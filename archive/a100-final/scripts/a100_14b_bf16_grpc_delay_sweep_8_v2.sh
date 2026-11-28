#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' '用法  bash a100_14b_bf16_grpc_delay_sweep_8_v2.sh [--test] [--background] [--root DIR]' \
        '在 A100 同卡双模型上测试额外 RTT 0、10、20、30、40、50、100、200 ms，每档 60 条。' \
        '--test 每档只验证 1 条。与 a100_14b_bf16_single_gpu_v2.sh 放在同一目录。' \
        '可用 --draft-dir DIR 和 --target-dir DIR 指定已准备的模型。'
}

ROOT=/workspace/specedge-a100-bf16
DRAFT=
TARGET=
BACKGROUND=false
REQUESTS=60
RTT_LEVELS=(0 10 20 30 40 50 100 200)
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --background) BACKGROUND=true; shift ;;
        --test) REQUESTS=1; shift ;;
        --root|--draft-dir|--target-dir)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            case "$1" in
                --root) ROOT=$2 ;;
                --draft-dir) DRAFT=$2 ;;
                --target-dir) TARGET=$2 ;;
            esac
            shift 2
            ;;
        *) usage >&2; exit 2 ;;
    esac
done

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd -P)
SELF="$SCRIPT_DIR/$(basename -- "$0")"
LAUNCHER="$SCRIPT_DIR/a100_14b_bf16_single_gpu_v2.sh"
if [[ ! -f $LAUNCHER ]]; then
    printf '缺少同目录脚本 %s\n' "$LAUNCHER" >&2
    exit 1
fi
if [[ ! -x "$ROOT/upstream/.venv/bin/python" ]]; then
    printf '找不到已部署的 A100 环境 %s\n' "$ROOT" >&2
    exit 1
fi
ROOT=$(cd -- "$ROOT" && pwd -P)
arguments=(--root "$ROOT")
if [[ -n $DRAFT ]]; then arguments+=(--draft-dir "$DRAFT"); fi
if [[ -n $TARGET ]]; then arguments+=(--target-dir "$TARGET"); fi

RESULTS="$ROOT/results/a100-bf16-single-gpu-delay-sweep-8-v2"
if ((REQUESTS == 1)); then RESULTS="$RESULTS-test"; fi
mkdir -p "$RESULTS"
SWEEP=${SPECEDGE_A100_DELAY_SWEEP_8_V2_DIR:-}
if [[ -z $SWEEP ]]; then
    SWEEP=$(mktemp -d "$RESULTS/sweep-8-rtt-$(date +%Y%m%d-%H%M%S)_XXXXXX")
fi
INDEX="$SWEEP/trials.tsv"

if "$BACKGROUND"; then
    if ((REQUESTS == 1)); then arguments+=(--test); fi
    SPECEDGE_A100_DELAY_SWEEP_8_V2_DIR="$SWEEP" nohup bash "$SELF" "${arguments[@]}" \
        > "$SWEEP/console.log" 2>&1 < /dev/null &
    printf '%s\n' "$!" > "$SWEEP/pid"
    printf 'A100 八档延迟实验已在后台启动，PID %s\n' "$!"
    printf '进度日志 %s/console.log\n结果索引 %s\n' "$SWEEP" "$INDEX"
    exit 0
fi

run_delay() {
    python3 -u - "$LAUNCHER" "$@" <<'PY'
import argparse
import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

launcher = Path(sys.argv[1])
parser = argparse.ArgumentParser()
parser.add_argument("rtt_ms", type=int)
parser.add_argument("--full", action="store_true")
parser.add_argument("--trial-dir", type=Path, required=True)
parser.add_argument("--root", type=Path, default=Path("/workspace/specedge-a100-bf16"))
parser.add_argument("--draft-dir", type=Path)
parser.add_argument("--target-dir", type=Path)
args = parser.parse_args(sys.argv[2:])
if args.rtt_ms < 0:
    parser.error("额外 RTT 需为非负整数")
leg_seconds = args.rtt_ms / 2000

suffix = "full" if args.full else "test"
run = args.trial_dir.resolve()
run.mkdir()
print(f"延迟实验目录 {run}", flush=True)

source = launcher.read_text(encoding="utf-8")
edits = {
    'with socket.socket() as listener:\n'
    '    listener.bind(("127.0.0.1", 0))\n'
    '    endpoint = f"127.0.0.1:{listener.getsockname()[1]}"':
        'listen_endpoint = os.environ["SPECEDGE_DELAY_VERIFIER"]\n'
        'endpoint = os.environ["SPECEDGE_DELAY_PROXY"]',
    'f\'server.add_insecure_port("{endpoint}")\'':
        'f\'server.add_insecure_port("{listen_endpoint}")\'',
    'results = root / "results" / group':
        'results = Path(os.environ["SPECEDGE_DELAY_TRIAL_DIR"]) / "specedge-results"',
}
for prior, updated in edits.items():
    if source.count(prior) != 1:
        raise SystemExit("单卡脚本版本不匹配，请用同批提供的原版文件。")
    source = source.replace(prior, updated)
adapter = run / "a100_14b_bf16_single_gpu_delay_v2_adapter.sh"
adapter.write_text(source, encoding="utf-8")


class DelayLink:
    def __init__(self, target_port):
        self.target_port = target_port
        self.connections = set()
        self.errors = []
        self.accepted = 0
        self.directions = {
            name: {"bytes": 0, "chunks": 0, "delay_sum_ms": 0.0}
            for name in ("draft_to_target", "target_to_draft")
        }

    async def forward(self, reader, writer, name):
        pending = asyncio.Queue(maxsize=64)
        loop = asyncio.get_running_loop()

        async def receive():
            while True:
                data = await reader.read(65536)
                await pending.put((loop.time(), data))
                if not data:
                    break

        async def deliver():
            while True:
                arrival, data = await pending.get()
                remaining = arrival + leg_seconds - loop.time()
                if remaining > 0:
                    await asyncio.sleep(remaining)
                if not data:
                    if writer.can_write_eof():
                        writer.write_eof()
                        await writer.drain()
                    return
                stats = self.directions[name]
                stats["bytes"] += len(data)
                stats["chunks"] += 1
                stats["delay_sum_ms"] += 1000 * (loop.time() - arrival)
                writer.write(data)
                await writer.drain()

        await run_pair(receive(), deliver())

    def accept(self, reader, writer):
        task = asyncio.create_task(self.handle(reader, writer))
        self.connections.add(task)
        task.add_done_callback(self.connections.discard)

    async def handle(self, reader, writer):
        remote = None
        self.accepted += 1
        try:
            incoming, remote = await asyncio.wait_for(
                asyncio.open_connection("127.0.0.1", self.target_port), timeout=10,
            )
            await run_pair(self.forward(reader, remote, "draft_to_target"),
                           self.forward(incoming, writer, "target_to_draft"))
        except (OSError, asyncio.TimeoutError) as error:
            self.errors.append(f"{type(error).__name__}: {error}")
        finally:
            for stream in (writer, remote):
                if stream is not None:
                    stream.close()
            for stream in (writer, remote):
                if stream is not None:
                    with suppress(OSError, asyncio.TimeoutError):
                        await asyncio.wait_for(stream.wait_closed(), timeout=2)


async def run_pair(*coroutines):
    tasks = [asyncio.create_task(coroutine) for coroutine in coroutines]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def main():
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        target_port = reserved.getsockname()[1]
        link = DelayLink(target_port)
        server = await asyncio.start_server(link.accept, "127.0.0.1", 0)
    local_proxy = f"127.0.0.1:{server.sockets[0].getsockname()[1]}"
    local_verifier = f"127.0.0.1:{target_port}"
    client_result = None
    process = None
    started = time.monotonic()
    try:
        async with server:
            print(f"额外 RTT {args.rtt_ms} ms | 单向 {1000 * leg_seconds:g} ms | 本机 → {local_proxy} → {local_verifier}", flush=True)
            command = ["bash", str(adapter), "--root", str(args.root.expanduser().resolve())]
            if args.full:
                command.append("--full")
            for flag, value in (("--draft-dir", args.draft_dir), ("--target-dir", args.target_dir)):
                if value is not None:
                    command.extend((flag, str(value.expanduser().resolve())))
            env = dict(os.environ, SPECEDGE_DELAY_VERIFIER=local_verifier, SPECEDGE_DELAY_PROXY=local_proxy,
                       SPECEDGE_DELAY_TRIAL_DIR=str(run))
            for key in ("no_proxy", "NO_PROXY"):
                env[key] = ",".join(filter(None, (env.get(key, ""), "127.0.0.1", "localhost")))
            process = await asyncio.create_subprocess_exec(
                *command, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
            with (run / "client-console.log").open("w", encoding="utf-8", buffering=1) as console:
                async for raw_line in process.stdout:
                    line = raw_line.decode("utf-8", errors="replace")
                    print(line, end="", flush=True)
                    console.write(line)
                    if line.startswith("结果目录 "):
                        client_result = line.removeprefix("结果目录 ").strip()
            await process.wait()
    finally:
        if process is not None and process.returncode is None:
            with suppress(ProcessLookupError):
                process.send_signal(signal.SIGINT)
            try:
                await asyncio.wait_for(process.wait(), timeout=25)
            except asyncio.TimeoutError:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
        pending = list(link.connections)
        for connection in pending:
            connection.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for stats in link.directions.values():
            total = stats.pop("delay_sum_ms")
            stats["mean_proxy_hold_ms"] = total / stats["chunks"] if stats["chunks"] else None
        metadata = {
            "added_rtt_ms": args.rtt_ms,
            "added_one_way_ms": 1000 * leg_seconds,
            "proxy_endpoint": local_proxy,
            "target_endpoint": local_verifier,
            "mode": suffix,
            "startup_and_client_wall_seconds": time.monotonic() - started,
            "client_result_dir": client_result,
            "client_exit_status": None if process is None else process.returncode,
            "connections": link.accepted,
            "directions": link.directions,
            "proxy_errors": link.errors,
        }
        (run / "delay.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if process.returncode:
        raise SystemExit(process.returncode)
    if not client_result or any(not direction["chunks"] for direction in link.directions.values()):
        raise SystemExit(f"未找到有效的双向实验记录。查看 {run / 'delay.json'}")
    print(f"PASS | 延迟实验 +{args.rtt_ms} ms | {run}", flush=True)


asyncio.run(main())
PY
}

if [[ -e $INDEX ]]; then
    printf '结果目录已有实验索引 %s\n' "$INDEX" >&2
    exit 1
fi
printf 'added_rtt_ms\tstatus\ttrial_dir\n' > "$INDEX"
printf '八档实验目录 %s\n' "$SWEEP"
trial_args=("${arguments[@]}")
if ((REQUESTS == 60)); then trial_args+=(--full); fi
for rtt in "${RTT_LEVELS[@]}"; do
    printf '\n[%s] 开始额外 RTT +%s ms，%s 条请求\n' "$(date '+%F %T')" "$rtt" "$REQUESTS"
    log="$SWEEP/rtt-${rtt}ms.log"
    status=0
    trial="$SWEEP/rtt-${rtt}ms"
    run_delay "$rtt" --trial-dir "$trial" "${trial_args[@]}" 2>&1 | tee "$log" || status=$?
    if ((status != 0)) || [[ ! -s "$trial/delay.json" ]]; then
        printf '%s\tFAILED\t%s\n' "$rtt" "$trial" >> "$INDEX"
        printf '延迟组 +%s ms 未完成，已停止。查看 %s\n' "$rtt" "$log" >&2
        if ((status == 0)); then status=1; fi
        exit "$status"
    fi
    printf '%s\tPASS\t%s\n' "$rtt" "$trial" >> "$INDEX"
done

python3 - "$INDEX" "$REQUESTS" <<'PY'
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
import sys


def load_rounds(path):
    with path.open() as result:
        return [json.loads(line) for line in result if line.strip()]


index = Path(sys.argv[1])
expected_requests = int(sys.argv[2])
with index.open() as source:
    trials = list(csv.DictReader(source, delimiter="\t"))
if [int(row["added_rtt_ms"]) for row in trials] != [0, 10, 20, 30, 40, 50, 100, 200]:
    raise SystemExit("八档延迟清单不完整。")

summary = []
all_comparisons = {}
for trial in trials:
    rtt = int(trial["added_rtt_ms"])
    trial_dir = Path(trial["trial_dir"])
    info = json.loads((trial_dir / "delay.json").read_text())
    run = Path(info["client_result_dir"])
    if trial["status"] != "PASS" or info["added_rtt_ms"] != rtt or info["client_exit_status"] != 0:
        raise SystemExit(f"延迟 +{rtt} ms 的运行状态不一致。查看 {trial_dir}")
    server = load_rounds(run / "server.jsonl")
    client = load_rounds(run / "client_0.jsonl")
    answers = {row["req_idx"]: row for row in load_rounds(run / "requests.jsonl")}
    manifest = json.loads((run / "requests-selected.json").read_text())
    signature = manifest, (run / "dataset.sha256").read_text().strip()
    groups = defaultdict(list)
    for draft_row, target_row in zip(client, server, strict=True):
        if bool(draft_row["target"]["prefill"]) != bool(target_row["target"]["prefill"]):
            raise SystemExit(f"延迟 +{rtt} ms 的预填充轮未对齐。查看 {run}")
        groups[draft_row["req_idx"]].append((draft_row, target_row))
    if (len(groups) != expected_requests or set(groups) != set(answers)
        or sorted(groups) != [row["req_idx"] for row in manifest]
        or any([row["step_idx"] for row, _ in rounds] != list(range(len(rounds)))
               for rounds in groups.values())):
        raise SystemExit(f"延迟 +{rtt} ms 的请求数或轮次异常。查看 {run}")
    decode = [pair for rounds in groups.values() for pair in rounds[1:-1]]
    if not decode:
        raise SystemExit(f"延迟 +{rtt} ms 没有可汇总的解码轮。查看 {run}")
    waits = [client_row["target"]["client_wait"] for client_row, _ in decode]
    verify = [server_row["target"]["server_end_to_end_t"] for _, server_row in decode]
    elapsed = sum(row["draft"]["end_to_end"] + row["target"]["end_to_end"] for row, _ in decode)
    decode_tokens = sum(row["num_accepted_tokens"] for row, _ in decode)
    tokens = sum(len(row["token_ids"]) for row in answers.values())
    timed_ms = sum(row["comparison_latency_ms"] for row in answers.values())
    if not tokens or timed_ms <= 0 or not decode_tokens or elapsed <= 0:
        raise SystemExit(f"延迟 +{rtt} ms 缺少有效的 token 或计时。查看 {run}")
    token_ms = timed_ms / tokens
    if rtt == 0:
        baseline_wait = mean(waits)
        baseline_ms = token_ms
        baseline_signature = signature
        reference = answers
    if signature != baseline_signature:
        raise SystemExit(f"延迟 +{rtt} ms 的数据集或清单与 0 ms 档不一致。")
    checks = []
    for req_idx in sorted(answers):
        row, ref = answers[req_idx], reference[req_idx]
        same_input = (row["prompt_token_ids"], row["eos_token_id"]) == (ref["prompt_token_ids"], ref["eos_token_id"])
        actual, expected = row["token_ids"], ref["token_ids"]
        first = next((pos for pos, (a, b) in enumerate(zip(actual, expected), 1) if a != b), None)
        if first is None and len(actual) != len(expected):
            first = min(len(actual), len(expected)) + 1
        checks.append({"req_idx": req_idx,
                       "status": ("input_mismatch" if not same_input else "match" if first is None else "output_mismatch"),
                       "first_divergent_token": first if same_input else None})
    all_comparisons[str(rtt)] = checks
    (trial_dir / "token-comparison.json").write_text(json.dumps(checks, indent=2) + "\n")
    summary.append({
        "added_rtt_ms": rtt, "requests": len(groups), "decode_rounds": len(decode),
        "comparison_output_tokens": tokens,
        "comparison_timed_seconds": round(timed_ms / 1000, 6),
        "comparison_ms_per_token": round(token_ms, 3),
        "ms_per_token_change_vs_zero_percent": round((token_ms / baseline_ms - 1) * 100, 3),
        "median_ttft_ms": round(median(row["ttft_ms"] for row in answers.values()), 3),
        "median_comparison_latency_ms": round(median(row["comparison_latency_ms"] for row in answers.values()), 3),
        "mean_client_wait_ms": round(mean(waits), 3),
        "p50_client_wait_ms": round(median(waits), 3),
        "p95_client_wait_ms": round(sorted(waits)[math.ceil(0.95 * len(waits)) - 1], 3),
        "mean_client_wait_change_vs_zero_ms": round(mean(waits) - baseline_wait, 3),
        "mean_server_inference_ms": round(mean(verify), 3),
        "decode_ms_per_token": round(elapsed / decode_tokens, 3),
        "decode_tokens_per_second": round(1000 * decode_tokens / elapsed, 3),
        "mean_proxy_hold_ms_draft_to_target": info["directions"]["draft_to_target"]["mean_proxy_hold_ms"],
        "mean_proxy_hold_ms_target_to_draft": info["directions"]["target_to_draft"]["mean_proxy_hold_ms"],
        "prompt_mismatches_vs_zero": sum(row["status"] == "input_mismatch" for row in checks),
        "token_matches_vs_zero": sum(row["status"] == "match" for row in checks),
        "output_mismatches_vs_zero": sum(row["status"] == "output_mismatch" for row in checks),
    })

destination = index.with_name("latency-summary.csv")
with destination.open("x", newline="") as result:
    writer = csv.DictWriter(result, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
(index.with_name("summary.json")).write_text(json.dumps({
    "comparison_scope": "draft initialization to verified batch reaching common cap or EOS",
    "round_scope": "ordinary decode rounds excluding prefill and terminal rounds",
    "trials": summary,
    "token_comparisons_vs_zero_ms": all_comparisons,
}, indent=2) + "\n")
print(f"延迟汇总 {destination}")
PY
printf '\nPASS | A100 八档延迟实验完成 | %s 档共 %s 条 | %s\n' \
    "${#RTT_LEVELS[@]}" "$(( ${#RTT_LEVELS[@]} * REQUESTS ))" "$INDEX"
