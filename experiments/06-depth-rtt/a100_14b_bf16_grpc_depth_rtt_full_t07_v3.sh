#!/usr/bin/env bash
set -euo pipefail

# A background run re-executes this file and extracts its own independent copy.
export SPECEDGE_DEPTH_RTT_SINGLE_ENTRY="$(cd -- "$(dirname -- "$0")" && pwd -P)/$(basename -- "$0")"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT

cat > "$stage/a100_14b_bf16_single_gpu_grpc_t07_v3.sh" <<'SPECEDGE_RTT_GRPC_LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' '用法  bash a100_14b_bf16_single_gpu_grpc_t07_v3.sh [--prepare | --full] [--root DIR] [--draft-dir DIR] [--target-dir DIR] [--depth N]' \
        'A100 同卡 gRPC，验证温度固定 0.7，默认树深 4、树预算 32。' \
        '--prepare 只准备 1.7B 权重。--full 跑正式 60 条。'
}

ROOT=/workspace/specedge-a100-bf16
TARGET=/workspace/models/Qwen3-14B-ms
DRAFT=/workspace/models/Qwen3-1.7B
MODE=test
DEPTH=4
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --prepare|--full)
            if [[ $MODE != test ]]; then usage >&2; exit 2; fi
            MODE=${1#--}
            shift
            ;;
        --root|--target-dir|--draft-dir|--depth)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            case "$1" in
                --root) ROOT=$2 ;;
                --target-dir) TARGET=$2 ;;
                --draft-dir) DRAFT=$2 ;;
                --depth)
                    if [[ ! $2 =~ ^[2-7]$ ]]; then usage >&2; exit 2; fi
                    DEPTH=$2
                    ;;
            esac
            shift 2
            ;;
        *) usage >&2; exit 2 ;;
    esac
done

UPSTREAM="$ROOT/upstream"
PYTHON="$UPSTREAM/.venv/bin/python"
REV=1edcaf02ffc41a7b57726450c5357ed216a3b9bc
if [[ ! -x $PYTHON || ! -s "$TARGET/config.json" ]]; then
    printf '%s\n' '找不到已经通过 A100 基线测试的 Python 环境或 14B 权重。' >&2
    exit 1
fi
if [[ $(git -C "$UPSTREAM" rev-parse HEAD) != "$REV" || -n $(git -C "$UPSTREAM" status --porcelain) ]]; then
    printf '需要干净的作者源码 %s。\n' "$REV" >&2
    exit 1
fi

check_draft() {
    "$PYTHON" - "$DRAFT" <<'PY'
import json
from pathlib import Path
import sys

model = Path(sys.argv[1])
try:
    config = json.loads((model / "config.json").read_text())
    if (config.get("model_type"), config.get("hidden_size"), config.get("num_hidden_layers")) != ("qwen3", 2048, 28):
        raise ValueError("unexpected model")
    manifest = model / "model.safetensors.index.json"
    index = json.loads(manifest.read_text()) if manifest.is_file() else {}
    shards = set(index.get("weight_map", {}).values()) or {"model.safetensors"}
    sizes = [(model / name).stat().st_size for name in shards]
    complete = all(sizes) and sum(sizes) >= index.get("metadata", {}).get("total_size", 1)
    complete &= all((model / name).stat().st_size > 0 for name in ("tokenizer.json", "tokenizer_config.json"))
except (OSError, ValueError, TypeError):
    complete = False
raise SystemExit(0 if complete else 1)
PY
}

if ! check_draft; then
    mkdir -p "$DRAFT"
    printf '准备 Qwen3-1.7B 权重到 %s\n' "$DRAFT"
    if command -v ms-hub >/dev/null; then
        downloader=(ms-hub)
    elif [[ -x "$HOME/.venvs/modelscope-download/bin/ms-hub" ]]; then
        downloader=("$HOME/.venvs/modelscope-download/bin/ms-hub")
    elif [[ -x "$ROOT/uv-tool/bin/uv" ]]; then
        downloader=("$ROOT/uv-tool/bin/uv" tool run --from modelscope-hub==0.7.2 ms-hub)
    elif command -v uv >/dev/null; then
        downloader=(uv tool run --from modelscope-hub==0.7.2 ms-hub)
    else
        printf '%s\n' '找不到魔搭下载工具或 uv。可用 --draft-dir 指定已上传的完整权重。' >&2
        exit 1
    fi
    "${downloader[@]}" --endpoint https://modelscope.cn download Qwen/Qwen3-1.7B --local-dir "$DRAFT"
    if ! check_draft; then
        printf '1.7B 权重目录缺少完整文件 %s\n' "$DRAFT" >&2
        exit 1
    fi
fi
printf 'READY | 草稿权重 %s\n' "$DRAFT"
if [[ $MODE == prepare ]]; then exit 0; fi

ROOT=$(cd -- "$ROOT" && pwd -P)
TARGET=$(cd -- "$TARGET" && pwd -P)
DRAFT=$(cd -- "$DRAFT" && pwd -P)
UPSTREAM="$ROOT/upstream"
export HF_HUB_OFFLINE=1
export PYTHONPATH="$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$UPSTREAM"
exec "$UPSTREAM/.venv/bin/python" -O -u - "$ROOT" "$TARGET" "$DRAFT" "$MODE" "$REV" "$DEPTH" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
from statistics import median
import subprocess
import sys
import tempfile
import time

import grpc
import torch
import yaml

root, target, draft = map(Path, sys.argv[1:4])
mode, revision, depth = sys.argv[4:]
for directory, name, hidden, layers in (
    (target, "Qwen3-14B", 5120, 40),
    (draft, "Qwen3-1.7B", 2048, 28),
):
    config = json.loads((directory / "config.json").read_text())
    model_shape = (config.get("model_type"), config.get("hidden_size"), config.get("num_hidden_layers"))
    if model_shape != ("qwen3", hidden, layers) or config.get("torch_dtype", config.get("dtype")) != "bfloat16":
        raise SystemExit(f"任务 6 要求 {name} BF16 原版权重。请检查 {directory / 'config.json'}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch 看不到 CUDA。")
gpu = torch.cuda.get_device_name(0)
if "A100" not in gpu or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit(f"cuda:0 需要是支持 BF16 的 A100，当前设备为 {gpu}。")
print(f"{gpu} | 两个模型都使用 cuda:0", flush=True)

group = f"a100-bf16-single-gpu-grpc-t07-v3-depth-{depth}" + ("-test" if mode == "test" else "")
results = root / "results" / group
results.mkdir(parents=True, exist_ok=True)
run = Path(tempfile.mkdtemp(prefix="run_", dir=results))
print(f"结果目录 {run}", flush=True)

if "qwen3" not in str(target).lower():
    alias = run / "Qwen3-14B"
    alias.symlink_to(target, target_is_directory=True)
    target = alias
if "qwen3" not in str(draft).lower():
    alias = run / "Qwen3-1.7B"
    alias.symlink_to(draft, target_is_directory=True)
    draft = alias

with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    endpoint = f"127.0.0.1:{listener.getsockname()[1]}"

config = yaml.safe_load(Path("config/specedge.example.yaml").read_text())
base, server_cfg, client_cfg = (config[key] for key in ("base", "server", "client"))
base.update(result_path=str(results), exp_name=run.name, dtype="bf16")
server_cfg.update(target_model=str(target), device="cuda:0", num_clients=1,
                  max_batch_size=1, temperature=0.7, cache_prefill=False)
client_cfg.update(max_beam_len=int(depth), max_budget=32)
client_cfg["proactive"]["type"] = "excluded"
client_cfg.update(host=endpoint, draft_model=str(draft))
if mode == "test":
    client_cfg.update(max_request_num=1, max_new_tokens=22, sample_req_cnt=1)
config.update(upstream_commit=revision, gpu=gpu, torch_seed_applied=True, topology="two models on cuda:0 via loopback gRPC",
              capture_version=2)
config_path = run / "config.yaml"
config_path.write_text(yaml.safe_dump(config, sort_keys=False))
dataset = Path("data/specbench_prompts.jsonl").read_bytes()
prompts = [json.loads(line) for line in dataset.splitlines() if line.strip()]
request_ids = list(range(1)) if mode == "test" else list(range(0, len(prompts), 8))
if len(request_ids) != (1 if mode == "test" else 60):
    raise SystemExit("请求数量与锁定的 SpecBench 清单不一致。")
selected = [{"req_idx": idx, "question_id": prompts[idx]["question_id"],
             "category": prompts[idx]["category"]} for idx in request_ids]
(run / "requests-selected.json").write_text(json.dumps(selected, indent=2) + "\n")
(run / "dataset.sha256").write_text(hashlib.sha256(dataset).hexdigest() + "\n")

# Preserve the upstream entry point and keep the parent and worker logs separate.
server_source = Path("src/script/batch_server.py").read_text()
bind_statement = 'server.add_insecure_port("[::]:8000")'
if server_source.count(bind_statement) != 1:
    raise SystemExit("找不到锁定版本的验证端监听入口。")
server_source = server_source.replace(bind_statement, f'server.add_insecure_port("{endpoint}")')
server_adapter = run / "batch_server_single_gpu_adapter.py"
server_adapter.write_text("""\
import functools
import log
import logging
import multiprocessing
from strategy.server_verify.specexec.grpc import InferenceController
from config import SpecEdgeBatchServerConfig as _server_config
from util import set_seed as _set_worker_seed

_author_log_config = log.get_default_log_config
_author_emit = log.ResultHandler.emit
_author_loop = InferenceController.loop

def emit_and_flush(handler, record):
    _author_emit(handler, record)
    handler.file.flush()

def separate_parent_log(directory, name):
    if name == "server" and multiprocessing.current_process().name == "MainProcess":
        name = "server_grpc"
    return _author_log_config(directory, name)

@functools.wraps(_author_loop)
def loop_and_drain_logs(controller):
    try:
        _set_worker_seed(_server_config.seed)
        log.get_logger().info("Verifier Torch seed: %s", _server_config.seed)
        return _author_loop(controller)
    finally:
        for logger in (logging.getLogger(), logging.getLogger("custom_log_result")):
            for handler in logger.handlers:
                listener = getattr(handler, "listener", None)
                if listener is not None:
                    listener.stop()
        logging.shutdown()

log.ResultHandler.emit = emit_and_flush
log.get_default_log_config = separate_parent_log
InferenceController.loop = loop_and_drain_logs
""" + server_source)

client_entry = """\
import asyncio
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import log
import torch
import specedge.network.grpc as wire
from script import client as author_client

original_encode = wire.encode

def encode(tensor):
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.contiguous().view(torch.int16)
    return original_encode(tensor)

wire.encode = encode
run = Path(sys.argv[1])
token_cap = int(sys.argv[2])
log.configure_logging(log.get_default_log_config(run, "client_0"))
log.log_unexpected_exception()

class MeasuredClient(author_client.SpecExecClient):
    def __init__(self, *args, **kwargs):
        self.started = perf_counter_ns()
        self.rounds = []
        super().__init__(*args, **kwargs)

    async def _cycle(self, req_idx, step_idx, prefill=False):
        tokens = await super()._cycle(req_idx, step_idx, prefill)
        self.rounds.append(dict(returned_tokens=tokens.numel(),
                                elapsed_ms=(perf_counter_ns() - self.started) / 1e6))
        return tokens

    async def generate(self, req_idx):
        await super().generate(req_idx)
        sequence = self._prefix_tokens[0].tolist()
        prompt = sequence[:self._num_original_tokens]
        raw_tokens = sequence[self._num_original_tokens:]
        tokens = raw_tokens[:token_cap]
        eos = self._tokenizer.eos_token_id
        if eos in tokens:
            tokens = tokens[:tokens.index(eos) + 1]
        if not tokens:
            raise RuntimeError(f"请求 {req_idx} 没有生成 token。")
        count = 0
        for point in self.rounds:
            count += point["returned_tokens"]
            if count >= len(tokens):
                comparison_ms = point["elapsed_ms"]
                break
        else:
            raise RuntimeError(f"请求 {req_idx} 的逐轮日志未覆盖最终输出。")
        row = dict(req_idx=req_idx, prompt_token_ids=prompt, token_ids=tokens,
                   raw_token_ids=raw_tokens, eos_token_id=eos,
                   comparison_output_tokens=len(tokens), text=self._tokenizer.decode(tokens, skip_special_tokens=True),
                   ttft_ms=self.rounds[0]["elapsed_ms"], comparison_latency_ms=comparison_ms,
                   verified_latency_ms=self.rounds[-1]["elapsed_ms"], rounds=self.rounds)
        print(json.dumps(row, ensure_ascii=False), file=trace, flush=True)

author_client.SpecExecClient = MeasuredClient
with (run / "requests.jsonl").open("x", encoding="utf-8") as trace:
    asyncio.run(author_client.main())
"""
values = {key: base[key] for key in ("result_path", "exp_name", "seed", "max_len", "dtype")}
values.update({key: value for key, value in client_cfg.items() if key != "proactive"})
values.update({f"proactive_{key}": value for key, value in client_cfg["proactive"].items()})
values.update(optimization=config["opt"], process_name="client_0", device="cuda:0", client_idx=0)
client_env = dict(os.environ, **{f"SPECEDGE_{key.upper()}": str(value) for key, value in values.items()})


def stop(process, timeout, process_group=False):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        if process_group:
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


with (run / "server-console.log").open("w") as console, (run / "gpu-vram.csv").open("w") as memory:
    # Sample the host throughout the overlap of the verifier and the draft client.
    sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,name,memory.used,memory.total",
                                "--format=csv,noheader,nounits", "-l", "1"], stdout=memory)
    verifier = None
    try:
        verifier = subprocess.Popen(
            [sys.executable, "-O", "-u", str(server_adapter), "--config", str(config_path)],
            stdout=console, stderr=subprocess.STDOUT, start_new_session=True,
        )
        print(f"正在加载 14B 验证端，随后启动同卡草稿 {draft.name}。", flush=True)
        ready_log = run / "server.log"
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline and verifier.poll() is None:
            if ready_log.is_file() and "Prefill caching is disabled" in ready_log.read_text(errors="replace"):
                break
            if "out of memory" in (run / "server-console.log").read_text(errors="replace").lower():
                break
            time.sleep(1)
        if not ready_log.is_file() or "Prefill caching is disabled" not in ready_log.read_text(errors="replace"):
            raise SystemExit(f"14B 验证端未就绪，查看 {run / 'server-console.log'}")
        with grpc.insecure_channel(endpoint) as channel:
            grpc.channel_ready_future(channel).result(timeout=10)
        print(f"本机验证端已就绪 {endpoint} | 温度 {server_cfg['temperature']} | 树深 {client_cfg['max_beam_len']} | {len(selected)} 条请求", flush=True)
        subprocess.run([sys.executable, "-O", "-u", "-c", client_entry, str(run),
                        str(client_cfg["max_new_tokens"])], env=client_env, check=True)
    finally:
        if verifier is not None:
            stop(verifier, 20, process_group=True)
        stop(sampler, 5)

if f"Verifier Torch seed: {base['seed']}" not in (run / "server.log").read_text(errors="replace"):
    raise SystemExit(f"验证进程未确认采样种子。查看 {run / 'server.log'}")
client_log = (run / "client_0.log").read_text(errors="replace")
finished = [int(value) for value in re.findall(r"Finished generating sequence req_idx=(\d+)\s*$", client_log, re.M)]
if sorted(finished) != request_ids:
    raise SystemExit(f"实际完成 {len(finished)} 条，请求清单不符。查看 {run / 'client_0.log'}")
with (run / "client_0.jsonl").open() as trace:
    client_rows = [json.loads(line) for line in trace if line.strip()]
with (run / "server.jsonl").open() as trace:
    server_rows = [json.loads(line) for line in trace if line.strip()]
if not client_rows or len(client_rows) != len(server_rows):
    raise SystemExit(f"请求已完成，计时日志行数需核对：客户端 {len(client_rows)}，服务端 {len(server_rows)}。{run}")
if [bool(row["target"]["prefill"]) for row in client_rows] != [bool(row["target"]["prefill"]) for row in server_rows]:
    raise SystemExit(f"两侧日志的预填充轮次不一致。查看 {run}")
answers = [json.loads(line) for line in (run / "requests.jsonl").read_text().splitlines()]
if sorted(row["req_idx"] for row in answers) != request_ids or sum(len(row["rounds"]) for row in answers) != len(client_rows):
    raise SystemExit(f"输出或逐轮记录不完整。查看 {run}")
tokens = sum(row["comparison_output_tokens"] for row in answers)
elapsed_ms = sum(row["comparison_latency_ms"] for row in answers)
summary = {
    "requests": len(answers), "validation_rounds": len(client_rows),
    "temperature": server_cfg["temperature"], "tree_depth": client_cfg["max_beam_len"],
    "torch_seed_applied": True,
    "tree_budget": client_cfg["max_budget"], "proactive": client_cfg["proactive"]["type"],
    "comparison_output_tokens": tokens, "comparison_timed_seconds": elapsed_ms / 1000,
    "comparison_ms_per_token": elapsed_ms / tokens,
    "median_ttft_ms": median(row["ttft_ms"] for row in answers),
    "median_comparison_latency_ms": median(row["comparison_latency_ms"] for row in answers),
    "client_wait_seconds": sum(row["target"]["client_wait"] for row in client_rows) / 1000,
    "server_inference_seconds": sum(row["target"]["server_end_to_end_t"] for row in server_rows) / 1000,
    "timing_scope": "draft initialization to verified batch reaching common cap or EOS, loopback gRPC",
}
(run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
print(f"PASS | A100 单卡双模型完成 | {len(finished)} 条，{len(client_rows)} 轮 | {run}", flush=True)
PY
SPECEDGE_RTT_GRPC_LAUNCHER

cat > "$stage/a100_14b_bf16_grpc_depth_rtt_sweep_t07_v3.sh" <<'SPECEDGE_RTT_TREE_DEPTH_SWEEP'
#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' '用法  bash a100_14b_bf16_grpc_depth_rtt_full_t07_v3.sh [--test] [--background] [--root DIR]' \
        'A100 同卡 gRPC，固定 14B + 1.7B BF16、验证温度 0.7、树预算 32、excluded。' \
        '正式测额外 RTT 0、20、50、100 ms 和树深 2–7，共 24 组、每组 60 条。' \
        '--test 测 RTT 0、100 ms 和深度 2、7，共 4 组、每组 1 条。' \
        '默认前台，--background 后台运行。' \
        '可用 --draft-dir DIR 和 --target-dir DIR 指定已准备的模型。'
}

ROOT=/workspace/specedge-a100-bf16
DRAFT=
TARGET=
BACKGROUND=false
REQUESTS=60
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
SELF="${SPECEDGE_DEPTH_RTT_SINGLE_ENTRY:?缺少独立脚本路径}"
LAUNCHER="$SCRIPT_DIR/a100_14b_bf16_single_gpu_grpc_t07_v3.sh"
if [[ ! -f $LAUNCHER ]]; then
    printf '缺少同目录脚本 %s\n' "$LAUNCHER" >&2
    exit 1
fi
if [[ ! -x "$ROOT/upstream/.venv/bin/python" ]]; then
    printf '找不到已部署的 A100 环境 %s\n' "$ROOT" >&2
    exit 1
fi
ROOT=$(cd -- "$ROOT" && pwd -P)
PYTHON="$ROOT/upstream/.venv/bin/python"
arguments=(--root "$ROOT")
if [[ -n $DRAFT ]]; then arguments+=(--draft-dir "$DRAFT"); fi
if [[ -n $TARGET ]]; then arguments+=(--target-dir "$TARGET"); fi

RESULTS="$ROOT/results/a100-bf16-single-gpu-depth-rtt-t07-v3"
if ((REQUESTS == 1)); then RESULTS="$RESULTS-test"; fi
mkdir -p "$RESULTS"
SWEEP=${SPECEDGE_A100_DEPTH_RTT_FULL_T07_DIR:-}
if [[ -z $SWEEP ]]; then
    SWEEP=$(mktemp -d "$RESULTS/run_$(date +%Y%m%d-%H%M%S)_XXXXXX")
fi
INDEX="$SWEEP/trials.tsv"

if "$BACKGROUND"; then
    if ((REQUESTS == 1)); then arguments+=(--test); fi
    SPECEDGE_A100_DEPTH_RTT_FULL_T07_DIR="$SWEEP" nohup bash "$SELF" "${arguments[@]}" \
        > "$SWEEP/console.log" 2>&1 < /dev/null &
    printf '%s\n' "$!" > "$SWEEP/pid"
    printf 'A100 树深 × RTT 实验已在后台启动，PID %s\n' "$!"
    printf '进度日志 %s/console.log\n结果索引 %s\n' "$SWEEP" "$INDEX"
    exit 0
fi

run_delay() {
    "$PYTHON" -u - "$LAUNCHER" "$@" <<'PY'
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
parser.add_argument("depth", type=int, choices=range(2, 8))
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
print(f"树深和延迟实验目录 {run}", flush=True)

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
adapter = run / "a100_14b_bf16_single_gpu_delay_t07_v3_adapter.sh"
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
            command = ["bash", str(adapter), "--root", str(args.root.expanduser().resolve()),
                       "--depth", str(args.depth)]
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
            "depth": args.depth,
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
    print(f"PASS | 深度 {args.depth} | 额外 RTT +{args.rtt_ms} ms | {run}", flush=True)


asyncio.run(main())
PY
}

if [[ -e $INDEX ]]; then
    printf '结果目录已有实验索引 %s\n' "$INDEX" >&2
    exit 1
fi
printf 'added_rtt_ms\tdepth\tstatus\ttrial_dir\n' > "$INDEX"
printf '实验总目录 %s\n' "$SWEEP"
trial_args=("${arguments[@]}")
if ((REQUESTS == 60)); then trial_args+=(--full); fi
schedule="$SWEEP/schedule.tsv"
"$PYTHON" - "$REQUESTS" <<'PY' > "$schedule"
import random
import sys
from itertools import product

rtts, depths = ([0, 20, 50, 100], range(2, 8)) if sys.argv[1] == "60" else ([0, 100], (2, 7))
groups = list(product(rtts, depths))
random.Random(42).shuffle(groups)
for rtt, depth in groups:
    print(f"{rtt}\t{depth}")
PY
groups=$(awk 'END { print NR }' "$schedule")
completed=0
while IFS=$'\t' read -r rtt depth; do
    printf '\n[%s] 第 %s/%s 组 | 深度 %s | 额外 RTT +%s ms | %s 条请求\n' \
        "$(date '+%F %T')" "$((completed + 1))" "$groups" "$depth" "$rtt" "$REQUESTS"
    trial="$SWEEP/rtt-${rtt}ms-depth-$depth"
    log="$trial.log"
    status=0
    run_delay "$rtt" "$depth" --trial-dir "$trial" "${trial_args[@]}" 2>&1 | tee "$log" || status=$?
    if ((status != 0)) || [[ ! -s "$trial/delay.json" ]]; then
        printf '%s\t%s\tFAILED\t%s\n' "$rtt" "$depth" "$trial" >> "$INDEX"
        printf '深度 %s、额外 RTT +%s ms 未完成，已停止。查看 %s\n' "$depth" "$rtt" "$log" >&2
        if ((status == 0)); then status=1; fi
        exit "$status"
    fi
    printf '%s\t%s\tPASS\t%s\n' "$rtt" "$depth" "$trial" >> "$INDEX"
    completed=$((completed + 1))
done < "$schedule"

"$PYTHON" - "$INDEX" "$REQUESTS" <<'PY'
from collections import defaultdict
import csv
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

import yaml


def load_rounds(path):
    with path.open() as result:
        return [json.loads(line) for line in result if line.strip()]


index = Path(sys.argv[1])
expected_requests = int(sys.argv[2])
with index.open() as source:
    trials = list(csv.DictReader(source, delimiter="\t"))
rtts, depths = ([0, 20, 50, 100], list(range(2, 8))) if expected_requests == 60 else ([0, 100], [2, 7])
conditions = [(int(row["added_rtt_ms"]), int(row["depth"])) for row in trials]
if sorted(conditions) != list(product(rtts, depths)):
    raise SystemExit("树深 × RTT 的实验清单不完整。")

summary = []
all_comparisons = {}
by_condition = {}
references = {}
signature_ref = None
for (rtt, depth), trial in sorted(zip(conditions, trials), key=lambda pair: pair[0]):
    trial_dir = Path(trial["trial_dir"])
    info = json.loads((trial_dir / "delay.json").read_text())
    run = Path(info["client_result_dir"])
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    settings = cfg["client"]
    if (trial["status"] != "PASS" or (info["added_rtt_ms"], info["depth"]) != (rtt, depth)
        or info["client_exit_status"] != 0 or cfg["base"]["dtype"] != "bf16" or "A100" not in cfg["gpu"]
        or cfg["server"]["temperature"] != 0.7 or cfg.get("torch_seed_applied") is not True
        or settings["max_beam_len"] != depth or settings["max_budget"] != 32
        or settings["proactive"]["type"] != "excluded" or settings["max_new_tokens"] != (64 if expected_requests == 60 else 22)):
        raise SystemExit(f"深度 {depth}、额外 RTT +{rtt} ms 的配置或运行状态不一致。查看 {trial_dir}")
    server = load_rounds(run / "server.jsonl")
    client = load_rounds(run / "client_0.jsonl")
    answers = {row["req_idx"]: row for row in load_rounds(run / "requests.jsonl")}
    manifest = json.loads((run / "requests-selected.json").read_text())
    signature = manifest, (run / "dataset.sha256").read_text().strip()
    if signature_ref is None:
        signature_ref = signature
    if signature != signature_ref:
        raise SystemExit(f"深度 {depth}、额外 RTT +{rtt} ms 的数据集或清单与首组不一致。")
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
        raise SystemExit(f"深度 {depth}、额外 RTT +{rtt} ms 没有可汇总的解码轮。查看 {run}")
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
        references[depth] = mean(waits), token_ms, answers
    baseline_wait, baseline_ms, reference = references[depth]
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
    all_comparisons[f"rtt-{rtt}ms-depth-{depth}"] = checks
    (trial_dir / "token-comparison.json").write_text(json.dumps(checks, indent=2) + "\n")
    metrics = {
        "added_rtt_ms": rtt, "depth": depth, "temperature": 0.7, "torch_seed_applied": True,
        "requests": len(groups),
        "validation_rounds": len(client), "decode_rounds": len(decode),
        "comparison_output_tokens": tokens,
        "comparison_timed_seconds": round(timed_ms / 1000, 6),
        "comparison_ms_per_token": token_ms,
        "ms_per_token_change_vs_same_depth_zero_percent": round((token_ms / baseline_ms - 1) * 100, 3),
        "median_ttft_ms": round(median(row["ttft_ms"] for row in answers.values()), 3),
        "median_comparison_latency_ms": round(median(row["comparison_latency_ms"] for row in answers.values()), 3),
        "mean_client_wait_ms": round(mean(waits), 3),
        "p50_client_wait_ms": round(median(waits), 3),
        "p95_client_wait_ms": round(sorted(waits)[math.ceil(0.95 * len(waits)) - 1], 3),
        "mean_client_wait_change_vs_same_depth_zero_ms": round(mean(waits) - baseline_wait, 3),
        "mean_server_inference_ms": round(mean(verify), 3),
        "mean_draft_ms_per_decode_round": round(mean(row["draft"]["end_to_end"] for row, _ in decode), 3),
        "mean_returned_tokens_per_decode_round": round(decode_tokens / len(decode), 3),
        "decode_ms_per_token": round(elapsed / decode_tokens, 3),
        "decode_tokens_per_second": round(1000 * decode_tokens / elapsed, 3),
        "mean_proxy_hold_ms_draft_to_target": info["directions"]["draft_to_target"]["mean_proxy_hold_ms"],
        "mean_proxy_hold_ms_target_to_draft": info["directions"]["target_to_draft"]["mean_proxy_hold_ms"],
        "prompt_mismatches_vs_zero": sum(row["status"] == "input_mismatch" for row in checks),
        "token_matches_vs_zero": sum(row["status"] == "match" for row in checks),
        "output_mismatches_vs_zero": sum(row["status"] == "output_mismatch" for row in checks),
        "run_dir": str(run.relative_to(index.parent)),
    }
    by_condition[rtt, depth] = metrics
    summary.append(metrics)

reference_depth = 4 if 4 in depths else depths[0]
for row in summary:
    ref_ms = by_condition[row["added_rtt_ms"], reference_depth]["comparison_ms_per_token"]
    row["ms_per_token_change_vs_reference_depth_percent"] = round((row["comparison_ms_per_token"] / ref_ms - 1) * 100, 3)
fastest = {
    str(rtt): min((by_condition[rtt, d] for d in depths), key=lambda row: row["comparison_ms_per_token"])
    for rtt in rtts
}

destination = index.with_name("latency-summary.csv")
with destination.open("x", newline="") as result:
    writer = csv.DictWriter(result, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
(index.with_name("summary.json")).write_text(json.dumps({
    "rtt_levels_ms": rtts,
    "depths": depths,
    "reference_depth_within_rtt": reference_depth,
    "run_order": [{"added_rtt_ms": rtt, "depth": depth} for rtt, depth in conditions],
    "comparison_scope": "draft initialization to verified batch reaching common cap or EOS",
    "round_scope": "ordinary decode rounds excluding prefill and terminal rounds",
    "trials": summary,
    "fastest_measured_at_each_rtt": fastest,
    "token_comparisons_vs_same_depth_zero_ms": all_comparisons,
}, indent=2) + "\n")
for rtt, row in fastest.items():
    print(f"RTT +{rtt} ms 本轮最快 | 深度 {row['depth']} | {row['comparison_ms_per_token']:.2f} ms/token")
print(f"树深 × RTT 汇总 {destination}")
PY
printf '\nPASS | A100 树深 × RTT 实验完成 | %s 组共 %s 条 | %s\n' \
    "$completed" "$((completed * REQUESTS))" "$INDEX"
SPECEDGE_RTT_TREE_DEPTH_SWEEP

bash "$stage/a100_14b_bf16_grpc_depth_rtt_sweep_t07_v3.sh" "$@"
