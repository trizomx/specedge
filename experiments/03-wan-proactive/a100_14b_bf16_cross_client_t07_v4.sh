#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' '用法  bash a100_14b_bf16_cross_client_t07_v4.sh A100_HOST:PORT [--task proactive|depth] [--full]' \
        '在本地 5060 WSL 运行。默认试跑，每组 1 条。--full 每组 60 条，最多统计 64 个新 token。' \
        '--task proactive 跑任务 3，深度 4 下依次测 disabled、excluded、included。' \
        '--task depth 跑任务 4，included 下测深度 4、6。--compare-to DIR 可复用任务 3 的 included 目录。' \
        '可选 --model-dir DIR、--root DIR。先启动配套的 A100 0.7 验证端。'
}

if [[ ${1:-} == -h || ${1:-} == --help || $# == 0 ]]; then usage; exit 0; fi
ENDPOINT=$1
if [[ ! $ENDPOINT =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*:[0-9]{1,5}$ ]]; then usage >&2; exit 2; fi
shift
MODE=test
TASK=proactive
ROOT="$HOME/specedge-a100-bf16-draft"
MODEL=
COMPARE_TO=
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --full) MODE=full; shift ;;
        --test) MODE=test; shift ;;
        --task|--root|--model-dir|--compare-to)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            case "$1" in
                --task) TASK=$2 ;;
                --root) ROOT=$2 ;;
                --model-dir) MODEL=$2 ;;
                --compare-to) COMPARE_TO=$2 ;;
            esac
            shift 2
            ;;
        *) usage >&2; exit 2 ;;
    esac
done
case "$TASK" in
    proactive|depth) ;;
    *) usage >&2; exit 2 ;;
esac
if [[ $TASK != depth && -n $COMPARE_TO ]]; then usage >&2; exit 2; fi

SOURCE=${SPECEDGE_BF16_DRAFT_SOURCE:-"$HOME/specedge"}
if [[ ! -x "$SOURCE/.venv/bin/python" ]]; then
    printf '找不到已有的 5060 Python 环境 %s/.venv。\n' "$SOURCE" >&2
    exit 1
fi
PYTHON=$(cd -- "$SOURCE" && pwd -P)/.venv/bin/python
mkdir -p "$ROOT"
ROOT=$(cd -- "$ROOT" && pwd -P)
UPSTREAM="$ROOT/upstream"
REV=1edcaf02ffc41a7b57726450c5357ed216a3b9bc
if [[ ! -d "$UPSTREAM/.git" ]]; then
    git clone --quiet --local "$SOURCE" "$UPSTREAM"
    git -C "$UPSTREAM" checkout --quiet --detach "$REV"
fi
if [[ $(git -C "$UPSTREAM" rev-parse HEAD) != "$REV" || -n $(git -C "$UPSTREAM" status --porcelain) ]]; then
    printf '需要干净的作者源码 %s。请检查 %s。\n' "$REV" "$UPSTREAM" >&2
    exit 1
fi
if [[ -n $MODEL ]]; then MODEL=$(cd -- "$MODEL" && pwd -P); fi
if [[ -n $COMPARE_TO ]]; then COMPARE_TO=$(cd -- "$COMPARE_TO" && pwd -P); fi

export HF_HUB_OFFLINE=1
export PYTHONPATH="$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$UPSTREAM"

RESULTS="$ROOT/results/a100-bf16-cross-$TASK-t07-v4-$MODE"
mkdir -p "$RESULTS"
PAIR=$(mktemp -d "$RESULTS/run_$(date +%Y%m%d-%H%M%S)_XXXXXX")
printf '跨机实验目录 %s\n' "$PAIR"

run_client() {
    local proactive_mode=$1 depth=$2 name=$3 reference_dir=$4
    local RUN="$PAIR/$name"
    mkdir "$RUN"
    printf '结果目录 %s\n' "$RUN"
    "$PYTHON" -O -u - "$ENDPOINT" "$MODEL" "$MODE" "$proactive_mode" "$depth" "$RUN" "$REV" "$reference_dir" "$TASK" <<'PY' 2>&1 | tee "$RUN/console.log"
import asyncio
from collections import defaultdict
import hashlib
import json
import logging
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import grpc
import torch
import yaml
from specedge_grpc import specedge_pb2, specedge_pb2_grpc

endpoint, model, mode, proactive, depth, directory, revision, compare_to, task = sys.argv[1:]
depth = int(depth)
run = Path(directory)
if not 1 <= int(endpoint.rsplit(":", 1)[1]) <= 65535:
    raise SystemExit("gRPC 端口必须在 1 至 65535 之间。")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch 看不到 CUDA。")
gpu = torch.cuda.get_device_name(0)
if "RTX 5060" not in gpu or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit(f"需要支持原生 BF16 的 5060，当前为 {gpu}。")
if not model:
    from huggingface_hub import snapshot_download

    model = snapshot_download("Qwen/Qwen3-1.7B", local_files_only=True)
model_config = Path(model) / "config.json"
if not model_config.is_file():
    raise SystemExit(f"找不到 1.7B 模型目录 {model}。")
weights = json.loads(model_config.read_text())
shape = (weights.get("model_type"), weights.get("hidden_size"), weights.get("num_hidden_layers"))
if shape != ("qwen3", 2048, 28) or weights.get("torch_dtype", weights.get("dtype")) != "bfloat16":
    raise SystemExit(f"需要 Qwen3-1.7B 原版 BF16 权重。请检查 {model_config}")
if "qwen3" not in model.lower():
    alias = run / "Qwen3-1.7B"
    alias.symlink_to(model, target_is_directory=True)
    model = str(alias)

with grpc.insecure_channel(endpoint) as channel:
    try:
        grpc.channel_ready_future(channel).result(timeout=20)
        stub = specedge_pb2_grpc.SpecEdgeServiceStub(channel)
        print(f"等待 A100 验证端 {endpoint} 加载完成并确认配置。", flush=True)
        _, call = stub.Sync.with_call(specedge_pb2.SyncRequest(), timeout=310)
    except grpc.FutureTimeoutError as error:
        raise SystemExit(f"无法连接 A100 验证端 {endpoint}。请检查端口映射。") from error
    except grpc.RpcError as error:
        raise SystemExit(f"A100 验证端未通过启动检查 {endpoint}。云端回复 {error.details()}") from error
stamp = dict(call.trailing_metadata() or ())
if (stamp.get("specedge-experiment"), stamp.get("specedge-verifier-temperature"),
        stamp.get("specedge-verifier-seed")) != ("cross-host-t07-v4", "0.7", "42"):
    raise SystemExit("当前端口的温度或启动种子不符合计划。请启动配套的 A100 0.7 验证端。")
remote_run = stamp.get("specedge-verifier-run")
if not remote_run:
    raise SystemExit("验证端未提供运行编号。")

config = yaml.safe_load(Path("config/specedge.example.yaml").read_text())
base, server, client = (config[key] for key in ("base", "server", "client"))
base.update(result_path=str(run.parent), exp_name=run.name, dtype="bf16")
server.update(device="cuda:0", num_clients=1, max_batch_size=1, temperature=0.7, cache_prefill=False)
client.update(host=endpoint, draft_model=model, max_beam_len=depth, max_budget=32)
client["proactive"]["type"] = proactive
if mode == "test":
    client.update(max_request_num=1, max_new_tokens=22, sample_req_cnt=1)
config.update(upstream_commit=revision, gpu=gpu, wire_encoding="bfloat16 raw bits through int16 view",
              capture_version=4, experiment="cross-host-t07-v4", task=task, verified_remote_run=remote_run)
(run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

dataset = Path("data/specbench_prompts.jsonl").read_bytes()
records = [json.loads(line) for line in dataset.splitlines() if line.strip()]
max_requests = client["max_request_num"]
stop = max_requests if max_requests > 0 else len(records)
indices = list(range(client["req_offset"], stop, client["sample_req_cnt"]))
if len(indices) != (60 if mode == "full" else 1):
    raise SystemExit("请求数与已锁定的实验清单不一致。")
manifest = [{"req_idx": idx, "question_id": records[idx]["question_id"],
             "category": records[idx]["category"]} for idx in indices]
(run / "requests-selected.json").write_text(json.dumps(manifest, indent=2) + "\n")
dataset_hash = hashlib.sha256(dataset).hexdigest()
(run / "dataset.sha256").write_text(dataset_hash + "\n")

reference = {}
if compare_to:
    ref_path = Path(compare_to)
    try:
        ref_cfg = yaml.safe_load((ref_path / "config.yaml").read_text())
        ref_client = ref_cfg["client"]
        rows = [json.loads(line) for line in (ref_path / "requests.jsonl").read_text().splitlines()]
        reference = {row["req_idx"]: row for row in rows}
        ref_depth = ref_client["max_beam_len"]
        ref_mode = ref_client["proactive"]["type"]
        intended_change = (
            (task == "proactive" and ref_depth == depth and proactive != ref_mode)
            or (task == "depth" and ref_mode == proactive == "included" and (ref_depth, depth) == (4, 6))
        )
        compatible = (
            intended_change
            and ref_cfg.get("capture_version") == 4 and ref_cfg.get("upstream_commit") == revision
            and ref_cfg.get("verified_remote_run") == remote_run
            and {k: v for k, v in ref_cfg["base"].items() if k not in {"result_path", "exp_name"}}
                == {k: v for k, v in base.items() if k not in {"result_path", "exp_name"}}
            and ref_cfg.get("gpu") == gpu and ref_cfg["base"]["dtype"] == base["dtype"]
            and ref_cfg["server"] == server
            and {k: v for k, v in ref_client.items() if k not in {"draft_model", "proactive", "max_beam_len"}}
                == {k: v for k, v in client.items() if k not in {"draft_model", "proactive", "max_beam_len"}}
            and Path(ref_client["draft_model"]).resolve() == Path(model).resolve()
            and {k: v for k, v in ref_client["proactive"].items() if k != "type"}
                == {k: v for k, v in client["proactive"].items() if k != "type"}
            and (ref_path / "dataset.sha256").read_text().strip() == dataset_hash
            and json.loads((ref_path / "requests-selected.json").read_text()) == manifest
            and set(reference) == set(indices) and len(reference) == len(rows)
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"无法读取跨机 0.7 对照结果 {ref_path}：{error}") from error
    if not compatible:
        raise SystemExit("对照需要使用同一个 A100 验证服务、相同模型、地址和请求清单，并且只改变计划中的实验变量。")

values = {key: base[key] for key in ("result_path", "exp_name", "seed", "max_len", "dtype")}
values.update({key: value for key, value in client.items() if key != "proactive"})
values.update({f"proactive_{key}": value for key, value in client["proactive"].items()})
values.update(optimization=config["opt"], process_name="client_0", device="cuda:0", client_idx=0)
os.environ.update({f"SPECEDGE_{key.upper()}": str(value) for key, value in values.items()})

import log
from script import client as author_client
import specedge.network.grpc as wire

original_encode = wire.encode


def encode(tensor):
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.contiguous().view(torch.int16)
    return original_encode(tensor)


wire.encode = encode
log.configure_logging(log.get_default_log_config(run, "client_0"))
log.log_unexpected_exception()
requests = []


class MeasuredClient(author_client.SpecExecClient):
    def __init__(self, *args, **kwargs):
        self.started = perf_counter_ns()
        self.rounds = []
        super().__init__(*args, **kwargs)

    async def _cycle(self, req_idx, step_idx, prefill=False):
        tokens = await super()._cycle(req_idx, step_idx, prefill)
        self.rounds.append({
            "returned_tokens": tokens.numel(),
            "elapsed_ms": (perf_counter_ns() - self.started) / 1e6,
            "reused_proactive": bool(getattr(self, "_previous_proactive_draft", False)),
        })
        return tokens

    async def generate(self, req_idx):
        await super().generate(req_idx)
        prefix = self._prefix_tokens[0].tolist()
        prompt_tokens = prefix[:self._num_original_tokens]
        output_tokens = prefix[self._num_original_tokens:]
        comparable = output_tokens[:client["max_new_tokens"]]
        eos = self._tokenizer.eos_token_id
        if eos in comparable:
            comparable = comparable[:comparable.index(eos) + 1]
        if not comparable:
            raise RuntimeError(f"请求 {req_idx} 没有有效生成结果。")
        count = 0
        for point in self.rounds:
            count += point["returned_tokens"]
            if count >= len(comparable):
                comparison_time = point["elapsed_ms"]
                break
        else:
            raise RuntimeError(f"请求 {req_idx} 的逐轮记录不完整。")
        row = {
            "req_idx": req_idx, "output_tokens": len(output_tokens),
            "comparison_output_tokens": len(comparable), "token_ids": comparable,
            "prompt_token_ids": prompt_tokens, "raw_token_ids": output_tokens, "eos_token_id": eos,
            "text": self._tokenizer.decode(comparable, skip_special_tokens=True),
            "ttft_ms": self.rounds[0]["elapsed_ms"], "comparison_latency_ms": comparison_time,
            "verified_latency_ms": self.rounds[-1]["elapsed_ms"], "rounds": self.rounds,
        }
        print(json.dumps(row), file=trace, flush=True)
        requests.append(row)


author_client.SpecExecClient = MeasuredClient
print(f"A100 {remote_run} + 5060 | 温度 0.7 | 深度 {depth} | proactive={proactive} | {len(indices)} 条请求", flush=True)
with (run / "requests.jsonl").open("x", encoding="utf-8") as trace:
    asyncio.run(author_client.main())
if sorted(row["req_idx"] for row in requests) != indices:
    raise RuntimeError("实际完成请求与清单不一致。")

for logger in (logging.getLogger(), logging.getLogger("custom_log_result")):
    for handler in logger.handlers:
        listener = getattr(handler, "listener", None)
        if listener is not None:
            listener.stop()
logging.shutdown()

rounds = [point for request in requests for point in request["rounds"]]
author_rounds = defaultdict(list)
for line in (run / "client_0.jsonl").read_text().splitlines():
    if line.strip():
        row = json.loads(line)
        author_rounds[row["req_idx"]].append(row)
if sorted(author_rounds) != indices:
    raise SystemExit(f"作者逐轮日志请求清单不符。查看 {run / 'client_0.jsonl'}")
for request in requests:
    author = author_rounds[request["req_idx"]]
    if ([row["step_idx"] for row in author] != list(range(len(author)))
            or [row["num_accepted_tokens"] for row in author]
                != [point["returned_tokens"] for point in request["rounds"]]):
        raise SystemExit(f"逐轮校验记录与输出不一致。查看 {run / 'client_0.jsonl'}")
ordinary = [row for group in author_rounds.values() for row in group[1:-1]]
ordinary_ms = sum(row["draft"]["end_to_end"] + row["target"]["end_to_end"] for row in ordinary)
ordinary_tokens = sum(row["num_accepted_tokens"] for row in ordinary)
decode = [point for request in requests for point in request["rounds"][1:]]
comparison_tokens = sum(row["comparison_output_tokens"] for row in requests)
comparison_time = sum(row["comparison_latency_ms"] for row in requests) / 1000
summary = {
    "proactive": proactive,
    "tree_depth": depth,
    "tree_budget": 32,
    "verifier_temperature": 0.7,
    "verifier_run": remote_run,
    "requests": len(requests),
    "median_ttft_ms": median(row["ttft_ms"] for row in requests),
    "median_comparison_latency_ms": median(row["comparison_latency_ms"] for row in requests),
    "comparison_output_tokens": comparison_tokens,
    "comparison_timed_seconds": comparison_time,
    "comparison_tokens_per_second": comparison_tokens / comparison_time,
    "comparison_ms_per_token": 1000 * comparison_time / comparison_tokens,
    "ordinary_decode_rounds": len(ordinary),
    "ordinary_decode_ms_per_token": ordinary_ms / ordinary_tokens if ordinary_tokens else None,
    "ordinary_mean_returned_tokens_per_round": ordinary_tokens / len(ordinary) if ordinary else None,
    "ordinary_mean_client_wait_ms": sum(r["target"]["client_wait"] for r in ordinary) / len(ordinary) if ordinary else None,
    "validation_rounds": len(rounds),
    "non_prefill_rounds": len(decode),
    "proactive_reuse_rounds": sum(point["reused_proactive"] for point in decode),
    "mean_returned_tokens_per_decode_round": (
        sum(point["returned_tokens"] for point in decode) / len(decode) if decode else None
    ),
    "timing_scope": "draft request initialization to first/last verified batch; cap or EOS matched at round boundary",
}
(run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
if reference:
    checks = []
    for row in requests:
        ref = reference[row["req_idx"]]
        same_input = (row["prompt_token_ids"], row["eos_token_id"]) == (ref["prompt_token_ids"], ref["eos_token_id"])
        actual, expected = row["token_ids"], ref["token_ids"]
        first = next((i for i, (a, b) in enumerate(zip(actual, expected), 1) if a != b), None)
        if first is None and len(actual) != len(expected):
            first = min(len(actual), len(expected)) + 1
        checks.append({
            "req_idx": row["req_idx"],
            "status": ("input_mismatch" if not same_input else "match" if first is None else "output_mismatch"),
            "first_divergent_token": first if same_input else None,
        })
    reference_time = sum(row["comparison_latency_ms"] for row in reference.values()) / 1000
    reference_tokens = sum(row["comparison_output_tokens"] for row in reference.values())
    reference_ms_per_token = 1000 * reference_time / reference_tokens
    comparison = {
        "current_mode": proactive,
        "reference_mode": ref_client["proactive"]["type"],
        "current_depth": depth,
        "reference_depth": ref_client["max_beam_len"],
        "input_mismatch_requests": sum(row["status"] == "input_mismatch" for row in checks),
        "current_ms_per_token": summary["comparison_ms_per_token"],
        "reference_ms_per_token": reference_ms_per_token,
        "ms_per_token_change_percent": (summary["comparison_ms_per_token"] / reference_ms_per_token - 1) * 100,
        "reference_run": str(ref_path),
        "matching_requests": sum(row["status"] == "match" for row in checks),
        "current_timed_seconds": comparison_time,
        "reference_timed_seconds": reference_time,
        "time_change_percent": (comparison_time / reference_time - 1) * 100,
        "requests": sorted(checks, key=lambda row: row["req_idx"]),
    }
    (run / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps({key: value for key, value in comparison.items() if key != "requests"}, indent=2))
    if comparison["input_mismatch_requests"]:
        raise SystemExit(f"部分输入 token 不一致。查看 {run / 'comparison.json'}")
print(f"PASS | 跨机实验 | 深度 {depth} | {proactive} | {len(requests)} 条 | {run}")
PY
}

if [[ $TASK == proactive ]]; then
    run_client disabled 4 disabled ""
    run_client excluded 4 excluded "$PAIR/disabled"
    run_client included 4 included "$PAIR/disabled"
    printf '任务 4 可复用的深度 4 目录 %s/included\n' "$PAIR"
else
    if [[ -z $COMPARE_TO ]]; then
        run_client included 4 depth-4 ""
        COMPARE_TO="$PAIR/depth-4"
    fi
    run_client included 6 depth-6 "$COMPARE_TO"
fi

"$PYTHON" - "$PAIR" "$TASK" "$COMPARE_TO" <<'PY'
import csv
import json
from pathlib import Path
import sys

pair = Path(sys.argv[1])
task = sys.argv[2]
if task == "proactive":
    conditions = [pair / name for name in ("disabled", "excluded", "included")]
else:
    conditions = [Path(sys.argv[3]), pair / "depth-6"]
rows = [json.loads((condition / "summary.json").read_text()) for condition in conditions]
if len({(row["verifier_run"], row["requests"]) for row in rows}) != 1:
    raise SystemExit("各组使用的远端验证运行或请求数不同。")
for row, directory in zip(rows, conditions, strict=True):
    row["run_dir"] = str(directory)
with (pair / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"PASS | 跨机 {task} | {len(rows)} 组 | {pair / 'summary.csv'}", flush=True)
PY
