#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' '用法  bash a100_14b_bf16_dual_proactive_v2.sh A100_HOST:PORT [--full] [--both | --proactive included|excluded]' \
        '在本地 5060 的 WSL 运行。默认 included，默认试跑 1 条。--full 跑相同的 60 条。' \
        '--both 依次跑 excluded 和 included，自动保存两轮结果并生成 comparison.json。' \
        '--compare-to DIR 可传入另一种模式的 V2 结果目录，核对 token 并比较计时。' \
        '可选 --model-dir DIR、--root DIR。复用原 A100 BF16 验证端与 5060 Python 环境。'
}

if [[ ${1:-} == -h || ${1:-} == --help || $# == 0 ]]; then usage; exit 0; fi
ENDPOINT=$1
if [[ ! $ENDPOINT =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*:[0-9]{1,5}$ ]]; then usage >&2; exit 2; fi
shift
MODE=test
PROACTIVE=
BOTH=false
ROOT="$HOME/specedge-a100-bf16-draft"
MODEL=
COMPARE_TO=
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --full) MODE=full; shift ;;
        --both) BOTH=true; shift ;;
        --root|--model-dir|--proactive|--compare-to)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            case "$1" in
                --root) ROOT=$2 ;;
                --model-dir) MODEL=$2 ;;
                --compare-to) COMPARE_TO=$2 ;;
                --proactive)
                    if [[ $2 != included && $2 != excluded ]]; then usage >&2; exit 2; fi
                    PROACTIVE=$2
                    ;;
            esac
            shift 2
            ;;
        *) usage >&2; exit 2 ;;
    esac
done
if "$BOTH" && [[ -n $PROACTIVE || -n $COMPARE_TO ]]; then
    printf '%s\n' '--both 会自动选择两种模式和对照目录，请单独使用。' >&2
    exit 2
fi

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

run_client() {
    local proactive_mode=$1 reference_dir=$2 results
    results="$ROOT/results/a100-bf16-dual-proactive-v2-$proactive_mode-$MODE"
    mkdir -p "$results"
    RUN=$(mktemp -d "$results/run_$(date +%Y%m%d-%H%M%S)_XXXXXX")
    printf '结果目录 %s\n' "$RUN"
    "$PYTHON" -O -u - "$ENDPOINT" "$MODEL" "$MODE" "$proactive_mode" "$RUN" "$REV" "$reference_dir" <<'PY' 2>&1 | tee "$RUN/console.log"
import asyncio
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import grpc
import torch
import yaml

endpoint, model, mode, proactive, directory, revision, compare_to = sys.argv[1:]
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
if not (Path(model) / "config.json").is_file():
    raise SystemExit(f"找不到 1.7B 模型目录 {model}。")
if "qwen3" not in model.lower():
    alias = run / "Qwen3-1.7B"
    alias.symlink_to(model, target_is_directory=True)
    model = str(alias)

with grpc.insecure_channel(endpoint) as channel:
    try:
        grpc.channel_ready_future(channel).result(timeout=10)
    except grpc.FutureTimeoutError as error:
        raise SystemExit(f"无法连接 A100 验证端 {endpoint}。") from error

config = yaml.safe_load(Path("config/specedge.example.yaml").read_text())
base, server, client = (config[key] for key in ("base", "server", "client"))
base.update(result_path=str(run.parent), exp_name=run.name, dtype="bf16")
server.update(device="cuda:0", num_clients=1, max_batch_size=1, temperature=0.0, cache_prefill=False)
client.update(host=endpoint, draft_model=model)
client["proactive"]["type"] = proactive
if mode == "test":
    client.update(max_request_num=1, max_new_tokens=22, sample_req_cnt=1)
config.update(upstream_commit=revision, gpu=gpu, wire_encoding="bfloat16 raw bits through int16 view",
              capture_version=2)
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
        compatible = (
            ref_cfg.get("capture_version") == 2 and ref_cfg.get("upstream_commit") == revision
            and ref_cfg.get("gpu") == gpu and ref_cfg["base"]["dtype"] == base["dtype"]
            and ref_cfg["server"] == server
            and {k: v for k, v in ref_client.items() if k not in {"draft_model", "proactive"}}
                == {k: v for k, v in client.items() if k not in {"draft_model", "proactive"}}
            and Path(ref_client["draft_model"]).resolve() == Path(model).resolve()
            and {k: v for k, v in ref_client["proactive"].items() if k != "type"}
                == {k: v for k, v in client["proactive"].items() if k != "type"}
            and ref_client["proactive"]["type"] == ("included" if proactive == "excluded" else "excluded")
            and (ref_path / "dataset.sha256").read_text().strip() == dataset_hash
            and json.loads((ref_path / "requests-selected.json").read_text()) == manifest
            and set(reference) == set(indices) and len(reference) == len(rows)
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"无法读取 V2 对照结果 {ref_path}：{error}") from error
    if not compatible:
        raise SystemExit("对照必须来自相同模型、地址、配置和请求清单下的另一种 V2 主动草稿模式。")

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
            "reused_proactive": bool(self._previous_proactive_draft),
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
print(f"A100 + 5060 | proactive={proactive} | {len(indices)} 条请求", flush=True)
with (run / "requests.jsonl").open("x", encoding="utf-8") as trace:
    asyncio.run(author_client.main())
if sorted(row["req_idx"] for row in requests) != indices:
    raise RuntimeError("实际完成请求与清单不一致。")

rounds = [point for request in requests for point in request["rounds"]]
decode = [point for request in requests for point in request["rounds"][1:]]
comparison_tokens = sum(row["comparison_output_tokens"] for row in requests)
comparison_time = sum(row["comparison_latency_ms"] for row in requests) / 1000
summary = {
    "proactive": proactive,
    "requests": len(requests),
    "median_ttft_ms": median(row["ttft_ms"] for row in requests),
    "median_comparison_latency_ms": median(row["comparison_latency_ms"] for row in requests),
    "comparison_output_tokens": comparison_tokens,
    "comparison_timed_seconds": comparison_time,
    "comparison_tokens_per_second": comparison_tokens / comparison_time,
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
    comparison = {
        "current_mode": proactive,
        "reference_mode": ref_client["proactive"]["type"],
        "reference_run": str(ref_path),
        "matching_requests": sum(row["status"] == "match" for row in checks),
        "current_timed_seconds": comparison_time,
        "reference_timed_seconds": reference_time,
        "time_change_percent": (comparison_time / reference_time - 1) * 100,
        "requests": sorted(checks, key=lambda row: row["req_idx"]),
    }
    (run / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps(comparison, indent=2))
print(f"PASS | 跨机主动草稿实验 | {proactive} | {len(requests)} 条 | {run}")
PY
}

if "$BOTH"; then
    run_client excluded ""
    excluded_run=$RUN
    run_client included "$excluded_run"
    printf 'excluded 结果 %s\nincluded 结果 %s\n对照结果 %s/comparison.json\n' "$excluded_run" "$RUN" "$RUN"
else
    run_client "${PROACTIVE:-included}" "$COMPARE_TO"
fi
