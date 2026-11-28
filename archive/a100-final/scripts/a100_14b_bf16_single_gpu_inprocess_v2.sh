#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' '用法  bash a100_14b_bf16_single_gpu_inprocess_v2.sh [--full] [--budget N]' \
        '沿用作者 server_only 推理逻辑，在 A100 同一进程运行 14B BF16 和 1.7B BF16。' \
        '默认试跑 1 条。--full 跑相同的 60 条。默认树预算 32，与同卡 gRPC 组对齐。' \
        '可选 --root DIR、--target-dir DIR、--draft-dir DIR。'
}

ROOT=/workspace/specedge-a100-bf16
TARGET=/workspace/models/Qwen3-14B-ms
DRAFT=/workspace/models/Qwen3-1.7B
MODE=test
BUDGET=32
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --full) MODE=full; shift ;;
        --root|--target-dir|--draft-dir|--budget)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            case "$1" in
                --root) ROOT=$2 ;;
                --target-dir) TARGET=$2 ;;
                --draft-dir) DRAFT=$2 ;;
                --budget)
                    if [[ ! $2 =~ ^[1-9][0-9]*$ ]]; then usage >&2; exit 2; fi
                    BUDGET=$2
                    ;;
            esac
            shift 2
            ;;
        *) usage >&2; exit 2 ;;
    esac
done

if [[ ! -x "$ROOT/upstream/.venv/bin/python" || ! -s "$TARGET/config.json" || ! -s "$DRAFT/config.json" ]]; then
    printf '%s\n' '需要现有的 A100 Python 环境以及完整的 14B 和 1.7B 原版模型目录。' >&2
    exit 1
fi
ROOT=$(cd -- "$ROOT" && pwd -P)
TARGET=$(cd -- "$TARGET" && pwd -P)
DRAFT=$(cd -- "$DRAFT" && pwd -P)
UPSTREAM="$ROOT/upstream"
PYTHON="$UPSTREAM/.venv/bin/python"
REV=1edcaf02ffc41a7b57726450c5357ed216a3b9bc
if [[ $(git -C "$UPSTREAM" rev-parse HEAD) != "$REV" || -n $(git -C "$UPSTREAM" status --porcelain) ]]; then
    printf '需要干净的作者源码 %s。\n' "$REV" >&2
    exit 1
fi

RESULT_GROUP="a100-bf16-single-gpu-inprocess-v2-$MODE"
RESULTS="$ROOT/results/$RESULT_GROUP"
mkdir -p "$RESULTS"
RUN=$(mktemp -d "$RESULTS/run_$(date +%Y%m%d-%H%M%S)_XXXXXX")
printf '作者进程内同卡基线 | 结果目录 %s\n' "$RUN"

export HF_HUB_OFFLINE=1
export PYTHONPATH="$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}"
# Upstream server_only's config loader omits this required shared setting.
export SPECEDGE_CACHE_PREFILL=False
cd "$UPSTREAM"
"$PYTHON" - "$RUN" "$TARGET" "$DRAFT" "$MODE" "$BUDGET" "$REV" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

import torch
import yaml

run, target, draft = map(Path, sys.argv[1:4])
mode, budget, revision = sys.argv[4:]
if not torch.cuda.is_available():
    raise SystemExit("PyTorch 看不到 CUDA。")
gpu = torch.cuda.get_device_name(0)
if "A100" not in gpu or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit(f"cuda:0 需要是支持原生 BF16 的 A100，实际为 {gpu}。")

models = []
for model, name in ((target, "Qwen3-14B"), (draft, "Qwen3-1.7B")):
    if "qwen3" not in str(model).lower():
        alias = run / name
        alias.symlink_to(model, target_is_directory=True)
        model = alias
    models.append(str(model))

dataset = Path("data/specbench_prompts.jsonl").read_bytes()
prompts = [json.loads(line) for line in dataset.splitlines() if line.strip()]
stride, limit = (1, 1) if mode == "test" else (8, len(prompts))
ids = list(range(0, limit, stride))
if len(ids) != (1 if mode == "test" else 60):
    raise SystemExit("请求清单与锁定实验组不一致。")
selected = [{"req_idx": idx, "question_id": prompts[idx]["question_id"],
             "category": prompts[idx]["category"]} for idx in ids]
config = yaml.safe_load(Path("config/server_only.example.yaml").read_text())
config["base"].update(result_path=str(run.parent), exp_name=run.name, dtype="bf16")
config["server"].update(device="cuda:0", target_model=models[0], temperature=0.0, cache_prefill=False)
config["client"].update(device="cuda:0", draft_model=models[1], max_batch_size=1,
                        max_budget=int(budget), max_new_tokens=22 if mode == "test" else 64,
                        max_request_num=limit, sample_req_cnt=stride)
config.update(upstream_commit=revision, gpu=gpu, topology="author in-process server_only on cuda:0",
              capture_version=2)
(run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
(run / "requests-selected.json").write_text(json.dumps(selected, indent=2) + "\n")
(run / "dataset.sha256").write_text(hashlib.sha256(dataset).hexdigest() + "\n")

def replace_once(source, original, replacement):
    if source.count(original) != 1:
        raise SystemExit("作者 server_only 入口和锁定版本不符。")
    return source.replace(original, replacement, 1)

entry = Path("src/script/server_only.py").read_text()
entry = replace_once(entry, "import asyncio\n", "import asyncio\nimport json\nfrom time import perf_counter_ns\n")
entry = replace_once(entry, "    iter_idx = 0", """    remove_requests = tree.remove_requests
    terminal = {}
    rounds = []
    started = None

    def capture_before_removal(batch_ids):
        for batch in batch_ids.tolist():
            status = req_manager.req_statuses[batch]
            start = req_manager.initial_prefix_len[batch].item()
            end = tree.prefix_len[batch].item()
            terminal[batch] = (status.req_idx, start, tree.tokens[batch, :end].clone())
        return remove_requests(batch_ids)

    tree.remove_requests = capture_before_removal
    iter_idx = 0""")
entry = replace_once(entry, "        while True:", """        while True:
            if started is None:
                started = perf_counter_ns()""")
entry = replace_once(entry, "            n_fresh_tokens = n_fresh_tokens.cpu().numpy()", """            n_fresh_tokens = n_fresh_tokens.cpu().numpy()
            elapsed_ms = (perf_counter_ns() - started) / 1e6
            rounds.append(dict(returned_tokens=int(n_fresh_tokens[0]), elapsed_ms=elapsed_ms,
                               prefill=bool(prefill_requests)))
            if 0 in terminal:
                req_idx, start, tensor = terminal.pop(0)
                sequence = tensor.tolist()
                raw_tokens = sequence[start:]
                tokens = raw_tokens[:client_config.max_new_tokens]
                eos = _tokenizer.eos_token_id
                if eos in tokens:
                    tokens = tokens[:tokens.index(eos) + 1]
                if not tokens:
                    raise RuntimeError(f"请求 {req_idx} 没有生成 token。")
                count = 0
                for point in rounds:
                    count += point["returned_tokens"]
                    if count >= len(tokens):
                        comparison_ms = point["elapsed_ms"]
                        break
                else:
                    raise RuntimeError(f"请求 {req_idx} 的逐轮日志未覆盖最终输出。")
                output = dict(req_idx=req_idx, prompt_token_ids=sequence[:start], token_ids=tokens,
                              raw_token_ids=raw_tokens, eos_token_id=eos, comparison_output_tokens=len(tokens),
                              text=_tokenizer.decode(tokens, skip_special_tokens=True),
                              ttft_ms=rounds[0]["elapsed_ms"], comparison_latency_ms=comparison_ms,
                              verified_latency_ms=elapsed_ms, rounds=rounds)
                with Path(os.environ["SPECEDGE_INPROCESS_TRACE"]).open("a", encoding="utf-8") as trace:
                    trace.write(json.dumps(output, ensure_ascii=False) + "\\n")
                rounds = []
                started = None""")
(run / "server_only_capture.py").write_text(entry)
print(f"{gpu} | {len(ids)} 条请求 | 草稿树预算 {budget}", flush=True)
PY

SPECEDGE_INPROCESS_TRACE="$RUN/requests.jsonl" \
    "$PYTHON" -O -u "$RUN/server_only_capture.py" --config "$RUN/config.yaml" 2>&1 | tee "$RUN/console.log"

"$PYTHON" - "$RUN" <<'PY'
import json
from pathlib import Path
import re
import statistics
import sys

run = Path(sys.argv[1])
log = (run / "server_only.log").read_text(errors="replace")
console = (run / "console.log").read_text(errors="replace")
selected = [row["req_idx"] for row in json.loads((run / "requests-selected.json").read_text())]
added = [int(value) for value in re.findall(r"Request (\d+) added in \d+\.", log)]
removed = len(re.findall(r"Removing requests \[0\]", log))
if sorted(added) != selected or removed != len(selected) or "Dataset exhausted." not in console:
    raise SystemExit(f"作者日志显示已加入 {len(added)} 条、结束 {removed} 条。查看 {run / 'server_only.log'}")

with (run / "server_only.jsonl").open() as trace:
    rows = [json.loads(line) for line in trace if line.strip()]
decode = [row for row in rows if not row["prefill"]]
times = [row["draft"]["end_to_end"] + row["target"]["end_to_end"] for row in decode]
tokens = sum(row["num_accepted_tokens"] for row in decode)
if not tokens or sum(times) <= 0 or not {row["req_idx"] for row in rows} <= set(selected):
    raise SystemExit(f"缺少可用于统计的作者解码日志。查看 {run}")
answers = [json.loads(line) for line in (run / "requests.jsonl").read_text().splitlines()]
if sorted(row["req_idx"] for row in answers) != selected:
    raise SystemExit(f"输入或输出 token 记录不完整。查看 {run}")
comparison_tokens = sum(row["comparison_output_tokens"] for row in answers)
comparison_ms = sum(row["comparison_latency_ms"] for row in answers)
summary = {
    "requests": len(selected),
    "upstream_logged_rounds": len(rows),
    "upstream_logged_decode_rounds": len(decode),
    "upstream_logged_decode_tokens": tokens,
    "mean_returned_tokens_per_logged_decode_round": statistics.mean(row["num_accepted_tokens"] for row in decode),
    "upstream_decode_ms_per_token": sum(times) / tokens,
    "upstream_decode_tokens_per_second": 1000 * tokens / sum(times),
    "timing_scope": "author server_only non-prefill logged rounds; terminal rounds omitted upstream",
    "comparison_output_tokens": comparison_tokens,
    "comparison_timed_seconds": comparison_ms / 1000,
    "comparison_ms_per_token": comparison_ms / comparison_tokens,
    "median_ttft_ms": statistics.median(row["ttft_ms"] for row in answers),
    "median_comparison_latency_ms": statistics.median(row["comparison_latency_ms"] for row in answers),
    "comparison_timing_scope": "in-process first drafting round to verification reaching common cap or EOS",
}
(run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
print(f"PASS | 作者进程内同卡基线完成 | {len(selected)} 条 | {run}")
PY
