#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' '用法  bash q6_baseline.sh [取样间隔]' \
        '默认间隔 40，当前 SpecBench 取 12 条，每条最多生成 64 个 token。' \
        '设为 8 可采用作者示例的取样间隔。'
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
SAMPLE_STRIDE=${1:-40}
if (( $# > 1 )) || [[ ! $SAMPLE_STRIDE =~ ^[1-9][0-9]*$ ]]; then
    usage >&2
    exit 2
fi

Q6_ROOT=${SPECEDGE_Q6_ROOT:-/home/vipuser/specedge-cloud}
UPSTREAM="$Q6_ROOT/upstream"
Q6_CODE="$Q6_ROOT/project/experiments/q6"
BUNDLE="$Q6_ROOT/llama-b12810-bin-ubuntu-cuda-12.8-x64"
Q6_LIB="$BUNDLE/llama-b12810"
Q6_CUDA="$BUNDLE/cudart-${BUNDLE##*/}"
PYTHON="$Q6_ROOT/server-venv/bin/python"
DRIVER=${SPECEDGE_Q6_BASELINE_DRIVER:-/home/vipuser/q6_baseline_test.py}
MODEL="$Q6_ROOT/Qwen3-14B-Q6_K.gguf"
TOKENIZER="$Q6_ROOT/Qwen3-1.7B-tokenizer"
DATASET="$UPSTREAM/data/specbench_prompts.jsonl"
TEMPLATE="$UPSTREAM/config/auto_batch.example.yaml"

for path in "$PYTHON" "$DRIVER" "$Q6_LIB/q6_worker" "$MODEL" "$TOKENIZER/tokenizer.json" "$DATASET" "$TEMPLATE"; do
    if [[ ! -f $path ]]; then
        printf '找不到已部署的文件 %s\n' "$path" >&2
        exit 1
    fi
done

RESULTS="$Q6_ROOT/results/q6-baseline"
mkdir -p "$RESULTS"
RUN=$(mktemp -d "$RESULTS/run-$(date +%Y%m%d-%H%M%S)-XXXXXX")
"$PYTHON" - "$TEMPLATE" "$DATASET" "$SAMPLE_STRIDE" "$RUN" <<'PY'
import json
from pathlib import Path
import sys

import yaml

template, dataset, stride, directory = sys.argv[1:]
stride = int(stride)
directory = Path(directory)
config = yaml.safe_load(Path(template).read_text(encoding="utf-8"))
records = [json.loads(line) for line in Path(dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
if not records:
    raise SystemExit("SpecBench 数据集为空。")
config["base"].update(
    result_path=str(directory.parent), exp_name=directory.name,
    max_request_num=len(records), sample_req_cnt=stride,
)
manifest = [
    {"req_idx": i, "question_id": records[i]["question_id"], "category": records[i]["category"]}
    for i in range(0, len(records), stride)
]
(directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
(directory / "requests-selected.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(f"正式无草稿基线，{len(manifest)} 条请求，每条最多 {config['base']['max_new_tokens']} 个 token。")
print(f"结果目录 {directory}")
PY

cd "$UPSTREAM"
if ! PYTHONPATH="$Q6_CODE/src:$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}" \
    LD_LIBRARY_PATH="$Q6_LIB:$Q6_CUDA${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    HF_HUB_OFFLINE=1 "$PYTHON" -u "$DRIVER" \
    --config "$RUN/config.yaml" --tokenizer "$TOKENIZER" \
    --worker "$Q6_LIB/q6_worker" --model "$MODEL" \
    --output "$RUN/requests.jsonl" 2>"$RUN/worker.log"; then
    printf '基线运行失败，查看 %s/worker.log\n' "$RUN" >&2
    tail -n 12 "$RUN/worker.log" >&2
    exit 1
fi

"$PYTHON" - "$RUN" <<'PY'
import json
from pathlib import Path
from statistics import mean, median
import sys

directory = Path(sys.argv[1])
requests = [json.loads(line) for line in (directory / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
steps = [json.loads(line) for line in (directory / "auto.jsonl").read_text(encoding="utf-8").splitlines()]
selected = json.loads((directory / "requests-selected.json").read_text(encoding="utf-8"))
if [row["req_idx"] for row in requests] != [row["req_idx"] for row in selected]:
    raise SystemExit("实际请求 ID 与取样清单不一致。")
tokens = sum(row["output_tokens"] for row in requests)
if len(steps) != tokens:
    raise SystemExit("逐 token 日志条数与生成 token 数不一致。")
seconds = sum(row["latency_ms"] for row in requests) / 1000
decode_times = [row["forward_t"] for row in steps if row["prefill_cnt"] == 0]
summary = {
    "requests": len(requests), "output_tokens": tokens,
    "median_ttft_ms": median(row["ttft_ms"] for row in requests),
    "mean_inter_token_ms": mean(decode_times) if decode_times else None,
    "total_timed_seconds": seconds, "tokens_per_second": tokens / seconds,
}
text = json.dumps(summary, indent=2)
(directory / "summary.json").write_text(text + "\n", encoding="utf-8")
print(text)
print(f"PASS | 正式无草稿基线完成 | {directory}")
PY
