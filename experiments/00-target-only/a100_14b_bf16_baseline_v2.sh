#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' '用法  bash a100_14b_bf16_baseline_v2.sh [--test] [--prepare] [--root DIR] [--model-dir DIR]' \
        '默认运行正式无草稿基线，60 条 SpecBench 请求，每条最多 64 个 token。' \
        '--test 验证第 0 条请求，最多 22 个 token。' \
        '同一次运行保存回答文本、完整输出 token ID 和计时。' \
        '--prepare 只准备环境和模型，可在无卡实例上使用。' \
        '--root 指定部署目录，默认 /workspace/specedge-a100-bf16。' \
        '--model-dir 指定已有权重目录，也可用于继续下载同一份模型。'
}

A100_ROOT=${SPECEDGE_A100_ROOT:-/workspace/specedge-a100-bf16}
MODEL_DIR=${SPECEDGE_A100_MODEL_DIR:-}
PREPARE_ONLY=false
MODE=full
while (($#)); do
    case "$1" in
        --prepare) PREPARE_ONLY=true; shift ;;
        --test) MODE=test; shift ;;
        --full) MODE=full; shift ;;
        --root|--model-dir)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then
                usage >&2
                exit 2
            fi
            case "$1" in
                --root) A100_ROOT=$2 ;;
                --model-dir) MODEL_DIR=$2 ;;
            esac
            shift 2
            ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

if ! "$PREPARE_ONLY"; then
    nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader
fi

mkdir -p "$A100_ROOT"
A100_ROOT=$(cd -- "$A100_ROOT" && pwd -P)
UPSTREAM="$A100_ROOT/upstream"
UPSTREAM_REV=1edcaf02ffc41a7b57726450c5357ed216a3b9bc
PYPI_INDEX=${SPECEDGE_A100_PYPI_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}
export UV_CACHE_DIR=${UV_CACHE_DIR:-"$A100_ROOT/.uv-cache"}

printf '\n[1/4] 准备作者仓库和锁定环境\n'
if [[ ! -d "$UPSTREAM/.git" ]]; then
    git clone https://github.com/kaist-ina/specedge.git "$UPSTREAM"
fi
git -C "$UPSTREAM" checkout --detach "$UPSTREAM_REV"

if command -v uv >/dev/null; then
    UV=$(command -v uv)
elif [[ -x "$HOME/.local/bin/uv" ]]; then
    UV="$HOME/.local/bin/uv"
else
    UV="$A100_ROOT/uv-tool/bin/uv"
    if [[ ! -x $UV ]]; then
        curl -fLsS --retry 2 --connect-timeout 15 https://astral.sh/uv/0.13.6/install.sh |
            UV_UNMANAGED_INSTALL="$A100_ROOT/uv-tool/bin" sh
    fi
fi
PYTHON="$UPSTREAM/.venv/bin/python"
(
    cd "$UPSTREAM"
    if [[ ! -x $PYTHON ]]; then
        "$UV" venv --python 3.14 .venv
    fi
    "$UV" export --frozen --no-emit-project --no-header > "$A100_ROOT/requirements.locked.txt"
    "$UV" pip sync --python "$PYTHON" --default-index "$PYPI_INDEX" --require-hashes \
        "$A100_ROOT/requirements.locked.txt"
)

check_model() {
    "$PYTHON" - "$1" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]).expanduser()
try:
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = set(manifest["weight_map"].values())
    sizes = [(root / shard).stat().st_size for shard in shards]
    complete = (
        cfg.get("model_type") == "qwen3" and cfg.get("hidden_size") == 5120
        and cfg.get("num_hidden_layers") == 40
        and cfg.get("torch_dtype", cfg.get("dtype")) == "bfloat16"
        and len(sizes) == 8 and all(sizes)
        and sum(sizes) >= manifest["metadata"]["total_size"]
        and all((root / name).is_file() for name in ("tokenizer.json", "tokenizer_config.json"))
    )
except (OSError, ValueError, KeyError, TypeError):
    complete = False
raise SystemExit(0 if complete else 1)
PY
}

printf '\n[2/4] 查找 Qwen3-14B 原版 BF16 权重\n'
if [[ -z $MODEL_DIR ]]; then
    for candidate in "$A100_ROOT/models/Qwen3-14B" /workspace/models/Qwen3-14B-ms /workspace/models/Qwen3-14B; do
        if check_model "$candidate"; then
            MODEL_DIR=$candidate
            break
        fi
    done
fi
if [[ -z $MODEL_DIR ]]; then
    cached=$("$PYTHON" - <<'PY'
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

try:
    print(snapshot_download("Qwen/Qwen3-14B", local_files_only=True))
except LocalEntryNotFoundError:
    pass
PY
)
    if [[ -n $cached ]] && check_model "$cached"; then
        MODEL_DIR=$cached
    fi
fi
if [[ -z $MODEL_DIR ]]; then
    MODEL_DIR="$A100_ROOT/models/Qwen3-14B"
    for candidate in /workspace/models/Qwen3-14B-ms /workspace/models/Qwen3-14B; do
        if [[ -d $candidate ]]; then
            MODEL_DIR=$candidate
            break
        fi
    done
fi
if ! check_model "$MODEL_DIR"; then
    mkdir -p "$MODEL_DIR"
    printf '从魔搭下载 14B 原版权重，约 29.6 GB。目录 %s\n' "$MODEL_DIR"
    if command -v ms-hub >/dev/null; then
        ms-hub --endpoint https://modelscope.cn download Qwen/Qwen3-14B --local-dir "$MODEL_DIR"
    elif [[ -x "$HOME/.venvs/modelscope-download/bin/ms-hub" ]]; then
        "$HOME/.venvs/modelscope-download/bin/ms-hub" --endpoint https://modelscope.cn \
            download Qwen/Qwen3-14B --local-dir "$MODEL_DIR"
    else
        "$UV" tool run --default-index "$PYPI_INDEX" --from modelscope-hub==0.7.2 \
            ms-hub --endpoint https://modelscope.cn download Qwen/Qwen3-14B --local-dir "$MODEL_DIR"
    fi
    if ! check_model "$MODEL_DIR"; then
        printf '目录 %s 缺少完整的原版 BF16 权重或 tokenizer。\n' "$MODEL_DIR" >&2
        exit 1
    fi
fi
MODEL_DIR=$(cd -- "$MODEL_DIR" && pwd -P)
printf '模型目录 %s\n' "$MODEL_DIR"

if "$PREPARE_ONLY"; then
    printf 'READY | A100 BF16 环境和模型已准备 | %s\n' "$A100_ROOT"
    exit 0
fi

printf '\n[3/4] 检查 A100 和原生 BF16 运算\n'
"$PYTHON" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("PyTorch 看不到 CUDA。")
name = torch.cuda.get_device_name(0)
if "A100" not in name or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit(f"cuda:0 需要是支持原生 BF16 的 A100，当前设备为 {name}。")
matrix = torch.ones((16, 16), device="cuda:0", dtype=torch.bfloat16)
if (matrix @ matrix)[0, 0].item() != 16:
    raise SystemExit("BF16 CUDA 运算校验失败。")
print(f"GPU {name} | torch {torch.__version__} | CUDA {torch.version.cuda} | BF16 PASS")
PY

# The upstream model loader selects its model class from the Qwen3 path name.
if [[ $MODEL_DIR != *[Qq][Ww][Ee][Nn]3* ]]; then
    alias_path="$A100_ROOT/Qwen3-14B-local"
    if [[ -L $alias_path ]]; then
        ln -sfn "$MODEL_DIR" "$alias_path"
    else
        ln -s "$MODEL_DIR" "$alias_path"
    fi
    MODEL_DIR=$alias_path
fi

printf '\n[4/4] 运行作者 auto_batch 无草稿基线并记录输出\n'
RESULTS="$A100_ROOT/results/a100-bf16-baseline-v2"
if [[ $MODE == test ]]; then RESULTS="$RESULTS-test"; fi
mkdir -p "$RESULTS"
RUN=$(mktemp -d "$RESULTS/run-$(date +%Y%m%d-%H%M%S)_XXXXXX")
"$PYTHON" - "$UPSTREAM" "$RUN" "$MODEL_DIR" "$MODE" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

import yaml

upstream, directory = map(Path, sys.argv[1:3])
model = sys.argv[3]
mode = sys.argv[4]
config = yaml.safe_load((upstream / "config/auto_batch.example.yaml").read_text(encoding="utf-8"))
dataset = (upstream / "data/specbench_prompts.jsonl").read_bytes()
records = [json.loads(line) for line in dataset.splitlines() if line.strip()]
limit, stride, token_cap = (1, 1, 22) if mode == "test" else (len(records), 8, 64)
indices = list(range(0, limit, stride))
if len(indices) != (1 if mode == "test" else 60):
    raise SystemExit("SpecBench 取样数量和原基线不一致。")
manifest = [{"req_idx": i, "question_id": records[i]["question_id"], "category": records[i]["category"]}
            for i in indices]
config["base"].update(
    result_path=str(directory.parent), exp_name=directory.name, model=model, dtype="bf16",
    max_request_num=limit, max_new_tokens=token_cap, sample_req_cnt=stride,
)
(directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
(directory / "requests-selected.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
(directory / "dataset.sha256").write_text(hashlib.sha256(dataset).hexdigest() + "\n", encoding="utf-8")

# Instrument a run-local copy at request completion, after the author's timer.
source = (upstream / "src/script/auto_batch.py").read_text(encoding="utf-8")
def replace_once(text, old, new):
    if text.count(old) != 1:
        raise SystemExit("作者脚本与锁定版本不符，无法安全写入输出记录。")
    return text.replace(old, new, 1)

source = replace_once(source, "    server_step_idx = 0", "    prompts = {}\n    server_step_idx = 0")
source = replace_once(source, "last_token, _offset = _prefill(tokenizer, engine, prompt, batch_idx)",
                      "last_token, _offset, prompts[batch_idx] = _prefill(tokenizer, engine, prompt, batch_idx)")
source = replace_once(source, "    return last_token, offset", "    return last_token, offset, _input_ids[0]")
anchor = '                    logger.debug("Request %d completed.", req_idx)'
capture = """                    token_count = generated_cnt[batch_idx].item()
                    token_ids = generated_tokens[batch_idx, :token_count].tolist()
                    answer = {
                        "req_idx": req_idx,
                        "output_tokens": token_count,
                        "token_ids": token_ids,
                        "prompt_token_ids": prompts.pop(batch_idx).tolist(),
                        "eos_token_id": tokenizer.eos_token_id,
                        "finish_reason": "eos" if token_ids[-1] == tokenizer.eos_token_id else "length",
                        "text": tokenizer.decode(token_ids, skip_special_tokens=True),
                    }
                    output_path = Path(os.environ["SPECEDGE_TOKEN_OUTPUT"])
                    with output_path.open("a", encoding="utf-8") as output:
                        output.write(json.dumps(answer, ensure_ascii=False) + "\\n")
"""
adapter = replace_once(source, "import argparse\n", "import argparse\nimport json\n")
(directory / "auto_batch_capture.py").write_text(replace_once(adapter, anchor, capture + anchor), encoding="utf-8")
print(f"A100 14B BF16 无草稿 | {len(indices)} 条，每条最多 {token_cap} 个 token | {directory}", flush=True)
PY

(
    cd "$UPSTREAM"
    HF_HUB_OFFLINE=1 SPECEDGE_TOKEN_OUTPUT="$RUN/requests.jsonl" \
        PYTHONPATH="$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}" \
        "$PYTHON" -O -u "$RUN/auto_batch_capture.py" --config "$RUN/config.yaml" 2>&1 | tee "$RUN/console.log"
)

"$PYTHON" - "$RUN" <<'PY'
import json
from pathlib import Path
from statistics import mean, median
import sys

directory = Path(sys.argv[1])
trace = directory / "auto.jsonl"
steps = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line.strip()] if trace.is_file() else []
if "All requests completed." not in (directory / "console.log").read_text(encoding="utf-8", errors="replace"):
    raise SystemExit(f"作者脚本没有报告请求结束。查看 {directory / 'console.log'}")
request_path = directory / "requests.jsonl"
answers = [json.loads(line) for line in request_path.read_text(encoding="utf-8").splitlines()]
selected = json.loads((directory / "requests-selected.json").read_text(encoding="utf-8"))
ids = [row["req_idx"] for row in selected]
by_request = {req_idx: [] for req_idx in ids}
for step in steps:
    request = by_request.get(step["req_idx"])
    if request is None or step["step_idx"] != len(request):
        raise SystemExit(f"逐步计时的请求 ID 或 token 顺序不一致。查看 {trace}")
    request.append(step["forward_t"])
if [row["req_idx"] for row in answers] != ids:
    raise SystemExit(f"输出请求与清单不一致。查看 {request_path}")
for row in answers:
    times = by_request[row["req_idx"]]
    if not times or len(times) != len(row["token_ids"]) or len(times) != row["output_tokens"]:
        raise SystemExit(f"输出 token 与逐步计时不一致。查看 {request_path}")
    row.update(ttft_ms=times[0], latency_ms=sum(times))
combined = directory / "requests-with-timing.tmp"
combined.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in answers), encoding="utf-8")
combined.replace(request_path)
elapsed_ms = sum(step["forward_t"] for step in steps)
decode = [step["forward_t"] for step in steps if step["step_idx"] > 0]
summary = {
    "requests": len(answers),
    "output_tokens": len(steps),
    "median_ttft_ms": median(row["ttft_ms"] for row in answers),
    "mean_inter_token_ms": mean(decode) if decode else None,
    "total_timed_ms": elapsed_ms,
    "tokens_per_second": 1000 * len(steps) / elapsed_ms,
    "timing_scope": "upstream_generation_cycles",
}
(directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
if len(answers) == 1:
    print(f"生成回答\n{answers[0]['text']}")
print(json.dumps(summary, indent=2))
print(f"PASS | A100 14B BF16 无草稿基线完成 | {directory}")
PY
