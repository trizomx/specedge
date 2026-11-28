#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' '用法  bash q6_single_gpu_install.sh [--root DIR] [--model-dir DIR] [--wheelhouse DIR]' \
        '在已部署 14B Q6 的 5090 上准备 1.7B 草稿。默认复用 /home/vipuser/specedge-cloud。'
}

Q6_ROOT=/home/vipuser/specedge-cloud
MODEL_DIR=
WHEELHOUSE=
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --root|--model-dir|--wheelhouse)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            case "$1" in
                --root) Q6_ROOT=$2 ;;
                --model-dir) MODEL_DIR=$2 ;;
                --wheelhouse) WHEELHOUSE=$2 ;;
            esac
            shift 2
            ;;
        *) usage >&2; exit 2 ;;
    esac
done

if [[ ! -s "$Q6_ROOT/Qwen3-14B-Q6_K.gguf" || ! -d "$Q6_ROOT/upstream/.git" ]]; then
    printf '找不到现有 14B Q6 部署 %s。若目录不同，请用 --root 指定。\n' "$Q6_ROOT" >&2
    exit 1
fi
Q6_ROOT=$(cd -- "$Q6_ROOT" && pwd -P)
gpu_row=$(nvidia-smi -i "${SPECEDGE_Q6_GPU:-0}" --query-gpu=uuid,name --format=csv,noheader)
IFS=, read -r gpu_uuid gpu_name <<< "$gpu_row"
if [[ $gpu_row == *$'\n'* || $gpu_uuid != GPU-* || $gpu_name != *"RTX 5090"* ]]; then
    printf '单卡实验需要选择一张 RTX 5090，实际设备为 %s\n' "$gpu_row" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
DRAFT="$Q6_ROOT/single-gpu-draft"
UPSTREAM="$DRAFT/upstream"
REV=1edcaf02ffc41a7b57726450c5357ed216a3b9bc
PYPI_INDEX=${SPECEDGE_DRAFT_PYPI_INDEX:-https://pypi.org/simple}
export UV_CACHE_DIR=${UV_CACHE_DIR:-"$DRAFT/.uv-cache"}
mkdir -p "$DRAFT"

printf '\n[1/3] 准备单卡专用草稿源码\n'
if [[ ! -d "$UPSTREAM/.git" ]]; then
    git clone --local "$Q6_ROOT/upstream" "$UPSTREAM"
fi
if [[ $(git -C "$UPSTREAM" rev-parse HEAD) != "$REV" ]]; then
    git -C "$UPSTREAM" checkout --detach "$REV"
fi

get_uv() {
    if command -v uv >/dev/null; then
        UV=$(command -v uv)
    elif [[ -x "$HOME/.local/bin/uv" ]]; then
        UV="$HOME/.local/bin/uv"
    elif [[ -x /workspace/specedge-a100-bf16/uv-tool/bin/uv ]]; then
        UV=/workspace/specedge-a100-bf16/uv-tool/bin/uv
    else
        UV="$DRAFT/uv-tool/bin/uv"
        if [[ ! -x $UV ]]; then
            curl -fLsS --retry 2 --connect-timeout 15 https://astral.sh/uv/0.13.6/install.sh |
                UV_UNMANAGED_INSTALL="$DRAFT/uv-tool/bin" sh
        fi
    fi
}

printf '\n[2/3] 查找可用的草稿 Python 环境\n'
PYTHON=
for candidate in "$DRAFT/client-venv/bin/python" "$Q6_ROOT/upstream/.venv/bin/python" \
    /workspace/specedge-a100-bf16/upstream/.venv/bin/python; do
    if [[ -x $candidate ]] && PYTHONPATH="$UPSTREAM/src" "$candidate" -c \
        'import accelerate, grpc, torch, yaml; from transformers import AutoModelForCausalLM; from specedge_grpc import specedge_pb2_grpc; raise SystemExit(not torch.cuda.is_available())' \
        >/dev/null 2>&1; then
        PYTHON=$candidate
        break
    fi
done
if [[ -z $PYTHON ]]; then
    get_uv
    PYTHON="$DRAFT/client-venv/bin/python"
    if [[ ! -x $PYTHON ]]; then
        "$UV" venv --python 3.14 "$DRAFT/client-venv"
    fi
    "$UV" --directory "$UPSTREAM" export --frozen --no-emit-project --no-header > "$DRAFT/requirements.locked.txt"
    if [[ -z $WHEELHOUSE && -d /workspace/specedge-a100-bf16/wheels ]]; then
        WHEELHOUSE=/workspace/specedge-a100-bf16/wheels
    fi
    if [[ -n $WHEELHOUSE ]]; then
        index=(--offline --no-index --find-links "$WHEELHOUSE")
    else
        index=(--default-index "$PYPI_INDEX")
    fi
    "$UV" pip sync --python "$PYTHON" "${index[@]}" --require-hashes "$DRAFT/requirements.locked.txt"
fi
printf '草稿 Python %s\n' "$PYTHON"
PYTHONPATH="$UPSTREAM/src" "$PYTHON" - <<'PY'
import accelerate
import grpc
import torch
import yaml
from specedge_grpc import specedge_pb2_grpc
from transformers import AutoModelForCausalLM

if torch.cuda.device_count() != 1 or "RTX 5090" not in torch.cuda.get_device_name(0):
    raise SystemExit("草稿 Python 无法使用所选的 RTX 5090。")
matrix = torch.ones((16, 16), device="cuda:0", dtype=torch.float16)
if (matrix @ matrix)[0, 0].item() != 16:
    raise SystemExit("RTX 5090 FP16 CUDA 运算检查失败。")
print(f"CUDA PASS | {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
PY

printf '\n[3/3] 查找 Qwen3-1.7B 完整权重\n'
find_model() {
    "$PYTHON" - "$1" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]).expanduser()
try:
    config = json.loads((root / "config.json").read_text())
    index = root / "model.safetensors.index.json"
    index_data = json.loads(index.read_text()) if index.is_file() else {}
    files = set(index_data.get("weight_map", {}).values()) or {"model.safetensors"}
    sizes = [(root / file).stat().st_size for file in files]
    if (config["model_type"] == "qwen3" and config["hidden_size"] == 2048
        and config["num_hidden_layers"] == 28
        and all(sizes) and sum(sizes) >= index_data.get("metadata", {}).get("total_size", 1)
        and all((root / name).stat().st_size for name in ("tokenizer.json", "tokenizer_config.json"))):
        print(root.resolve())
        raise SystemExit(0)
except (OSError, ValueError, KeyError, TypeError):
    pass
raise SystemExit(1)
PY
}

DESTINATION=${MODEL_DIR:-"$DRAFT/models/Qwen3-1.7B"}
LOCATED=
if [[ -z $MODEL_DIR ]]; then
    cached=$("$PYTHON" - <<'PY'
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

try:
    print(snapshot_download("Qwen/Qwen3-1.7B", local_files_only=True))
except LocalEntryNotFoundError:
    pass
PY
)
    for candidate in "$DESTINATION" "$Q6_ROOT/models/Qwen3-1.7B" /workspace/models/Qwen3-1.7B "$cached"; do
        if [[ -n $candidate ]] && LOCATED=$(find_model "$candidate"); then break; fi
    done
else
    LOCATED=$(find_model "$DESTINATION") || true
fi
if [[ -z $LOCATED ]]; then
    mkdir -p "$DESTINATION"
    if command -v ms-hub >/dev/null; then
        downloader=(ms-hub)
    elif [[ -x "$HOME/.venvs/modelscope-download/bin/ms-hub" ]]; then
        downloader=("$HOME/.venvs/modelscope-download/bin/ms-hub")
    elif [[ -x "$Q6_ROOT/server-venv/bin/ms-hub" ]]; then
        downloader=("$Q6_ROOT/server-venv/bin/ms-hub")
    else
        get_uv
        downloader=("$UV" tool run --default-index "$PYPI_INDEX" --from modelscope-hub==0.7.2 ms-hub)
    fi
    "${downloader[@]}" --endpoint https://modelscope.cn download Qwen/Qwen3-1.7B --local-dir "$DESTINATION"
    if ! LOCATED=$(find_model "$DESTINATION"); then
        printf '没有找到完整的 1.7B 权重 %s\n' "$DESTINATION" >&2
        exit 1
    fi
fi

settings=$(mktemp "$DRAFT/draft-paths.XXXXXX")
printf '%s\n' "$PYTHON" "$LOCATED" > "$settings"
mv -f "$settings" "$DRAFT/draft-paths"
printf 'READY | 5090 单卡草稿环境已准备 | %s\n' "$LOCATED"
