#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    cat <<'EOF'
用法
  bash cloud5090_q6_serve_8800.sh

在 Ubuntu x86-64 上准备 Qwen3-14B Q6_K 验证端并监听 0.0.0.0:8800。
可设置 SPECEDGE_Q6_ROOT 指定持久盘目录，默认 /home/vipuser/specedge-cloud。
可设置 SPECEDGE_Q6_GPU 指定 nvidia-smi 的 GPU 编号或 UUID，默认使用编号 0。
EOF
    exit 0
fi
if (( $# )); then
    printf '使用 --help 查看启动方式。\n' >&2
    exit 2
fi

if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    printf '此版本使用 Ubuntu x86-64 CUDA 运行包。\n' >&2
    exit 1
fi
if ! command -v nvidia-smi >/dev/null; then
    printf '未找到 nvidia-smi。请使用已安装 NVIDIA 驱动的 GPU 实例。\n' >&2
    exit 1
fi

install_packages() {
    local -a apt=(apt-get)
    if (( EUID != 0 )); then
        apt=(sudo apt-get)
    fi
    if ! command -v "${apt[0]}" >/dev/null || ! command -v apt-get >/dev/null; then
        printf '当前环境无法自动安装系统依赖，请先安装 %s。\n' "$*" >&2
        return 1
    fi
    "${apt[@]}" update
    "${apt[@]}" install -y "$@"
}

printf '\n[1/6] 检查 NVIDIA GPU\n'
gpu_row=$(nvidia-smi -i "${SPECEDGE_Q6_GPU:-0}" \
    --query-gpu=uuid,name,memory.total,driver_version --format=csv,noheader,nounits)
IFS=, read -r gpu_uuid gpu_name gpu_memory driver <<< "$gpu_row"
gpu_memory=${gpu_memory//[[:space:]]/}
printf 'GPU %s | %s MiB | NVIDIA 驱动%s\n' "$gpu_name" "$gpu_memory" "$driver"
if [[ $gpu_uuid != GPU-* || ! $gpu_memory =~ ^[0-9]+$ ]]; then
    printf '无法读取所选 GPU 的 UUID 或显存。\n' >&2
    exit 1
fi
if (( gpu_memory < 11561 )); then
    printf '所选 GPU 的显存小于 14B Q6 权重大小，请选择显存更大的卡。\n' >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$gpu_uuid"

packages=()
for command in python3 git curl tar; do
    if ! command -v "$command" >/dev/null; then
        packages+=("$command")
    fi
done
if (( ${#packages[@]} )); then
    install_packages "${packages[@]}"
fi
python3 - <<'PY'
import socket

with socket.socket() as probe:
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        probe.bind(("0.0.0.0", 8800))
    except OSError as error:
        raise SystemExit(f"无法监听 8800，请检查现有服务或端口占用。{error}") from error
PY

Q6_ROOT=${SPECEDGE_Q6_ROOT:-/home/vipuser/specedge-cloud}
mkdir -p "$Q6_ROOT"
Q6_ROOT=$(cd "$Q6_ROOT" && pwd -P)
PYPI_INDEX=${SPECEDGE_Q6_PYPI_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}
UPSTREAM="$Q6_ROOT/upstream"
PROJECT="$Q6_ROOT/project"
Q6_CODE="$PROJECT/experiments/q6"
UPSTREAM_REV=1edcaf02ffc41a7b57726450c5357ed216a3b9bc
PROJECT_REV=3b9eab8e2123e0b6e55e83518852a1c7f45b227d
Q6_BUNDLE="$Q6_ROOT/llama-b12810-bin-ubuntu-cuda-12.8-x64"
Q6_LIB="$Q6_BUNDLE/llama-b12810"
Q6_CUDA="$Q6_BUNDLE/cudart-${Q6_BUNDLE##*/}"
Q6_MODEL=Qwen3-14B-Q6_K.gguf
Q6_BYTES=12121937248
TOKENIZER="$Q6_ROOT/Qwen3-1.7B-tokenizer"
SERVER_ENV="$Q6_ROOT/server-venv"
SERVER_PYTHON="$SERVER_ENV/bin/python"

printf '\n[2/6] 准备 SpecEdge 和 Python 依赖\n'
if [[ ! -d "$UPSTREAM/.git" ]]; then
    git clone https://github.com/kaist-ina/specedge.git "$UPSTREAM"
    git -C "$UPSTREAM" checkout --detach "$UPSTREAM_REV"
fi
if [[ ! -f "$UPSTREAM/src/specedge_grpc/specedge_pb2_grpc.py" ]]; then
    printf '缺少 SpecEdge 的 gRPC 定义，请检查 %s。\n' "$UPSTREAM" >&2
    exit 1
fi
if [[ ! -d "$PROJECT/.git" ]]; then
    git clone https://github.com/trizomx/specedge.git "$PROJECT"
    git -C "$PROJECT" checkout --detach "$PROJECT_REV"
fi
if [[ ! -x "$SERVER_PYTHON" ]] || ! "$SERVER_PYTHON" -m pip --version >/dev/null 2>&1; then
    if ! python3 -m venv "$SERVER_ENV"; then
        install_packages python3-venv
        python3 -m venv "$SERVER_ENV"
    fi
fi
export PYTHONPATH="$Q6_CODE/src:$UPSTREAM/src"
if ! "$SERVER_PYTHON" -c 'import grpc, jinja2, numpy, yaml; from transformers import AutoTokenizer; from specedge_grpc import specedge_pb2_grpc' >/dev/null 2>&1; then
    numpy_version=$("$SERVER_PYTHON" -c 'import sys; print("2.3.4" if sys.version_info >= (3, 11) else "2.2.6")')
    "$SERVER_PYTHON" -m pip install -i "$PYPI_INDEX" \
        grpcio==1.75.1 protobuf==6.33.0 "numpy==$numpy_version" \
        PyYAML==6.0.3 transformers==4.57.1 jinja2==3.1.6
fi

printf '\n[3/6] 查找 Q6 权重和 1.7B tokenizer\n'
tokenizer_files=(config.json tokenizer.json tokenizer_config.json vocab.json merges.txt)
missing_tokenizer=()
for file in "${tokenizer_files[@]}"; do
    if [[ ! -s "$TOKENIZER/$file" ]]; then
        missing_tokenizer+=("$file")
    fi
done
if [[ -e "$Q6_ROOT/$Q6_MODEL" && $(stat -c %s "$Q6_ROOT/$Q6_MODEL") != "$Q6_BYTES" ]]; then
    printf '现有 GGUF 大小不符。请将该文件移到其他位置后重跑，魔搭会下载完整版本。\n' >&2
    exit 1
fi
if [[ ! -f "$Q6_ROOT/$Q6_MODEL" ]] || (( ${#missing_tokenizer[@]} )); then
    if command -v ms-hub >/dev/null; then
        ms_hub=$(command -v ms-hub)
    else
        ms_hub="$SERVER_ENV/bin/ms-hub"
        if [[ ! -x $ms_hub ]]; then
            "$SERVER_PYTHON" -m pip install -i "$PYPI_INDEX" modelscope-hub==0.7.2
        fi
    fi
    if [[ ! -f "$Q6_ROOT/$Q6_MODEL" ]]; then
        "$ms_hub" --endpoint https://modelscope.cn download Qwen/Qwen3-14B-GGUF "$Q6_MODEL" --local-dir "$Q6_ROOT"
    fi
    if (( ${#missing_tokenizer[@]} )); then
        "$ms_hub" --endpoint https://modelscope.cn download Qwen/Qwen3-1.7B \
            "${missing_tokenizer[@]}" --local-dir "$TOKENIZER"
    fi
fi
if [[ $(stat -c %s "$Q6_ROOT/$Q6_MODEL") != "$Q6_BYTES" ]]; then
    printf 'GGUF 大小校验失败。\n' >&2
    exit 1
fi

printf '\n[4/6] 准备 llama.cpp CUDA 运行包\n'
"$SERVER_PYTHON" - "$Q6_CODE/script/cloud5090_14B_q6.py" "$Q6_ROOT" "$gpu_uuid" <<'PY'
from pathlib import Path
import runpy
import sys

installer, directory, gpu = sys.argv[1:]
runtime = runpy.run_path(installer)
runtime["install"](Path(directory), gpu)
PY
export LD_LIBRARY_PATH="$Q6_LIB:$Q6_CUDA${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

printf '\n[5/6] 准备 Q6 GPU 验证程序\n'
NATIVE="$Q6_ROOT/native-build"
mkdir -p "$NATIVE/script" "$NATIVE/src/model"
"$SERVER_PYTHON" - "$Q6_CODE" "$NATIVE" <<'PY'
from pathlib import Path
import sys

source, destination = map(Path, sys.argv[1:])
worker_path = "src/model/q6_worker.cpp"
build_path = "script/build_q6_worker.sh"
worker = (source / worker_path).read_text()
if "ggml_backend_load_all();" not in worker:
    worker = worker.replace('#include "llama.h"', '#include "ggml-backend.h"\n#include "llama.h"', 1)
    worker = worker.replace("    llama_backend_init();", "    ggml_backend_load_all();\n    llama_backend_init();", 1)
worker = worker.replace("llama_supports_gpu_offload()", 'ggml_backend_dev_by_name("CUDA0") != nullptr')
if 'ggml_backend_dev_by_name("CUDA0")' not in worker:
    anchor = "        params.n_gpu_layers = std::stoi(argv[2]);"
    guard = '        require(params.n_gpu_layers == 0 || ggml_backend_dev_by_name("CUDA0") != nullptr, "GPU layers requested but CUDA0 is unavailable");'
    worker = worker.replace(anchor, f"{anchor}\n{guard}", 1)
build = (source / build_path).read_text()
if " -lggml " not in build:
    build = build.replace(" -lllama ", " -lllama -lggml ", 1)
if not all(fragment in worker for fragment in ("ggml_backend_load_all();", 'ggml_backend_dev_by_name("CUDA0")')) or " -lggml " not in build:
    raise SystemExit("Q6 worker 源码与预期版本不一致。")
for name, content in ((worker_path, worker), (build_path, build)):
    path = destination / name
    if not path.exists() or path.read_text() != content:
        path.write_text(content)
PY
WORKER="$Q6_LIB/q6_worker"
if [[ ! -x "$WORKER" || "$WORKER" -ot "$NATIVE/src/model/q6_worker.cpp" || "$WORKER" -ot "$NATIVE/script/build_q6_worker.sh" ]]; then
    if ! command -v "${CXX:-c++}" >/dev/null; then
        install_packages build-essential
    fi
    if [[ ! -f "$Q6_ROOT/llama-src/include/llama.h" ]]; then
        git clone --depth 1 --branch b12810 https://github.com/ggml-org/llama.cpp.git "$Q6_ROOT/llama-src"
    fi
    bash "$NATIVE/script/build_q6_worker.sh" "$Q6_ROOT/llama-src" "$Q6_LIB" "$WORKER.new"
    mv -f "$WORKER.new" "$WORKER"
fi

printf '\n[6/6] 启动 SpecEdge gRPC 验证端 8800\n'
SERVER_CONFIG="$Q6_ROOT/q6-server.yaml"
"$SERVER_PYTHON" - "$Q6_CODE/config/q6-smoke.yaml" "$SERVER_CONFIG" "$TOKENIZER" <<'PY'
from pathlib import Path
import sys

import yaml

template, config_path, tokenizer = map(Path, sys.argv[1:])
config = yaml.safe_load((config_path if config_path.is_file() else template).read_text())
config["client"]["draft_model"] = str(tokenizer)
staged = config_path.with_suffix(".yaml.tmp")
staged.write_text(yaml.safe_dump(config, sort_keys=False))
staged.replace(config_path)
PY
cd "$UPSTREAM"
HF_HUB_OFFLINE=1 "$SERVER_PYTHON" -u "$Q6_CODE/src/script/q6_server.py" \
    --config "$SERVER_CONFIG" --worker "$WORKER" \
    --model "$Q6_ROOT/$Q6_MODEL" --bind 0.0.0.0:8800 \
    2>&1 | tee "$Q6_ROOT/q6-verifier-8800.log" | \
    grep --line-buffered -Ei 'using device CUDA|CUDA[0-9]+[[:space:]]+(model|KV|compute) buffer size|offloaded|verifier ready|request=|error|traceback|Q6 worker:|no such file|not found'
