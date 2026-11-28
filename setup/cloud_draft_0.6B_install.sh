#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' '用法  bash cloud_draft_0.6B_install.sh [--root DIR] [--model-dir DIR] [--source modelscope|hf]' \
        '在 Ubuntu 云 GPU 上准备官方 Qwen3-0.6B，并用 BF16 在 GPU 上生成一小段。' \
        '默认复用 /workspace/specedge-a100-bf16/upstream/.venv，权重放在 /workspace/models/Qwen3-0.6B。' \
        '默认从魔搭下载。已有部署和权重可直接复用。'
}

ROOT=/workspace/specedge-a100-bf16
MODEL_DIR=/workspace/models/Qwen3-0.6B
DOWNLOAD_SOURCE=modelscope
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --root|--model-dir|--source)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            case "$1" in
                --root) ROOT=$2 ;;
                --model-dir) MODEL_DIR=$2 ;;
                --source) DOWNLOAD_SOURCE=$2 ;;
            esac
            shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ $DOWNLOAD_SOURCE != hf && $DOWNLOAD_SOURCE != modelscope ]]; then usage >&2; exit 2; fi

mkdir -p "$ROOT"
ROOT=$(cd "$ROOT" && pwd -P)
UPSTREAM="$ROOT/upstream"
PYTHON="$UPSTREAM/.venv/bin/python"
REV=1edcaf02ffc41a7b57726450c5357ed216a3b9bc
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
if [[ ! -d "$UPSTREAM/.git" ]]; then
    git clone https://github.com/kaist-ina/specedge.git "$UPSTREAM"
    git -C "$UPSTREAM" checkout --detach "$REV"
fi
if [[ $(git -C "$UPSTREAM" rev-parse HEAD) != "$REV" ]]; then
    printf '预期 SpecEdge 提交 %s，请用 --root 指向相应部署。\n' "$REV" >&2
    exit 1
fi

UV=$(command -v uv || true)
if [[ -z $UV && -x "$HOME/.local/bin/uv" ]]; then UV="$HOME/.local/bin/uv"; fi
if [[ -z $UV ]]; then UV="$ROOT/uv-tool/bin/uv"; fi
export CLOUD_DRAFT_UV="$UV"
if [[ ! -x $PYTHON ]]; then
    if [[ ! -x $UV ]]; then
        curl -fLsS --retry 2 --connect-timeout 15 https://astral.sh/uv/0.13.6/install.sh |
            UV_UNMANAGED_INSTALL="$ROOT/uv-tool/bin" sh
    fi
    (cd "$UPSTREAM" && "$UV" sync --locked --no-install-project \
        --default-index "${SPECEDGE_DRAFT_PYPI_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}")
fi

"$PYTHON" -u - "$MODEL_DIR" "$DOWNLOAD_SOURCE" <<'PY'
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

repo_id = "Qwen/Qwen3-0.6B"
revision = "c1899de289a04d12100db370d81485cdf75e47ca"
model_dir = Path(sys.argv[1]).expanduser().absolute()
source = sys.argv[2]
files = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
         "vocab.json", "merges.txt", "model.safetensors")
weight_bytes = 1503300328

if not torch.cuda.is_available():
    raise SystemExit("云端 PyTorch 环境看不到 CUDA，请检查当前实例和 NVIDIA 驱动。")
gpu = torch.cuda.get_device_name(0)
if not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit(f"cuda:0 需要支持原生 BF16，当前为 {gpu}。")


def complete(path):
    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        return (
            (config.get("model_type"), config.get("hidden_size"), config.get("num_hidden_layers"),
             config.get("vocab_size")) == ("qwen3", 1024, 28, 151936)
            and config.get("torch_dtype", config.get("dtype")) == "bfloat16"
            and all((path / name).is_file() and (path / name).stat().st_size > 0 for name in files)
            and (path / "model.safetensors").stat().st_size == weight_bytes
        )
    except (OSError, ValueError):
        return False


if not complete(model_dir) and not model_dir.exists():
    try:
        cached = Path(snapshot_download(repo_id, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError:
        pass
    else:
        if complete(cached):
            model_dir.parent.mkdir(parents=True, exist_ok=True)
            model_dir.symlink_to(cached, target_is_directory=True)

if complete(model_dir):
    print(f"复用 0.6B 权重 {model_dir}")
else:
    if (model_dir / "config.json").is_file():
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if (config.get("model_type"), config.get("hidden_size")) != ("qwen3", 1024):
            raise SystemExit(f"{model_dir} 里已有其他模型，请用 --model-dir 选一个新目录。")
    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"下载官方 Qwen3-0.6B，约 1.52 GB，目录 {model_dir}")
    if source == "hf":
        snapshot_download(repo_id, revision=revision, local_dir=model_dir,
                          allow_patterns=list(files), max_workers=4)
    else:
        ms_hub = shutil.which("ms-hub")
        if not ms_hub:
            for candidate in (Path.home() / ".venvs/modelscope-download/bin/ms-hub",
                              Path(os.environ["CLOUD_DRAFT_UV"]).parent / "ms-hub"):
                if os.access(candidate, os.X_OK):
                    ms_hub = str(candidate)
                    break
        if ms_hub:
            command = [ms_hub]
        else:
            uv = os.environ["CLOUD_DRAFT_UV"]
            if os.access(uv, os.X_OK):
                command = [uv, "tool", "run", "--from", "modelscope-hub==0.7.2", "ms-hub"]
            else:
                command = None
                print("未找到现成的魔搭客户端，改用 Hugging Face。")
                snapshot_download(repo_id, revision=revision, local_dir=model_dir,
                                  allow_patterns=list(files), max_workers=4)
        if command:
            subprocess.run([*command, "--endpoint", "https://modelscope.cn", "download",
                            repo_id, *files, "--local-dir", str(model_dir)], check=True)
    if not complete(model_dir):
        raise SystemExit(f"下载后仍缺少完整的 0.6B BF16 文件：{model_dir}")

device = torch.device("cuda:0")
torch.cuda.reset_peak_memory_stats(device)
tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    model_dir, torch_dtype=torch.bfloat16, device_map=str(device), local_files_only=True,
).eval()
if {parameter.device for parameter in model.parameters()} != {device} or model.dtype != torch.bfloat16:
    raise SystemExit("0.6B 的 BF16 权重未完整加载到 cuda:0。")

prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "用一句话解释云计算。"}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
)
inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
eos = tokenizer.eos_token_id
with torch.inference_mode():
    output = model.generate(
        **inputs, generation_config=GenerationConfig(
            do_sample=False, max_new_tokens=16, eos_token_id=eos,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos,
        ),
    )
torch.cuda.synchronize(device)
generated = output[0, inputs["input_ids"].shape[1]:]
if generated.numel() == 0:
    raise SystemExit("0.6B 测试没有生成 token。")
print(f"测试输出 {tokenizer.decode(generated, skip_special_tokens=True)}")
print(f"PASS | {gpu} | BF16 | {generated.numel()} tokens | "
      f"PyTorch 显存峰值 {torch.cuda.max_memory_allocated(device) / 2**20:.0f} MiB")
print(f"模型目录 {model_dir}")
PY
