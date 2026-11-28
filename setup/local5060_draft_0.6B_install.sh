#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' '用法  bash local5060_draft_0.6B_install.sh [--model-dir DIR] [--source hf|modelscope]' \
        '在 RTX 5060 的 Ubuntu WSL 上准备官方 Qwen3-0.6B，并用 BF16 在 GPU 上生成一小段。' \
        '默认复用 ~/specedge/.venv，权重放在 ~/models/Qwen3-0.6B，默认下载源为 Hugging Face。'
}

MODEL_DIR="$HOME/models/Qwen3-0.6B"
DOWNLOAD_SOURCE=hf
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --model-dir|--source)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            if [[ $1 == --model-dir ]]; then MODEL_DIR=$2; else DOWNLOAD_SOURCE=$2; fi
            shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ $DOWNLOAD_SOURCE != hf && $DOWNLOAD_SOURCE != modelscope ]]; then usage >&2; exit 2; fi

UPSTREAM=${SPECEDGE_BF16_DRAFT_SOURCE:-"$HOME/specedge"}
PYTHON="$UPSTREAM/.venv/bin/python"
if [[ ! -x $PYTHON ]]; then
    if [[ ! -f "$UPSTREAM/uv.lock" ]]; then
        printf '找不到已有的 SpecEdge 环境和 uv.lock。预期目录 %s\n' "$UPSTREAM" >&2
        exit 1
    fi
    UV=$(command -v uv || true)
    if [[ -z $UV ]]; then UV="$HOME/.local/bin/uv"; fi
    if [[ ! -x $UV ]]; then
        printf '找不到 uv，无法恢复原有 SpecEdge Python 环境。\n' >&2
        exit 1
    fi
    (cd "$UPSTREAM" && "$UV" sync --locked --no-install-project)
fi

if ! command -v nvidia-smi >/dev/null && [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then
    export PATH="/usr/lib/wsl/lib:$PATH"
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
"$PYTHON" -u - "$MODEL_DIR" "$DOWNLOAD_SOURCE" <<'PY'
import json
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
    raise SystemExit("现有 PyTorch 环境看不到 CUDA，请检查 Windows 驱动和 WSL。")
gpu = torch.cuda.get_device_name(0)
if "RTX 5060" not in gpu or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit(f"cuda:0 需要是支持 BF16 的 RTX 5060，当前为 {gpu}。")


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
                              Path.home() / "specedge-draft/modelscope-venv/bin/ms-hub"):
                if candidate.is_file():
                    ms_hub = str(candidate)
                    break
        if ms_hub:
            command = [ms_hub]
        else:
            uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
            command = [uv, "tool", "run", "--from", "modelscope-hub==0.7.2", "ms-hub"]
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
