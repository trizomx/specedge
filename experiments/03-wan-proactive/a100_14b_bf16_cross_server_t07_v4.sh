#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' '用法  bash a100_14b_bf16_cross_server_t07_v4.sh [--port 8800] [--root DIR] [--model-dir DIR]' \
        '在已部署的 A100 上启动 14B BF16 验证服务，温度固定 0.7。' \
        '前台运行并显示结果目录。任务 3 和 4 复用同一个验证服务。'
}

ROOT=/workspace/specedge-a100-bf16
MODEL=/workspace/models/Qwen3-14B-ms
PORT=8800
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --root|--model-dir|--port)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            case "$1" in
                --root) ROOT=$2 ;;
                --model-dir) MODEL=$2 ;;
                --port)
                    if [[ ! $2 =~ ^[0-9]{1,5}$ ]]; then usage >&2; exit 2; fi
                    PORT=$2
                    ;;
            esac
            shift 2
            ;;
        *) usage >&2; exit 2 ;;
    esac
done

ROOT=$(cd -- "$ROOT" && pwd -P)
MODEL=$(cd -- "$MODEL" && pwd -P)
UPSTREAM="$ROOT/upstream"
PYTHON="$UPSTREAM/.venv/bin/python"
REV=1edcaf02ffc41a7b57726450c5357ed216a3b9bc
if [[ ! -x $PYTHON || ! -s "$MODEL/config.json" ]]; then
    printf '%s\n' '找不到已部署的 Python 环境或 14B 原版权重。' >&2
    exit 1
fi
if [[ $(git -C "$UPSTREAM" rev-parse HEAD) != "$REV" || -n $(git -C "$UPSTREAM" status --porcelain) ]]; then
    printf '需要干净的作者源码 %s。\n' "$REV" >&2
    exit 1
fi

export HF_HUB_OFFLINE=1
export PYTHONPATH="$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$UPSTREAM"
exec "$PYTHON" -O -u - "$ROOT" "$MODEL" "$PORT" "$REV" <<'PY'
import json
import os
from pathlib import Path
import sys
import tempfile

import torch
import yaml

root, model = map(Path, sys.argv[1:3])
port, revision = int(sys.argv[3]), sys.argv[4]
if not 1 <= port <= 65535:
    raise SystemExit("验证端端口须在 1 至 65535 之间。")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch 看不到 CUDA。")
gpu = torch.cuda.get_device_name(0)
if "A100" not in gpu or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit(f"需要支持原生 BF16 的 A100，当前为 {gpu}。")

weights = json.loads((model / "config.json").read_text())
shape = (weights.get("model_type"), weights.get("hidden_size"), weights.get("num_hidden_layers"))
if shape != ("qwen3", 5120, 40) or weights.get("torch_dtype", weights.get("dtype")) != "bfloat16":
    raise SystemExit(f"需要 Qwen3-14B 原版 BF16 权重。请检查 {model / 'config.json'}")

results = root / "results" / "a100-bf16-cross-server-t07-v4"
results.mkdir(parents=True, exist_ok=True)
run = Path(tempfile.mkdtemp(prefix="run_", dir=results))
if "qwen3" not in str(model).lower():
    alias = run / "Qwen3-14B"
    alias.symlink_to(model, target_is_directory=True)
    model = alias
cfg = yaml.safe_load(Path("config/specedge.example.yaml").read_text())
cfg["base"].update(result_path=str(results), exp_name=run.name, dtype="bf16", seed=42)
cfg["server"].update(target_model=str(model), device="cuda:0", num_clients=1,
                     max_batch_size=1, temperature=0.7, cache_prefill=False)
cfg["client"].update(max_budget=32)
cfg.update(gpu=gpu, upstream_commit=revision, listen_port=port, experiment="cross-host-t07-v4")
config_file = run / "config.yaml"
config_file.write_text(yaml.safe_dump(cfg, sort_keys=False))

source = Path("src/script/batch_server.py").read_text()
binding = 'server.add_insecure_port("[::]:8000")'
fatal = '        logger.exception("Fatal error: %s", e)'
if source.count(binding) != 1 or source.count(fatal) != 1:
    raise SystemExit("作者验证端入口与锁定版本不符。")
source = source.replace(binding, f'server.add_insecure_port("[::]:{port}")')
source = source.replace(fatal, fatal + "\n        raise")

# Keep upstream inference and the Sync response. Add an experiment stamp to Sync
# so clients can confirm that they reached the verifier configured for this run.
adapter = r'''
import asyncio
import functools
import logging
import multiprocessing
from pathlib import Path

import grpc
import log
from config import SpecEdgeBatchServerConfig as _server_config
from strategy.server_verify.specexec.grpc import InferenceController, SpecExecBatchServer
from util import set_seed as _set_worker_seed

_author_log_config = log.get_default_log_config
_author_emit = log.ResultHandler.emit
_author_loop = InferenceController.loop
_author_sync = SpecExecBatchServer.Sync


def emit_and_flush(handler, record):
    _author_emit(handler, record)
    handler.file.flush()


def separate_parent_log(directory, name):
    if name == "server" and multiprocessing.current_process().name == "MainProcess":
        name = "server_grpc"
    return _author_log_config(directory, name)


def verifier_ready_file():
    return Path(_server_config.result_path) / _server_config.exp_name / "verifier-ready"


@functools.wraps(_author_loop)
def loop_and_drain_logs(controller):
    try:
        _set_worker_seed(_server_config.seed)
        verifier_ready_file().touch()
        log.get_logger().info("Verifier ready | Torch seed: %s", _server_config.seed)
        return _author_loop(controller)
    finally:
        for logger in (logging.getLogger(), logging.getLogger("custom_log_result")):
            for handler in logger.handlers:
                listener = getattr(handler, "listener", None)
                if listener is not None:
                    listener.stop()
        logging.shutdown()


@functools.wraps(_author_sync)
async def sync_with_experiment(controller, request, context):
    async def wait_for_worker():
        while not verifier_ready_file().is_file():
            if not controller._inference_process.is_alive():
                await context.abort(grpc.StatusCode.UNAVAILABLE, "Verifier worker exited before loading the model.")
            await asyncio.sleep(0.25)
        if not controller._inference_process.is_alive():
            await context.abort(grpc.StatusCode.UNAVAILABLE, "Verifier worker is no longer running.")

    try:
        await asyncio.wait_for(wait_for_worker(), timeout=300)
    except TimeoutError:
        await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "Verifier worker is still loading the model.")
    reply = await _author_sync(controller, request, context)
    context.set_trailing_metadata((
        ("specedge-experiment", "cross-host-t07-v4"),
        ("specedge-verifier-temperature", str(_server_config.temperature)),
        ("specedge-verifier-seed", str(_server_config.seed)),
        ("specedge-verifier-run", _server_config.exp_name),
    ))
    return reply


log.ResultHandler.emit = emit_and_flush
log.get_default_log_config = separate_parent_log
InferenceController.loop = loop_and_drain_logs
SpecExecBatchServer.Sync = sync_with_experiment
'''
entry = run / "batch_server_cross_adapter.py"
entry.write_text(adapter + "\n" + source)
print(f"A100 14B BF16 验证端 | 温度 0.7 | TCP {port}", flush=True)
print(f"结果目录 {run}", flush=True)
os.execv(sys.executable, [sys.executable, "-O", "-u", str(entry), "--config", str(config_file)])
PY
