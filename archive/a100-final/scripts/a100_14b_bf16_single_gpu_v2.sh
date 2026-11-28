#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' '用法  bash a100_14b_bf16_single_gpu_v2.sh [--prepare | --full] [--root DIR] [--draft-dir DIR] [--target-dir DIR]' \
        '默认在同一张 A100 上跑 14B BF16 + 1.7B BF16 单条联调。' \
        '--prepare 只准备 1.7B 权重。--full 跑正式 60 条。'
}

ROOT=/workspace/specedge-a100-bf16
TARGET=/workspace/models/Qwen3-14B-ms
DRAFT=/workspace/models/Qwen3-1.7B
MODE=test
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --prepare|--full)
            if [[ $MODE != test ]]; then usage >&2; exit 2; fi
            MODE=${1#--}
            shift
            ;;
        --root|--target-dir|--draft-dir)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            case "$1" in
                --root) ROOT=$2 ;;
                --target-dir) TARGET=$2 ;;
                --draft-dir) DRAFT=$2 ;;
            esac
            shift 2
            ;;
        *) usage >&2; exit 2 ;;
    esac
done

UPSTREAM="$ROOT/upstream"
PYTHON="$UPSTREAM/.venv/bin/python"
REV=1edcaf02ffc41a7b57726450c5357ed216a3b9bc
if [[ ! -x $PYTHON || ! -s "$TARGET/config.json" ]]; then
    printf '%s\n' '找不到已经通过 A100 基线测试的 Python 环境或 14B 权重。' >&2
    exit 1
fi
if [[ $(git -C "$UPSTREAM" rev-parse HEAD) != "$REV" || -n $(git -C "$UPSTREAM" status --porcelain) ]]; then
    printf '需要干净的作者源码 %s。\n' "$REV" >&2
    exit 1
fi

check_draft() {
    "$PYTHON" - "$DRAFT" <<'PY'
import json
from pathlib import Path
import sys

model = Path(sys.argv[1])
try:
    config = json.loads((model / "config.json").read_text())
    if (config.get("model_type"), config.get("hidden_size"), config.get("num_hidden_layers")) != ("qwen3", 2048, 28):
        raise ValueError("unexpected model")
    manifest = model / "model.safetensors.index.json"
    index = json.loads(manifest.read_text()) if manifest.is_file() else {}
    shards = set(index.get("weight_map", {}).values()) or {"model.safetensors"}
    sizes = [(model / name).stat().st_size for name in shards]
    complete = all(sizes) and sum(sizes) >= index.get("metadata", {}).get("total_size", 1)
    complete &= all((model / name).stat().st_size > 0 for name in ("tokenizer.json", "tokenizer_config.json"))
except (OSError, ValueError, TypeError):
    complete = False
raise SystemExit(0 if complete else 1)
PY
}

if ! check_draft; then
    mkdir -p "$DRAFT"
    printf '准备 Qwen3-1.7B 权重到 %s\n' "$DRAFT"
    if command -v ms-hub >/dev/null; then
        downloader=(ms-hub)
    elif [[ -x "$HOME/.venvs/modelscope-download/bin/ms-hub" ]]; then
        downloader=("$HOME/.venvs/modelscope-download/bin/ms-hub")
    elif [[ -x "$ROOT/uv-tool/bin/uv" ]]; then
        downloader=("$ROOT/uv-tool/bin/uv" tool run --from modelscope-hub==0.7.2 ms-hub)
    elif command -v uv >/dev/null; then
        downloader=(uv tool run --from modelscope-hub==0.7.2 ms-hub)
    else
        printf '%s\n' '找不到魔搭下载工具或 uv。可用 --draft-dir 指定已上传的完整权重。' >&2
        exit 1
    fi
    "${downloader[@]}" --endpoint https://modelscope.cn download Qwen/Qwen3-1.7B --local-dir "$DRAFT"
    if ! check_draft; then
        printf '1.7B 权重目录缺少完整文件 %s\n' "$DRAFT" >&2
        exit 1
    fi
fi
printf 'READY | 草稿权重 %s\n' "$DRAFT"
if [[ $MODE == prepare ]]; then exit 0; fi

ROOT=$(cd -- "$ROOT" && pwd -P)
TARGET=$(cd -- "$TARGET" && pwd -P)
DRAFT=$(cd -- "$DRAFT" && pwd -P)
UPSTREAM="$ROOT/upstream"
export HF_HUB_OFFLINE=1
export PYTHONPATH="$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$UPSTREAM"
exec "$UPSTREAM/.venv/bin/python" -O -u - "$ROOT" "$TARGET" "$DRAFT" "$MODE" "$REV" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
from statistics import median
import subprocess
import sys
import tempfile
import time

import grpc
import torch
import yaml

root, target, draft = map(Path, sys.argv[1:4])
mode, revision = sys.argv[4:]
if not torch.cuda.is_available():
    raise SystemExit("PyTorch 看不到 CUDA。")
gpu = torch.cuda.get_device_name(0)
if "A100" not in gpu or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit(f"cuda:0 需要是支持 BF16 的 A100，当前设备为 {gpu}。")
print(f"{gpu} | 两个模型都使用 cuda:0", flush=True)

group = "a100-bf16-single-gpu-v2" + ("-test" if mode == "test" else "")
results = root / "results" / group
results.mkdir(parents=True, exist_ok=True)
run = Path(tempfile.mkdtemp(prefix="run_", dir=results))
print(f"结果目录 {run}", flush=True)

if "qwen3" not in str(target).lower():
    alias = run / "Qwen3-14B"
    alias.symlink_to(target, target_is_directory=True)
    target = alias
if "qwen3" not in str(draft).lower():
    alias = run / "Qwen3-1.7B"
    alias.symlink_to(draft, target_is_directory=True)
    draft = alias

with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    endpoint = f"127.0.0.1:{listener.getsockname()[1]}"

config = yaml.safe_load(Path("config/specedge.example.yaml").read_text())
base, server_cfg, client_cfg = (config[key] for key in ("base", "server", "client"))
base.update(result_path=str(results), exp_name=run.name, dtype="bf16")
server_cfg.update(target_model=str(target), device="cuda:0", num_clients=1,
                  max_batch_size=1, temperature=0.0, cache_prefill=False)
client_cfg.update(host=endpoint, draft_model=str(draft))
if mode == "test":
    client_cfg.update(max_request_num=1, max_new_tokens=22, sample_req_cnt=1)
config.update(upstream_commit=revision, gpu=gpu, topology="two models on cuda:0 via loopback gRPC",
              capture_version=2)
config_path = run / "config.yaml"
config_path.write_text(yaml.safe_dump(config, sort_keys=False))
dataset = Path("data/specbench_prompts.jsonl").read_bytes()
prompts = [json.loads(line) for line in dataset.splitlines() if line.strip()]
request_ids = list(range(1)) if mode == "test" else list(range(0, len(prompts), 8))
if len(request_ids) != (1 if mode == "test" else 60):
    raise SystemExit("请求数量与锁定的 SpecBench 清单不一致。")
selected = [{"req_idx": idx, "question_id": prompts[idx]["question_id"],
             "category": prompts[idx]["category"]} for idx in request_ids]
(run / "requests-selected.json").write_text(json.dumps(selected, indent=2) + "\n")
(run / "dataset.sha256").write_text(hashlib.sha256(dataset).hexdigest() + "\n")

# Preserve the upstream entry point and keep the parent and worker logs separate.
server_source = Path("src/script/batch_server.py").read_text()
bind_statement = 'server.add_insecure_port("[::]:8000")'
if server_source.count(bind_statement) != 1:
    raise SystemExit("找不到锁定版本的验证端监听入口。")
server_source = server_source.replace(bind_statement, f'server.add_insecure_port("{endpoint}")')
server_adapter = run / "batch_server_single_gpu_adapter.py"
server_adapter.write_text("""\
import functools
import log
import logging
import multiprocessing
from strategy.server_verify.specexec.grpc import InferenceController

_author_log_config = log.get_default_log_config
_author_emit = log.ResultHandler.emit
_author_loop = InferenceController.loop

def emit_and_flush(handler, record):
    _author_emit(handler, record)
    handler.file.flush()

def separate_parent_log(directory, name):
    if name == "server" and multiprocessing.current_process().name == "MainProcess":
        name = "server_grpc"
    return _author_log_config(directory, name)

@functools.wraps(_author_loop)
def loop_and_drain_logs(controller):
    try:
        return _author_loop(controller)
    finally:
        for logger in (logging.getLogger(), logging.getLogger("custom_log_result")):
            for handler in logger.handlers:
                listener = getattr(handler, "listener", None)
                if listener is not None:
                    listener.stop()
        logging.shutdown()

log.ResultHandler.emit = emit_and_flush
log.get_default_log_config = separate_parent_log
InferenceController.loop = loop_and_drain_logs
""" + server_source)

client_entry = """\
import asyncio
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import log
import torch
import specedge.network.grpc as wire
from script import client as author_client

original_encode = wire.encode

def encode(tensor):
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.contiguous().view(torch.int16)
    return original_encode(tensor)

wire.encode = encode
run = Path(sys.argv[1])
token_cap = int(sys.argv[2])
log.configure_logging(log.get_default_log_config(run, "client_0"))
log.log_unexpected_exception()

class MeasuredClient(author_client.SpecExecClient):
    def __init__(self, *args, **kwargs):
        self.started = perf_counter_ns()
        self.rounds = []
        super().__init__(*args, **kwargs)

    async def _cycle(self, req_idx, step_idx, prefill=False):
        tokens = await super()._cycle(req_idx, step_idx, prefill)
        self.rounds.append(dict(returned_tokens=tokens.numel(),
                                elapsed_ms=(perf_counter_ns() - self.started) / 1e6))
        return tokens

    async def generate(self, req_idx):
        await super().generate(req_idx)
        sequence = self._prefix_tokens[0].tolist()
        prompt = sequence[:self._num_original_tokens]
        raw_tokens = sequence[self._num_original_tokens:]
        tokens = raw_tokens[:token_cap]
        eos = self._tokenizer.eos_token_id
        if eos in tokens:
            tokens = tokens[:tokens.index(eos) + 1]
        if not tokens:
            raise RuntimeError(f"请求 {req_idx} 没有生成 token。")
        count = 0
        for point in self.rounds:
            count += point["returned_tokens"]
            if count >= len(tokens):
                comparison_ms = point["elapsed_ms"]
                break
        else:
            raise RuntimeError(f"请求 {req_idx} 的逐轮日志未覆盖最终输出。")
        row = dict(req_idx=req_idx, prompt_token_ids=prompt, token_ids=tokens,
                   raw_token_ids=raw_tokens, eos_token_id=eos,
                   comparison_output_tokens=len(tokens), text=self._tokenizer.decode(tokens, skip_special_tokens=True),
                   ttft_ms=self.rounds[0]["elapsed_ms"], comparison_latency_ms=comparison_ms,
                   verified_latency_ms=self.rounds[-1]["elapsed_ms"], rounds=self.rounds)
        print(json.dumps(row, ensure_ascii=False), file=trace, flush=True)

author_client.SpecExecClient = MeasuredClient
with (run / "requests.jsonl").open("x", encoding="utf-8") as trace:
    asyncio.run(author_client.main())
"""
values = {key: base[key] for key in ("result_path", "exp_name", "seed", "max_len", "dtype")}
values.update({key: value for key, value in client_cfg.items() if key != "proactive"})
values.update({f"proactive_{key}": value for key, value in client_cfg["proactive"].items()})
values.update(optimization=config["opt"], process_name="client_0", device="cuda:0", client_idx=0)
client_env = dict(os.environ, **{f"SPECEDGE_{key.upper()}": str(value) for key, value in values.items()})


def stop(process, timeout, process_group=False):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        if process_group:
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


with (run / "server-console.log").open("w") as console, (run / "gpu-vram.csv").open("w") as memory:
    # Sample the host throughout the overlap of the verifier and the draft client.
    sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,name,memory.used,memory.total",
                                "--format=csv,noheader,nounits", "-l", "1"], stdout=memory)
    verifier = None
    try:
        verifier = subprocess.Popen(
            [sys.executable, "-O", "-u", str(server_adapter), "--config", str(config_path)],
            stdout=console, stderr=subprocess.STDOUT, start_new_session=True,
        )
        print("正在加载 14B 验证端，随后启动同卡 1.7B 草稿。", flush=True)
        ready_log = run / "server.log"
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline and verifier.poll() is None:
            if ready_log.is_file() and "Prefill caching is disabled" in ready_log.read_text(errors="replace"):
                break
            if "out of memory" in (run / "server-console.log").read_text(errors="replace").lower():
                break
            time.sleep(1)
        if not ready_log.is_file() or "Prefill caching is disabled" not in ready_log.read_text(errors="replace"):
            raise SystemExit(f"14B 验证端未就绪，查看 {run / 'server-console.log'}")
        with grpc.insecure_channel(endpoint) as channel:
            grpc.channel_ready_future(channel).result(timeout=10)
        print(f"本机验证端已就绪 {endpoint} | {len(selected)} 条请求", flush=True)
        subprocess.run([sys.executable, "-O", "-u", "-c", client_entry, str(run),
                        str(client_cfg["max_new_tokens"])], env=client_env, check=True)
    finally:
        if verifier is not None:
            stop(verifier, 20, process_group=True)
        stop(sampler, 5)

client_log = (run / "client_0.log").read_text(errors="replace")
finished = [int(value) for value in re.findall(r"Finished generating sequence req_idx=(\d+)\s*$", client_log, re.M)]
if sorted(finished) != request_ids:
    raise SystemExit(f"实际完成 {len(finished)} 条，请求清单不符。查看 {run / 'client_0.log'}")
with (run / "client_0.jsonl").open() as trace:
    client_rows = [json.loads(line) for line in trace if line.strip()]
with (run / "server.jsonl").open() as trace:
    server_rows = [json.loads(line) for line in trace if line.strip()]
if not client_rows or len(client_rows) != len(server_rows):
    raise SystemExit(f"请求已完成，计时日志行数需核对：客户端 {len(client_rows)}，服务端 {len(server_rows)}。{run}")
if [bool(row["target"]["prefill"]) for row in client_rows] != [bool(row["target"]["prefill"]) for row in server_rows]:
    raise SystemExit(f"两侧日志的预填充轮次不一致。查看 {run}")
answers = [json.loads(line) for line in (run / "requests.jsonl").read_text().splitlines()]
if sorted(row["req_idx"] for row in answers) != request_ids or sum(len(row["rounds"]) for row in answers) != len(client_rows):
    raise SystemExit(f"输出或逐轮记录不完整。查看 {run}")
tokens = sum(row["comparison_output_tokens"] for row in answers)
elapsed_ms = sum(row["comparison_latency_ms"] for row in answers)
summary = {
    "requests": len(answers), "validation_rounds": len(client_rows),
    "comparison_output_tokens": tokens, "comparison_timed_seconds": elapsed_ms / 1000,
    "comparison_ms_per_token": elapsed_ms / tokens,
    "median_ttft_ms": median(row["ttft_ms"] for row in answers),
    "median_comparison_latency_ms": median(row["comparison_latency_ms"] for row in answers),
    "client_wait_seconds": sum(row["target"]["client_wait"] for row in client_rows) / 1000,
    "server_inference_seconds": sum(row["target"]["server_end_to_end_t"] for row in server_rows) / 1000,
    "timing_scope": "draft initialization to verified batch reaching common cap or EOS, loopback gRPC",
}
(run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
print(f"PASS | A100 单卡双模型完成 | {len(finished)} 条，{len(client_rows)} 轮 | {run}", flush=True)
PY
