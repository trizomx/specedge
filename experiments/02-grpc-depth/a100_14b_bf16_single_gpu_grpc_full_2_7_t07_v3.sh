#!/usr/bin/env bash
set -euo pipefail

# Extract the launchers next to one another for this invocation.
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT

cat > "$stage/a100_14b_bf16_single_gpu_grpc_t07_v3.sh" <<'SPECEDGE_FULL_GRPC_LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' '用法  bash a100_14b_bf16_single_gpu_grpc_t07_v3.sh [--prepare | --full] [--root DIR] [--draft-dir DIR] [--target-dir DIR] [--depth N]' \
        'A100 同卡 gRPC，验证温度固定 0.7，默认树深 4、树预算 32。' \
        '--prepare 只准备 1.7B 权重。--full 跑正式 60 条。'
}

ROOT=/workspace/specedge-a100-bf16
TARGET=/workspace/models/Qwen3-14B-ms
DRAFT=/workspace/models/Qwen3-1.7B
MODE=test
DEPTH=4
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --prepare|--full)
            if [[ $MODE != test ]]; then usage >&2; exit 2; fi
            MODE=${1#--}
            shift
            ;;
        --root|--target-dir|--draft-dir|--depth)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            case "$1" in
                --root) ROOT=$2 ;;
                --target-dir) TARGET=$2 ;;
                --draft-dir) DRAFT=$2 ;;
                --depth)
                    if [[ ! $2 =~ ^[2-7]$ ]]; then usage >&2; exit 2; fi
                    DEPTH=$2
                    ;;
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
exec "$UPSTREAM/.venv/bin/python" -O -u - "$ROOT" "$TARGET" "$DRAFT" "$MODE" "$REV" "$DEPTH" <<'PY'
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
mode, revision, depth = sys.argv[4:]
if not torch.cuda.is_available():
    raise SystemExit("PyTorch 看不到 CUDA。")
gpu = torch.cuda.get_device_name(0)
if "A100" not in gpu or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit(f"cuda:0 需要是支持 BF16 的 A100，当前设备为 {gpu}。")
print(f"{gpu} | 两个模型都使用 cuda:0", flush=True)

group = f"a100-bf16-single-gpu-grpc-t07-v3-depth-{depth}" + ("-test" if mode == "test" else "")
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
                  max_batch_size=1, temperature=0.7, cache_prefill=False)
client_cfg.update(max_beam_len=int(depth), max_budget=32)
client_cfg["proactive"]["type"] = "excluded"
client_cfg.update(host=endpoint, draft_model=str(draft))
if mode == "test":
    client_cfg.update(max_request_num=1, max_new_tokens=22, sample_req_cnt=1)
config.update(upstream_commit=revision, gpu=gpu, torch_seed_applied=True, topology="two models on cuda:0 via loopback gRPC",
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
from config import SpecEdgeBatchServerConfig as _server_config
from util import set_seed as _set_worker_seed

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
        _set_worker_seed(_server_config.seed)
        log.get_logger().info("Verifier Torch seed: %s", _server_config.seed)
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
        print(f"正在加载 14B 验证端，随后启动同卡草稿 {draft.name}。", flush=True)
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
        print(f"本机验证端已就绪 {endpoint} | 温度 {server_cfg['temperature']} | 树深 {client_cfg['max_beam_len']} | {len(selected)} 条请求", flush=True)
        subprocess.run([sys.executable, "-O", "-u", "-c", client_entry, str(run),
                        str(client_cfg["max_new_tokens"])], env=client_env, check=True)
    finally:
        if verifier is not None:
            stop(verifier, 20, process_group=True)
        stop(sampler, 5)

if f"Verifier Torch seed: {base['seed']}" not in (run / "server.log").read_text(errors="replace"):
    raise SystemExit(f"验证进程未确认采样种子。查看 {run / 'server.log'}")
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
    "temperature": server_cfg["temperature"], "tree_depth": client_cfg["max_beam_len"],
    "torch_seed_applied": True,
    "tree_budget": client_cfg["max_budget"], "proactive": client_cfg["proactive"]["type"],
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
SPECEDGE_FULL_GRPC_LAUNCHER

cat > "$stage/a100_14b_bf16_single_gpu_grpc_tree_sweep_2_7_t07_v3.sh" <<'SPECEDGE_FULL_TREE_SWEEP'
#!/usr/bin/env bash
set -euo pipefail

TOPOLOGY=grpc
if [[ ${1:-} == --inprocess ]]; then TOPOLOGY=inprocess; shift; fi

usage() {
    printf '%s\n' "用法  bash a100_14b_bf16_single_gpu_grpc_full_2_7_t07_v3.sh [--model 1.7B|0.6B|both] [--depths 2-7|2,3,5,7] [--test]" \
        'A100 同卡运行 1.7B 和 0.6B，默认逐档测试树深 2 到 7，固定树预算 32、验证温度 0.7。' \
        '--model 只跑所选草稿模型，默认 both。每组 60 条，--test 每组只测第 0 条。' \
        '可选 --root DIR、--target-dir DIR、--draft-17-dir DIR、--draft-06-dir DIR。'
}

ROOT=/workspace/specedge-a100-bf16
TARGET=/workspace/models/Qwen3-14B-ms
DRAFT_17=/workspace/models/Qwen3-1.7B
DRAFT_06=/workspace/models/Qwen3-0.6B
MODE=full
MODEL=both
DEPTHS=2-7
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --test) MODE=test; shift ;;
        --full) MODE=full; shift ;;
        --root|--target-dir|--draft-17-dir|--draft-06-dir|--model|--depths)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            case "$1" in
                --root) ROOT=$2 ;;
                --target-dir) TARGET=$2 ;;
                --draft-17-dir) DRAFT_17=$2 ;;
                --draft-06-dir) DRAFT_06=$2 ;;
                --model) MODEL=$2 ;;
                --depths) DEPTHS=$2 ;;
            esac
            shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done
case "$MODEL" in
    1.7B|0.6B|both) ;;
    *) usage >&2; exit 2 ;;
esac

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd -P)
ROOT=$(cd -- "$ROOT" && pwd -P)
PYTHON="$ROOT/upstream/.venv/bin/python"
LAUNCHER="$SCRIPT_DIR/a100_14b_bf16_single_gpu_grpc_t07_v3.sh"
if [[ $TOPOLOGY == inprocess ]]; then LAUNCHER="$SCRIPT_DIR/a100_14b_bf16_single_gpu_inprocess_t07_v3.sh"; fi
if [[ ! -x $PYTHON || ! -s $LAUNCHER ]]; then
    printf '需要已部署的 A100 环境及同目录的现有实验脚本 %s\n' "$LAUNCHER" >&2
    exit 1
fi

"$PYTHON" -u - "$ROOT" "$TARGET" "$DRAFT_17" "$DRAFT_06" "$TOPOLOGY" "$MODE" "$LAUNCHER" "$MODEL" "$DEPTHS" <<'PY'
from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import sys
import tempfile

import yaml

root, target, draft_17, draft_06 = (Path(arg).resolve() for arg in sys.argv[1:5])
topology, mode, launcher, selected_model, depth_spec = sys.argv[5:]
expected_count, token_cap = (60, 64) if mode == "full" else (1, 22)

if re.fullmatch(r"[2-7]-[2-7]", depth_spec):
    start, stop = map(int, depth_spec.split("-"))
    depths = list(range(start, stop + 1))
elif re.fullmatch(r"[2-7](?:,[2-7])*", depth_spec):
    depths = list(map(int, depth_spec.split(",")))
else:
    depths = []
if not depths or len(depths) != len(set(depths)):
    raise SystemExit("--depths 必须使用 2 到 7 之间的不同整数，例如 2-7 或 2,3,5,7。")


def check_model(directory, hidden_size, layers):
    try:
        config = json.loads((directory / "config.json").read_text())
        shape = config["model_type"], config["hidden_size"], config["num_hidden_layers"]
        dtype = config.get("torch_dtype", config.get("dtype"))
        if shape != ("qwen3", hidden_size, layers) or dtype != "bfloat16":
            raise ValueError(f"权重配置不匹配，实际为 {shape} / {dtype}")
        index = directory / "model.safetensors.index.json"
        if index.is_file():
            manifest = json.loads(index.read_text())
            shards = set(manifest["weight_map"].values())
            weight_bytes = manifest["metadata"]["total_size"]
        else:
            shards, weight_bytes = {"model.safetensors"}, 1
        sizes = [(directory / shard).stat().st_size for shard in shards]
        if not sizes or not all(sizes) or sum(sizes) < weight_bytes:
            raise ValueError("权重文件不完整")
        if not all((directory / name).stat().st_size for name in ("tokenizer.json", "tokenizer_config.json")):
            raise ValueError("tokenizer 文件不完整")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"请先准备完整模型 {directory}。{error}") from error


check_model(target, 5120, 40)
drafts = {"1.7B": (draft_17, 2048), "0.6B": (draft_06, 1024)}
if selected_model != "both":
    drafts = {selected_model: drafts[selected_model]}
for directory, hidden_size in drafts.values():
    check_model(directory, hidden_size, 28)

sweep_tag = f"{topology}-{mode}" if selected_model == "both" else f"{topology}-{mode}-{selected_model}"
results = root / "results" / f"a100-bf16-tree-sweep-2-7-t07-v3-{sweep_tag}"
results.mkdir(parents=True, exist_ok=True)
sweep = Path(tempfile.mkdtemp(prefix="run_", dir=results))
print(f"实验总目录 {sweep}", flush=True)
print(f"树深 {', '.join(map(str, depths))} | 每组 {expected_count} 条 | 共 {len(depths) * len(drafts)} 组",
      flush=True)

# Apply only the sweep controls to a run-local copy. The original launchers
# continue to own CUDA checks, inference, token capture, and process cleanup.
source = Path(launcher).read_text()


def replace_once(old, new):
    global source
    if source.count(old) != 1:
        raise SystemExit(f"同卡 0.7 启动脚本与预期版本不符：{launcher}")
    source = source.replace(old, new, 1)


if topology == "grpc":
    first = source.index("if ! check_draft; then\n    mkdir -p")
    last = source.index("printf 'READY | 草稿权重", first)
    # The selected models were already validated above. The original fallback downloads 1.7B.
    replace_once(source[first:last], "")
    replace_once('results = root / "results" / group', 'results = Path(os.environ["A100_TREE_TRIAL_DIR"])')
else:
    replace_once('RESULTS="$ROOT/results/$RESULT_GROUP"', 'RESULTS="${A100_TREE_TRIAL_DIR:?}"')
    # The locked server_only entry exports the seed but does not seed the Torch sampler.
    setup = 'entry = Path("src/script/server_only.py").read_text()'
    seed_call = r"""
entry = replace_once(
    entry,
    '    logger.info("Starting SpecEdge edge server...")',
    '    util.set_seed(client_config.seed)\n    logger.info("Starting SpecEdge edge server...")',
)
""".rstrip()
    replace_once(setup, setup + seed_call)
    replace_once('config.update(upstream_commit=revision, gpu=gpu,',
                 'config.update(upstream_commit=revision, gpu=gpu, torch_seed_applied=True,')
adapter = sweep / "launcher-adapter.sh"
adapter.write_text(source)


def read_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def collect(run, model_label, model_dir, depth):
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    client = cfg["client"]
    if (cfg["base"]["dtype"] != "bf16" or "A100" not in cfg["gpu"]
        or cfg["server"]["temperature"] != 0.7
        or (topology == "grpc" and client["proactive"]["type"] != "excluded")
        or cfg.get("torch_seed_applied") is not True
        or client["max_beam_len"] != depth or client["max_budget"] != 32
        or client["max_new_tokens"] != token_cap or Path(client["draft_model"]).resolve() != model_dir
        or Path(cfg["server"]["target_model"]).resolve() != target):
        raise ValueError("实际 GPU、模型或实验参数与实验组不一致")

    manifest = json.loads((run / "requests-selected.json").read_text())
    sha = (run / "dataset.sha256").read_text().strip()
    answers = read_jsonl(run / "requests.jsonl")
    answer_idx = {row["req_idx"]: row for row in answers}
    if len(answers) != expected_count or len(answer_idx) != len(answers) or sorted(answer_idx) != [
        row["req_idx"] for row in manifest
    ]:
        raise ValueError("实际请求与清单不一致")
    for row in answers:
        count = row["comparison_output_tokens"]
        if not row["prompt_token_ids"] or len(row["token_ids"]) != count or not 0 < count <= token_cap:
            raise ValueError(f"请求 {row['req_idx']} 缺少有效输入或输出 token")
        if not math.isfinite(row["comparison_latency_ms"]) or row["comparison_latency_ms"] <= 0:
            raise ValueError(f"请求 {row['req_idx']} 缺少有效计时")

    log_name = "client_0.jsonl" if topology == "grpc" else "server_only.jsonl"
    stage_log = read_jsonl(run / log_name)
    stages = defaultdict(list)
    for row in stage_log:
        stages[row["req_idx"]].append(row)
    counts = Counter({row["req_idx"]: len(row["rounds"]) - (0 if topology == "grpc" else 1)
                      for row in answers})
    if Counter({i: len(rows) for i, rows in stages.items()}) != counts:
        raise ValueError("逐轮阶段记录与请求结果不一致")
    # Both paths exclude prefill and the terminal round for stage-level comparisons.
    # The upstream in-process stage log already omits terminal rounds.
    ordinary = [row for rows in stages.values() for row in (rows[1:-1] if topology == "grpc" else rows[1:])]
    tokens = sum(row["comparison_output_tokens"] for row in answers)
    elapsed_ms = sum(row["comparison_latency_ms"] for row in answers)
    metrics = {
        "topology": topology, "draft_model": model_label, "depth": depth, "tree_budget": 32, "temperature": 0.7,
        "torch_seed_applied": cfg.get("torch_seed_applied"),
        "requests": len(answers), "output_tokens": tokens, "timed_seconds": elapsed_ms / 1000,
        "ms_per_token": elapsed_ms / tokens,
        "median_ttft_ms": median(row["ttft_ms"] for row in answers),
        "median_request_ms": median(row["comparison_latency_ms"] for row in answers),
        "validation_rounds": sum(len(row["rounds"]) for row in answers),
        "ordinary_decode_rounds": len(ordinary),
        "mean_draft_ms_per_round": mean(row["draft"]["end_to_end"] for row in ordinary) if ordinary else None,
        "mean_returned_tokens_per_round": mean(row["num_accepted_tokens"] for row in ordinary) if ordinary else None,
        "mean_target_stage_ms_per_round": mean(row["target"]["end_to_end"] for row in ordinary) if ordinary else None,
        "mean_client_wait_ms_per_round": mean(row["target"]["client_wait"] for row in ordinary)
            if topology == "grpc" and ordinary else None,
        "run_dir": str(run.relative_to(sweep)),
    }
    return metrics, (sha, manifest), answer_idx


def compare_tokens(current, reference):
    output = []
    for req_idx, actual in sorted(current.items()):
        expected = reference[req_idx]
        same_input = (actual["prompt_token_ids"], actual["eos_token_id"]) == (
            expected["prompt_token_ids"], expected["eos_token_id"])
        left, right = actual["token_ids"], expected["token_ids"]
        first = next((i for i, (a, b) in enumerate(zip(left, right), 1) if a != b), None)
        if first is None and len(left) != len(right):
            first = min(len(left), len(right)) + 1
        output.append({"req_idx": req_idx,
                       "status": "input_mismatch" if not same_input else "match" if first is None else "output_mismatch",
                       "first_divergent_token": first if same_input else None})
    return output


rows, token_sets = {}, {}
signature = None
for label, (draft, _) in drafts.items():
    for depth in depths:
        name = f"{label}-depth-{depth}"
        trial = sweep / name
        trial.mkdir()
        options = ["--full"] if mode == "full" else []
        env = dict(os.environ, A100_TREE_TRIAL_DIR=str(trial))
        command = ["bash", str(adapter), "--root", str(root), "--target-dir", str(target),
                   "--draft-dir", str(draft), "--depth", str(depth), *options]
        print(f"开始 {topology} | {label} | 深度 {depth} | {expected_count} 条", flush=True)
        log = trial / "console.log"
        with log.open("w", encoding="utf-8") as handle:
            with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace") as process:
                for line in process.stdout:
                    handle.write(line)
                    handle.flush()
                    print(line, end="", flush=True)
                if process.wait():
                    raise SystemExit(f"{name} 未完成。查看 {log}")
        runs = list(trial.glob("run_*"))
        if len(runs) != 1:
            raise SystemExit(f"{name} 未生成唯一运行目录。查看 {trial}")
        metrics, trace_signature, answers = collect(runs[0], label, draft, depth)
        if signature is None:
            signature = trace_signature
        if trace_signature != signature:
            raise SystemExit(f"{name} 的取样清单或数据集哈希与首组不同。")
        rows[name] = metrics
        token_sets[name] = answers

comparisons = []
reference_depth = 4 if 4 in depths else min(depths)
comparison_pairs = [
    (f"{label}-depth-{reference_depth}", f"{label}-depth-{depth}")
    for label in drafts for depth in depths if depth != reference_depth
]
if len(drafts) == 2:
    comparison_pairs.extend((f"1.7B-depth-{depth}", f"0.6B-depth-{depth}") for depth in depths)
for reference, current in comparison_pairs:
    tokens = compare_tokens(token_sets[current], token_sets[reference])
    comparisons.append({
        "reference": reference, "current": current,
        "ms_per_token_change_percent": (rows[current]["ms_per_token"] / rows[reference]["ms_per_token"] - 1) * 100,
        "matching_requests": sum(row["status"] == "match" for row in tokens),
        "input_mismatch_requests": sum(row["status"] == "input_mismatch" for row in tokens),
        "requests": tokens,
    })
with (sweep / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(next(iter(rows.values()))))
    writer.writeheader()
    writer.writerows(rows.values())
best = {
    label: min((row for row in rows.values() if row["draft_model"] == label), key=lambda row: row["ms_per_token"])
    for label in drafts
}
report = {"depths": depths, "reference_depth": reference_depth, "runs": list(rows.values()),
          "fastest_measured_by_model": best, "comparisons": comparisons}
(sweep / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
for label, row in best.items():
    print(f"{label} 本轮最快 | 深度 {row['depth']} | {row['ms_per_token']:.2f} ms/token", flush=True)
print(f"PASS | {topology} {len(rows)} 组完成 | {sweep / 'summary.csv'}", flush=True)
print(f"对照结果 {sweep / 'comparison.json'}", flush=True)
PY
SPECEDGE_FULL_TREE_SWEEP

bash "$stage/a100_14b_bf16_single_gpu_grpc_tree_sweep_2_7_t07_v3.sh" "$@"
