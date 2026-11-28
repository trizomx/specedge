#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' 'A100 14B BF16 + 本地 5060 1.7B BF16，作者原版模型和推理入口。' \
        'A100   bash a100_14b_bf16_dual.sh server [--port PORT] [--root DIR] [--model-dir DIR]' \
        '5060   bash a100_14b_bf16_dual.sh client HOST:PORT [--full] [--model-dir DIR]' \
        '默认客户端测 SpecBench 第 0 条，最多 22 个新 token。--full 跑 60 条，每条最多 64 个。'
}

ROLE=${1:-}
case "$ROLE" in
    -h|--help|"") usage; exit 0 ;;
    server|client) shift ;;
    *) usage >&2; exit 2 ;;
esac

ENDPOINT=
MODE=test
MODEL=
SERVER_PORT=8000
if [[ $ROLE == server ]]; then
    ROOT=/workspace/specedge-a100-bf16
else
    ROOT="$HOME/specedge-a100-bf16-draft"
    if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
    ENDPOINT=${1:-}
    if [[ ! $ENDPOINT =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*:[0-9]+$ ]]; then
        printf '%s\n' '请传入 A100 的 gRPC 地址，格式 HOST:PORT。' >&2
        exit 2
    fi
    shift
fi
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --full)
            if [[ $ROLE != client ]]; then usage >&2; exit 2; fi
            MODE=full
            shift
            ;;
        --port)
            if [[ $ROLE != server ]] || (($# < 2)) || [[ ! $2 =~ ^[0-9]{1,5}$ ]]; then usage >&2; exit 2; fi
            SERVER_PORT=$2
            shift 2
            ;;
        --root|--model-dir)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            case "$1" in
                --root) ROOT=$2 ;;
                --model-dir) MODEL=$2 ;;
            esac
            shift 2
            ;;
        *) usage >&2; exit 2 ;;
    esac
done

mkdir -p "$ROOT"
ROOT=$(cd -- "$ROOT" && pwd -P)
UPSTREAM="$ROOT/upstream"
REV=1edcaf02ffc41a7b57726450c5357ed216a3b9bc
if [[ $ROLE == server ]]; then
    PYTHON="$UPSTREAM/.venv/bin/python"
    MODEL=${MODEL:-/workspace/models/Qwen3-14B-ms}
    GROUP=a100-bf16-dual-server
else
    SOURCE=${SPECEDGE_BF16_DRAFT_SOURCE:-"$HOME/specedge"}
    PYTHON="$SOURCE/.venv/bin/python"
    GROUP="a100-bf16-dual-client-$MODE"
    if [[ ! -d "$UPSTREAM/.git" && -d "$SOURCE/.git" && -x $PYTHON ]]; then
        git clone --quiet --local "$SOURCE" "$UPSTREAM"
        git -C "$UPSTREAM" checkout --quiet --detach "$REV"
    fi
fi
if [[ ! -x $PYTHON || ! -d "$UPSTREAM/.git" ]]; then
    printf '找不到已经部署的 SpecEdge 环境 %s\n' "$PYTHON" >&2
    exit 1
fi
if [[ $(git -C "$UPSTREAM" rev-parse HEAD) != "$REV" ]]; then
    printf '源码目录 %s 需要作者提交 %s\n' "$UPSTREAM" "$REV" >&2
    exit 1
fi

if [[ -n $MODEL ]]; then
    MODEL=$(cd -- "$MODEL" && pwd -P)
fi
export HF_HUB_OFFLINE=1
export PYTHONPATH="$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}"

RESULTS="$ROOT/results/$GROUP"
mkdir -p "$RESULTS"
RUN=$(mktemp -d "$RESULTS/run_$(date +%Y%m%d-%H%M%S)_XXXXXX")
printf '结果目录 %s\n' "$RUN"
cd "$UPSTREAM"

exec "$PYTHON" -O -u - "$ROLE" "$MODE" "$ENDPOINT" "$MODEL" "$RUN" "$REV" "$SERVER_PORT" <<'PY'
import os
from pathlib import Path
import runpy
import sys

import torch
import yaml

role, mode, endpoint, model, run, revision, server_port = sys.argv[1:]
run = Path(run)
server_port = int(server_port)
if not 1 <= server_port <= 65535:
    raise SystemExit("A100 端口必须在 1 至 65535 之间。")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch 看不到 CUDA。")
gpu = torch.cuda.get_device_name(0)
expected = "A100" if role == "server" else "RTX 5060"
if expected not in gpu or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit(f"{role} 需要支持原生 BF16 的 {expected}，当前为 {gpu}。")
if not model:
    from huggingface_hub import snapshot_download

    model = snapshot_download("Qwen/Qwen3-1.7B", local_files_only=True)
if not (Path(model) / "config.json").is_file():
    raise SystemExit(f"找不到完整模型目录 {model}。")
if "qwen3" not in model.lower():
    alias = run / ("Qwen3-14B" if role == "server" else "Qwen3-1.7B")
    alias.symlink_to(model, target_is_directory=True)
    model = str(alias)

config = yaml.safe_load(Path("config/specedge.example.yaml").read_text())
base, server, client = (config[key] for key in ("base", "server", "client"))
base.update(result_path=str(run.parent), exp_name=run.name, dtype="bf16")
server.update(device="cuda:0", num_clients=1, max_batch_size=1, temperature=0.0, cache_prefill=False)
config["upstream_commit"] = revision
config["gpu"] = gpu
config_path = run / "config.yaml"

if role == "server":
    server["target_model"] = model
    config["listen_port"] = server_port
    # The upstream controller can terminate its inference child at shutdown.
    # Write and flush each JSONL record before the child can lose a buffered tail.
    logging_source = Path("src/log.py").read_text()
    buffered = 'self.file = open(self.file_path, "a")'
    split_write = 'json.dump(log_entry, self.file)\n            self.file.write("\\n")'
    if logging_source.count(buffered) != 1 or logging_source.count(split_write) != 1:
        raise SystemExit("作者的逐轮日志实现与锁定版本不符。")
    logging_dir = run / "logging"
    logging_dir.mkdir()
    (logging_dir / "log.py").write_text(
        logging_source.replace(buffered, 'self.file = open(self.file_path, "a", buffering=1)')
        .replace(split_write, 'self.file.write(json.dumps(log_entry) + "\\n")')
    )
    os.environ["PYTHONPATH"] = os.pathsep.join((str(logging_dir), os.environ["PYTHONPATH"]))
    config["server_jsonl"] = "line-buffered, one write per record"
    entry = Path("src/script/batch_server.py")
    if server_port != 8000:
        source = entry.read_text()
        binding = 'server.add_insecure_port("[::]:8000")'
        if source.count(binding) != 1:
            raise SystemExit("作者的端口定义与锁定版本不符。")
        entry = run / "batch_server_port_adapter.py"
        entry.write_text(source.replace(binding, f'server.add_insecure_port("[::]:{server_port}")'))
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"A100 BF16 验证端启动在服务器 TCP {server_port} | {gpu}", flush=True)
    os.execv(sys.executable, [sys.executable, "-O", "-u", str(entry), "--config", str(config_path)])

import grpc
import specedge.network.grpc as wire

if not 1 <= int(endpoint.rsplit(":", 1)[1]) <= 65535:
    raise SystemExit("gRPC 端口必须在 1 至 65535 之间。")
with grpc.insecure_channel(endpoint) as channel:
    try:
        grpc.channel_ready_future(channel).result(timeout=10)
    except grpc.FutureTimeoutError as error:
        raise SystemExit(f"无法连接 {endpoint}。请确认 A100 验证端和平台端口映射。") from error

# NumPy cannot expose torch.bfloat16. Preserve its bytes for the author's decoder.
original_encode = wire.encode

def encode(tensor):
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.contiguous().view(torch.int16)
    return original_encode(tensor)

wire.encode = encode
config["wire_encoding"] = "bfloat16 raw bits through int16 view"
client.update(host=endpoint, draft_model=model)
if mode == "test":
    client.update(max_request_num=1, max_new_tokens=22, sample_req_cnt=1)
config_path.write_text(yaml.safe_dump(config, sort_keys=False))

values = {key: base[key] for key in ("result_path", "exp_name", "seed", "max_len", "dtype")}
values.update({key: value for key, value in client.items() if key != "proactive"})
values.update({f"proactive_{key}": value for key, value in client["proactive"].items()})
values.update(optimization=config["opt"], process_name="client_0", device="cuda:0", client_idx=0)
os.environ.update({f"SPECEDGE_{key.upper()}": str(value) for key, value in values.items()})
print(f"5060 BF16 草稿端连接 {endpoint} | {gpu} | {mode}", flush=True)
runpy.run_module("script.client", run_name="__main__")
print(f"PASS | A100 BF16 + 5060 双端请求结束 | {run}", flush=True)
PY
