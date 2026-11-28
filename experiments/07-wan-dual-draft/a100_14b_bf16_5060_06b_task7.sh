#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    server) source_dir=/workspace/specedge-a100-bf16/upstream ;;
    client|_draft) source_dir="$HOME/specedge" ;;
    -h|--help|"")
        printf '%s\n' \
            'A100 上：bash a100_14b_bf16_5060_06b_task7.sh server [--port 8800]' \
            '5060 上：bash a100_14b_bf16_5060_06b_task7.sh client --endpoint HOST:PORT [--test]' \
            '默认跑三组各 60 条。--test 跑三组各 2 条。' \
            '两端都支持 --source DIR、--model-dir DIR、--output DIR。'
        exit 0 ;;
    *) printf '请选择 server 或 client。\n' >&2; exit 2 ;;
esac

next_source=false
for argument in "$@"; do
    if "$next_source"; then source_dir=$argument; next_source=false
    elif [[ $argument == --source ]]; then next_source=true
    elif [[ $argument == --source=* ]]; then source_dir=${argument#--source=}
    fi
done
python="$source_dir/.venv/bin/python"
if [[ ! -x $python ]]; then
    printf '找不到已部署的 SpecEdge Python 环境 %s\n' "$python" >&2
    exit 1
fi
if [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then
    export PATH="$PATH:/usr/lib/wsl/lib"
fi
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0

exec "$python" -u -c '
import sys
from pathlib import Path
entry = str(Path(sys.argv.pop(1)).resolve())
sys.argv[0] = entry
code = Path(entry).read_text().split("\n: <<\x27TASK7_PYTHON\x27\n", 1)[1].rsplit("\nTASK7_PYTHON", 1)[0]
exec(compile(code, entry, "exec"))
' "$0" "$@"

: <<'TASK7_PYTHON'
import argparse
import asyncio
from collections import Counter
from contextlib import contextmanager
import csv
import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import signal
import sqlite3
from statistics import median
import subprocess
import sys
import tempfile
import time


EXPERIMENT = "a100-14b-5060-06b-task7-v1"
DEFAULT_ROOT = Path("/workspace/specedge-a100-bf16")
WSL_ROOT = Path.home() / "specedge-draft"
MODES = (("single", 1), ("fixed", 2), ("shared", 2))


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def new_run(root):
    root.mkdir(parents=True, exist_ok=True)
    date = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run = Path(tempfile.mkdtemp(prefix=f"run_{date}_", dir=root))
    print(f"结果目录 {run}", flush=True)
    return run


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def sample_gpu(path):
    with path.open("w") as handle:
        command = [
            "nvidia-smi", "--id=0", "--format=csv,noheader,nounits",
            "--query-gpu=timestamp,index,name,memory.used,memory.total",
        ]
        first = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10)
        handle.write(first.stdout)
        handle.flush()
        monitor = subprocess.Popen([*command, "-l", "1"], stdout=handle)
        try:
            yield
        finally:
            stop(monitor)


def gpu_samples(path):
    with path.open() as handle:
        return [
            (int(row[3]), int(row[4]))
            for row in csv.reader(handle)
            if len(row) == 5 and row[3].strip().isdigit() and row[4].strip().isdigit()
        ]


def check_model(path, hidden_size, layers):
    config = read_json(path / "config.json")
    shape = (config.get("model_type"), config.get("hidden_size"), config.get("num_hidden_layers"))
    if shape != ("qwen3", hidden_size, layers) or config.get("torch_dtype", config.get("dtype")) != "bfloat16":
        raise RuntimeError(f"模型目录不是所需的原版 Qwen3 BF16 权重 {path}")


def check_gpu(name):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch 看不到 CUDA。")
    gpu = torch.cuda.get_device_name(0)
    if name not in gpu or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(f"需要支持原生 BF16 的 {name}，当前设备为 {gpu}。")
    return gpu


def get_config(source):
    import yaml

    config = yaml.safe_load((source / "config/specedge.example.yaml").read_text())
    config["base"].update(dtype="bf16", seed=42, max_len=2048)
    config["server"].update(num_clients=2, max_batch_size=1, batch_type="static",
                            device="cuda:0", temperature=0.7, cache_prefill=False)
    config["client"].update(max_budget=32, max_n_beams=32, max_beam_len=4, max_new_tokens=64)
    config["client"]["proactive"].update(type="excluded")
    return config


# Like the V4 adapter, this runs in the verifier parent and its spawned GPU worker.
SERVER_ADAPTER = r"""
import asyncio
import logging
import multiprocessing
from pathlib import Path
import time
import grpc
import log
from config import SpecEdgeBatchServerConfig as _task7_config
from specedge_grpc import specedge_pb2
from strategy.server_verify.specexec.grpc import InferenceController, SpecExecBatchServer
from util import set_seed as _task7_seed

_original_loop = InferenceController.loop
_original_log_config = log.get_default_log_config
_original_emit = log.ResultHandler.emit

def _task7_directory():
    return Path(_task7_config.result_path) / _task7_config.exp_name

def _task7_emit(handler, record):
    _original_emit(handler, record)
    handler.file.flush()

def _task7_log_config(directory, name):
    if name == "server" and multiprocessing.current_process().name == "MainProcess":
        name = "server_grpc"
    return _original_log_config(directory, name)

def _task7_loop(controller):
    _task7_seed(_task7_config.seed)
    (_task7_directory() / "verifier-ready").touch()
    print("READY | Task 7 14B BF16 verifier | clients=2 | batch=1", flush=True)
    return _original_loop(controller)

async def _task7_sync(controller, request, context):
    deadline = time.monotonic() + 240
    while not (_task7_directory() / "verifier-ready").is_file():
        if not controller._inference_process.is_alive():
            await context.abort(grpc.StatusCode.UNAVAILABLE, "14B worker exited before loading.")
        if time.monotonic() >= deadline:
            await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "14B worker is still loading.")
        await asyncio.sleep(0.2)
    if not controller._inference_process.is_alive():
        await context.abort(grpc.StatusCode.UNAVAILABLE, "14B worker exited.")
    context.set_trailing_metadata((
        ("specedge-experiment", "a100-14b-5060-06b-task7-v1"),
        ("specedge-verifier-run", _task7_config.exp_name),
        ("specedge-verifier-epoch-ns", str(time.time_ns())),
    ))
    return specedge_pb2.SyncResponse()

log.get_default_log_config = _task7_log_config
log.ResultHandler.emit = _task7_emit
InferenceController.loop = _task7_loop
SpecExecBatchServer.Sync = _task7_sync
"""


def serve(args):
    import yaml

    gpu = check_gpu("A100")
    check_model(args.model_dir, 5120, 40)
    run = new_run(args.output)
    cfg = get_config(args.source)
    cfg["base"].update(result_path=str(run.parent), exp_name=run.name)
    cfg["server"]["target_model"] = str(args.model_dir)
    cfg.update(experiment=EXPERIMENT, gpu=gpu, listen_port=args.port)
    config_file = run / "config.yaml"
    config_file.write_text(yaml.safe_dump(cfg, sort_keys=False))
    code = (args.source / "src/script/batch_server.py").read_text()
    bind = 'server.add_insecure_port("[::]:8000")'
    grpc_start = "server = grpc.aio.server()"
    if code.count(bind) != 1 or code.count(grpc_start) != 1:
        raise RuntimeError("作者验证端入口版本不匹配。")
    code = code.replace(grpc_start, 'server = grpc.aio.server(options=[("grpc.so_reuseport", 0)])')
    code = code.replace(bind, f'server.add_insecure_port("[::]:{args.port}")')
    code = code.replace('logger.exception("Fatal error: %s", e)', 'logger.exception("Fatal error: %s", e)\n        raise')
    entry = run / "verifier.py"
    entry.write_text(SERVER_ADAPTER + "\n" + code)
    env = dict(os.environ, PYTHONPATH=str(args.source / "src"))
    print(f"A100 | 14B BF16 | 温度 0.7 | 双客户端 KV | 监听 {args.port}", flush=True)
    with sample_gpu(run / "gpu-vram.csv"):
        process = subprocess.Popen(
            [sys.executable, "-O", "-u", str(entry), "--config", str(config_file)],
            cwd=args.source, env=env, start_new_session=True,
        )
        try:
            if process.wait() != 0 or not (run / "verifier-ready").exists():
                raise RuntimeError(f"14B 验证器未正常运行，查看 {run}")
        finally:
            stop(process)


def confirm_server(endpoint):
    import grpc
    from specedge_grpc import specedge_pb2, specedge_pb2_grpc

    try:
        with grpc.insecure_channel(endpoint) as channel:
            grpc.channel_ready_future(channel).result(timeout=15)
            stub = specedge_pb2_grpc.SpecEdgeServiceStub(channel)
            _, call = stub.Sync.with_call(specedge_pb2.SyncRequest(), timeout=250)
    except grpc.FutureTimeoutError as error:
        raise RuntimeError(f"无法连接 {endpoint}，请确认任务 7 已启动且公网端口映射正确。") from error
    except grpc.RpcError as error:
        raise RuntimeError(f"任务 7 验证端未就绪 {endpoint} | {error.details()}") from error
    stamp = dict(call.trailing_metadata() or ())
    if stamp.get("specedge-experiment") != EXPERIMENT:
        raise RuntimeError("端口没有连接任务 7 的 14B 服务。")
    return {"run": stamp["specedge-verifier-run"], "epoch_ns": int(stamp["specedge-verifier-epoch-ns"])}


def create_queue(path, req_ids, mode):
    owners = {
        "single": [0] * len(req_ids),
        "fixed": [position % 2 for position in range(len(req_ids))],
        "shared": [None] * len(req_ids),
    }[mode]
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE jobs (position INTEGER PRIMARY KEY, req_idx INTEGER UNIQUE, "
                   "owner INTEGER, worker INTEGER, finished INTEGER NOT NULL DEFAULT 0)")
        db.executemany(
            "INSERT INTO jobs(position, req_idx, owner) VALUES (?, ?, ?)",
            [(pos, req_idx, owner) for pos, (req_idx, owner) in enumerate(zip(req_ids, owners, strict=True))],
        )


def claim(db, worker):
    with db:
        db.execute("BEGIN IMMEDIATE")
        job = db.execute(
            "SELECT req_idx FROM jobs WHERE worker IS NULL AND (owner IS NULL OR owner = ?) "
            "ORDER BY position LIMIT 1", (worker,),
        ).fetchone()
        if job is None:
            return None
        db.execute("UPDATE jobs SET worker = ? WHERE req_idx = ?", (worker, job[0]))
        return job[0]


def gpu_memory(torch):
    free, total = torch.cuda.mem_get_info()
    return {
        "gpu": torch.cuda.get_device_name(0),
        "gpu_used_mib": (total - free) // 2**20,
        "gpu_total_mib": total // 2**20,
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() // 2**20,
        "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() // 2**20,
    }


def close_logs():
    for name in (None, "custom_log_result"):
        for handler in logging.getLogger(name).handlers:
            listener = getattr(handler, "listener", None)
            if listener is not None:
                listener.stop()
    logging.shutdown()


async def draft_worker(args):
    import torch
    import util
    import log
    import specedge.network.grpc as wire
    from specedge.client.specexec import SpecExecClient
    from specedge.engine.graph import GraphEngine

    run, worker = args.output, args.worker
    name = f"client_{worker}"
    cfg = get_config(args.source)
    client = cfg["client"]
    cap = 22 if args.test else client["max_new_tokens"]
    values = {key: cfg["base"][key] for key in ("seed", "max_len", "dtype")}
    values.update({key: val for key, val in client.items() if key != "proactive"})
    values.update({f"proactive_{key}": val for key, val in client["proactive"].items()})
    values.update(result_path=str(run.parent), exp_name=run.name, process_name=name,
                  optimization=cfg["opt"], device="cuda:0", draft_model=str(args.model_dir),
                  host=args.endpoint, client_idx=worker, num_clients=2, max_new_tokens=cap)
    os.environ.update({f"SPECEDGE_{key.upper()}": str(val) for key, val in values.items()})
    log.configure_logging(log.get_default_log_config(run, name))
    original_encode = wire.encode

    def encode(tensor):
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.contiguous().view(torch.int16)
        return original_encode(tensor)

    wire.encode = encode
    check_gpu("RTX 5060")
    torch.cuda.reset_peak_memory_stats()
    model = util.load_graph_model(str(args.model_dir), torch.device("cuda:0"), torch.bfloat16)
    engine = GraphEngine(model, max_len=values["max_len"], max_n_beams=values["max_n_beams"])
    tokenizer = util.load_tokenizer(str(args.model_dir))
    prompts = util.load_dataset("specbench", model_name=str(args.model_dir), reasoning=False)

    class MeasuredClient(SpecExecClient):
        def __init__(self, prompt):
            self.started_ns = time.monotonic_ns()
            self.rounds = []
            super().__init__(engine, tokenizer, prompt, values["max_len"])

        async def _cycle(self, req_idx, step_idx, prefill=False):
            tokens = await super()._cycle(req_idx, step_idx, prefill)
            self.rounds.append({"returned_tokens": tokens.numel(), "finished_ns": time.monotonic_ns()})
            return tokens

        async def measured_generate(self, req_idx):
            try:
                await super().generate(req_idx)
                raw = self._prefix_tokens[0].tolist()
                prompt_tokens = raw[:self._num_original_tokens]
                output_tokens = raw[self._num_original_tokens:]
                comparable = output_tokens[:cap]
                eos = tokenizer.eos_token_id
                if eos in comparable:
                    comparable = comparable[:comparable.index(eos) + 1]
                if not comparable:
                    raise RuntimeError(f"请求 {req_idx} 没有输出。")
                count = 0
                for point in self.rounds:
                    count += point["returned_tokens"]
                    if count >= len(comparable):
                        finished_ns = point["finished_ns"]
                        break
                else:
                    raise RuntimeError(f"请求 {req_idx} 的逐轮计时不完整。")
                return {
                    "req_idx": req_idx, "client_idx": worker,
                    "start_ns": self.started_ns, "end_ns": self.rounds[-1]["finished_ns"],
                    "comparison_end_ns": finished_ns,
                    "ttft_ms": (self.rounds[0]["finished_ns"] - self.started_ns) / 1e6,
                    "comparison_latency_ms": (finished_ns - self.started_ns) / 1e6,
                    "comparison_output_tokens": len(comparable), "eos_token_id": eos,
                    "prompt_token_ids": prompt_tokens, "token_ids": comparable, "raw_token_ids": output_tokens,
                    "rounds": self.rounds, "gpu": gpu_memory(torch),
                }
            finally:
                await self._validator._channel.close()

    try:
        with sqlite3.connect(run / "work.sqlite", timeout=20) as db, \
                (run / f"{name}-requests.jsonl").open("x", encoding="utf-8") as trace:
            req_idx = claim(db, worker)
            if req_idx is None:
                raise RuntimeError(f"客户端 {worker} 没有分到起始请求。")
            torch.cuda.synchronize()
            write_json(run / f"{name}-ready.json", gpu_memory(torch))
            while not (run / "start.json").exists():
                await asyncio.sleep(0.02)
            while req_idx is not None:
                draft = MeasuredClient(prompts[req_idx])
                row = await draft.measured_generate(req_idx)
                del draft
                print(json.dumps(row), file=trace, flush=True)
                with db:
                    db.execute("UPDATE jobs SET finished = 1 WHERE req_idx = ?", (req_idx,))
                req_idx = claim(db, worker)
            write_json(run / f"{name}-memory.json", gpu_memory(torch))
    finally:
        close_logs()


def check_workers(workers, run):
    for worker, process in enumerate(workers):
        if process.poll() not in (None, 0):
            log_file = run / f"client_{worker}-console.log"
            tail = log_file.read_text(errors="replace").splitlines()[-18:]
            raise RuntimeError(f"客户端 {worker} 退出码 {process.returncode}，日志 {log_file}\n" + "\n".join(tail))


def launch_group(args, run, mode, count, req_ids):
    create_queue(run / "work.sqlite", req_ids, mode)
    workers = []
    with sample_gpu(run / "gpu-vram.csv"):
        try:
            for worker in range(count):
                print(f"{mode} | 加载 0.6B 草稿进程 {worker}", flush=True)
                command = [
                    "bash", sys.argv[0], "_draft", "--source", str(args.source),
                    "--model-dir", str(args.model_dir), "--output", str(run),
                    "--endpoint", args.endpoint, "--worker", str(worker),
                ]
                if args.test:
                    command.append("--test")
                with (run / f"client_{worker}-console.log").open("w") as console:
                    workers.append(subprocess.Popen(command, stdout=console, stderr=subprocess.STDOUT))
                ready = run / f"client_{worker}-ready.json"
                deadline = time.monotonic() + 600
                while not ready.is_file():
                    check_workers(workers, run)
                    if time.monotonic() >= deadline or workers[-1].poll() is not None:
                        raise RuntimeError(f"{mode} 的客户端 {worker} 初始化未完成。")
                    time.sleep(0.2)
                sample = read_json(ready)
                print(f"{mode} | 客户端 {worker} 就绪 | RTX 5060 已用 {sample['gpu_used_mib']} MiB", flush=True)
            before = confirm_server(args.endpoint)
            write_json(run / "start.json", {"client_start_ns": time.monotonic_ns(), "verifier": before})
            last_progress = -1
            progress_at = time.monotonic()
            with sqlite3.connect(run / "work.sqlite", timeout=20) as db:
                while any(process.poll() is None for process in workers):
                    check_workers(workers, run)
                    done = db.execute("SELECT count(*) FROM jobs WHERE finished = 1").fetchone()[0]
                    if done != last_progress:
                        print(f"{mode} | {done}/{len(req_ids)} 条完成", flush=True)
                        last_progress = done
                        progress_at = time.monotonic()
                    elif time.monotonic() - progress_at > 180:
                        raise RuntimeError(f"{mode} 已三分钟没有完成新请求，查看 {run}")
                    time.sleep(1)
            check_workers(workers, run)
            after = confirm_server(args.endpoint)
            if before["run"] != after["run"]:
                raise RuntimeError("实验中途更换了 14B 验证器。")
            write_json(run / "verifier-span.json", {"start": before, "end": after})
        finally:
            for process in workers:
                stop(process)


def summarize(run, mode, count, req_ids):
    requests = []
    clients = []
    for worker in range(count):
        prefix = f"client_{worker}"
        rows = read_rows(run / f"{prefix}-requests.jsonl")
        if not rows or any(row["client_idx"] != worker for row in rows):
            raise RuntimeError(f"{prefix} 的请求日志不完整。")
        worker_rounds = Counter(row["req_idx"] for row in read_rows(run / f"{prefix}.jsonl"))
        if worker_rounds != Counter({row["req_idx"]: len(row["rounds"]) for row in rows}):
            raise RuntimeError(f"{prefix} 的逐轮日志与请求结果不一致。")
        samples = [read_json(run / f"{prefix}-{suffix}.json") for suffix in ("ready", "memory")]
        samples.extend(row["gpu"] for row in rows)
        clients.append({
            "client_idx": worker, "requests": len(rows),
            "ms_per_token": sum(row["comparison_latency_ms"] for row in rows)
            / sum(row["comparison_output_tokens"] for row in rows),
            "vram_mib": {key: max(sample[key] for sample in samples)
                         for key in ("gpu_used_mib", "torch_peak_allocated_mib", "torch_peak_reserved_mib")},
        })
        requests.extend(rows)
    if Counter(row["req_idx"] for row in requests) != Counter(req_ids):
        raise RuntimeError("请求清单有遗漏或重复。")
    with sqlite3.connect(run / "work.sqlite") as db:
        actual = Counter(db.execute("SELECT req_idx, worker FROM jobs WHERE finished = 1"))
    if actual != Counter((row["req_idx"], row["client_idx"]) for row in requests):
        raise RuntimeError("队列分配记录与请求日志不一致。")
    if mode == "fixed" and any(info["requests"] != len(req_ids) // 2 for info in clients):
        raise RuntimeError("固定分配组未均分。")
    if count == 2 and not any(
        a["client_idx"] != b["client_idx"] and max(a["start_ns"], b["start_ns"]) < min(a["end_ns"], b["end_ns"])
        for a in requests for b in requests
    ):
        raise RuntimeError("两个客户端的请求时间没有重叠。")
    requests.sort(key=lambda row: row["start_ns"])
    with (run / "requests.jsonl").open("w", encoding="utf-8") as handle:
        for row in requests:
            print(json.dumps(row), file=handle)
    tokens = sum(row["comparison_output_tokens"] for row in requests)
    wall_seconds = (max(row["end_ns"] for row in requests) - requests[0]["start_ns"]) / 1e9
    samples = gpu_samples(run / "gpu-vram.csv")
    samples += [(row["gpu"]["gpu_used_mib"], row["gpu"]["gpu_total_mib"]) for row in requests]
    summary = {
        "mode": mode, "requests": len(requests), "comparison_output_tokens": tokens,
        "wall_seconds": wall_seconds, "tokens_per_second": tokens / wall_seconds,
        "ms_per_token": sum(row["comparison_latency_ms"] for row in requests) / tokens,
        "median_ttft_ms": median(row["ttft_ms"] for row in requests),
        "gpu_peak_sampled_mib": max([used for used, _ in samples]
                                    + [info["vram_mib"]["gpu_used_mib"] for info in clients]),
        "gpu_total_mib": samples[0][1], "clients": clients,
    }
    write_json(run / "summary.json", summary)
    return summary


def run_client(args):
    sys.path.insert(0, str(args.source / "src"))
    check_model(args.model_dir, 1024, 28)
    start = confirm_server(args.endpoint)
    run = new_run(args.output)
    dataset = (args.source / "data/specbench_prompts.jsonl").read_bytes()
    records = [json.loads(line) for line in dataset.splitlines() if line.strip()]
    req_ids = list(range(0, len(records), 8))
    if len(req_ids) != 60:
        raise RuntimeError(f"SpecBench 数据与任务设置不一致，预期抽样 60 条，实际 {len(req_ids)}。")
    if args.test:
        req_ids = req_ids[:2]
    else:
        random.Random(42).shuffle(req_ids)
    write_json(run / "requests-selected.json", [
        {"req_idx": req_idx, "prompt": records[req_idx]["turns"][0]} for req_idx in req_ids
    ])
    write_json(run / "config.json", {
        "experiment": EXPERIMENT, "draft": "Qwen3-0.6B", "target": "Qwen3-14B", "dtype": "bf16",
        "temperature": 0.7, "seed": 42, "tree_depth": 4, "tree_budget": 32, "proactive": "excluded",
        "max_len": 2048, "max_new_tokens": 22 if args.test else 64, "endpoint": args.endpoint,
        "verifier_run": start["run"], "dataset_sha256": hashlib.sha256(dataset).hexdigest(),
    })
    fields = ["mode", "requests", "comparison_output_tokens", "wall_seconds", "tokens_per_second",
              "ms_per_token", "median_ttft_ms", "gpu_peak_sampled_mib", "gpu_total_mib",
              "client_0_requests", "client_1_requests", "throughput_gain_pct_vs_single"]
    summaries = []
    with (run / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for mode, count in MODES:
            group = run / mode
            group.mkdir()
            launch_group(args, group, mode, count, req_ids)
            if read_json(group / "verifier-span.json")["start"]["run"] != start["run"]:
                raise RuntimeError("不同组使用了不同的 14B 验证器。")
            summary = summarize(group, mode, count, req_ids)
            rates = summary["tokens_per_second"]
            baseline = summaries[0]["tokens_per_second"] if summaries else rates
            summary["throughput_gain_pct_vs_single"] = 100 * (rates / baseline - 1)
            summaries.append(summary)
            row = {key: summary[key] for key in fields if key in summary}
            for client in summary["clients"]:
                row[f"client_{client['client_idx']}_requests"] = client["requests"]
            writer.writerow(row)
            handle.flush()
            write_json(run / "summary.json", summaries)
            print(f"PASS | {mode} | {rates:.2f} tok/s | "
                  f"5060 显存峰值采样 {summary['gpu_peak_sampled_mib']} MiB", flush=True)
    print(f"PASS | Task 7 三组完成 | {run}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="任务 7 | 5060 双客户端跨机流水")
    commands = parser.add_subparsers(dest="role", required=True)
    for role in ("server", "client", "_draft"):
        sub = commands.add_parser(role)
        server = role == "server"
        sub.add_argument("--source", type=Path, default=DEFAULT_ROOT / "upstream" if server else Path.home() / "specedge")
        sub.add_argument("--model-dir", type=Path, default=Path("/workspace/models/Qwen3-14B-ms") if server else Path.home() / "models/Qwen3-0.6B")
        sub.add_argument("--output", type=Path)
        if server:
            sub.add_argument("--port", type=int, default=8800)
        else:
            sub.add_argument("--endpoint", required=True)
            sub.add_argument("--test", action="store_true")
        if role == "_draft":
            sub.add_argument("--worker", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    for key in ("source", "model_dir", "output"):
        path = getattr(args, key)
        if path is not None:
            setattr(args, key, path.expanduser().absolute())
    if args.role == "server":
        if not 1 <= args.port <= 65535:
            parser.error("端口须在 1–65535。")
        args.output = args.output or DEFAULT_ROOT / "results" / f"{EXPERIMENT}-server"
        serve(args)
    elif args.role == "client":
        args.output = args.output or WSL_ROOT / "results" / (EXPERIMENT + ("-test" if args.test else ""))
        run_client(args)
    else:
        os.chdir(args.source)
        sys.path.insert(0, str(args.source / "src"))
        asyncio.run(draft_worker(args))


def interrupt(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"FAIL | {error}") from None
TASK7_PYTHON
