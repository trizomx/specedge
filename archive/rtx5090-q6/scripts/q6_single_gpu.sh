#!/usr/bin/env bash
set -euo pipefail

Q6_ROOT=/home/vipuser/specedge-cloud
if [[ ${1:-} == --root ]]; then
    if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then
        printf '%s\n' '--root 后需要提供现有 Q6 部署目录。' >&2
        exit 2
    fi
    Q6_ROOT=$2
    shift 2
fi
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf '%s\n' '用法  bash q6_single_gpu.sh [--root DIR] [--test | --stride N | --manifest FILE]' \
        '需先运行 q6_single_gpu_install.sh，并保持本机 Q6 verifier 运行。' \
        '默认 60 条，每条最多 64 个新 token。--test 测 1 条，最多 22 个新 token。' \
        '可加 --baseline-results FILE 核对 token，--port PORT 指定本机 gRPC 端口。'
    exit 0
fi
DRAFT="$Q6_ROOT/single-gpu-draft"
UPSTREAM="$DRAFT/upstream"
if [[ ! -s "$DRAFT/draft-paths" ]]; then
    printf '%s\n' '请先运行 bash q6_single_gpu_install.sh 完成安装。' >&2
    exit 1
fi
{
    IFS= read -r PYTHON
    IFS= read -r MODEL
} < "$DRAFT/draft-paths"
if [[ ! -x $PYTHON || ! -d $MODEL || ! -d "$UPSTREAM/.git" ]]; then
    printf '%s\n' '草稿环境或模型已移动，请重新运行 q6_single_gpu_install.sh。' >&2
    exit 1
fi

HF_HUB_OFFLINE=1 "$PYTHON" -O -u - "$UPSTREAM" "$Q6_ROOT" "$MODEL" "$@" <<'PY'
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import yaml

upstream, root, model = (Path(path).resolve() for path in sys.argv[1:4])
parser = argparse.ArgumentParser(prog="bash q6_single_gpu.sh", description="5090 单卡双模型实验")
selection = parser.add_mutually_exclusive_group()
selection.add_argument("--stride", type=int, help="SpecBench 取样间隔，默认 8")
selection.add_argument("--manifest", type=Path, help="无草稿基线的 requests-selected.json")
selection.add_argument("--test", action="store_true", help="只测第 0 条请求，单独保存")
parser.add_argument("--port", type=int, default=8800, help="本机 Q6 gRPC 端口")
parser.add_argument("--proactive", choices=("excluded", "disabled"), default="excluded", help="默认启用作者示例的主动草稿")
parser.add_argument("--baseline-results", type=Path, help="无草稿基线的 requests.jsonl，用于逐 token 对照")
args = parser.parse_args(sys.argv[4:])
if args.stride is not None and args.stride < 1:
    parser.error("取样间隔必须为正整数")

if not 1 <= args.port <= 65535:
    parser.error("端口必须在 1 至 65535 之间")
host = f"127.0.0.1:{args.port}"
gpu = subprocess.check_output(
    ["nvidia-smi", "-i", os.environ.get("SPECEDGE_Q6_GPU", "0"),
     "--query-gpu=uuid,name", "--format=csv,noheader"],
    text=True, timeout=10,
).strip()
gpu_uuid, _, gpu_name = gpu.partition(",")
if not gpu_uuid.startswith("GPU-") or "RTX 5090" not in gpu_name or "\n" in gpu_name:
    parser.error(f"单卡模式需要选择 RTX 5090，当前为 {gpu}")
os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid


def check_target_gpu():
    """Check the native worker belonging to this listening gRPC process."""
    bundle = root / "llama-b12810-bin-ubuntu-cuda-12.8-x64"
    expected_worker = bundle / "llama-b12810/q6_worker"
    expected_model = root / "Qwen3-14B-Q6_K.gguf"
    try:
        listen = subprocess.check_output(
            ["ss", "-H", "-ltnp", f"sport = :{args.port}"], text=True, timeout=10,
        )
        listeners = {
            int(pid)
            for line in listen.splitlines()
            if len(line.split()) >= 4
            and line.split()[3] in {host, f"0.0.0.0:{args.port}", f"*:{args.port}", f"[::]:{args.port}"}
            for pid in re.findall(r"\bpid=(\d+),", line)
        }
        if len(listeners) != 1:
            raise ValueError("无法确认本机端口对应的 verifier PID，请与服务使用同一系统用户运行。")
        verifier_pid = listeners.pop()
        children = Path(f"/proc/{verifier_pid}/task/{verifier_pid}/children").read_text().split()
        workers = [
            int(pid) for pid in children
            if Path(f"/proc/{pid}/exe").resolve() == expected_worker.resolve()
        ]
        if len(workers) != 1:
            raise ValueError("该端口的 verifier 没有对应的 14B Q6 原生 worker。")
        worker_pid = workers[0]
        cmdline = Path(f"/proc/{worker_pid}/cmdline").read_bytes().decode().split("\0")
        if len(cmdline) < 5 or Path(cmdline[1]).resolve() != expected_model.resolve() or int(cmdline[2]) < 41:
            raise ValueError("worker 使用了不同权重或没有请求卸载全部 41 层。")
        compute = subprocess.check_output(
            ["nvidia-smi", "-i", gpu_uuid, "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"], text=True, timeout=10,
        )
        worker_mib = next((
            int(memory.strip()) for pid, _, memory in (row.partition(",") for row in compute.splitlines())
            if pid.strip() == str(worker_pid) and memory.strip().isdigit()
        ), 0)
        # The known Q6 model keeps its input embeddings on the host. Allow for that,
        # but reject a CPU worker or one that only reserves a small CUDA buffer.
        minimum_mib = expected_model.stat().st_size * 0.9 / (1024 * 1024)
        if worker_mib < minimum_mib:
            raise ValueError(f"worker PID {worker_pid} 在选定 5090 上的显存为 {worker_mib} MiB，"
                             f"低于完整卸载的检查阈值 {minimum_mib:.0f} MiB。")
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise SystemExit(f"14B CUDA 检查失败：{error} 请先启动更新后的 cloud5090_q6_serve_8800.sh。") from error
    return {"verifier_pid": verifier_pid, "worker_pid": worker_pid, "worker_vram_mib": worker_mib}


target_gpu = check_target_gpu()
print(f"14B CUDA PASS | worker PID {target_gpu['worker_pid']} | {gpu_uuid} | {target_gpu['worker_vram_mib']} MiB")

import torch

if torch.cuda.device_count() != 1 or "RTX 5090" not in torch.cuda.get_device_name(0):
    raise SystemExit("草稿 Python 无法在所选 RTX 5090 上使用 CUDA。")

# Reuse the Q6 adapter's existing parent-before-child ordering patch.
tree_patch = """diff --git a/src/specedge/client/specexec.py b/src/specedge/client/specexec.py
--- a/src/specedge/client/specexec.py
+++ b/src/specedge/client/specexec.py
@@ -358,12 +358,13 @@ class SpecExecClient:
         return best_new_logprob >= lowest_tree_logprob
 
     def _trim_by_budget(self):
+        # Keep the insertion order so parents precede children after compaction.
         src_indices = (
             self._tree.logprobs[self._tree.prefix_len : self._tree.end]
             .topk(k=self._max_budget, sorted=False)
             .indices
             + self._tree.prefix_len
-        )
+        ).sort().values
         dest_indices = torch.arange(
             self._tree.prefix_len,
             self._tree.prefix_len + src_indices.size(-1),
"""
reverse = subprocess.run(["git", "apply", "--reverse", "--check", "-"], cwd=upstream,
                         input=tree_patch, text=True, capture_output=True)
if reverse.returncode:
    subprocess.run(["git", "apply", "-"], cwd=upstream, input=tree_patch, text=True, check=True)

dataset_bytes = (upstream / "data/specbench_prompts.jsonl").read_bytes()
records = [json.loads(line) for line in dataset_bytes.splitlines() if line.strip()]
manifest = json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest else None
if manifest is not None:
    indices = [row["req_idx"] for row in manifest]
    if not indices or any(type(index) is not int or not 0 <= index < len(records) for index in indices):
        parser.error("请求清单包含空列表或无效的 SpecBench 请求 ID")
    stride = indices[1] - indices[0] if len(indices) > 1 else 1
    if stride < 1 or indices != list(range(indices[0], indices[-1] + 1, stride)):
        parser.error("请求清单必须可以由作者的固定间隔取样表示")
else:
    stride = args.stride or 8
    indices = [0] if args.test else list(range(0, len(records), stride))
selected = [
    {"req_idx": i, "question_id": records[i]["question_id"], "category": records[i]["category"]}
    for i in indices
]
if not selected or (manifest is not None and selected != manifest):
    parser.error("请求清单和本地 SpecBench 数据不一致")

baseline = {}
if args.baseline_results:
    reference_rows = [json.loads(line) for line in args.baseline_results.read_text(encoding="utf-8").splitlines()
                      if line.strip()]
    baseline = {row["req_idx"]: row["token_ids"] for row in reference_rows}
    if len(baseline) != len(reference_rows) or not set(indices).issubset(baseline):
        parser.error("基线结果存在重复 ID 或缺少选定请求")

result_root = root / "results" / ("q6-single-gpu-test" if args.test else "q6-single-gpu")
result_root.mkdir(parents=True, exist_ok=True)
run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=result_root))
# The author loader selects the model class from the supplied path.
if "qwen3" not in str(model).lower():
    model_alias = run_dir / "Qwen3-1.7B"
    model_alias.symlink_to(model, target_is_directory=True)
    model = model_alias
config = yaml.safe_load(subprocess.check_output(
    ["git", "show", "HEAD:config/specedge.example.yaml"], cwd=upstream, text=True,
))
base, server, client = (config[key] for key in ("base", "server", "client"))
base.update(result_path=str(result_root), exp_name=run_dir.name)
server.update(num_clients=1, temperature=0.0, cache_prefill=False)
client.update(host=host, draft_model=str(model), req_offset=indices[0],
              max_request_num=indices[-1] + 1, sample_req_cnt=stride)
if args.test:
    client["max_new_tokens"] = 22
client["proactive"]["type"] = args.proactive
config["target_runtime"] = {"gpu": gpu_name.strip(), "gpu_uuid": gpu_uuid,
                            "model_format": "GGUF Q6_K", "backend": "llama.cpp", **target_gpu}
config["draft_runtime"] = {"gpu": gpu_name.strip(), "gpu_uuid": gpu_uuid, "transport": "loopback gRPC"}
config["upstream_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip()
config["measurement"] = {
    "start": "before draft request initialization and tokenization",
    "ttft": "first verified batch ready at draft client",
    "latency": "last verified batch ready at draft client",
    "comparison": "first verified batch covering the token limit or EOS",
}
if args.baseline_results:
    config["baseline_results"] = str(args.baseline_results.resolve())
(run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
(run_dir / "requests-selected.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
(run_dir / "dataset.sha256").write_text(hashlib.sha256(dataset_bytes).hexdigest() + "\n", encoding="utf-8")

# Start the author client directly instead of using client_host.py's SSH launcher.
values = {key: base[key] for key in ("result_path", "exp_name", "seed", "max_len", "dtype")}
values.update({key: value for key, value in client.items() if key != "proactive"})
values.update({f"proactive_{key}": value for key, value in client["proactive"].items()})
values.update(optimization=config["opt"], process_name="client_0", device="cuda:0", client_idx=0,
              num_clients=server["num_clients"])
os.environ.update({f"SPECEDGE_{key.upper()}": str(value) for key, value in values.items()})
os.chdir(upstream)
sys.path.insert(0, str(upstream / "src"))

import grpc
import log
from script import client as author_client
from specedge_grpc import specedge_pb2, specedge_pb2_grpc

with grpc.insecure_channel(host) as channel:
    stub = specedge_pb2_grpc.SpecEdgeServiceStub(channel)
    try:
        stub.Sync(specedge_pb2.SyncRequest(), timeout=10)
    except grpc.RpcError as error:
        raise SystemExit(f"本机 {host} 的 Q6 verifier 未就绪。请先运行原 cloud5090_q6_serve_8800.sh。{error.details()}") from error

print(f"5090 单卡双模型{'验证' if args.test else '实验'}，{len(selected)} 条，主动草稿 {args.proactive}。结果目录 {run_dir}")
log.configure_logging(log.get_default_log_config(run_dir, "client_0"))
rows = []

load_graph_model = author_client.util.load_graph_model


def load_cuda_draft(*args, **kwargs):
    draft = load_graph_model(*args, **kwargs)
    device = torch.device("cuda:0")
    if {param.device for param in draft.parameters()} != {device} or any(
        buffer.device != device for buffer in draft.buffers()
    ):
        raise RuntimeError("1.7B 草稿模型权重或缓冲区没有全部放在 cuda:0。")
    print(f"1.7B CUDA PASS | {torch.cuda.get_device_name(0)} | {gpu_uuid} | "
          f"{torch.cuda.memory_allocated(0) / (1024 * 1024):.0f} MiB allocated")
    return draft


author_client.util.load_graph_model = load_cuda_draft


class MeasuredClient(author_client.SpecExecClient):
    def __init__(self, *args, **kwargs):
        self.started = perf_counter_ns()
        super().__init__(*args, **kwargs)

    async def _cycle(self, req_idx, step_idx, prefill=False):
        tokens = await asyncio.wait_for(super()._cycle(req_idx, step_idx, prefill), timeout=120)
        self.rounds.append({
            "step_idx": step_idx, "returned_tokens": tokens.numel(),
            "elapsed_ms": (perf_counter_ns() - self.started) / 1e6,
            "proactive_reused": bool(getattr(self, "_proactive_draft", False)),
        })
        return tokens

    async def generate(self, req_idx):
        self.rounds = []
        try:
            await super().generate(req_idx)
            client_wall = (perf_counter_ns() - self.started) / 1e6
            tokens = self._prefix_tokens[0, self._num_original_tokens:].tolist()
            comparable = tokens[:client["max_new_tokens"]]
            eos = self._tokenizer.eos_token_id
            if eos in comparable:
                comparable = comparable[:comparable.index(eos) + 1]
            comparison_tokens = len(comparable)
            if not comparison_tokens or not self.rounds:
                raise RuntimeError(f"请求 {req_idx} 没有生成可统计的 token")
            total = 0
            for round_result in self.rounds:
                total += round_result["returned_tokens"]
                if total >= comparison_tokens:
                    comparison_latency = round_result["elapsed_ms"]
                    break
            else:
                raise RuntimeError(f"请求 {req_idx} 的 token 数超出逐轮返回记录")
            row = {
                "req_idx": req_idx, "output_tokens": len(tokens), "token_ids": tokens,
                "ttft_ms": self.rounds[0]["elapsed_ms"], "latency_ms": self.rounds[-1]["elapsed_ms"],
                "client_wall_ms": client_wall,
                "comparison_output_tokens": comparison_tokens, "comparison_latency_ms": comparison_latency,
                "rounds": self.rounds,
            }
            if baseline:
                expected = baseline[req_idx][:client["max_new_tokens"]]
                row["matches_baseline_tokens"] = comparable == expected
                if not row["matches_baseline_tokens"]:
                    row["first_token_mismatch_index"] = next(
                        (i for i, (actual, reference) in enumerate(zip(comparable, expected)) if actual != reference),
                        min(len(comparable), len(expected)),
                    )
            output.write(json.dumps(row) + "\n")
            output.flush()
            rows.append(row)
        finally:
            await self._validator._channel.close()


author_client.SpecExecClient = MeasuredClient
with (run_dir / "requests.jsonl").open("x", encoding="utf-8") as output:
    asyncio.run(author_client.main())
if check_target_gpu()["worker_pid"] != target_gpu["worker_pid"]:
    raise RuntimeError("运行期间 verifier worker 已更换，设备验证失效。")
if sorted(row["req_idx"] for row in rows) != indices:
    raise RuntimeError("实际请求 ID 和选定清单不一致")

tokens = sum(row["output_tokens"] for row in rows)
seconds = sum(row["latency_ms"] for row in rows) / 1000
comparison_tokens = sum(row["comparison_output_tokens"] for row in rows)
comparison_seconds = sum(row["comparison_latency_ms"] for row in rows) / 1000
rounds = [round_result for row in rows for round_result in row["rounds"]]
summary = {
    "requests": len(rows), "output_tokens": tokens, "total_timed_seconds": seconds,
    "median_ttft_ms": statistics.median(row["ttft_ms"] for row in rows),
    "tokens_per_second": tokens / seconds,
    "comparison_output_tokens": comparison_tokens, "comparison_timed_seconds": comparison_seconds,
    "comparison_tokens_per_second": comparison_tokens / comparison_seconds,
    "validation_rounds": len(rounds),
    "mean_returned_tokens_per_round": statistics.mean(step["returned_tokens"] for step in rounds),
    "proactive_reused_rounds": sum(step["proactive_reused"] for step in rounds),
    "proactive": args.proactive,
}
if baseline:
    summary["baseline_token_matches"] = sum(row["matches_baseline_tokens"] for row in rows)
    summary["baseline_token_mismatch_request_ids"] = [row["req_idx"] for row in rows if not row["matches_baseline_tokens"]]
(run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2))
if summary.get("baseline_token_mismatch_request_ids"):
    mismatches = summary["baseline_token_mismatch_request_ids"]
    print(f"TOKEN CHECK MISMATCH | {mismatches} | {run_dir}", file=sys.stderr)
    raise SystemExit(1)
print(f"PASS | 单卡双模型运行完成 | {run_dir}")
PY
