#!/usr/bin/env bash
set -euo pipefail

UPSTREAM=${SPECEDGE_DRAFT_UPSTREAM:-"$HOME/specedge"}
PYTHON="$UPSTREAM/.venv/bin/python"
if [[ ! -x $PYTHON ]]; then
    printf '找不到已部署的草稿环境 %s\n' "$PYTHON" >&2
    exit 1
fi

HF_HUB_OFFLINE=1 "$PYTHON" -O -u - "$UPSTREAM" "$@" <<'PY'
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import yaml

upstream = Path(sys.argv[1]).resolve()
parser = argparse.ArgumentParser(prog="bash q6_distributed.sh", description="SpecEdge 双端 Q6 实验")
selection = parser.add_mutually_exclusive_group()
selection.add_argument("--stride", type=int, help="SpecBench 取样间隔，默认 8")
selection.add_argument("--manifest", type=Path, help="无草稿基线的 requests-selected.json")
selection.add_argument("--test", action="store_true", help="只测第 0 条请求，单独保存")
parser.add_argument("--host", required=True, help="5090 gRPC 地址")
parser.add_argument("--model", default=os.environ.get("SPECEDGE_DRAFT_MODEL", "Qwen/Qwen3-1.7B"), help="本地 1.7B 路径或缓存模型 ID")
parser.add_argument("--proactive", choices=("excluded", "disabled"), default="excluded", help="默认启用作者示例的主动草稿")
parser.add_argument("--baseline-results", type=Path, help="无草稿基线的 requests.jsonl，用于逐 token 对照")
args = parser.parse_args(sys.argv[2:])
if args.stride is not None and args.stride < 1:
    parser.error("取样间隔必须为正整数")

model = Path(args.model).expanduser()
if model.is_dir():
    model = model.absolute()
else:
    from huggingface_hub import snapshot_download
    model = Path(snapshot_download(args.model, local_files_only=True))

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

root = Path(os.environ.get("SPECEDGE_DRAFT_ROOT", Path.home() / "specedge-draft")).expanduser().resolve()
result_root = root / "results" / ("q6-distributed-test" if args.test else "q6-distributed")
result_root.mkdir(parents=True, exist_ok=True)
run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=result_root))
config = yaml.safe_load(subprocess.check_output(
    ["git", "show", "HEAD:config/specedge.example.yaml"], cwd=upstream, text=True,
))
base, server, client = (config[key] for key in ("base", "server", "client"))
base.update(result_path=str(result_root), exp_name=run_dir.name)
server.update(num_clients=1, temperature=0.0, cache_prefill=False)
client.update(host=args.host, draft_model=str(model), req_offset=indices[0],
              max_request_num=indices[-1] + 1, sample_req_cnt=stride)
if args.test:
    client["max_new_tokens"] = 22
client["proactive"]["type"] = args.proactive
config["target_runtime"] = {"gpu": "RTX 5090", "model_format": "GGUF Q6_K", "backend": "llama.cpp"}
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

with grpc.insecure_channel(args.host) as channel:
    stub = specedge_pb2_grpc.SpecEdgeServiceStub(channel)
    stub.Sync(specedge_pb2.SyncRequest(), timeout=10)

print(f"5060 双端{'验证' if args.test else '实验'}，{len(selected)} 条，主动草稿 {args.proactive}。结果目录 {run_dir}")
log.configure_logging(log.get_default_log_config(run_dir, "client_0"))
rows = []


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
print(f"PASS | 双端运行完成 | {run_dir}")
PY
