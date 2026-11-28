#!/usr/bin/env bash
set -euo pipefail

TOPOLOGY=grpc
if [[ ${1:-} == --inprocess ]]; then TOPOLOGY=inprocess; shift; fi

usage() {
    printf '%s\n' "用法  bash a100_14b_bf16_single_gpu_${TOPOLOGY}_tree_sweep_2_7_v2.sh [--model 1.7B|0.6B|both] [--depths 2-7|2,3,5,7] [--test]" \
        'A100 同卡运行 1.7B 和 0.6B，默认逐档测试树深 2 到 7，固定树预算 32。' \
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
LAUNCHER="$SCRIPT_DIR/a100_14b_bf16_single_gpu_v2.sh"
if [[ $TOPOLOGY == inprocess ]]; then LAUNCHER="$SCRIPT_DIR/a100_14b_bf16_single_gpu_inprocess_v2.sh"; fi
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
results = root / "results" / f"a100-bf16-tree-sweep-2-7-v2-{sweep_tag}"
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
        raise SystemExit(f"现有 V2 脚本与预期版本不符：{launcher}")
    source = source.replace(old, new, 1)


if topology == "grpc":
    first = source.index("if ! check_draft; then\n    mkdir -p")
    last = source.index("printf 'READY | 草稿权重", first)
    # The selected models were already validated above. The original fallback downloads 1.7B.
    replace_once(source[first:last], "")
    replace_once('results = root / "results" / group', 'results = Path(os.environ["A100_TREE_TRIAL_DIR"])')
    replace_once("client_cfg.update(host=endpoint, draft_model=str(draft))",
                 'client_cfg.update(host=endpoint, draft_model=str(draft), max_budget=32, '
                 'max_beam_len=int(os.environ["A100_TREE_DEPTH"]))')
else:
    replace_once('RESULTS="$ROOT/results/$RESULT_GROUP"', 'RESULTS="${A100_TREE_TRIAL_DIR:?}"')
    replace_once("import hashlib\nimport json\n", "import hashlib\nimport json\nimport os\n")
    replace_once('max_budget=int(budget), max_new_tokens=22 if mode == "test" else 64,',
                 'max_budget=int(budget), max_beam_len=int(os.environ["A100_TREE_DEPTH"]),\n'
                 '                        max_new_tokens=22 if mode == "test" else 64,')
adapter = sweep / "launcher-adapter.sh"
adapter.write_text(source)


def read_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def collect(run, model_label, model_dir, depth):
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    client = cfg["client"]
    if (cfg["base"]["dtype"] != "bf16" or "A100" not in cfg["gpu"]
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
        "topology": topology, "draft_model": model_label, "depth": depth, "tree_budget": 32,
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
        env = dict(os.environ, A100_TREE_TRIAL_DIR=str(trial), A100_TREE_DEPTH=str(depth))
        command = ["bash", str(adapter), "--root", str(root), "--target-dir", str(target),
                   "--draft-dir", str(draft), *options]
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
