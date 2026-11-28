#!/usr/bin/env bash
set -euo pipefail

# Extract the launchers next to one another for this invocation.
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT

cat > "$stage/a100_14b_bf16_single_gpu_inprocess_t07_v3.sh" <<'SPECEDGE_FULL_INPROCESS_LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' '用法  bash a100_14b_bf16_single_gpu_inprocess_t07_v3.sh [--full] [--depth N] [--budget N]' \
        '在 A100 同一进程运行 Qwen3-14B BF16 和 Qwen3-1.7B BF16，验证温度固定为 0.7。' \
        '默认试跑 1 条。--full 跑原来的 60 条、每条最多 64 个新 token。默认树深 4、树预算 32。' \
        '可选 --root DIR、--target-dir DIR、--draft-dir DIR。'
}

ROOT=/workspace/specedge-a100-bf16
TARGET=/workspace/models/Qwen3-14B-ms
DRAFT=/workspace/models/Qwen3-1.7B
MODE=test
BUDGET=32
DEPTH=4
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --full) MODE=full; shift ;;
        --root|--target-dir|--draft-dir|--depth|--budget)
            if (($# < 2)) || [[ -z $2 || $2 == --* ]]; then usage >&2; exit 2; fi
            case "$1" in
                --root) ROOT=$2 ;;
                --target-dir) TARGET=$2 ;;
                --draft-dir) DRAFT=$2 ;;
                --depth)
                    if [[ ! $2 =~ ^[2-7]$ ]]; then usage >&2; exit 2; fi
                    DEPTH=$2
                    ;;
                --budget)
                    if [[ ! $2 =~ ^[1-9][0-9]*$ ]]; then usage >&2; exit 2; fi
                    BUDGET=$2
                    ;;
            esac
            shift 2
            ;;
        *) usage >&2; exit 2 ;;
    esac
done

if [[ ! -x "$ROOT/upstream/.venv/bin/python" || ! -s "$TARGET/config.json" || ! -s "$DRAFT/config.json" ]]; then
    printf '%s\n' '需要现有的 A100 Python 环境以及完整的 14B 和 1.7B 原版模型目录。' >&2
    exit 1
fi
ROOT=$(cd -- "$ROOT" && pwd -P)
TARGET=$(cd -- "$TARGET" && pwd -P)
DRAFT=$(cd -- "$DRAFT" && pwd -P)
UPSTREAM="$ROOT/upstream"
PYTHON="$UPSTREAM/.venv/bin/python"
REV=1edcaf02ffc41a7b57726450c5357ed216a3b9bc
if [[ $(git -C "$UPSTREAM" rev-parse HEAD) != "$REV" || -n $(git -C "$UPSTREAM" status --porcelain) ]]; then
    printf '需要干净的作者源码 %s。\n' "$REV" >&2
    exit 1
fi

RESULT_GROUP="a100-bf16-single-gpu-inprocess-t07-v3-depth-$DEPTH-$MODE"
RESULTS="$ROOT/results/$RESULT_GROUP"
mkdir -p "$RESULTS"
RUN=$(mktemp -d "$RESULTS/run_$(date +%Y%m%d-%H%M%S)_XXXXXX")
printf 'A100 进程内同卡 | 验证温度 0.7 | 树深 %s | 结果目录 %s\n' "$DEPTH" "$RUN"

export HF_HUB_OFFLINE=1
export PYTHONPATH="$UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}"
# Upstream server_only's config loader omits this required shared setting.
export SPECEDGE_CACHE_PREFILL=False
cd "$UPSTREAM"
"$PYTHON" - "$RUN" "$TARGET" "$DRAFT" "$MODE" "$BUDGET" "$DEPTH" "$REV" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

import torch
import yaml

run, target, draft = map(Path, sys.argv[1:4])
mode, budget, depth, revision = sys.argv[4:]
if not torch.cuda.is_available():
    raise SystemExit("PyTorch 看不到 CUDA。")
gpu = torch.cuda.get_device_name(0)
if "A100" not in gpu or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit(f"cuda:0 需要是支持原生 BF16 的 A100，实际为 {gpu}。")

models = []
for model, name in ((target, "Qwen3-14B"), (draft, "Qwen3-1.7B")):
    if "qwen3" not in str(model).lower():
        alias = run / name
        alias.symlink_to(model, target_is_directory=True)
        model = alias
    models.append(str(model))

dataset = Path("data/specbench_prompts.jsonl").read_bytes()
prompts = [json.loads(line) for line in dataset.splitlines() if line.strip()]
stride, limit = (1, 1) if mode == "test" else (8, len(prompts))
ids = list(range(0, limit, stride))
if len(ids) != (1 if mode == "test" else 60):
    raise SystemExit("请求清单与锁定实验组不一致。")
selected = [{"req_idx": idx, "question_id": prompts[idx]["question_id"],
             "category": prompts[idx]["category"]} for idx in ids]
config = yaml.safe_load(Path("config/server_only.example.yaml").read_text())
config["base"].update(result_path=str(run.parent), exp_name=run.name, dtype="bf16")
config["server"].update(device="cuda:0", target_model=models[0], temperature=0.7, cache_prefill=False)
config["client"].update(device="cuda:0", draft_model=models[1], max_batch_size=1,
                        max_budget=int(budget), max_beam_len=int(depth), max_new_tokens=22 if mode == "test" else 64,
                        max_request_num=limit, sample_req_cnt=stride)
config.update(upstream_commit=revision, gpu=gpu, topology="author in-process server_only on cuda:0",
              capture_version=2)
(run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
(run / "requests-selected.json").write_text(json.dumps(selected, indent=2) + "\n")
(run / "dataset.sha256").write_text(hashlib.sha256(dataset).hexdigest() + "\n")

def replace_once(source, original, replacement):
    if source.count(original) != 1:
        raise SystemExit("作者 server_only 入口和锁定版本不符。")
    return source.replace(original, replacement, 1)

entry = Path("src/script/server_only.py").read_text()
entry = replace_once(entry, "import asyncio\n", "import asyncio\nimport json\nfrom time import perf_counter_ns\n")
entry = replace_once(entry, "    iter_idx = 0", """    remove_requests = tree.remove_requests
    terminal = {}
    rounds = []
    started = None

    def capture_before_removal(batch_ids):
        for batch in batch_ids.tolist():
            status = req_manager.req_statuses[batch]
            start = req_manager.initial_prefix_len[batch].item()
            end = tree.prefix_len[batch].item()
            terminal[batch] = (status.req_idx, start, tree.tokens[batch, :end].clone())
        return remove_requests(batch_ids)

    tree.remove_requests = capture_before_removal
    iter_idx = 0""")
entry = replace_once(entry, "        while True:", """        while True:
            if started is None:
                started = perf_counter_ns()""")
entry = replace_once(entry, "            n_fresh_tokens = n_fresh_tokens.cpu().numpy()", """            n_fresh_tokens = n_fresh_tokens.cpu().numpy()
            elapsed_ms = (perf_counter_ns() - started) / 1e6
            rounds.append(dict(returned_tokens=int(n_fresh_tokens[0]), elapsed_ms=elapsed_ms,
                               prefill=bool(prefill_requests)))
            if 0 in terminal:
                req_idx, start, tensor = terminal.pop(0)
                sequence = tensor.tolist()
                raw_tokens = sequence[start:]
                tokens = raw_tokens[:client_config.max_new_tokens]
                eos = _tokenizer.eos_token_id
                if eos in tokens:
                    tokens = tokens[:tokens.index(eos) + 1]
                if not tokens:
                    raise RuntimeError(f"请求 {req_idx} 没有生成 token。")
                count = 0
                for point in rounds:
                    count += point["returned_tokens"]
                    if count >= len(tokens):
                        comparison_ms = point["elapsed_ms"]
                        break
                else:
                    raise RuntimeError(f"请求 {req_idx} 的逐轮日志未覆盖最终输出。")
                output = dict(req_idx=req_idx, prompt_token_ids=sequence[:start], token_ids=tokens,
                              raw_token_ids=raw_tokens, eos_token_id=eos, comparison_output_tokens=len(tokens),
                              text=_tokenizer.decode(tokens, skip_special_tokens=True),
                              ttft_ms=rounds[0]["elapsed_ms"], comparison_latency_ms=comparison_ms,
                              verified_latency_ms=elapsed_ms, rounds=rounds)
                with Path(os.environ["SPECEDGE_INPROCESS_TRACE"]).open("a", encoding="utf-8") as trace:
                    trace.write(json.dumps(output, ensure_ascii=False) + "\\n")
                rounds = []
                started = None""")
(run / "server_only_capture.py").write_text(entry)
print(f"{gpu} | {len(ids)} 条请求 | 每条最多 {config['client']['max_new_tokens']} 个新 token | 树预算 {budget}",
      flush=True)
PY

SPECEDGE_INPROCESS_TRACE="$RUN/requests.jsonl" \
    "$PYTHON" -O -u "$RUN/server_only_capture.py" --config "$RUN/config.yaml" 2>&1 | tee "$RUN/console.log"

"$PYTHON" - "$RUN" "$DEPTH" "$BUDGET" <<'PY'
import json
from pathlib import Path
import re
import statistics
import sys

import yaml

run = Path(sys.argv[1])
depth, budget = map(int, sys.argv[2:])
settings = yaml.safe_load((run / "config.yaml").read_text())
if (settings["server"]["temperature"] != 0.7 or settings["client"]["max_beam_len"] != depth
        or settings["client"]["max_budget"] != budget):
    raise SystemExit(f"验证温度、树深或树预算与本次运行设置不一致。查看 {run / 'config.yaml'}")
log = (run / "server_only.log").read_text(errors="replace")
console = (run / "console.log").read_text(errors="replace")
selected = [row["req_idx"] for row in json.loads((run / "requests-selected.json").read_text())]
added = [int(value) for value in re.findall(r"Request (\d+) added in \d+\.", log)]
removed = len(re.findall(r"Removing requests \[0\]", log))
if sorted(added) != selected or removed != len(selected) or "Dataset exhausted." not in console:
    raise SystemExit(f"作者日志显示已加入 {len(added)} 条、结束 {removed} 条。查看 {run / 'server_only.log'}")

with (run / "server_only.jsonl").open() as trace:
    rows = [json.loads(line) for line in trace if line.strip()]
decode = [row for row in rows if not row["prefill"]]
times = [row["draft"]["end_to_end"] + row["target"]["end_to_end"] for row in decode]
tokens = sum(row["num_accepted_tokens"] for row in decode)
if not tokens or sum(times) <= 0 or not {row["req_idx"] for row in rows} <= set(selected):
    raise SystemExit(f"缺少可用于统计的作者解码日志。查看 {run}")
answers = [json.loads(line) for line in (run / "requests.jsonl").read_text().splitlines()]
if sorted(row["req_idx"] for row in answers) != selected:
    raise SystemExit(f"输入或输出 token 记录不完整。查看 {run}")
comparison_tokens = sum(row["comparison_output_tokens"] for row in answers)
comparison_ms = sum(row["comparison_latency_ms"] for row in answers)
summary = {
    "requests": len(selected),
    "temperature": settings["server"]["temperature"],
    "tree_depth": depth,
    "tree_budget": budget,
    "upstream_logged_rounds": len(rows),
    "upstream_logged_decode_rounds": len(decode),
    "upstream_logged_decode_tokens": tokens,
    "mean_returned_tokens_per_logged_decode_round": statistics.mean(row["num_accepted_tokens"] for row in decode),
    "upstream_decode_ms_per_token": sum(times) / tokens,
    "upstream_decode_tokens_per_second": 1000 * tokens / sum(times),
    "timing_scope": "author server_only non-prefill logged rounds; terminal rounds omitted upstream",
    "comparison_output_tokens": comparison_tokens,
    "comparison_timed_seconds": comparison_ms / 1000,
    "comparison_ms_per_token": comparison_ms / comparison_tokens,
    "median_ttft_ms": statistics.median(row["ttft_ms"] for row in answers),
    "median_comparison_latency_ms": statistics.median(row["comparison_latency_ms"] for row in answers),
    "comparison_timing_scope": "in-process first drafting round to verification reaching common cap or EOS",
}
(run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
print(f"PASS | A100 进程内同卡 0.7 完成 | {len(selected)} 条 | {run}")
PY
SPECEDGE_FULL_INPROCESS_LAUNCHER

cat > "$stage/a100_14b_bf16_single_gpu_grpc_tree_sweep_2_7_t07_v3.sh" <<'SPECEDGE_FULL_TREE_SWEEP'
#!/usr/bin/env bash
set -euo pipefail

TOPOLOGY=grpc
if [[ ${1:-} == --inprocess ]]; then TOPOLOGY=inprocess; shift; fi

usage() {
    printf '%s\n' "用法  bash a100_14b_bf16_single_gpu_inprocess_full_2_7_t07_v3.sh [--model 1.7B|0.6B|both] [--depths 2-7|2,3,5,7] [--test]" \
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
        or (topology == "inprocess" and cfg.get("torch_seed_applied") is not True)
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

bash "$stage/a100_14b_bf16_single_gpu_grpc_tree_sweep_2_7_t07_v3.sh" --inprocess "$@"
