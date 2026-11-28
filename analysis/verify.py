"""Recompute the primary outcomes from the published request measurements."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "experiments"
EXPECTED = {0: 1, 1: 12, 2: 12, 3: 3, 4: 2, 5: 8, 6: 24, 7: 3, 8: 3}


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def check(observed, reported):
    # The least precise archived condition summary retains three decimals.
    if not math.isclose(observed, float(reported), rel_tol=1e-8, abs_tol=0.00051):
        raise ValueError(f"{observed} differs from reported {reported}")


def condition(task, row):
    if task in (1, 2):
        return f"{row['draft_model']}-depth-{row['depth']}"
    if task == 3:
        return row["proactive"]
    if task == 4:
        return f"depth-{row['tree_depth']}"
    if task in (5, 6):
        suffix = f"-depth-{row['depth']}" if task == 6 else ""
        return f"rtt-{row['added_rtt_ms']}ms{suffix}"
    return row["mode"]


def main():
    selected = {r["req_idx"] for r in json.loads((ROOT / "requests-selected.json").read_text())}
    assert len(selected) == 60
    total = 0
    for task, count in EXPECTED.items():
        folder = next(ROOT.glob(f"{task:02}-*"))
        groups = defaultdict(list)
        for r in read(folder / "requests.csv"):
            groups[r["condition"]].append(r)
        assert len(groups) == count
        results = read(folder / "summary.csv") if task else [json.loads((folder / "summary.json").read_text())]
        assert len(results) == count
        for result in results:
            name = condition(task, result) if task else "baseline"
            records = groups[name]
            assert len(records) == 60 and {int(r["request_id"]) for r in records} == selected
            tokens = sum(int(r["tokens"]) for r in records)
            latency = sum(float(r["latency_ms"]) for r in records)
            check(tokens, result.get("comparison_output_tokens", result.get("output_tokens")))
            check(median(float(r["ttft_ms"]) for r in records), result["median_ttft_ms"])
            if task:
                check(latency / tokens, result.get("comparison_ms_per_token", result.get("ms_per_token")))
            else:
                check(latency, result["total_timed_ms"])
                check(tokens * 1000 / latency, result["tokens_per_second"])
            if task in (7, 8):
                wall = (max(int(r["end_offset_ns"]) for r in records) -
                        min(int(r["start_offset_ns"]) for r in records)) / 1e9
                check(wall, result["wall_seconds"])
                check(tokens / wall, result["tokens_per_second"])
            if task in (5, 6):
                reference = groups[name.replace(f"rtt-{result['added_rtt_ms']}ms", "rtt-0ms")]
                digests = {r["request_id"]: r["output_digest"] for r in reference}
                assert all(r["output_digest"] == digests[r["request_id"]] for r in records)
            total += len(records)
        print(f"{folder.name}: {count} conditions verified")
    assert total == 4080
    print("Verified 4,080 request observations.")


if __name__ == "__main__":
    main()
