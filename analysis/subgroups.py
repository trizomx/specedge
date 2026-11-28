"""Descriptive strata and client completion times from archived request records."""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def requests(task, condition):
    path = next(EXPERIMENTS.glob(f"{task:02}-*/requests.csv"))
    with path.open() as stream:
        return [r for r in csv.DictReader(stream) if r["condition"] == condition]


def category_rows():
    manifest = json.loads((EXPERIMENTS / "requests-selected.json").read_text())
    categories = {str(r["req_idx"]): r["category"] for r in manifest}
    for task, condition in [(0, "baseline"), (1, "0.6B-depth-4"), (3, "included")]:
        groups = defaultdict(list)
        rows = requests(task, condition)
        assert len(rows) == len(categories) and {r["request_id"] for r in rows} == categories.keys()
        for r in rows:
            groups[categories[r["request_id"]]].append(r)
        for category, group in sorted(groups.items()):
            tokens = sum(int(r["tokens"]) for r in group)
            latency = sum(float(r["latency_ms"]) for r in group)
            yield dict(task=task, condition=condition, category=category, requests=len(group),
                       tokens=tokens, ms_per_token=latency / tokens)


def completion_rows():
    for task in (7, 8):
        for mode in ("fixed", "shared"):
            rows = requests(task, mode)
            for client in ("0", "1"):
                group = [r for r in rows if r["client"] == client]
                yield dict(task=task, mode=mode, client=client, requests=len(group),
                           tokens=sum(int(r["tokens"]) for r in group),
                           finish_seconds=max(int(r["end_offset_ns"]) for r in group) / 1e9)


if __name__ == "__main__":
    output = ROOT / "docs" / "data"
    output.mkdir(exist_ok=True)
    for name, rows in [("category", list(category_rows())), ("completion", list(completion_rows()))]:
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
