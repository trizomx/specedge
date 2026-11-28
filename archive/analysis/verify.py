"""Recalculate the archived summary values from public request records."""
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1]
for name, expected in [('a100-final', 37), ('rtx5090-q6', 3)]:
    folder = root / name
    groups = defaultdict(list)
    with (folder / 'requests.csv').open() as f:
        for r in csv.DictReader(f):
            groups[r['condition']].append(r)
    with (folder / 'conditions.csv').open() as f:
        conditions = list(csv.DictReader(f))
    assert len(conditions) == len(groups) == expected
    for summary in conditions:
        requests = groups[summary['condition']]
        assert len(requests) == len({r['request_id'] for r in requests}) == int(summary['requests']) == 60
        tokens = sum(int(r['tokens']) for r in requests)
        seconds = sum(float(r['latency_ms']) for r in requests) / 1000
        assert tokens == int(summary['tokens'])
        for field, value in [('timed_seconds', seconds), ('ms_per_token', seconds * 1000 / tokens),
                             ('tokens_per_second', tokens / seconds),
                             ('median_ttft_ms', median(float(r['ttft_ms']) for r in requests))]:
            assert isclose(value, float(summary[field]), rel_tol=1e-9), (name, field)
        if summary.get('baseline_token_matches'):
            assert sum(int(r['matches_baseline']) for r in requests) == int(summary['baseline_token_matches'])
    print(f'{name}: {expected} conditions, {expected * 60} requests verified.')
