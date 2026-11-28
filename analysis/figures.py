"""Render the study figures from the published condition summaries."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from subgroups import category_rows

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs" / "figures"
DEST.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                     "svg.hashsalt": "specedge-a100", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left"})
COLORS = ["#18557c", "#b04b29", "#34735a", "#704485"]


def rows(task):
    path = next((ROOT / "experiments").glob(f"{task:02}-*/summary.csv"))
    with path.open() as stream:
        return list(csv.DictReader(stream))


def finish(fig, name):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=0.45, alpha=0.35)
    fig.savefig(DEST / f"{name}.svg", metadata={"Date": None}, bbox_inches="tight")
    plt.close(fig)


def series(ax, data, x, y, label, index):
    ax.plot([float(r[x]) for r in data], [float(r[y]) for r in data],
            color=COLORS[index], marker=["o", "s", "^", "D"][index],
            linestyle=["-", "--", "-.", ":"][index], label=label, markersize=5)


fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True, layout="constrained")
for ax, task, title in zip(axes, [1, 2], ["a   In-process", "b   Loopback gRPC"]):
    for i, model in enumerate(["0.6B", "1.7B"]):
        series(ax, [r for r in rows(task) if r["draft_model"] == model],
               "depth", "ms_per_token", model, i)
    ax.set(title=title, xlabel="Tree depth", xticks=range(2, 8))
    ax.legend(frameon=False)
axes[0].set_ylabel("Request time (ms/token)")
finish(fig, "topology-depth")

fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), layout="constrained")
for ax, task, field, title in zip(axes, [3, 4], ["proactive", "tree_depth"],
                                  ["a   Proactive drafting (depth 4)", "b   Tree depth (included)"]):
    data = rows(task)
    vals = [float(r["comparison_ms_per_token"]) for r in data]
    bars = ax.bar([r[field] for r in data], vals, color=COLORS[:len(vals)], width=0.58)
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set(title=title, ylim=(0, 80), ylabel="Request time (ms/token)")
finish(fig, "wan")

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), layout="constrained")
series(axes[0], rows(5), "added_rtt_ms", "comparison_ms_per_token", "Depth 4", 0)
axes[0].set(title="a   Fixed depth 4", xlabel="Added RTT (ms)", ylabel="Request time (ms/token)")
for i, delay in enumerate([0, 20, 50, 100]):
    series(axes[1], [r for r in rows(6) if int(r["added_rtt_ms"]) == delay],
           "depth", "comparison_ms_per_token", f"{delay} ms", i)
axes[1].set(title="b   Tree depth by added RTT", xlabel="Tree depth", ylabel="Request time (ms/token)", xticks=range(2, 8))
axes[1].legend(frameon=False, ncol=2, fontsize=9)
finish(fig, "rtt-depth")

fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), layout="constrained")
for i, (ax, field, label) in enumerate(zip(axes, ["tokens_per_second", "median_ttft_ms"],
                                          ["Batch throughput (token/s)", "Median TTFT (ms)"])):
    for j, (task, title) in enumerate([(7, "RTX 5060 + A100"), (8, "A100 only")]):
        data = rows(task)
        ax.bar([n + (j - 0.5) * 0.36 for n in range(3)], [float(r[field]) for r in data],
               width=0.36, color=COLORS[j], label=title)
    ax.set(xticks=range(3), xticklabels=["Single", "Fixed", "Shared"], ylabel=label,
           title=["a   Total throughput", "b   First-token latency"][i])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
axes[0].legend(frameon=False, fontsize=8)
finish(fig, "concurrency")


# Separate panels keep the greedy reference and sampling runs identifiable.
categories = list(category_rows())
fig, axes = plt.subplots(1, 3, sharey=True, sharex=True, figsize=(9.8, 5.1), layout="constrained")
for ax, task, title in zip(axes, [0, 1, 3], ["a   Greedy reference", "b   In-process, 0.6B", "c   WAN, included"]):
    data = [r for r in categories if r["task"] == task]
    labels = [f"{r['category']}  (n={r['requests']})" for r in data]
    ax.scatter([r["ms_per_token"] for r in data], range(len(data)), color=COLORS[0], s=24)
    ax.set(title=title, xlabel="Time (ms/token)", yticks=range(len(data)), yticklabels=labels,
           xlim=(15, 85))
axes[0].invert_yaxis()
finish(fig, "category")
