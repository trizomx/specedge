"""Plot the historical measurements using the two published condition tables."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "specedge-history",
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
def read(name):
    with (ROOT / name / "conditions.csv").open() as stream:
        return list(csv.DictReader(stream))

def save(fig, name):
    for ax in fig.axes:
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    fig.savefig(ROOT / "figures" / name, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)

rows = read("a100-final")
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
for ax, topology, title in zip(axes, ("inprocess", "grpc"), ("a   In-process", "b   Loopback gRPC")):
    for model, color, marker in [("0.6B", "#226080", "o"), ("1.7B", "#ac4c2a", "s")]:
        data = sorted((r for r in rows if r["topology"] == topology and r["draft"] == model),
                      key=lambda r: int(r["depth"]))
        ax.plot([int(r["depth"]) for r in data], [float(r["ms_per_token"]) for r in data],
                color=color, marker=marker, label=model)
    ax.set(title=title, xlabel="Tree depth", xticks=range(2, 8), ylim=(20, 60))
    ax.legend(frameon=False)
axes[0].set_ylabel("Request time (ms/token)")
rtt = [r for r in rows if r["added_rtt_ms"]]
axes[2].plot([int(r["added_rtt_ms"]) for r in rtt], [float(r["ms_per_token"]) for r in rtt],
             color="#34735a", marker="o")
axes[2].set(title="c   Fixed depth 4, 1.7B", xlabel="Added RTT (ms)", ylabel="Request time (ms/token)")
save(fig, "a100-greedy.svg")

rows = read("rtx5090-q6")
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), layout="constrained")
for ax, field, title, unit in zip(axes, ["tokens_per_second", "median_ttft_ms"],
                                ["a   Generation rate", "b   First-token latency"],
                                ["Output token/s", "Median TTFT (ms)"]):
    vals = [float(r[field]) for r in rows]
    bars = ax.bar(["Target only", "Colocated", "Remote draft"], vals, color=["#226080", "#ac4c2a", "#34735a"])
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set(title=title, ylabel=unit, ylim=(0, max(vals)*1.2))
save(fig, "q6-deployment.svg")
