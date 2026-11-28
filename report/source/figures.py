"""Generate the paper figures from a checkout of trizomx/specedge."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib import font_manager

parser = argparse.ArgumentParser()
parser.add_argument("repository", type=Path)
args = parser.parse_args()
out = Path(__file__).resolve().parent / "figures"
out.mkdir(exist_ok=True)
colors = ["0.08", "0.30", "0.12", "0.40"]
markers = ["o", "s", "^", "D"]
styles = ["-", "--", "-.", ":"]
plt.rcParams.update({"font.family": "DejaVu Serif", "axes.titlesize": 9, "axes.titlepad": 3, "axes.linewidth": .65, "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.labelsize": 8.5, "legend.fontsize": 8})
def rows(task):
    with next((args.repository / "experiments").glob(f"{task:02}-*/summary.csv")).open() as f:
        return list(csv.DictReader(f))

def export(fig, name):
    fig.savefig(out / f"{name}{suffix}.pdf")
    plt.close(fig)

for zh in (False, True):
    suffix = "-zh" if zh else ""
    def tr(en, cn):
        return cn if zh else en
    if zh:
        for family in ("Heiti SC", "Noto Sans CJK SC", "PingFang SC"):
            if family in font_manager.get_font_names():
                plt.rcParams["font.family"] = family
                break
        else:
            raise RuntimeError("Install a Simplified Chinese font for Chinese figures.")
    fig, ax = plt.subplots(figsize=(3.4, 1.68))
    fig.subplots_adjust(left=.015, right=.985, bottom=.03, top=.97)
    ax.axis("off")
    for i, (title, left, right, link) in enumerate([
        (tr("One process on A100", "A100 同进程"), tr("Draft","草稿"), tr("Verifier","验证"), tr("direct call","直接调用")),
        (tr("Two processes on A100","A100 同卡双进程"),tr("Draft","草稿"),tr("Verifier","验证"),"gRPC"),
        (tr("Two GPU hosts","两台 GPU 主机"),"RTX 5060","A100","WAN gRPC")]):
        y=.78-i*.335
        ax.text(.02,y+.125,title,weight="bold",size=9)
        for x,label,c in ((.02,left,colors[0]),(.66,right,colors[2])):
            ax.add_patch(Rectangle((x,y-.09),.32,.16,edgecolor=c,facecolor="white"))
            ax.text(x+.16,y-.01,label,ha="center",va="center",color=c)
        ax.annotate("",(.65,y-.02),(.35,y-.02),arrowprops={"arrowstyle":"<->","color":"0.35"})
        ax.text(.50,y+.025,link,ha="center",size=7.6)
    export(fig,"placement")
    def panels():
        fig, axes=plt.subplots(1,2,figsize=(6.85,2.02))
        fig.subplots_adjust(left=.095,right=.98,top=.72,bottom=.22,wspace=.36)
        for ax in axes:
            ax.grid(axis="y",alpha=.23)
            ax.set_axisbelow(True)
        return fig,axes
    def series(ax, x, y, i, label):
        return ax.plot(x,y,color=colors[i],marker=markers[i],linestyle=styles[i],ms=4.2,lw=1.15,markerfacecolor=("white" if i % 2 else colors[i]),markeredgewidth=.85,label=label)[0]
    def legend(fig, handles):
        fig.legend(handles=handles,loc="upper center",ncol=len(handles),frameon=False)
    depth=tr("Tree depth","候选树深度")
    cost=tr("Request time (ms/token)","请求用时 (ms/token)")
    fig, axes=panels()
    for task,ax,title in zip((1,2),axes,(tr("(a) In-process","(a) 进程内"),tr("(b) Loopback gRPC","(b) 同卡 gRPC"))):
        handles=[]
        for i,model in enumerate(("0.6B","1.7B")):
            group=sorted((r for r in rows(task) if r["draft_model"]==model),key=lambda r:int(r["depth"]))
            handles.append(series(ax,[int(r["depth"]) for r in group],[float(r["ms_per_token"]) for r in group],i,model))
        ax.set(title=title,xlabel=depth,xticks=range(2,8),ylim=(26,58),ylabel=cost)
    legend(fig,handles)
    export(fig,"depth")
    fig, axes=panels()
    for ax,key,label,title in zip(axes,("comparison_ms_per_token","median_ttft_ms"),(cost,"TTFT (ms)"),
                                  (tr("(a) Request time","(a) 请求用时"),tr("(b) Median first output","(b) 首批输出中位时间"))):
        handles=[]
        for i,delay in enumerate((0,20,50,100)):
            group=sorted((r for r in rows(6) if int(r["added_rtt_ms"])==delay),key=lambda r:int(r["depth"]))
            handles.append(series(ax,[int(r["depth"]) for r in group],[float(r[key]) for r in group],i,f"+{delay} ms"))
        ax.set(title=title,xlabel=depth,xticks=range(2,8),ylabel=label)
    legend(fig,handles)
    export(fig,"rtt")
    fig,axes=panels()
    data=sorted(rows(5),key=lambda r:int(r["added_rtt_ms"]))
    x=[int(r["added_rtt_ms"]) for r in data]
    handles=[]
    for ax,i,key,label in [(axes[0],0,"comparison_ms_per_token",tr("Request","请求")),
                            (axes[1],1,"mean_client_wait_ms",tr("Client wait","客户端等待")),
                            (axes[1],2,"mean_server_inference_ms",tr("Verifier elapsed","验证端计时"))]:
        handles.append(series(ax,x,[float(r[key]) for r in data],i,label))
    for ax in axes:
        ax.set_xlabel(tr("Added RTT (ms)","额外 RTT (ms)"))
    axes[0].set(title=tr("(a) End-to-end","(a) 端到端"),ylabel=cost)
    axes[1].set(title=tr("(b) Ordinary rounds","(b) 普通验证轮"),ylabel=tr("Time (ms/round)","时间 (ms/轮)"))
    legend(fig,handles)
    export(fig,"stages")

    # Logical order only. Widths are illustrative, independent of measured timers.
    fig, ax = plt.subplots(figsize=(3.45, 1.62))
    fig.subplots_adjust(left=.02, right=.98, top=.96, bottom=.04)
    ax.set(xlim=(0, 10), ylim=(0, 3.2))
    ax.axis("off")
    def block(x0, x1, y, label, color):
        ax.add_patch(Rectangle((x0, y), x1-x0, .43, facecolor="white", edgecolor=color))
        ax.text((x0+x1)/2, y+.215, label, ha="center", va="center", fontsize=8, color=color)
    ax.text(0, 2.94, tr("Draft client","草稿客户端"), weight="bold")
    block(.05, 2.05, 2.30, tr("Draft","常规起草"), colors[0])
    block(2.22, 6.45, 2.30, tr("Optional proactive draft","可选的提前起草"), colors[0])
    block(7.95, 9.93, 2.30, tr("Commit","确认输出"), colors[0])
    for x in (2.12, 7.85):
        ax.plot([x,x],[.84,2.22], ls=":", lw=.9, color=".45")
    ax.text(0, 1.80, tr("RPC path","验证路径"), weight="bold")
    block(2.20, 3.55, 1.23, "ΔRTT/2", colors[1])
    block(3.64, 6.36, 1.23, tr("14B verify","14B 验证"), colors[2])
    block(6.45, 7.78, 1.23, "ΔRTT/2", colors[1])
    ax.annotate("", (7.85,.80), (2.12,.80), arrowprops={"arrowstyle":"<->","color":".3"})
    ax.text(4.98,.50,tr("RPC launch to result retrieval","启动 RPC 至客户端取回结果"),ha="center",fontsize=8)
    ax.text(.02,.10,tr("Time →   schematic, not to scale","时间 →   示意图，非实测比例"),fontsize=7.5)
    export(fig,"round")

    # Both endpoints use the common clock of the two workers' drafting host.
    with (args.repository / "docs/data/completion.csv").open() as stream:
        ends = list(csv.DictReader(stream))
    fig, ax = plt.subplots(figsize=(3.4, 1.38))
    fig.subplots_adjust(left=.30, right=.94, bottom=.30, top=.96)
    for y, task in enumerate((7, 8)):
        for mode, marker in (("fixed", "s"), ("shared", "o")):
            times = [float(r["finish_seconds"]) for r in ends
                     if int(r["task"]) == task and r["mode"] == mode]
            assert len(times) == 2
            gap = max(times) - min(times)
            ax.plot(gap, y, marker=marker, ms=5, color="black",
                    markerfacecolor="white" if mode == "fixed" else "black")
            ax.text(gap, y+.19, f"{gap:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set(yticks=(0,1), yticklabels=("5060 + A100","A100"), ylim=(-.4,1.62),
           xticks=range(5), xlim=(0,4.6), xlabel=tr("Client finish gap (s)","客户端完工时间差 (s)"))
    ax.grid(axis="x",color=".86",linewidth=.5)
    ax.set_axisbelow(True)
    export(fig,"finish-gap")
