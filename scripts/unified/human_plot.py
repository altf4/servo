"""Plot the fixed development panels from a completed imitation run."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from assets import check, load, sha


STYLES = {
    "A": ("Baseline", "#586887", "s", "--"),
    "B": ("Separate encoders", "#B75A13", "^", "-."),
    "C": ("Shared encoder", "#00796C", "o", "-"),
}


def plot(root, out):
    lock = sha(root/"lock.json")
    records = []
    for a in STYLES:
        for epoch in range(1,11):
            row = load(root/a/f"epoch-{epoch:02}"/"complete.json")
            check(row["arm"]==a and row["epoch"]==epoch and row["lock"]==lock, "wrong checkpoint")
            d = row["development"]
            policy = d["policy"]
            value = d["value"]["visible"]
            reader = d["reader"]
            check((policy["samples"], value["n"], reader["positions"]) == (12159,3072,1024),
                  "development panel changed")
            records.append(dict(arm=a, epoch=epoch, policy_ce=policy["cross_entropy"],
                                top1=policy["top1_accuracy"], brier=value["brier"],
                                hand_nll=reader["hand_nll"], training_ce=row["policy"]["cross_entropy"],
                                epoch_seconds=row["seconds"], checkpoint_sha256=row["checkpoint"]))
    with (out/"development.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    ink = "#152C3E"
    gray = "#526677"
    fig, axes = plt.subplots(2, 2, figsize=(12,8.3), dpi=160)
    fig.subplots_adjust(left=.082, right=.969, top=.795, bottom=.119, wspace=.25, hspace=.47)
    fig.text(.048,.939,"How the three models learned over ten epochs",
             fontsize=21, weight="bold", color=ink)
    fig.text(.049,.897,"Fixed development samples    /    12,159 actions    ·    3,072 positions    ·    1,024 public histories",
             fontsize=11.3, color=gray)
    handles = [Line2D([],[],color=c,marker=m,linestyle=s,lw=2,label=a+"   "+label,markersize=5.5)
               for a,(label,c,m,s) in STYLES.items()]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.04,.885),ncol=3,
               frameon=False,fontsize=10.6,handlelength=2.6,columnspacing=2.6,labelcolor=ink)
    panels = [
        ("policy_ce","Action cross-entropy","Lower is better"),
        ("top1","Top choice agreement","Higher is better"),
        ("brier","Outcome Brier score","Lower is better"),
        ("hand_nll","Conditional hand loss","Lower is better"),
    ]
    for ax,(key,title,hint) in zip(axes.flat, panels, strict=True):
        for a,(_,color,marker,style) in STYLES.items():
            y = [r[key] for r in records if r["arm"]==a]
            ax.plot(range(1,11),y,color=color,linestyle=style,lw=2.35 if a=="C" else 1.85,
                    marker=marker,markersize=5.5,markeredgecolor="white",markeredgewidth=.7)
        ax.set_title(title,loc="left",fontsize=13.5,color=ink,weight="bold",pad=10)
        ax.set_title(hint,loc="right",fontsize=10,color=gray,pad=10)
        ax.set_xticks(range(1,11))
        ax.set_xlim(.78,10.22)
        ax.margins(y=.12)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if key=="top1":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:.0%}"))
        ax.tick_params(colors=gray,labelsize=9.6,length=0,pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#DEE6EB")
        ax.spines[:].set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color("#C6D1D8")
        if ax in axes[1]:
            ax.set_xlabel("Epoch", color=gray,labelpad=5)
    fig.text(.049,.019,"One training seed. Outcome scores precede calibration. Hand loss assumes the deck is known.",
             color=gray,fontsize=10)
    fig.savefig(out/"development.png",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    study=parser.parse_args().study
    plot(study/"imitation",study)
