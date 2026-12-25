"""Render the archived blinded benchmark. No solver or decision computation."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
INK = "#172C43"
MUTED = "#506A7D"
THEME = {
    "random": ("#7C8895", "Random, exact mean", ":", "o"),
    "cycle": ("#4581B5", "Round robin", "--", "s"),
    "raw": ("#CE6234", "Max raw / upper", "-", "^"),
    "point": ("#875D9D", "No reserve", "-.", "D"),
    "decision": ("#00786B", "Decision priority", "-", "o"),
}


def read(name):
    with (ROOT/"data"/f"active_bench_{name}.csv").open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def budget(ax, table, column, ylabel, ticks):
    for method,(color,_,style,marker) in THEME.items():
        group = [q for q in table if q["method"]==method and q["panel"]=="fixed"]
        values = [float(q[column]) for q in group]
        if column=="hit":
            values = [6-v for v in values]
        if method=="raw":
            alt = [float(q[column]) for q in table if q["method"]=="bound" and q["panel"]=="fixed"]
            if column=="hit":
                alt = [6-v for v in alt]
            np.testing.assert_allclose(alt,values)
        ax.plot([int(q["queries"]) for q in group], values, color=color, lw=2.1 if method=="decision" else 1.7,
                ls=style, marker=marker, ms=4.0 if method=="decision" else 6.0, markeredgewidth=1.3,
                markerfacecolor=color if method=="decision" else "white")
    ax.set_xticks(np.arange(0,13,2))
    ax.set_yticks(ticks)
    ax.set_xlabel("Layout–scenario pairs checked per device")
    ax.set_ylabel(ylabel)
    ax.set_xlim(-.3,12.3)
    ax.set_ylim(-.045*ticks[-1],1.08*ticks[-1])


def draw():
    plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","axes.titleweight":"bold",
                         "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#C9D3DE",
                         "axes.labelcolor":INK,"text.color":INK,"ytick.color":MUTED,"xtick.color":MUTED})
    table = read("curve")
    sweep = read("sweep")
    fig,axes = plt.subplots(2,2,figsize=(12.6,8.7))
    fig.text(.075,.967,"Recovering decisions under a fixed verification budget",fontsize=17,
             fontweight="bold",va="top")
    fig.text(.075,.919,"Six devices, 34 distinct proposals. Each query checks both grids. Panels a–c use 0.10 μm/s.",
             color=MUTED,fontsize=11)
    for ax,title in zip(axes.flat,("a   Wrong first choices", "b   Error in the Pareto set",
                                   "c   Feasible layouts rejected","d   One query per device at different tolerances"),
                        strict=True):
        ax.set_title(title,loc="left",pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#E1E7EC",lw=.75)
    budget(axes[0,0],table,"hit","Devices",np.arange(0,2.1,.5))
    budget(axes[0,1],table,"error","Symmetric difference (count)",np.arange(0,11,2))
    budget(axes[1,0],table,"fn","Layouts",np.arange(0,9,2))
    ax = axes[1,1]
    eps = list(dict.fromkeys(x["eps"] for x in sweep))
    x = np.arange(len(eps))
    for index,method in enumerate(("raw","point","decision")):
        y = [sum(1-int(q["hit"]) for q in sweep if q["eps"]==e and q["queries"]=="1"
                 and q["method"]==method) for e in eps]
        ax.bar(x+.24*(index-1),y,width=.215,color=THEME[method][0])
    ax.set_xticks(x,["0" if float(e)==0 else f"{float(e):g}" for e in eps])
    ax.set_xlim(-.55,len(eps)-.45)
    ax.set_yticks(np.arange(0,3))
    ax.set_ylabel("Wrong first choices")
    ax.set_xlabel("Equivalent-velocity limit (μm/s)")
    handles = [Line2D([],[],color=color,label=label,ls=style,marker=marker,ms=5,lw=2,
                      markerfacecolor=color if method=="decision" else "white")
               for method,(color,label,style,marker) in THEME.items()]
    fig.legend(handles=handles,ncol=5,loc="lower center",bbox_to_anchor=(.51,.057),frameon=False)
    fig.text(.51,.032,"Full-information reference covers 20 scenarios per grid. Overlapping curves share values. "
             "Orange bars in d use raw priority.",ha="center",color=MUTED,fontsize=9.5)
    fig.subplots_adjust(left=.075,right=.97,bottom=.18,top=.843,wspace=.19,hspace=.45)
    dest = ROOT/"figures"/"active_bench.png"
    dest.parent.mkdir(exist_ok=True)
    fig.savefig(dest,facecolor="white",dpi=170,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw()
