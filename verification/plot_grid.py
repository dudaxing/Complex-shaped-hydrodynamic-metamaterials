"""Replot the cross-grid evaluation from the two result summaries."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .collect_grid import read
from .grid_panel import NAMES
from .neighbor_fields import DATA

OUT = DATA.parent/"figures"
DEVICES = ("Circular cloak", "Circular concentrator", "Circular rotator",
           "Complex cloak", "Complex concentrator", "Complex rotator")
TAGS = ("Original", "Minimax regret")
COLORS = ("#aa5225", "#006c79")
INK = "#142d42"


def setup():
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "axes.titlecolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.spines.left": False, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.edgecolor": "#c4d1d4",
                         "axes.axisbelow": True, "axes.titleweight": "bold"})


def decisions(document, validation):
    arm = document["cases"]
    test = validation["cases"]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 6), sharey=True)
    fig.subplots_adjust(top=.735, bottom=.14, wspace=.16, left=.205, right=.97)
    fig.text(.02, .935, "Two M20 observations per design", size=16, weight="bold")
    fig.text(.02, .883, "Worst regret uses all seven candidates on M20, M25 and M30.  "
             "M35 evaluates only the two selected designs.", color="#486276")
    y = np.arange(len(NAMES))
    for col, (title, ax) in enumerate(zip(("Worst regret", "M30 loss", "M35 loss"), axes)):
        vals = []
        for method in ("legacy", "robust"):
            def score(n):
                v = arm[n]["decisions"][method]
                if col == 0:
                    return v["R"]
                if col == 1:
                    return arm[n]["loss"][2][v["selected"]]
                return test[n][method]["metrics"]["L"]
            vals.append(1000*np.array([score(n) for n in NAMES]))
        if col:
            shift = vals[1]-vals[0]
            bound = max(.1, np.max(abs(shift))*1.4)
            ax.axvline(0, color="#99aab4", lw=.9)
            for i, v in enumerate(shift):
                ax.barh(i, v, height=.44, color=COLORS[int(v <= 0)])
                ax.text(v+np.sign(v)*bound*.04, i, f"{v:+.2f}" if v else "=",
                        va="center", ha="left" if v > 0 else "right" if v < 0 else "center",
                        fontsize=8.5, bbox=dict(facecolor="white", alpha=.9, pad=.3, edgecolor="none"))
            ax.set_xlim(-bound, bound)
            ax.set_xlabel("Change × 1000")
        else:
            ax.hlines(y, vals[0], vals[1], color="#abc1ce", lw=1.4)
            for a, (v, c, tag) in enumerate(zip(vals, COLORS, TAGS)):
                ax.scatter(v, y, s=48 if not a else 26, facecolors=c if a else "none",
                           edgecolors=c, linewidth=1.35, zorder=3, label=tag)
            ax.set_xlabel("Regret × 1000")
            ax.set_yticks(y, [f"{n}   {b}" for n in DEVICES for b in ("F", "M")])
            ax.set_ylim(11.55, -.55)
        ax.set_title(title, loc="left", pad=11)
        ax.tick_params(length=0)
        for pos in np.arange(1.5, 11, 2):
            ax.axhline(pos, color="#d8e1e6", lw=.8)
    axes[0].legend(loc="upper left", bbox_to_anchor=(-.08, 1.225), ncol=2,
                   frameon=False, borderaxespad=0., handletextpad=.15, columnspacing=.65, fontsize=8)
    fig.text(.02, .025, "F  Free map     M  Matched map       •       Changes are minimax regret minus original.  Negative is better.  =  Same layout.",
             color="#486276", fontsize=9)
    fig.savefig(OUT/"grid_decisions.png", dpi=185)
    plt.close(fig)


def accuracy(summary):
    methods = ("carry", "trace", "common", "raw", "local", "world")
    labels = ("Reuse M20", "Gain drift", "Field drift", "Raw R6", "Local R6 + anchor", "World R6 + anchor")
    fig, ax = plt.subplots(1, 3, figsize=(11.4, 4.65))
    fig.subplots_adjust(left=.165, right=.98, top=.73, bottom=.14, wspace=.16)
    fig.text(.025, .91, "Transferring predictions across Stokes grids", size=16, weight="bold")
    fig.text(.025, .85, "Errors and ranking use 72 non-anchor candidates.   "
             "Reversals use all 252 within-menu pairs.", color="#486276")
    p = summary["predictions"]
    y = np.arange(len(methods))
    for col, (title, a) in enumerate(zip(("Loss MAE × 1000", "Pair accuracy (%)", "Reversals correct (%)"), ax)):
        for n, grid in enumerate(("25", "30")):
            values = []
            for key in methods:
                e = p[key]["metrics"][grid]
                r = p[key]["transitions"]["20-"+grid]
                values.append((e["abs_L"]*1000, e["pairs"]*100,
                               100*r["sign_correct_both"]/r["reversals"] if r["reversals"] else np.nan)[col])
            v = np.array(values)
            offset = y+(n-.5)*.36
            bars = a.barh(offset, v, color=("#86b6bf", "#12546e")[n], height=.32, label="M"+grid)
            a.bar_label(bars, labels=[f"{x:.2f}" if not col else f"{x:.1f}" for x in v],
                        padding=2, fontsize=8)
            a.set_title(title, loc="left", pad=10)
        a.set_yticks(y, labels if not col else [""]*len(y))
        a.tick_params(length=0)
        a.set_ylim(len(labels)-.45, -.55)
        a.set_xlim(0., 115. if col else 1.18*a.get_xlim()[1])
        a.grid(axis="x", color="#dce4eb", linewidth=.6)
    ax[2].legend(loc="upper right", bbox_to_anchor=(1., 1.3), ncol=2, frameon=False)
    fig.text(.025, .025, "A reversal counts only if both the M20 order and the finer-grid order are predicted correctly.",
             fontsize=9, color="#486276")
    fig.savefig(OUT/"grid_prediction.png", dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    setup()
    stats = read(DATA/"grid_statistics.json")
    accuracy(stats["summary"])
    decisions(stats, read(DATA/"grid_holdout.json"))
