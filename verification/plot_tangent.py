"""Two offline figures from the equal-budget comparison (no solver imports)."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .limit_work import DATA

STAGES = ("plain", "early", "split", "integral", "mixed")
SELECT = ("flat", "secant", "active")
DEVICES = ("circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot")
ARMS = [d+"_"+t for d in DEVICES for t in ("free", "matched")]
LABEL = ["Round cloak", "Round concentrator", "Round rotator",
         "Complex cloak", "Complex concentrator", "Complex rotator"]
TEAL, SKY, GOLD, RED, INK = "#05796f", "#4285b7", "#ce9136", "#b54430", "#1a3040"


def records(name):
    with (DATA/f"tangent_{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def frame(ax, title, grid="x"):
    ax.set_title(title, loc="left", color=INK, pad=12, weight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bac9d3")
    ax.tick_params(length=0, pad=6)
    ax.grid(axis=grid, color="#d5e0e5", lw=.65)
    ax.set_axisbelow(True)


def outcomes(folder, dpi):
    data = records("decisions")
    a = {(r["arm"], r["stage"], r["policy"]): r for r in data}
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.8, 6.6),
                                     gridspec_kw={"width_ratios": [1, 1.23]})
    fig.subplots_adjust(left=.125, right=.98, bottom=.16, top=.84, wspace=.54)
    fig.text(.01, .944, "Where the remaining regret comes from", weight="bold", size=17, color=INK)
    fig.text(.01, .901, "M20, M25 and M30   /   Shared reference within each device and constraint group"
             "   /   Lower is better", size=10, color=INK)
    frame(left, "a   Average over 12 groups")
    methods = [(s, p) for s in STAGES for p in SELECT]
    y = np.arange(15)+.55*(np.arange(15)//3)
    start = np.zeros(15)
    for k, title, color in (("floor", "Menu", SKY), ("pair_floor", "Proposal", GOLD),
                            ("pair_cost", "Final choice", TEAL)):
        x = np.array([np.mean([float(a[n, s, p][k]) for n in ARMS])*1e3 for s, p in methods])
        left.barh(y, x, left=start, height=.75, color=color, label=title)
        start += x
    for v, total in zip(y, start):
        left.text(total+.022*start.max(), v, f"{total:.2f}", va="center", fontsize=8.6, color=INK)
    left.set_yticks(y, [s+"  /  "+p for s, p in methods], fontsize=8.6)
    left.invert_yaxis()
    left.margins(y=.015)
    left.set_xlim(0, 1.18*start.max())
    left.set_xlabel("Excess over best layout in union  (×1000)", labelpad=9)
    left.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.46, -.14),
                handlelength=1., columnspacing=1.2, fontsize=9)

    x = np.array([[float(a[n, s, "active"]["excess"])*1e3 for s in STAGES] for n in ARMS])
    right.set_title("b   Excess by group with active sampling", loc="left", color=INK, pad=12,
                    weight="bold")
    norm = mpl.colors.PowerNorm(gamma=.53, vmin=0, vmax=x.max())
    cmap = mpl.colors.LinearSegmentedColormap.from_list("sea", ["#f1f6f6", "#89bbc0", "#18506e"])
    right.imshow(x, aspect="auto", cmap=cmap, norm=norm)
    for (i, j), val in np.ndenumerate(x):
        right.text(j, i, f"{val:.2f}", ha="center", va="center",
                   weight="bold" if val < 1.e-8 else "normal",
                   color="white" if norm(val) > .71 else INK, size=9.3)
    right.set_xticks(range(5), STAGES)
    right.set_yticks(range(12), [t+"   "+c for t in LABEL for c in ("F", "M")], fontsize=9)
    right.tick_params(length=0, pad=7)
    right.spines[:].set_visible(False)
    for line in np.arange(1.5, 11, 2):
        right.axhline(line, color="white", lw=2.7)
    right.set_xlabel("Excess ×1000     /     F  free     M  matched", labelpad=12)
    fig.savefig(folder/"tangent_outcomes.png", dpi=dpi, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


def transfer(folder, dpi):
    gen, alloc = records("components"), records("allocation")
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.75))
    fig.subplots_adjust(left=.135, right=.97, bottom=.11, top=.84, hspace=.58, wspace=.48)
    fig.text(.02, .947, "From field prediction to the deployed device", size=17,
             weight="bold", color=INK)
    fig.text(.02, .905, "a–b   Equal weight per group or menu     /     c–d   Mixed minus early,"
             " with the same active policy", color=INK)
    ax, bx, cx, dx = axes.flatten()
    frame(ax, "a   Generation loss MAE", "y")
    modes = ["shared", "coarse_only", "mixed_only", "integral", "exact_R6"]
    for k, (m, title, color) in enumerate(zip(modes, ("Shared", "M20 only", "Drift only", "Both", "Full R6"),
                                              (RED, GOLD, SKY, TEAL, INK))):
        vals = [np.mean([float(r["MAE"]) for r in gen if r["model"] == m and r["mesh"] == g])
                for g in ("20", "25", "30")]
        ax.bar(np.arange(3)+(k-2)*.165, np.array(vals)*1.e3, width=.145, label=title, color=color)
    ax.set_xticks(np.arange(3), ["M20", "M25", "M30"])
    ax.set_ylabel("Mean absolute error  (×1000)")
    ax.legend(ncol=3, fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.11),
              handlelength=1., columnspacing=1.5)

    frame(bx, "b   Unmeasured R6 field error")
    for i, policy in enumerate(SELECT):
        x, y = [sum(float(r["unseen_sq"]) for r in alloc
                    if r["allocation"] == policy and r["model"] == m) for m in ("flat", "secant")]
        v = 100*(1-y/x)
        bx.barh(i, v, height=.46, color=TEAL if v > 0 else RED)
        bx.annotate(f"{v:+.1f}%", (v, i), xytext=(-5 if v >= 0 else 5, 0), textcoords="offset points",
                    ha="left" if v < 0 else "right", color="white", weight="bold", va="center")
    bx.axvline(0, color=INK, lw=.8)
    bx.set_yticks(np.arange(3), [p+" queries" for p in SELECT])
    bx.invert_yaxis()
    bx.set_xlabel("Reduction in squared error from projection (%)", labelpad=9)

    d = {(r["arm"], r["stage"], r["mesh"]): float(r["L"])*1.e3 for r in records("metrics")
         if r["policy"] == "active"}
    for k, (ax, arm, name) in enumerate(((cx, "circ_rot", "Round rotator"),
                                         (dx, "comp_cloak", "Complex cloak"))):
        frame(ax, ("c" if k == 0 else "d")+"   "+name, "y")
        ax.axvspan(32.5, 42, fc="#e8f1f5", ec="none", zorder=-3)
        ax.axhline(0, color=INK, lw=.9)
        grids = [20, 25, 30, 35, 40]
        for b, c, marker in (("free", TEAL, "o"), ("matched", RED, "s")):
            n = arm+"_"+b
            delta = [d[n, "mixed", str(m)]-d[n, "early", str(m)] for m in grids]
            ax.plot(grids, delta, marker=marker, lw=2, color=c, label=b.capitalize())
        ax.set_xlim(18, 42)
        ax.set_xticks(grids, ["M"+str(m) for m in grids])
        ax.set_ylabel("Change in loss  (×1000)")
        ax.set_xlabel("Shaded grids held out from design", labelpad=9)
        ax.margins(y=.22)
        ax.legend(frameon=False, ncol=2, fontsize=9, loc="best")
    fig.savefig(folder/"tangent_prediction.png", dpi=dpi, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DATA.parent/"figures")
    p.add_argument("--dpi", type=int, default=190)
    args = p.parse_args()
    mpl.rcParams.update({"font.size": 9.5, "axes.titlesize": 11.2, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.titlepad": 10})
    args.folder.mkdir(parents=True, exist_ok=True)
    outcomes(args.folder, args.dpi)
    transfer(args.folder, args.dpi)
