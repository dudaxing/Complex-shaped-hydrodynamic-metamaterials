"""Plot paired changes, discrete trade-offs and holdout evidence from the archived tables."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .bridge_analysis import ORDER, ARMS, VARIANTS, EPS, records

DEST = Path(__file__).resolve().parent/"figures"
INK, MUTED, GRID = "#142d40", "#536a7e", "#dfe7e9"
COL = dict(bridge="#007f77", plain="#bb5b2c", zero="#6255aa", inc=INK, alt=MUTED, repair=MUTED)
LABEL = dict(bridge="Compensation + pairs", plain="Ordinary search", zero="Zero during search")
NAMES = ("Complex concentrator", "Circular cloak", "Complex cloak", "Circular concentrator",
         "Circular rotator", "Complex rotator")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.labelcolor": INK, "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED})


def finish(fig, name):
    DEST.mkdir(exist_ok=True)
    fig.savefig(DEST/("bridge_"+name+".png"), dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def title(fig, main, sub):
    fig.text(.065, .957, main, weight="bold", size=18, va="top")
    fig.text(.065, .908, sub, color=MUTED, size=11, va="top")


def panel():
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    title(fig, "Matched nominal and worst-case trade-offs",
          "Controls and frozen nominations. A positive coordinate means lower loss than the incumbent.")
    data = [q for q in records("profiles") if q["stage"] == "panel" and q["arm"] == "union"]
    for d, name, ax in zip(ORDER, NAMES, axes.flat, strict=True):
        rows = [r for r in data if r["device"] == d]
        h = next(x for x in rows if x["variant"] == "inc")
        for q in rows:
            v = q["variant"]
            x, y = [100*(1-float(q[k])/float(h[k])) for k in ("N", "W")]
            shade = COL[v.split("_")[0]]
            marker = "s" if v in VARIANTS[:3] else "^" if v.endswith("trial") else "o"
            ax.scatter(x, y, marker=marker, s=58, facecolors=shade if int(q["feasible"]) else "white",
                       edgecolors=shade, linewidths=1.5, zorder=3)
            if int(q["chosen"]):
                ax.scatter(x, y, s=165, facecolors="none", edgecolors=INK, lw=.9, zorder=4)
        ax.margins(.17)
        ax.axvline(0, color=MUTED, lw=.75)
        ax.axhline(0, color=MUTED, lw=.75)
        ax.set_axisbelow(True)
        ax.grid(color=GRID, lw=.5)
        ax.set_title(name, loc="left", pad=10)
    for ax in axes[-1]:
        ax.set_xlabel("Nominal improvement (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Worst-case improvement (%)")
    marks = [Line2D([], [], marker="o", color=COL[a], label=LABEL[a], ls="") for a in ARMS]
    marks += [Line2D([], [], marker=m, color=INK, label=t, ls="") for m, t in (
        ("s", "Controls"), ("^", "Trial"), ("o", "Refinement"))]
    fig.legend(handles=marks, ncol=6, loc="lower center", bbox_to_anchor=(.5, .064), frameon=False)
    fig.text(.5, .038, "Filled = feasible at 0.10 μm/s     •     Outer ring = pooled choice     •     "
             "Coincident markers can overlap", ha="center", color=MUTED)
    fig.subplots_adjust(top=.81, bottom=.2, left=.075, right=.97, wspace=.29, hspace=.37)
    finish(fig, "front")


def decisions():
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.8))
    title(fig, "How much tolerance changes the decision",
          "Best feasible score within each frozen five-layout pool. The dashed line marks the design allowance.")
    data = [q for q in records("sensitivity") if q["stage"] == "panel" and q["kind"] == "break"]
    for d, name, ax in zip(ORDER, NAMES, axes.flat, strict=True):
        for a, style in zip(ARMS, ("-", "--", ":"), strict=True):
            rows = [r for r in data if r["device"] == d and r["arm"] == a and float(r["eps"]) < .3]
            x, y = zip(*[(float(r["eps"]), 100*(1-float(r["score"])/(1+.30+.45+.50+.19+.24+.25))) for r in rows])
            ax.step([*x, .3], [*y, y[-1]], where="post", lw=2.4, color=COL[a], ls=style)
        ax.set_title(name, loc="left", pad=10)
        ax.set_axisbelow(True)
        ax.grid(color=GRID, lw=.55)
        ax.axvline(EPS, color=MUTED, ls="--", lw=1)
        ax.set_xlim(-.005, .30)
        ax.set_xticks([0., .05, .10, .15, .20, .25, .30])
        ax.tick_params(axis="x", labelsize=9)
        ax.margins(y=.18)
    for ax in axes[-1]:
        ax.set_xlabel("Allowance (μm/s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Score improvement (%)")
    fig.legend(handles=[Line2D([], [], color=COL[a], label=LABEL[a], ls=style, lw=2.3)
                        for a, style in zip(ARMS, ("-", "--", ":"), strict=True)], ncol=3,
               loc="lower center", bbox_to_anchor=(.5, .034), frameon=False)
    fig.subplots_adjust(top=.81, bottom=.17, left=.085, right=.97, wspace=.29, hspace=.36)
    finish(fig, "threshold")


def challenge():
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 6.1))
    title(fig, "Unseen in-plane field at 1,600 μm depth",
          "Compound growth, full height. Each delta compares a design with its own device incumbent.")
    data = [q for q in records("held") if q["variant"] != "inc"]
    for metric, name, ax in zip(("L", "F"), ("Combined loss", "Functional error"), axes, strict=True):
        rows = [q for q in data if q["metric"] == metric]
        x, y = np.array([(float(r["est_delta"]), float(r["delta"])) for r in rows]).T
        lo, hi = min(x.min(), y.min(), 0.), max(x.max(), y.max(), EPS)
        for m, shade, marker in (("30", COL["plain"], "o"), ("40", COL["bridge"], "^")):
            take = np.array([r["mesh"] == m for r in rows])
            ax.scatter(x[take], y[take], marker=marker, s=28, color=shade, alpha=.7, label="M"+m, zorder=3)
        ax.plot([lo, hi], [lo, hi], lw=1., color=INK)
        ax.axhline(EPS, lw=1., ls="--", color=MUTED)
        ax.axvline(EPS, lw=1., ls="--", color=MUTED)
        ax.grid(color=GRID, lw=.55)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(name, loc="left", pad=10)
        ax.set_xlabel("R6 predicted change (μm/s)")
        ax.set_ylabel("MAC change (μm/s)")
        ax.legend(frameon=False, loc="upper left")
    fig.text(.5, .045, "Diagonal = perfect agreement     •     Dashed lines = 0.10 μm/s     •     "
             "Labels can share a layout", ha="center", color=MUTED)
    fig.subplots_adjust(top=.79, bottom=.17, left=.08, right=.97, wspace=.27)
    finish(fig, "held")


if __name__ == "__main__":
    panel()
    decisions()
    challenge()
