"""Plot paired changes, discrete trade-offs and holdout evidence from the archived tables."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .reserve_analysis import ORDER, ARMS, VARIANTS, EPS, records

DEST = Path(__file__).resolve().parent/"figures"
INK, MUTED, GRID = "#142d40", "#536a7e", "#dfe7e9"
COL = dict(adaptive="#007f77", strict="#bb5b2c", tangent="#6255aa", inc=INK, elite=MUTED, buffer=MUTED)
LABEL = dict(adaptive="Adaptive reserve", strict="Strict generation", tangent="Tangent ranking")
NAMES = ("Complex concentrator", "Circular cloak", "Complex cloak", "Circular concentrator",
         "Circular rotator", "Complex rotator")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.labelcolor": INK, "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED})


def finish(fig, name):
    DEST.mkdir(exist_ok=True)
    fig.savefig(DEST/("reserve_"+name+".png"), dpi=175, bbox_inches="tight", facecolor="white")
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
            ax.scatter(x, y, marker=marker, s=58, facecolors=shade if int(q["guarded"]) else "white",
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
    fig.text(.5, .038, "Filled = passes reserved limits     •     Outer ring = pooled choice     •     "
             "Coincident markers can overlap", ha="center", color=MUTED)
    fig.subplots_adjust(top=.81, bottom=.2, left=.075, right=.97, wspace=.29, hspace=.37)
    finish(fig, "front")


def safety():
    fig, axes = plt.subplots(1, 2, figsize=(12.7, 6.6))
    title(fig, "Allowance left after historical transfer error",
          "Generation and post-solve budgets are measured against the same device incumbent.")
    data = records("calibration")
    for ax, key, desc in zip(axes, ("L","F"), ("Combined loss", "Functional error"), strict=True):
        y = np.arange(len(ORDER))[::-1]
        q = [next(r for r in data if r["device"] == d and r["metric"] == key) for d in ORDER]
        g, p = [[float(r[k]) for r in q] for k in ("train_budget","post_budget")]
        ax.barh(y+.16, g, height=.29, color=COL["adaptive"], label="Before MAC")
        ax.barh(y-.16, p, height=.29, color=COL["tangent"], label="After training MAC")
        ax.axvline(0, color=INK, lw=.9)
        ax.axvline(EPS, color=MUTED, ls="--")
        ax.set_yticks(y, NAMES if key == "L" else [""]*6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.6)
        ax.set_xlim(-.36,.13)
        ax.set_title(desc, loc="left", pad=11)
        ax.set_xlabel("Available equivalent velocity (μm/s)")
    fig.subplots_adjust(left=.19, right=.96, top=.785, bottom=.21, wspace=.12)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="lower center", frameon=False,
               bbox_to_anchor=(.54,.07))
    fig.text(.54, .035, "Negative values require an improvement. The dashed line is the 0.10 μm/s final allowance.",
             ha="center", color=MUTED)
    finish(fig, "allowance")


def sensitivity():
    fig, axes = plt.subplots(2, 3, figsize=(13.1, 7.6))
    title(fig, "Effect of reserving error on the unverified scenarios",
          "Each curve holds the candidate pool fixed. A higher score improvement is better.")
    data = records("scaling")
    profiles = records("profiles")
    limits = {(q["device"], q["variant"]): float(q["scale_max"]) if q["scale_max"] else -np.inf
              for q in records("radius")}
    for d, name, ax in zip(ORDER, NAMES, axes.flat, strict=True):
        for a, style in zip(ARMS, ("-", "--", ":"), strict=True):
            q = [r for r in data if r["device"] == d and r["arm"] == a]
            pool = [r for r in profiles if r["device"] == d and r["arm"] == a and r["stage"] == "panel"]
            steps = sorted({0., 2., *(limits[d, r["variant"]] for r in pool
                                      if 0. <= limits[d, r["variant"]] <= 2.)})
            best = [min(float(r["score"]) for r in pool
                        if r["variant"] == "inc" or limits[d, r["variant"]] >= t) for t in steps]
            ax.step(steps, [100*(1-v/2.93) for v in best], where="pre", color=COL[a], ls=style, lw=2.3)
            ax.scatter([float(r["scale"]) for r in q], [100*(1-float(r["score"])/2.93) for r in q],
                       s=11, color=COL[a])
        ax.set_title(name, loc="left", pad=8)
        ax.set_axisbelow(True)
        ax.grid(color=GRID, lw=.6)
        ax.axvline(1., color=MUTED, ls="--", lw=1)
        ax.set_xticks([0., .5, 1., 1.5, 2.])
        ax.margins(y=.18)
    for ax in axes[-1]:
        ax.set_xlabel("Error multiplier")
    for ax in axes[:, 0]:
        ax.set_ylabel("Score improvement (%)")
    fig.legend(handles=[Line2D([], [], color=COL[a], label=LABEL[a], ls=style, lw=2.3)
                        for a, style in zip(ARMS, ("-", "--", ":"), strict=True)], ncol=3,
               loc="lower center", bbox_to_anchor=(.5, .034), frameon=False)
    fig.subplots_adjust(top=.81, bottom=.17, left=.085, right=.97, wspace=.29, hspace=.36)
    finish(fig, "scaling")


if __name__ == "__main__":
    panel()
    safety()
    sensitivity()
