"""Recreate the two tolerance figures from the archived CSV records."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .tol_compare import rows, DEVICES, VARIANTS, DATA

FIG = DATA.parent/"figures"
TEAL, BLUE, RED = "#007B72", "#22538F", "#C3502E"
INK = "#18334C"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "ytick.color": INK, "xtick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#ACC1CB",
                     "axes.titleweight": "bold", "axes.titlecolor": INK})


def effects():
    cases = [("minus2", "Wall inward  2 µm"), ("plus2", "Wall outward  2 µm"),
             ("minus5", "Wall inward  5 µm"), ("plus5", "Wall outward  5 µm"),
             ("plus2_shell", "Outward  2 µm   /   shell"),
             ("plus2_background", "Outward  2 µm   /   outside shell"),
             ("round10", "Round  10 µm"), ("round20", "Round  20 µm"),
             ("shrink50", "Local shrinkage  0.5%"),
             ("height1520", "Contact height  −80 µm"), ("height1680", "Contact height  +80 µm"),
             ("raised40", "Raised lid  40 µm"), ("short40", "Short pillars  40 µm"),
             ("raised160", "Raised lid  160 µm"), ("short160", "Short pillars  160 µm"),
             ("mix_minus_1560_80", "Combined inward corner")]
    panel = rows("anchor")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 7), sharey=True)
    fig.subplots_adjust(left=.29, right=.965, bottom=.14, top=.825, wspace=.14)
    fig.text(.043, .938, "Hydraulic effects of fabrication errors", weight="bold", fontsize=17)
    fig.text(.043, .887, "M40    /    18 layouts    /    Matched background    /    Nominal MAC + R6 field changes",
             color="#526C7E", fontsize=11)
    for i, (name, _) in enumerate(cases):
        data = [r for r in panel if r["mesh"] == "40" and r["scenario"] == name]
        for j, (ax, key) in enumerate(zip(axes, ("dP_change_pct", "delta_L"))):
            x = np.array([float(q[key]) for q in data])
            if i % 2 == 0:
                ax.axhspan(i-.48, i+.48, color="#F0F5F7", zorder=-3)
            color = BLUE if j == 0 else RED
            ax.plot([min(x), max(x)], [i, i], color=color, lw=2.1, solid_capstyle="round")
            ax.scatter(x, np.repeat(i, len(x)), color=color, alpha=.42, s=9, lw=0, zorder=2)
            ax.scatter(x.mean(), i, s=38, color=color, edgecolor="white", linewidth=.8, zorder=3)
    axes[0].set_yticks(range(len(cases)), [s for _, s in cases])
    axes[0].set_ylim(len(cases)-.5, -.5)
    for ax, title in zip(axes, ("Equivalent pressure change (%)", "Change in functional loss  ΔL")):
        ax.axvline(0, color="#78929E", lw=.95, zorder=-1)
        ax.tick_params(axis="y", length=0, pad=10)
        ax.grid(axis="x", lw=.45, color="#CBDBE0", zorder=-2)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", pad=11, fontsize=11)
    fig.text(.043, .043, "Dots show individual layouts. The large dot marks their mean. Lines span the minimum and maximum.",
             fontsize=10, color="#526C7E")
    fig.savefig(FIG/"tolerance_effects.png", dpi=185, facecolor="white")
    plt.close(fig)


def ranking():
    rows_by_key = {(r["device"], r["variant"]): r for r in rows("decision")}
    names = ("Circular cloak", "Circular concentrator", "Circular rotator",
             "Complex cloak", "Complex concentrator", "Complex rotator")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7))
    fig.subplots_adjust(left=.1, right=.975, bottom=.15, top=.79, hspace=.63, wspace=.39)
    fig.text(.036, .93, "Functional loss across six devices", weight="bold", fontsize=17)
    series = [("nominal40", "Nominal, M40", TEAL, "o"),
              ("direct_L", "Wall stress, direct MAC", BLUE, "D"),
              ("full_L", "53 scenarios, combined estimate", RED, "s")]
    symbols = [Line2D([], [], label=label, color=c, marker=mark, ls="none", ms=7)
               for field, label, c, mark in series]
    fig.legend(handles=symbols, loc="upper left", bbox_to_anchor=(.025, .899), ncol=3,
               columnspacing=2, handletextpad=.4, frameon=False, fontsize=11)
    for title, dev, ax in zip(names, DEVICES, axes.flat, strict=True):
        for j, v in enumerate(VARIANTS):
            row = rows_by_key[dev, v]
            x = [float(row[key]) for key, *_ in series]
            ax.plot([min(x), max(x)], [j, j], color="#BFD2DB", lw=2, zorder=1)
            for value, (_, _, color, marker) in reversed(list(zip(x, series))):
                ax.scatter(value, j, marker=marker, s=58 if color == RED else 43, color=color,
                           edgecolor="white", lw=.7, zorder=3)
        ax.set_ylim(2.5, -.5)
        ax.set_yticks([0, 1, 2], ["Free", "Matched", "V6"])
        ax.tick_params(axis="y", length=0, pad=6)
        ax.set_title(title, loc="left", fontsize=12)
        ax.grid(axis="x", lw=.6, color="#D5E0E4")
        ax.set_axisbelow(True)
        ax.margins(x=.13)
        ax.locator_params(axis="x", nbins=4)
    fig.text(.037, .046, "Lower is better. Stress values are maxima over M30 and M40. Each panel has its own scale. Geometry is assessed separately.",
             color="#526C7E")
    fig.savefig(FIG/"tolerance_ranking.png", dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    effects()
    ranking()
