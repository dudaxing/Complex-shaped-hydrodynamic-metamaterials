"""Replot the complex-concentrator mechanism from the offline tables."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
import numpy as np

from .guard_growth import DATA, GOAL, MESHES, ARMS, FACTOR_NAMES, read
from .plot_fabrication import GREEN, BLUE, INK, SLATE

ORANGE = "#AE6204"
GREY = "#92A7B2"
COLOR = {30: BLUE, 40: GREEN}


def draw():
    direct = {(int(q["mesh"]), q["arm"], q["scenario"]): float(q["gain"])
              for q in read(DATA/"guard_growth_mac.csv")}
    change = {int(q["mesh"]): q for q in read(DATA/"guard_growth_contrast.csv") if q["arm"] == "joint"}
    effects = {(int(q["mesh"]), q["experiment"], q["factor"]): float(q["gain"]) for q in
               read(DATA/"guard_growth_effects.csv") if q["arm"] == "joint" and q["method"] == "anchored"}
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.5))
    fig.subplots_adjust(left=.115, bottom=.135, top=.735, right=.958, wspace=.42, hspace=.61)
    fig.text(.043, .936, "Why the complex concentrator overshoots under wall growth",
             fontsize=18, weight="bold", color=INK)
    fig.text(.043, .889, "The 5 μm offset raises gain in all three layouts. The primary layout already "
             "exceeds the target at nominal geometry.", fontsize=10.5, color=SLATE)
    markers = {"short160": ("s", "160 μm gap, fixed cover"), "nominal": ("o", "Nominal"),
               "plus5": ("D", "+5 μm offset")}
    handles = [Patch(facecolor=COLOR[m], label="M"+str(m)) for m in MESHES]
    handles += [Line2D([], [], marker=marker, color=SLATE, lw=0, label=label)
                for marker, label in markers.values()]
    handles += [Line2D([], [], color=ORANGE, lw=1.2, ls="--", label="Target gain")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.033, .867), frameon=False,
               labelcolor=INK, fontsize=9.5, ncol=6, columnspacing=1.7)
    titles = ("A    Core gain from direct channels", "B    Change in loss at +5 μm",
              "C    Where wall growth raises gain", "D    Where the nominal gain shift starts")
    labels = ("Gain relative to the process-matched control", "Primary minus previous, 10³ ΔL²",
              "Primary layout, 10³ Δg from +5 μm", "Primary minus previous, 10³ Δg at nominal")
    names = (["Previous", "Primary", "Secondary"], ["Exterior error", "Amplitude", "Angle", "Nonconformal", "Total"],
             ["Core", "Shell", "Exterior"], ["Inner shell", "Middle shell", "Outer shell"])
    for k, ax in enumerate(axes.ravel()):
        ax.set_title(titles[k], loc="left", fontsize=12, fontweight="bold", color=INK, pad=13)
        ax.set_xlabel(labels[k], fontsize=9.5, labelpad=7, color=SLATE)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color(GREY)
        ax.tick_params(colors=INK, labelsize=9)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.grid(axis="x", color="#DCE6EA", linewidth=.6)
        ax.set_axisbelow(True)
        ax.set_yticks(range(len(names[k])), names[k])
        ax.set_ylim(len(names[k])-.48, -.48)
        if k == 0:
            ax.axvline(GOAL, color=ORANGE, ls="--", lw=1.1)
            ax.set_xlim(1.610, 1.674)
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        else:
            ax.axvline(0, color=GREY, lw=1.)
            ax.set_xlim(*[(-.20, .415), (-15, 39), (-4.5, 14.9)][k-1])
        for m, delta in zip(MESHES, (-.15, .15), strict=True):
            y = np.arange(len(names[k]))+delta
            if k == 0:
                for a, y0 in zip(ARMS, y, strict=True):
                    vals = [direct[m, a, t] for t in markers]
                    ax.plot(vals, [y0]*len(vals), color=COLOR[m], lw=1.)
                    for (symbol, _), value in zip(markers.values(), vals, strict=True):
                        ax.scatter(value, y0, marker=symbol, color=COLOR[m], s=35, zorder=5)
                continue
            if k == 1:
                vals = [1000*float(change[m]["change_"+v]) for v in ("E2", "scale", "angle", "skew", "L2")]
            else:
                src = "wall" if k == 2 else "nominal"
                vals = [1000*effects[m, src, name] for name in FACTOR_NAMES[src]]
            ax.barh(y, vals, height=.23, color=COLOR[m])
            for yp, v in zip(y, vals, strict=True):
                ax.annotate(f"{v:.3f}" if k == 1 else f"{v:.2f}", xy=(v, yp),
                            xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                            va="center", ha="left" if v >= 0 else "right", color=INK, fontsize=8.)
    fig.text(.043, .034, "A and B use whole-array MAC channels with the finite-height model. "
             "C and D show Shapley contributions from two distinct R6 experiments.",
             color=SLATE, fontsize=9.5)
    dest = DATA.parent/"figures"
    dest.mkdir(exist_ok=True)
    fig.savefig(dest/"guard_growth.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
