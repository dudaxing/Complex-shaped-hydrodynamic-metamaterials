"""Grid sensitivity of paired acceptance margins, using independent MAC fields."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from .active_model import DATA, EPS, NEW
from .fab_panel import read
from .stop_high import CASES, GRIDS

INK = "#143249"
TEAL = "#00776d"
PLUM = "#983553"
BLUE = "#46639e"
ORANGE = "#c16920"
GRAY = "#526c7d"
NAMES = {"comp_conc": "Complex concentrator", "comp_rot": "Complex rotator"}
LABEL = {"seek": "Seek", "lead": "Lead", "guard": "Guard", "refine": "Refine", "best": "Best"}
STYLE = {"lead": (BLUE, "o"), "refine": (PLUM, "D"), "best": (TEAL, "s"), "guard": (ORANGE, "^")}


def make(dest=DATA):
    rows = read(dest/"stop_high_points.csv")
    data = {(q["device"], q["variant"], int(q["mesh"])): q for q in rows}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#becfd8", "xtick.color": GRAY,
                         "ytick.color": GRAY})
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4))
    fig.text(.06, .955, "Which apparent failures survive mesh refinement?",
             va="top", size=17, weight="bold")
    fig.text(.06, .905, "Independent two-load MAC solutions at fixed physical geometry. "
             "Values above the dashed line fail the paired test.", size=11, va="top", color=GRAY)
    for ax in axes.ravel():
        ax.grid(axis="y", color="#e0e9ef", lw=.65)
        ax.axhline(EPS, color=INK, ls="--", lw=1.2)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_axisbelow(True)
        ax.margins(y=.18)
    for j, (d, (_, tags)) in enumerate(CASES.items()):
        ax, bx = axes[:, j]
        title = NAMES[d]
        ax.set_title(("a    " if j == 0 else "b    ")+title+"    /    Previous layouts", loc="left", pad=12)
        for v in tags[2:]:
            style, marker = STYLE[v]
            y = [float(data[d, v, m]["DF"]) for m in GRIDS]
            ax.plot(GRIDS, y, marker=marker, ms=6, color=style, label=LABEL[v], lw=1.7)
        ax.set_xticks(GRIDS, [f"M{m}" for m in GRIDS])
        ax.legend(loc="upper center", ncol=len(tags)-2, frameon=False, bbox_to_anchor=(.5, -.115))
        bx.set_title(("c    " if j == 0 else "d    ")+title+"    /    New nominations", loc="left", pad=12)
        for i, v in enumerate(NEW):
            x = i+np.array([-.08, .08])
            y = [max(float(data[d, "next_"+v, m][k]) for k in ("DL", "DF")) for m in (50, 60)]
            bx.plot(x, y, color="#94aeb9", lw=1.4)
            for a, b, c, mark in zip(x, y, (TEAL, BLUE), ("o", "s"), strict=True):
                bx.plot(a, b, color=c, marker=mark, ms=7, mec="white", mew=.6)
        bx.set_xticks(range(4), [LABEL[v] for v in NEW])
        bx.set_xlim(-.47, 3.47)
    axes[0, 0].set_ylabel("Functional difference (μm/s)")
    axes[1, 0].set_ylabel("Larger paired difference (μm/s)")
    fig.legend(handles=[Line2D([], [], color=TEAL, marker="o", ls="", label="M50"),
                        Line2D([], [], color=BLUE, marker="s", ls="", label="M60")],
               ncol=2, loc="lower center", bbox_to_anchor=(.5, .07), frameon=False)
    fig.text(.5, .045, "Left, −2 μm outside the shell.    Right, opposing ±2 μm half-plane shifts.    "
             "The lower panels show the larger of the loss and function changes.", ha="center", color=GRAY)
    fig.subplots_adjust(top=.81, bottom=.16, hspace=.57, wspace=.205, left=.095, right=.967)
    fig.savefig(dest.parent/"figures"/"stop_high.png", dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make()
