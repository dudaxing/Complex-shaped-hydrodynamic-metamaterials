"""Plot differences on identical physical grids and isolate frozen-x controls."""
import csv

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

from .band_statistics import DATA, DEVICES, GRIDS, RULES, read

FIG = DATA.parent/"figures"
NAMES = ("Circular cloak", "Circular concentrator", "Circular rotator",
         "Complex cloak", "Complex concentrator", "Complex rotator")
KEYS = dict(center="Center", average="Area only", band="Contact", conserve="Conserved")
COLORS = dict(center="#374357", average="#9261a9", band="#c75824", conserve="#006f81")
MARKS = dict(center="o", average="v", band="s", conserve="^")


def grids(values):
    arms = [(d, b) for d in DEVICES for b in (0, 1)]
    score = {r: np.array([[values[d, b, r, m] for m in GRIDS] for d, b in arms])
             for r in RULES}
    shift = [1000*(score[r]-score["center"]) for r in RULES[1:]]
    vmax = np.ceil(max(abs(a).max() for a in shift))
    cm = LinearSegmentedColormap.from_list("signed", ["#146083", "#b3ddeb", "#f8f9fa",
                                                     "#f6c49f", "#ab421b"])
    fig, ax = plt.subplots(1, 3, figsize=(10.1, 6.4), width_ratios=(1.25, 1, 1))
    fig.subplots_adjust(left=.23, right=.98, bottom=.13, top=.8, wspace=.12)
    fig.text(.023, .94, "Frozen designs across three Stokes grids", size=16, weight="bold")
    fig.text(.023, .89, "Loss in thousandths   /   Blue marks a reduction relative to center sampling",
             size=10, color="#41516a")
    for j, (a, data) in enumerate(zip(ax, [1000*score["center"], *shift])):
        if j:
            a.imshow(data, cmap=cm, vmin=-vmax, vmax=vmax, aspect="auto")
        else:
            a.set_facecolor("#eef1f4")
            a.set_xlim(-.5, 2.5)
            a.set_ylim(11.5, -.5)
        a.set_xticks(range(3), ["M20", "M25", "M30"])
        a.xaxis.tick_top()
        labels = [name+"     "+tag for name in NAMES for tag in ("F", "M")]
        a.set_yticks(range(12), labels if not j else [""]*12)
        a.tick_params(length=0, pad=5, labelsize=9)
        a.set_title(("Center loss", "Contact − center", "Conserved − center")[j],
                    pad=25, weight="bold", size=11)
        for (r, k), v in np.ndenumerate(data):
            label = f"{v:+.3f}" if abs(v) < .005 else f"{v:+.2f}"
            a.text(k, r, label if j else f"{v:.2f}", ha="center", va="center",
                   fontsize=9.2, color=("white" if j and abs(v) > .73*vmax else "#102943"))
        for y in np.arange(1.5, 11., 2.):
            a.axhline(y, color="white", lw=2.5)
        for spine in a.spines.values():
            spine.set_visible(False)
    fig.text(.023, .052, "F  free map      M  first-order matching at both boundaries"
             "      •      All layouts selected on M20", color="#41516a")
    fig.savefig(FIG/"band_grids.png", dpi=200)
    plt.close(fig)


def cloak(values):
    fixed = read("band_fixed_results")["cases"]
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.1, right=.97, bottom=.14, top=.8, wspace=.16, hspace=.37)
    fig.text(.043, .93, "Complex cloak    /    geometry rule and re-optimization", fontsize=15, weight="bold")
    fig.text(.043, .878, "Each curve follows one frozen layout through mesh refinement.",
             color="#41516a", fontsize=10)
    for (b, j), ax in np.ndenumerate(axes):
        name = "comp_cloak_"+("matched" if b else "free")
        for rule in ("center", "average", "band", "conserve"):
            if j == 1 and rule == "average":
                continue
            y = [values["comp_cloak", b, rule, m] if j else fixed[name][rule]["M"+str(m)]["L"]
                 for m in GRIDS]
            ax.plot(GRIDS, 1000*np.array(y), marker=MARKS[rule], color=COLORS[rule], lw=1.9,
                    ms=5.5, linestyle="--" if rule == "average" else "-")
        ax.set_title(("Matched" if b else "Free")+"   /   "+("MF-DCO" if j else "fixed parameters"),
                     loc="left", size=11, weight="bold")
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2ccd5")
        ax.set_xlim(19, 31)
        ax.grid(axis="y", color="#e1e5e9")
        ax.tick_params(length=0, labelbottom=True)
        ax.set_xticks(GRIDS, ["M20", "M25", "M30"])
        if not j:
            ax.set_ylabel("Loss × 1000")
    fig.legend([Line2D([0], [0], marker=MARKS[r], color=COLORS[r],
                       linestyle="--" if r == "average" else "-") for r in KEYS],
               list(KEYS.values()), loc="lower center", frameon=False, ncol=4,
               bbox_to_anchor=(.5, .012))
    fig.savefig(FIG/"band_cloak.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    with (DATA/"band_all_grids.csv").open(encoding="utf8") as f:
        layout = {(r["device"], int(r["matched"]), r["rule"], int(r["mesh"])): float(r["L"])
                  for r in csv.DictReader(f)}
    assert len(layout) == 108
    plt.rcParams.update({"text.color": "#1b3041", "axes.labelcolor": "#1b3041",
                         "xtick.color": "#44576a", "ytick.color": "#44576a"})
    grids(layout)
    cloak(layout)
