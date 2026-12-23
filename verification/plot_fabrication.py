"""Manufacturing-aware MF-DCO. Rebuild the scientific figures from archived results."""
import argparse
from pathlib import Path
import tempfile
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
import numpy as np
from reproduction import geometry
from .fab_panel import read
from .fab_generate import load
from .tol_layouts import load_layouts
from .neighbor_fields import DEVICES, archived_workflow, masks, DATA

BLUE, GREEN, RED, INK = "#27578F", "#007C71", "#C24B24", "#152F44"
LIGHT, SLATE = "#E5EDF0", "#506B7D"
NAMES = dict(zip(DEVICES, ("Circular cloak", "Circular concentrator", "Circular rotator",
                           "Complex cloak", "Complex concentrator", "Complex rotator"), strict=True))
V = dict(free="Free", matched="Matched", v6="V6")
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "ytick.color": INK, "xtick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#ADC2CC",
                     "axes.titleweight": "bold", "axes.titlecolor": INK})


def p0(data, out):
    devices = ("circ_rot", "comp_cloak")
    previous = load_layouts()
    final = load(data/"fab_winners.npz")
    menu = load(data/"fab_candidates.npz")
    costs = {r["device"]: r for r in read(data/"fab_cost.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.75))
    fig.subplots_adjust(left=.038, right=.962, top=.807, bottom=.12, wspace=.075)
    fig.text(.045, .931, "Where the two priority designs changed", fontsize=17, weight="bold")
    symbols = [Patch(color=color, label=lab) for color, lab in
               (("#BBCBD2", "Background"), (BLUE, "Unchanged shell"),
                (GREEN, "Geometric repair only"), (RED, "Hydraulic update"))]
    fig.legend(handles=symbols, loc="upper left", frameon=False, bbox_to_anchor=(.036, .905),
               ncol=4, fontsize=10, columnspacing=2)
    with tempfile.TemporaryDirectory() as td:
        micro = archived_workflow(Path(td))[0]
        for ax, dev in zip(axes, devices, strict=True):
            v = costs[dev]["winner_variant"]
            init = previous[dev, v]
            fix = menu[dev, v+"_s0r0"]
            grid = final[dev, "robust"]
            shell = masks(geometry, dev)[1]

            def changed(a, b):
                return (a[0] != b[0]) | np.any(a[1] != b[1], axis=2)

            repair = changed(init, fix)
            step = changed(fix, grid)
            vertices, colors = [], []
            for i, j in np.ndindex(50, 50):
                x = grid[1][i, j]
                c, s = np.cos(x[2]), np.sin(x[2])
                xy = micro.shape_local_polygon(int(grid[0][i, j]), x, n_pts=160)
                vertices.append(.8*(xy@np.array([[c, s], [-s, c]])+[i+.5, j+.5]))
                colors.append(RED if step[i, j] else GREEN if repair[i, j] else
                              BLUE if shell[i, j] else "#BBCBD2")
            ax.add_collection(PolyCollection(vertices, facecolors=colors, edgecolors="none"))
            ax.set(xlim=(0, 40), ylim=(0, 40), xticks=[], yticks=[], aspect="equal")
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(f"{NAMES[dev]}   /   {V[v]} start", loc="left", fontsize=12, pad=6)
            ax.text(0., -.054, f"{repair.sum()} pillars repaired   ·   {step.sum()} differ from repaired layout",
                    transform=ax.transAxes, color=SLATE)
    fig.text(.045, .02, "Final 40 mm arrays. Colors indicate the last change at each cell. Sampled outlines are for display only.",
             fontsize=9, color=SLATE)
    fig.savefig(out/"fab_priority.png", dpi=210, facecolor="white")
    plt.close(fig)


def comparison(data, out):
    rows = {r["device"]: r for r in read(data/"fab_comparison.csv")}
    keys = list(DEVICES)
    y = np.arange(len(keys))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.85), gridspec_kw=dict(width_ratios=[1, 1, 1.04]))
    fig.subplots_adjust(left=.182, right=.972, bottom=.2, top=.758, wspace=.23)
    fig.text(.037, .925, "Manufacturability and hydraulic performance", fontsize=17, weight="bold")
    fig.text(.037, .865, "Previous best worst-case layout per device versus the new feasible design    /    M30 and M40",
             fontsize=11, color=SLATE)
    for ax in axes:
        ax.set_yticks(y)
        ax.set_yticklabels([])
        ax.set_ylim(len(keys)-.5, -.5)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        for j in range(0, len(y), 2):
            ax.axhspan(j-.47, j+.47, color="#F0F5F7", zorder=-2)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LIGHT, linewidth=.7)
    a = axes[0]
    a.set_title("Geometry passes / 53", loc="left", pad=10, fontsize=11)
    a.set_yticklabels([NAMES[d] for d in keys])
    a.tick_params(axis="y", pad=8)
    a.set_xlim(0, 61)
    a.set_xticks([0, 10, 20, 30, 40, 53])
    for j, dev in enumerate(keys):
        x = int(rows[dev]["old_pass"])
        new = int(rows[dev]["new_pass"])
        a.plot([x, new], [j, j], color="#B7C8D0", lw=2)
        a.scatter(x, j, color=BLUE, s=40)
        a.scatter(new, j, color=GREEN, s=43, marker="s")
        a.text(x-2.2, j, str(x), color=BLUE, ha="right", va="center")
        a.text(new+2.2, j, str(new), color=GREEN, va="center")
    for ax, key, title in zip(axes[1:], ("L_nom40_pct", "full_L_pct"),
                              ("Nominal loss change, M40 (%)", "Worst loss change, 53 cases (%)"), strict=True):
        ax.set_title(title, loc="left", pad=10, fontsize=11)
        values = np.array([float(rows[d][key]) for d in keys])
        left, right = min(-1., values.min()), max(1., values.max())
        pad = (right-left)*.29
        ax.set_xlim(left-pad, right+pad)
        ax.axvline(0., color="#8AA1AA", lw=.9)
        for j, x in enumerate(values):
            color, sign = (GREEN, -1) if x < 0 else (RED, 1)
            ax.barh(j, x, height=.37, color=color)
            ax.text(x+sign*pad*.09, j, f"{x:+.1f}", color=color, weight="bold",
                    va="center", ha="left" if sign > 0 else "right", fontsize=9)
    fig.text(.037, .079, "Geometry uses the published numerical tolerance. Negative loss changes indicate improvement. The 53 cases have no probability weights.",
             color=SLATE, fontsize=9.5)
    fig.text(.037, .036, "Five cases use direct channels, four use the nominal direct solution with gap elimination, and 44 use calibrated R6 predictions.",
             color=SLATE, fontsize=9.5)
    fig.savefig(out/"fab_comparison.png", dpi=175, facecolor="white")
    plt.close(fig)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DATA.parent/"figures")
    parser.add_argument("--priority-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    p0(args.data, args.out)
    if not args.priority_only:
        comparison(args.data, args.out)
