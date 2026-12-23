"""Figures for the whole-array Pareto audit and the two circular rotator choices."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
from .joint_analysis import bydev
from .joint_front import staircase
from .fab_generate import ORDER, load
from .fab_panel import read, DATA, archived_workflow
from .plot_fabrication import GREEN, BLUE, RED, INK, LIGHT, SLATE, NAMES

GREY = "#8AA2B1"
GOLD = "#AF7013"


def canvas(title, subtitle, size):
    fig = plt.figure(figsize=size)
    fig.text(.042, .94, title, fontsize=17, weight="bold", color=INK)
    fig.text(.042, .895, subtitle, fontsize=10, color=SLATE)
    return fig


def save(fig, path):
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


def front(folder, dest):
    data = read(folder/"joint_shortlist.csv")
    alt = read(folder/"joint_secondary_selection.csv")
    fig = canvas("How direct solves change the Pareto front",
                 "Both losses are relative to the preceding feasible design. Lower and farther left are better.",
                 (13.3, 8.2))
    fig.subplots_adjust(left=.093, right=.974, top=.758, bottom=.136, hspace=.42, wspace=.27)
    symbols = [("o", GREEN, "Selected"), ("D", GOLD, "Second design"),
               ("s", BLUE, "Other finalist"), ("X", INK, "Preceding design"), ("o", GREY, "R6 prediction")]
    fig.legend(handles=[Line2D([], [], marker=m, color=c, markerfacecolor="white" if c == GREY else c,
                               ls="none", markersize=7, label=k) for m, c, k in symbols],
               loc="upper left", ncol=len(symbols), frameon=False, bbox_to_anchor=(.034, .88), fontsize=10)
    for ax, d in zip(fig.subplots(2, 3).flat, ORDER, strict=True):
        rows = bydev(data, d)
        secondary = bydev(alt, d)[0]["tag"]
        def coords(suffix):
            return np.array([[float(q[k+suffix]) for k in ("N", "W")] for q in rows])
        raw = coords("")
        pts = 100*(raw/raw[0]-1)
        pred = 100*(coords("_pred")/raw[0]-1)
        limits = np.vstack((pts, pred))
        low = limits.min(axis=0)
        high = limits.max(axis=0)
        pad = (high-low)*.16+.15
        ax.set(xlim=(low[0]-pad[0], high[0]+pad[0]), ylim=(low[1]-pad[1], high[1]+pad[1]))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(labelsize=8)
        ax.set_title(NAMES[d], fontsize=11.5, loc="left", pad=8)
        ax.axvspan(0, high[0]+pad[0], color="#FCF0E9")
        ax.axvline(0, c=RED, lw=1, ls="--")
        ax.axhline(0, c=GREY, lw=.7)
        ax.set_axisbelow(True)
        ax.grid(color=LIGHT, lw=.7)
        ids = staircase(pts)
        xy = np.vstack((pts[ids], [high[0]+pad[0], pts[ids[-1], 1]]))
        ax.step(*xy.T, where="post", c=GREEN, lw=1.5)
        for i, q in enumerate(rows):
            sym = 3 if i == 0 else 0 if int(q["chosen"]) else 1 if q["tag"] == secondary else 2
            marker, color, _ = symbols[sym]
            a, b = pred[i], pts[i]
            ax.plot([a[0], b[0]], [a[1], b[1]], color=GREY, lw=1)
            ax.scatter(*a, s=28, facecolor="white", edgecolor=GREY, zorder=3)
            ax.scatter(*b, marker=marker, color=color, edgecolor="white", linewidth=.7, s=60, zorder=4)
        if d == "circ_conc":
            inset = ax.inset_axes([.09, .55, .47, .328])
            inset.set_facecolor("#F6FAFB")
            inset.set(xlim=(-32., -30.65), ylim=(-27.18, -26.59))
            inset.set_xticks([-31.7, -31.0])
            inset.set_yticks([-27., -26.7])
            inset.tick_params(labelsize=7, length=2, pad=2)
            inset.set_title("Two close choices (%)", color=SLATE, loc="left", pad=3, fontsize=8)
            inset.step(*xy.T, where="post", c=GREEN, lw=1.15)
            for i in ids:
                marker, color, _ = symbols[0 if int(rows[i]["chosen"]) else 1]
                inset.scatter(*pts[i], marker=marker, color=color, edgecolor="white", linewidth=.7, s=55, zorder=4)
    fig.text(.505, .068, "Nominal loss change (%)", ha="center", fontsize=11)
    fig.text(.024, .445, "Worst loss change over five cases (%)", va="center", rotation=90, fontsize=11)
    fig.text(.042, .021, "Green steps give the best feasible worst loss as the nominal limit is relaxed. "
             "The dashed line marks the original nominal limit. Shading indicates values above this limit.",
             fontsize=9, color=SLATE)
    save(fig, dest/"joint_front.png")


def performance(folder, dest):
    rows = read(folder/"joint_extended.csv")
    fig = canvas("Nominal and manufacturing performance",
                 "Change from the preceding feasible layout on M30 and M40. Negative values indicate lower loss.",
                 (13.3, 6.2))
    fig.subplots_adjust(left=.17, right=.967, top=.735, bottom=.14, wspace=.25)
    y = np.arange(len(ORDER))
    for k, (ax, metric, title) in enumerate(zip(fig.subplots(1, 3), ("N", "ten", "W"),
                                                 ("Nominal, two grids", "10 supported cases", "All 53 cases"),
                                                 strict=True)):
        ax.set_title(title, loc="left", fontsize=11.5, pad=9)
        ax.set_yticks(y, [NAMES[d] for d in ORDER] if k == 0 else [])
        ax.set_ylim(len(y)-.5, -.5)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g%%"))
        ax.tick_params(axis="x", labelsize=8)
        ax.axvline(0, color=GREY, lw=1)
        for j in range(0, len(y), 2):
            ax.axhspan(j-.48, j+.48, color="#EFF5F6", zorder=-4)
        series = []
        for t in ("joint", "secondary"):
            series.append([float(next(q["pct_"+metric] for q in bydev(rows, d) if q["variant"] == t))
                           for d in ORDER])
        delta = max(1., np.ptp([0., *np.ravel(series)]))
        ax.set_xlim(min(0., np.min(series))-.29*delta, max(0., np.max(series))+(.28 if np.max(series) > 0. else .07)*delta)
        for vals, offset, color in zip(series, (-.17, .17), (GREEN, GOLD), strict=True):
            ax.barh(y+offset, vals, color=color, height=.24)
            for j, val in enumerate(vals):
                sign = -1 if val < 0 else 1
                ax.text(val+.02*sign*delta, j+offset, f"{val:+.1f}", fontsize=8.5, color=color,
                        va="center", ha="left" if sign == 1 else "right")
    fig.legend(handles=[Line2D([], [], color=c, lw=6, label=l) for c, l in
                        ((GREEN, "Primary choice"), (GOLD, "Secondary comparison"))],
               loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(.034, .88))
    fig.text(.042, .031, "The 10 cases use full-array channels including algebraic gap updates. "
             "The 53-case protocol retains the historical split of 9 supported cases and 44 calibrated predictions.",
             fontsize=9, color=SLATE)
    save(fig, dest/"joint_performance.png")


def rotation(folder, dest):
    dev = "circ_rot"
    menu = load(folder/"joint_shortlist.npz")
    prior = menu[dev, "prior"]
    rows = bydev(read(folder/"joint_shortlist.csv"), dev)
    primary, = [r["tag"] for r in rows if int(r["chosen"])]
    guarded, = [r["tag"] for r in bydev(read(folder/"joint_policies.csv"), dev) if r["rule"] == "components"]
    info = bydev(read(folder/"joint_rotation.csv"), dev)
    fig = canvas("Two ways to recover circular rotation performance",
                 "Selected 40 mm layouts. Each highlighted pillar differs from the preceding feasible design.",
                 (12.1, 7.35))
    fig.subplots_adjust(left=.046, right=.955, top=.765, bottom=.108, wspace=.09)
    fig.legend(handles=[Line2D([], [], marker="s", color=c, ls="none", label=l, markersize=8)
                        for c, l in (("#8CAABC", "Unchanged"), (BLUE, "Section only"),
                                     (GOLD, "Orientation only"), (RED, "Both parameters"))],
               loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(.034, .875))
    with TemporaryDirectory() as work:
        micro = archived_workflow(Path(work))[0]
        for ax, name, tag in zip(fig.subplots(1, 2), ("Nominal cap", "Component safeguards"),
                                 (primary, guarded), strict=True):
            sid, params = menu[dev, tag]
            diff = params != prior[1]
            angle = diff[..., 2]
            shape = (sid != prior[0]) | diff[..., :2].any(axis=2) | diff[..., 3:].any(axis=2)
            vs, colors = [], []
            for i, j in np.ndindex(50, 50):
                x = params[i, j]
                c, s = np.cos(x[2]), np.sin(x[2])
                xy = micro.shape_local_polygon(int(sid[i, j]), x, n_pts=144)
                vs.append(.8*(xy@np.array([[c, s], [-s, c]])+[i+.5, j+.5]))
                colors.append((RED if angle[i, j] else BLUE) if shape[i, j] else
                              GOLD if angle[i, j] else "#8CAABC")
            ax.add_collection(PolyCollection(vs, facecolors=colors, edgecolors="none"))
            ax.set(xlim=(0, 40), ylim=(0, 40), aspect="equal")
            ax.set_axis_off()
            ax.set_title(f"{name}   /   {(shape | angle).sum()} pillars changed", fontsize=11.5, pad=9)
            at, = [r for r in info if r["tag"] == tag and r["scenario"] == "nominal" and r["mesh"] == "40"]
            label = (f"M40   {float(at['angle_deg']):.3f}°   ·   gain {float(at['gain']):.4f}"
                     f"   ·   exterior error {float(at['E']):.4f}")
            ax.text(.5, -.055, label, ha="center", transform=ax.transAxes, color=SLATE)
    fig.text(.042, .018, "Orientation refers to the stored parameter, including cross-family replacements. "
             "Contours are subsampled for illustration.", color=SLATE, fontsize=9)
    save(fig, dest/"joint_rotation.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=DATA.parent/"figures")
    p.add_argument("--rotation-only", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rotation(args.data, args.out)
    if not args.rotation_only:
        front(args.data, args.out)
        performance(args.data, args.out)
