"""Functional Pareto and matched-grid comparison figures for the guard study."""
import argparse
from pathlib import Path
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from .plot_joint import canvas, save, Line2D, INK, SLATE, GREEN, BLUE, RED, GOLD, GREY, NAMES, MaxNLocator
from .guard_model import PRIORITY
from .joint_front import staircase
from .guard_analysis import subset, pct
from .fab_panel import DATA, read


def front(folder, out):
    points = read(folder/"guard_front.csv")
    fig = canvas("Direct Pareto fronts with device requirements",
                 "Seven layouts per device. Both axes show changes from the Fab reference. Lower and farther left are better.",
                 (13.5, 8.3))
    fig.subplots_adjust(left=.092, right=.969, top=.76, bottom=.145, hspace=.46, wspace=.30)
    symbols = [("o", GREEN, "Selected"), ("s", BLUE, "Feasible"), ("X", RED, "Fails a limit"),
               ("D", INK, "Fab reference"), ("o", GOLD, "Previous primary")]
    handles = [Line2D([], [], ls="none", marker=m, markerfacecolor=c if c != GOLD else "none",
                      markeredgewidth=1.6, markeredgecolor=c, markersize=6.8 if c != GOLD else 10, label=t)
               for m, c, t in symbols]
    fig.legend(handles=handles, ncol=5, loc="upper left", bbox_to_anchor=(.036, .879),
               fontsize=10, columnspacing=1.8, frameon=False)
    for ax, d in zip(fig.subplots(2, 3).flat, PRIORITY, strict=True):
        rows = subset(points, d)
        ref, = [r for r in rows if r["tag"] == "fab"]
        xs = np.array([[pct(r[k], ref[k]) for k in ("N", "W")] for r in rows])
        delta = np.maximum(1., np.ptp(xs, axis=0))
        lo, hi = xs.min(axis=0)-.11*delta, xs.max(axis=0)+.11*delta
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_title(NAMES[d], loc="left", fontsize=11, color=INK, pad=9, weight="bold")
        ax.grid(color="#DFE8ED", lw=.7)
        for k in ("left", "bottom"):
            ax.spines[k].set_color(GREY)
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)
        ax.tick_params(labelsize=8, colors=INK)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        eligible = xs[[bool(int(r["feasible"])) for r in rows]]
        for bank, color, style in ((xs, GREY, "--"), (eligible, GREEN, "-")):
            path = bank[staircase(bank)]
            ax.step([*path[:, 0], hi[0]], [*path[:, 1], path[-1, 1]], where="post",
                    lw=1.5, color=color, ls=style, zorder=2)
        for r, (x, y) in zip(rows, xs, strict=True):
            selected = int(r["chosen"])
            i = 0 if selected else 3 if r["tag"] == "fab" else 1 if int(r["feasible"]) else 2
            sym, c, _ = symbols[i]
            ax.scatter(x, y, marker=sym, s=88 if selected else 61, color=c,
                       edgecolors="white", linewidths=.9, zorder=6 if selected else 4)
            if r["tag"] == "joint":
                ax.scatter(x, y, s=182, marker="o", facecolors="none", edgecolors=GOLD, linewidths=1.2, zorder=7)
        ax.text(.98, 1.055, f"{len(eligible)}/7 pass", ha="right", color=SLATE,
                fontsize=8.5, transform=ax.transAxes)
    fig.text(.52, .078, "Nominal loss change (%)", ha="center", color=INK, fontsize=11)
    fig.text(.026, .45, "Worst training loss change (%)", va="center", rotation=90, fontsize=11, color=INK)
    fig.text(.042, .027, "Green steps show the best eligible loss at each nominal limit. "
             "Gray dashes show the same pool without functional limits. Nearby points can overlap.",
             color=SLATE, fontsize=9)
    save(fig, out/"guard_front.png")


def change(folder, out):
    summary = read(folder/"guard_summary.csv")
    cases = read(folder/"guard_front.csv")
    matrix, caption = [], []
    for d in PRIORITY:
        by = {q["variant"]: q for q in subset(summary, d)}
        front = subset(cases, d)
        current, = [q for q in front if int(q["chosen"])]
        prior, = [q for q in front if q["tag"] == "joint"]
        base, = [q for q in front if q["tag"] == "fab"]
        for ref, r in (("fab", base), ("joint", prior)):
            x = [float(by[ref]["new_pct_"+k]) for k in ("N", "train", "W")]
            for name in ("F0", "Fpeak", "Lplus", "b0"):
                if name == "b0" and not d.endswith("rot"):
                    x.append(np.nan)
                else:
                    x.append(max(pct(current[f"{name}_{m}"], r[f"{name}_{m}"]) for m in (30, 40)))
            matrix.append(x)
            caption.append("Fab" if ref == "fab" else "Previous")
    mat = np.array(matrix)
    fig = canvas("What changes when function is protected?",
                 "Selected layout relative to each reference, in percent. Negative values mean a smaller error or loss.",
                 (13.5, 8.4))
    ax = fig.add_axes((.272, .148, .69, .647))
    colors = LinearSegmentedColormap.from_list("performance", ["#037268", "#E8F5F1", "#FAFAF9", "#FBECE7", "#AC4234"],
                                               N=601)
    colors.set_bad("#F0F3F6")
    ax.imshow(np.ma.masked_invalid(mat), cmap=colors, vmin=-40, vmax=40, aspect="auto")
    for i in range(len(mat)):
        for j, x in enumerate(mat[i]):
            label = "—" if not np.isfinite(x) else f"{x:+.2f}" if abs(x) < 1 else f"{x:+.1f}"
            ax.text(j, i, label, ha="center", va="center", color="white" if abs(x)>32 else INK, fontsize=9.7,
                    weight="bold" if np.isfinite(x) and x > 0 else "normal")
    ax.set_xticks(range(mat.shape[1]), ["Nominal\nloss", "Training\nworst", "53-case\nworst", "Nominal\nfunction",
                                         "Training\nfunction", "+5 μm\nloss", "Nominal\nrotator b"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(caption)), caption)
    ax.tick_params(length=0, pad=7, colors=INK, labelsize=9.4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, dev in enumerate(PRIORITY):
        ax.text(-.331, 1-(2*i+1)/12, NAMES[dev], ha="left", va="center", color=INK,
                fontsize=10.5, weight="bold", transform=ax.transAxes)
        ax.axhline(2*i+1.5, color="white", lw=3.)
    ax.axvline(2.5, color="white", lw=3.5)
    fig.text(.042, .078, "The first three columns compare two-grid maxima. The last four use the less favorable of the two grid-wise changes.",
             fontsize=9.6, color=INK)
    fig.text(.042, .041, "Previous denotes the prior joint primary. Function means angle error, gain error or exterior disturbance. "
             "Colors saturate at ±40%.", fontsize=9.2, color=SLATE)
    save(fig, out/"guard_change.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DATA.parent/"figures")
    opt = parser.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    front(opt.folder, opt.out)
    change(opt.folder, opt.out)
