"""Render the circular-rotator intervention masks and finite path allocation."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from reproduction import geometry
from .guard_rotation import sources, bands, changed, read_csv
from .plot_joint import canvas, save, SLATE, INK, GREEN, GOLD, GREY


def main(dest):
    h, j = sources()[-2:]
    x, y = geometry.unit_centroids_mm()
    zones = bands()
    shifts = changed(h, j)
    effects = read_csv("guard_rotation_effects")
    fig = canvas("Why the circular rotator loses angle",
                 "Moving from free_11 to free_12. Both layouts meet the geometric manufacturing limits.",
                 (13.6, 5.9))
    left = fig.add_axes((.03, .20, .305, .61))
    left.set_aspect("equal")
    left.axis("off")
    left.set_title("52 additional substitutions", loc="left", fontsize=12, pad=14, color=INK)
    for selector, size, col in ((zones["shell"], 13, "#DEE7ED"),
                                (shifts & zones["inner"], 24, GREEN),
                                (shifts & ~zones["inner"], 24, GOLD)):
        left.scatter(10*x[selector], 10*y[selector], s=size, marker="s", color=col, linewidths=0.)
    for r in (7., 7.+8/3, 15.):
        left.add_patch(plt.Circle((0., 0.), r, linewidth=.8, edgecolor=GREY, fill=False, zorder=0))
    for j, (s, col) in enumerate((("24 inner", GREEN), ("28 other", GOLD))):
        left.text(0., 1.2-2.4*j, s, ha="center", va="center", fontsize=10.5, color=col, weight="bold")
    left.text(.5, -.08, "Each square marks one pillar centre.", ha="center", fontsize=9, color=SLATE,
              transform=left.transAxes)

    axes = [fig.add_axes((.445+.28*k, .225, .238, .515)) for k in range(2)]
    labels = ["Inner length", "Inner orientation", "Inner profile", "Outside inner ring",
              "R6 total", "Direct MAC total"]
    yy = np.array([0., 1., 2., 3., 4.35, 5.35])
    # Different colors for the two meshes to avoid confusion with the map.
    points = [("#29578A", "M30"), ("#875284", "M40")]
    for k, (ax, (field, title, units, limits, ticks)) in enumerate(zip(axes, (
            ("angle_deg", "Change in rotation angle", "degrees", (-.89, .49), [-.8, -.4, 0., .4]),
            ("anisotropy", "Change in nonconformality", r"$10^3\,\Delta b$", (-.29, .68), [-.2, 0., .2, .4, .6])),
            strict=True)):
        ax.set_yticks(yy, labels if not k else [], fontsize=9.5)
        ax.set_ylim(6., -.65)
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.set_xlabel(units, color=SLATE, fontsize=9.5)
        ax.tick_params(axis="y", length=0, pad=8, labelcolor=INK)
        ax.tick_params(axis="x", labelsize=8.5, length=3, color=GREY)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color(GREY)
        ax.set_title(title, loc="left", fontsize=11, pad=7, color=INK)
        ax.axvline(0, lw=1., color=GREY)
        ax.axhspan(3.7, 6, color="#F1F5F8", zorder=-1)
        for (col, label), offset in zip(points, (-.18, .18), strict=True):
            values = {(q["method"], q["section"], q["factor"]): float(q[field])*(1000 if k else 1)
                      for q in effects if q["mesh"] == label[1:]}
            path = [values["R6_F", "path1", key]
                    for key in ("retract", "angle", "profile", "extend", "remote")]
            data = [path[0]+path[3], path[1], path[2], path[4], sum(path),
                    values["MAC", "step", "secondary_to_primary"]]
            ax.barh(yy+offset, data, color=col, height=.26)
            for z, v in zip(yy+offset, data, strict=True):
                s = 1 if v >= 0 else -1
                ax.text(v+s*.014*(limits[1]-limits[0]), z, f"{v:+.3f}", va="center",
                        ha="left" if s == 1 else "right", color=col, fontsize=8.4)
    fig.legend(handles=[Line2D([], [], color=c, lw=6, label=l) for c, l in points], loc="upper left",
               ncol=2, frameon=False, bbox_to_anchor=(.436, .865), fontsize=10)
    fig.text(.042, .035, "The first four rows allocate the nominal R6 change along a shared-length path. "
             "Full-array MAC results validate the endpoints only.", color=SLATE, fontsize=9.5)
    save(fig, dest/"guard_rotation.png")


if __name__ == "__main__":
    main(Path(__file__).parent/"figures")
