"""Generate a Minimalist, Publication-Grade 1x7 Vector Legend of the 7 Real Solid Micropillars:
  paper/figures/seven_micropillar_legend.{png,pdf}

Clean, zero-clutter layout with ONLY the 7 real unit-cell geometries (Background + S0-S5)
and short single-line labels underneath.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Rectangle

from verification.study_v6_tomas_micro import shape_local_polygon
from .build_device_gallery import DEV_SHAPE_PAL

OUT_DIR = os.path.join(os.path.dirname(__file__), "figures")


def build_seven_micropillar_legend():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    th = np.radians(25.0)
    # 7 real solid micropillar geometries inside identical normalized [-0.5, 0.5]^2 unit cells
    items = [
        (0, np.array([0.56, 0.56, 0.0, 0, 0, 0, 0, 0, 0]),               "#C7D4E2", "#64748B", "Background"),
        (0, np.array([0.84, 0.28, th,  0, 0, 0, 0, 0, 0]),               DEV_SHAPE_PAL[0], "#16202A", "S0 Rectangle"),
        (1, np.array([0.90, 0.34, th,  0, 0, 0, 0, 0, 0]),               DEV_SHAPE_PAL[1], "#16202A", "S1 Ellipse"),
        (2, np.array([0.90, 0.28, th,  0, 0, 0, 0, 0, 0]),               DEV_SHAPE_PAL[2], "#16202A", "S2 Capsule"),
        (3, np.array([0.84, 0.40, th,  3.6, 0, 0, 0, 0, 0]),             DEV_SHAPE_PAL[3], "#16202A", "S3 Superellipse"),
        (4, np.array([0.92, 0.36, th,  0.55, 0, 0, 0, 0, 0]),            DEV_SHAPE_PAL[4], "#16202A", "S4 Fish"),
        (5, np.array([0.92, 0.42, th,  1.0, 0.52, 4.0, 1.25, 7.2, 1.8]), DEV_SHAPE_PAL[5], "#16202A", "S5 Gielis-9D"),
    ]

    fig, axes = plt.subplots(1, 7, figsize=(14.0, 2.35), dpi=300)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.94, bottom=0.18, wspace=0.16)

    for ax, (sid, pv, fc, ec, lbl) in zip(axes, items):
        ax.set_facecolor("#EDF2F7")
        # Clean unit cell boundary
        ax.add_patch(Rectangle(
            (-0.5, -0.5), 1.0, 1.0,
            facecolor="#EDF2F7", edgecolor="#94A3B8", linestyle="--", linewidth=1.0, zorder=1,
        ))
        npts = 4 if sid == 0 else 160
        pl = shape_local_polygon(sid, pv, n_pts=npts)
        c, s = np.cos(float(pv[2])), np.sin(float(pv[2]))
        pts = np.column_stack([pl[:, 0] * c - pl[:, 1] * s,
                               pl[:, 0] * s + pl[:, 1] * c])
        ax.add_patch(MplPolygon(
            pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=3,
        ))
        ax.set_xlim(-0.56, 0.56)
        ax.set_ylim(-0.56, 0.56)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        ax.text(0.0, -0.63, lbl, ha="center", va="top",
                fontsize=10.5, fontweight="bold", color="#0F172A")

    out_png = os.path.join(OUT_DIR, "seven_micropillar_legend.png")
    out_pdf = os.path.join(OUT_DIR, "seven_micropillar_legend.pdf")
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {out_png} & .pdf", flush=True)
    return out_png


if __name__ == "__main__":
    build_seven_micropillar_legend()
