"""Generate Complete Publication-Grade CAD Device Blueprints & Lithography Masks for ALL 6 Devices:

Outputs:
  1. paper/figures/FigS1_all6_device_blueprints.{pdf,png}
       2x3 Master Gallery of ALL 6 final strict >=8.0 um designed devices (full 50x50, 4x4 mm
       exact vector polygons colored by shape family, R1/R2 boundaries, scale bars & metrics).
  2. paper/figures/FigS2_circular_trio_cad_detail.{pdf,png}
       3x4 CAD & Lithography Detail Plate for Circular Cloak, Circular Concentrator & Circular 60 deg Rotator:
       [Full 50x50 Shape-Coded | Full 50x50 Binary Photomask | 5x Zoom Current (>=8 um) | 5x Zoom Original Paper]
  3. paper/figures/FigS3_complex_trio_cad_detail.{pdf,png}
       3x4 CAD & Lithography Detail Plate for Complex Cloak, Complex Concentrator & Complex 22.5 deg Rotator.
  4. paper/figures/devices/device_01_circ_cloak.png ... device_06_comp_rot.png
       6 standalone ultra-high-resolution individual device blueprints (full 50x50 CAD + 5x zoomed shell
       + binary fabrication mask + exact composition & M25/tolerance spec card).

Usage:
  C:\\ProgramData\\anaconda3\\python.exe -m paper.build_device_gallery
"""

import os
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon as MplPolygon, Rectangle, Patch
from matplotlib.collections import PatchCollection

from reproduction.geometry import (
    DOMAIN_SIZE_MM, N_UNITS, UNIT_SIZE_MM, unit_centroids_mm,
)
from reproduction.homogenization import build_or_load_database, design_device_units
from reproduction.plotting import _plot_shape_curves
from verification.study_v6_tomas_micro import shape_local_polygon, SHAPE_NAMES
from verification.study_ellipse_reachability import ALL_SIX_DEVICES
from verification.study_reviewer_defense import reconstruct_all6_final_designs
from .nature_style import (
    MM_TO_IN, DOUBLE_COL_IN, PAL,
    apply_nature_rc, add_panel_label, save_nature_fig,
)


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "verification", "data")
PAPER50_PATH = os.path.join(ROOT, "reproduction", "data", "stokes_database_50x50.npz")
OUT_DIR = os.path.join(os.path.dirname(__file__), "figures")
DEV_DIR = os.path.join(OUT_DIR, "devices")

# High-contrast colorblind-safe 6-family shape palette (distinct Fish gold vs Gielis crimson)
DEV_SHAPE_PAL = {
    0: "#5D6D7E",  # S0 Rectangle (slate)
    1: "#0072B2",  # S1 Ellipse (blue)
    2: "#009E73",  # S2 Capsule (green)
    3: "#6C5CE7",  # S3 Superellipse (violet)
    4: "#F0B429",  # S4 Fish (gold)
    5: "#C0392B",  # S5 Gielis / Active-9D (crimson)
}

DEV_FULL_NAMES = {
    "circ_cloak": "Circular Cloak",
    "circ_conc":  "Circular Concentrator",
    "circ_rot":   "Circular 60° Rotator",
    "comp_cloak": "Complex Cloak",
    "comp_conc":  "Complex Concentrator",
    "comp_rot":   "Complex 22.5° Rotator",
}

DEV_FILE_STEMS = {
    "circ_cloak": "device_01_circ_cloak",
    "circ_conc":  "device_02_circ_conc",
    "circ_rot":   "device_03_circ_rot",
    "comp_cloak": "device_04_comp_cloak",
    "comp_conc":  "device_05_comp_conc",
    "comp_rot":   "device_06_comp_rot",
}

# 10x10 cell (0.80 x 0.80 mm) zoom windows aligned cleanly to 0.08 mm cell edges
# spanning core -> inner R1 -> oblique shell -> outer R2 -> background
ZOOM_BOXES = {
    "circ_cloak": (0.32, 1.12, 0.32, 1.12),
    "circ_conc":  (0.32, 1.12, 0.32, 1.12),
    "circ_rot":   (0.32, 1.12, 0.32, 1.12),
    "comp_cloak": (0.32, 1.12, 0.16, 0.96),
    "comp_conc":  (0.32, 1.12, 0.16, 0.96),
    "comp_rot":   (0.32, 1.12, 0.16, 0.96),
}


def _add_scale_bar(ax, length_mm, label_txt, loc="lower right",
                   bar_color="#111111", bg_alpha=0.88, fontsize=5.6):
    """Draw a crisp physical scale bar inside a clean white pill box."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    W = x1 - x0
    H = y1 - y0
    pad_x = 0.045 * W
    pad_y = 0.045 * H
    box_w = length_mm + 0.05 * W
    box_h = 0.088 * H
    if loc == "lower right":
        bx = x1 - pad_x - box_w
        by = y0 + pad_y
    else:
        bx = x0 + pad_x
        by = y0 + pad_y

    ax.add_patch(Rectangle(
        (bx, by), box_w, box_h,
        facecolor="white", edgecolor="#AAB7B8", lw=0.45, alpha=bg_alpha, zorder=18,
    ))
    sx0 = bx + 0.5 * (box_w - length_mm)
    sy = by + 0.30 * box_h
    ax.plot([sx0, sx0 + length_mm], [sy, sy], color=bar_color, lw=1.6,
            solid_capstyle="butt", zorder=19)
    ax.text(sx0 + 0.5 * length_mm, by + 0.52 * box_h, label_txt,
            ha="center", va="bottom", fontsize=fontsize, fontweight="bold",
            color=bar_color, zorder=19)


def _draw_tomas_device(ax, des, XC, YC, x_lim=(-2.0, 2.0), y_lim=(-2.0, 2.0),
                       mode="shape_family", show_curves=True, curve_lw=0.75,
                       n_pts_curve=44, edge_lw=0.18, zoom_box=None,
                       scale_bar_mm=None, scale_label=None, scale_fs=5.5):
    """Render exact physical-scale (mm) vector polygons of a TOMAS/multi-family 50x50 design."""
    pitch = UNIT_SIZE_MM  # 0.08 mm = 80 um
    sh = des["shell_mask"]
    u_sid = des["unit_shape_id"]
    u_prm = des["unit_params"]
    x0, x1 = x_lim
    y0, y1 = y_lim
    pad = 0.10

    if mode == "photomask":
        ax.set_facecolor("#FFFFFF")
        bg_fc, bg_ec = "#16202A", "none"
    else:
        ax.set_facecolor("#EBF1F6")
        bg_fc, bg_ec = "#C5D2DF", "#8A9FB2"

    bg_polys = []
    by_shape = {k: [] for k in range(6)}

    for i in range(N_UNITS):
        cx = float(XC[i, 0])
        if cx < x0 - pad or cx > x1 + pad:
            continue
        for j in range(N_UNITS):
            cy = float(YC[i, j])
            if cy < y0 - pad or cy > y1 + pad:
                continue
            sid = int(u_sid[i, j])
            pvec = u_prm[i, j]
            npts = 4 if sid == 0 else n_pts_curve
            pl = shape_local_polygon(sid, pvec, n_pts=npts) * pitch
            th = float(pvec[2])
            c, s = np.cos(th), np.sin(th)
            pts = np.column_stack([cx + pl[:, 0] * c - pl[:, 1] * s,
                                   cy + pl[:, 0] * s + pl[:, 1] * c])
            poly = MplPolygon(pts, closed=True)
            if sh[i, j]:
                by_shape[sid].append(poly)
            else:
                bg_polys.append(poly)

    if bg_polys:
        ax.add_collection(PatchCollection(
            bg_polys, facecolor=bg_fc, edgecolor=bg_ec,
            linewidths=(0.0 if mode == "photomask" else max(edge_lw * 0.75, 0.12)),
            zorder=2,
        ))
    for sid in range(6):
        if not by_shape[sid]:
            continue
        if mode == "photomask":
            fc, ec, lw = "#16202A", "none", 0.0
        else:
            fc, ec, lw = DEV_SHAPE_PAL[sid], "#1B2631", edge_lw
        ax.add_collection(PatchCollection(
            by_shape[sid], facecolor=fc, edgecolor=ec, linewidths=lw, zorder=3,
        ))

    if show_curves:
        c_col = "#E74C3C" if mode == "photomask" else "#1B2631"
        _plot_shape_curves(ax, des["device_key"], color=c_col, lw=curve_lw, ls="--")

    if zoom_box is not None:
        zx0, zx1, zy0, zy1 = zoom_box
        ax.add_patch(Rectangle(
            (zx0, zy0), zx1 - zx0, zy1 - zy0,
            fill=False, edgecolor="#D91E18", lw=1.05, ls="-", zorder=12,
        ))

    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    for spn in ax.spines.values():
        spn.set_edgecolor("#566573")
        spn.set_linewidth(0.65)

    if scale_bar_mm is not None and scale_label is not None:
        _add_scale_bar(ax, scale_bar_mm, scale_label, fontsize=scale_fs)


def _draw_paper_device(ax, pdes, x_lim=(-2.0, 2.0), y_lim=(-2.0, 2.0),
                       show_curves=True, curve_lw=0.75, edge_lw=0.40,
                       scale_bar_mm=None, scale_label=None, scale_fs=5.5):
    """Render exact physical-scale (mm) vector polygons of Original Paper's rectangular design."""
    ax.set_facecolor("#EBF1F6")
    X, Y = pdes["X"], pdes["Y"]
    W = pdes["unit_w"] * UNIT_SIZE_MM
    H = pdes["unit_h"] * UNIT_SIZE_MM
    TH = pdes["unit_th"]
    sh = pdes["shell_mask"]
    x0, x1 = x_lim
    y0, y1 = y_lim
    pad = 0.10

    bg_polys, sh_polys = [], []
    for i in range(N_UNITS):
        cx = float(X[i, 0])
        if cx < x0 - pad or cx > x1 + pad:
            continue
        for j in range(N_UNITS):
            cy = float(Y[i, j])
            if cy < y0 - pad or cy > y1 + pad:
                continue
            hw, hh = 0.5 * float(W[i, j]), 0.5 * float(H[i, j])
            c, s = np.cos(float(TH[i, j])), np.sin(float(TH[i, j]))
            pts = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
            rot = np.column_stack([cx + pts[:, 0] * c - pts[:, 1] * s,
                                   cy + pts[:, 0] * s + pts[:, 1] * c])
            poly = MplPolygon(rot, closed=True)
            if sh[i, j]:
                sh_polys.append(poly)
            else:
                bg_polys.append(poly)

    if bg_polys:
        ax.add_collection(PatchCollection(
            bg_polys, facecolor="#C5D2DF", edgecolor="#8A9FB2", linewidths=max(edge_lw * 0.7, 0.15), zorder=2,
        ))
    if sh_polys:
        ax.add_collection(PatchCollection(
            sh_polys, facecolor="#8B5A2B", edgecolor="#1B2631", linewidths=edge_lw, alpha=0.88, zorder=3,
        ))
    if show_curves:
        _plot_shape_curves(ax, pdes["device_key"], color="#1B2631", lw=curve_lw, ls="--")

    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    for spn in ax.spines.values():
        spn.set_edgecolor("#C0392B")
        spn.set_linewidth(0.75)

    if scale_bar_mm is not None and scale_label is not None:
        _add_scale_bar(ax, scale_bar_mm, scale_label, fontsize=scale_fs)


def _legend_handles_6family():
    labels = [
        ("Background Square (44.8 μm)", "#C5D2DF", "#8A9FB2"),
        ("S0 Rectangle",                DEV_SHAPE_PAL[0], "#1B2631"),
        ("S1 Ellipse",                  DEV_SHAPE_PAL[1], "#1B2631"),
        ("S2 Capsule",                  DEV_SHAPE_PAL[2], "#1B2631"),
        ("S3 Superellipse",             DEV_SHAPE_PAL[3], "#1B2631"),
        ("S4 Fish",                     DEV_SHAPE_PAL[4], "#1B2631"),
        ("S5 Gielis / Active-9D",       DEV_SHAPE_PAL[5], "#1B2631"),
    ]
    return [Patch(facecolor=fc, edgecolor=ec, lw=0.6, label=lbl) for lbl, fc, ec in labels]


# ==============================================================================
# 1. FigS1: Master 2x3 Gallery of ALL 6 Final Designed Devices (Full 50x50 CAD)
# ==============================================================================
def build_figS1_all6_gallery(designs, cap, rd, XC, YC):
    apply_nature_rc()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 152.0 * MM_TO_IN))
    gs = GridSpec(2, 3, figure=fig, left=0.025, right=0.985, top=0.955, bottom=0.118,
                  wspace=0.10, hspace=0.25)

    panel_tags = ["a", "b", "c", "d", "e", "f"]
    r1_devs = rd["r1_m25_grid_convergence"]["devices"]

    for idx, dk in enumerate(ALL_SIX_DEVICES):
        r, c_i = divmod(idx, 3)
        ax = fig.add_subplot(gs[r, c_i])
        des = designs[dk]
        ev = cap["devices"][dk]["Current_Full_CoDesign"]
        m25 = r1_devs[dk]["M25"]

        _draw_tomas_device(
            ax, des, XC, YC, x_lim=(-2.0, 2.0), y_lim=(-2.0, 2.0),
            mode="shape_family", show_curves=True, curve_lw=0.65,
            n_pts_curve=36, edge_lw=0.16, zoom_box=ZOOM_BOXES[dk],
            scale_bar_mm=1.0, scale_label="1.0 mm", scale_fs=5.4,
        )
        add_panel_label(ax, panel_tags[idx], x=-0.02, y=1.025, fontsize=9.0)
        ax.set_title(f"{DEV_FULL_NAMES[dk]}", fontsize=7.5, fontweight="bold", pad=4.0, color=PAL["dark"])

        n_sh = int(des["shell_mask"].sum())
        nonrect = ev["frac_nonrect_cells"] * 100.0
        n9d = ev["frac_unlocked_9d_cells"] * 100.0
        if "rot" in dk:
            perf_s = f"Rot {m25['polar_rot_deg']:+.1f}° (tgt +{m25['target_rot_deg']:.1f}°) | $L_{{M25}}$={m25['L_comb']:.3f}"
        else:
            perf_s = f"Gain {m25['polar_iso_gain']:.3f} (tgt {m25['target_gain']:.3f}) | $L_{{M25}}$={m25['L_comb']:.3f}"
        sub_txt = (f"{n_sh} shell units ({nonrect:.0f}% non-Rect, {n9d:.0f}% 9D) | "
                   f"$h_{{\\mathrm{{eff}}}}$≥{ev['h_eff_min_um']:.1f}, $g$≥{ev['min_clearance_um']:.1f} μm\n"
                   f"{perf_s}")
        ax.text(0.50, -0.025, sub_txt, transform=ax.transAxes, ha="center", va="top",
                fontsize=5.35, color="#2C3E50", linespacing=1.22)

    fig.legend(
        handles=_legend_handles_6family(), loc="lower center",
        bbox_to_anchor=(0.50, 0.008), ncol=4, frameon=True,
        facecolor="white", edgecolor="#CCCCCC", fontsize=5.8,
        columnspacing=1.2, handlelength=1.4,
    )
    return save_nature_fig(fig, OUT_DIR, "FigS1_all6_device_blueprints", png_dpi=600)


# ==============================================================================
# 2 & 3. FigS2 (Circular Trio) & FigS3 (Complex Trio): 3x4 Detailed CAD Plates
# ==============================================================================
def build_trio_cad_plate(dev_keys, stem, designs, paper_designs, cap, rd, XC, YC):
    apply_nature_rc()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 155.0 * MM_TO_IN))
    gs = GridSpec(3, 4, figure=fig, left=0.045, right=0.985, top=0.922, bottom=0.082,
                  wspace=0.09, hspace=0.19)

    col_titles = [
        "Full 50×50 Layout\n(Shape-Coded CAD)",
        "Binary Lithography Mask\n(Solid/Fluid Channels)",
        "5× Zoom: Current Final\n(800×800 μm, ≥8.0 μm)",
        "5× Zoom: Original Paper\n(800×800 μm, Rect Only)",
    ]
    row_tags = [("a", "b", "c", "d"), ("e", "f", "g", "h"), ("i", "j", "k", "l")]
    r1_devs = rd["r1_m25_grid_convergence"]["devices"]

    for r, dk in enumerate(dev_keys):
        des = designs[dk]
        pdes = paper_designs[dk]
        ev = cap["devices"][dk]["Current_Full_CoDesign"]
        m25 = r1_devs[dk]["M25"]
        zb = ZOOM_BOXES[dk]
        zx_lim = (zb[0], zb[1])
        zy_lim = (zb[2], zb[3])

        # Col 0: Full 50x50 Shape-Coded
        ax0 = fig.add_subplot(gs[r, 0])
        _draw_tomas_device(
            ax0, des, XC, YC, x_lim=(-2.0, 2.0), y_lim=(-2.0, 2.0),
            mode="shape_family", show_curves=True, curve_lw=0.60,
            n_pts_curve=32, edge_lw=0.14, zoom_box=zb,
            scale_bar_mm=1.0, scale_label="1 mm", scale_fs=5.0,
        )
        add_panel_label(ax0, row_tags[r][0], x=-0.04, y=1.02, fontsize=8.4)
        ax0.set_ylabel(DEV_FULL_NAMES[dk], fontsize=7.0, fontweight="bold", labelpad=5.0, color=PAL["dark"])

        # Col 1: Full 50x50 Binary Lithography Mask
        ax1 = fig.add_subplot(gs[r, 1])
        _draw_tomas_device(
            ax1, des, XC, YC, x_lim=(-2.0, 2.0), y_lim=(-2.0, 2.0),
            mode="photomask", show_curves=True, curve_lw=0.55,
            n_pts_curve=32, edge_lw=0.0, zoom_box=zb,
            scale_bar_mm=1.0, scale_label="1 mm", scale_fs=5.0,
        )
        add_panel_label(ax1, row_tags[r][1], x=-0.04, y=1.02, fontsize=8.4)

        # Col 2: 5x Zoomed Current Final (>=8 um super-shapes)
        ax2 = fig.add_subplot(gs[r, 2])
        _draw_tomas_device(
            ax2, des, XC, YC, x_lim=zx_lim, y_lim=zy_lim,
            mode="shape_family", show_curves=True, curve_lw=0.85,
            n_pts_curve=64, edge_lw=0.45, zoom_box=None,
            scale_bar_mm=0.20, scale_label="200 μm", scale_fs=5.0,
        )
        add_panel_label(ax2, row_tags[r][2], x=-0.04, y=1.02, fontsize=8.4)
        for spn in ax2.spines.values():
            spn.set_edgecolor(PAL["curr"])
            spn.set_linewidth(0.95)
        ax2.text(
            0.03, 0.965,
            f"$h_{{\\mathrm{{eff}}}}$≥{ev['h_eff_min_um']:.1f}, $g$≥{ev['min_clearance_um']:.1f} μm\n$L_{{M25}}$={m25['L_comb']:.3f}",
            transform=ax2.transAxes, ha="left", va="top", fontsize=5.1, fontweight="bold",
            color=PAL["curr"],
            bbox=dict(fc="white", ec=PAL["curr"], lw=0.45, alpha=0.90, pad=1.6),
            zorder=20,
        )

        # Col 3: 5x Zoomed Original Paper (Rect only)
        ax3 = fig.add_subplot(gs[r, 3])
        _draw_paper_device(
            ax3, pdes, x_lim=zx_lim, y_lim=zy_lim,
            show_curves=True, curve_lw=0.85, edge_lw=0.45,
            scale_bar_mm=0.20, scale_label="200 μm", scale_fs=5.0,
        )
        add_panel_label(ax3, row_tags[r][3], x=-0.04, y=1.02, fontsize=8.4)
        p_L = cap["devices"][dk]["Paper_Original"]["L_comb"]
        ax3.text(
            0.03, 0.965,
            f"Paper Rect Only\n$L_{{M20}}$={p_L:.3f}",
            transform=ax3.transAxes, ha="left", va="top", fontsize=5.1, fontweight="bold",
            color=PAL["paper"],
            bbox=dict(fc="white", ec=PAL["paper"], lw=0.45, alpha=0.90, pad=1.6),
            zorder=20,
        )

        if r == 0:
            for ax_c, ttl in zip([ax0, ax1, ax2, ax3], col_titles):
                ax_c.set_title(ttl, fontsize=6.6, fontweight="bold", pad=11.0, color=PAL["dark"])

    handles = _legend_handles_6family() + [
        Patch(facecolor="#8B5A2B", edgecolor="#1B2631", lw=0.6, alpha=0.88, label="Original Paper Rect"),
    ]
    fig.legend(
        handles=handles, loc="lower center",
        bbox_to_anchor=(0.51, 0.008), ncol=4, frameon=True,
        facecolor="white", edgecolor="#CCCCCC", fontsize=5.7,
        columnspacing=1.1, handlelength=1.35,
    )
    return save_nature_fig(fig, OUT_DIR, stem, png_dpi=600)


# ==============================================================================
# 4. Individual Ultra-High-Resolution Standalone Device Blueprints (All 6)
# ==============================================================================
def build_standalone_device_plate(dk, des, pdes, cap, rd, XC, YC):
    apply_nature_rc()
    fig = plt.figure(figsize=(10.5, 6.2), dpi=300)
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.62, 1.0, 1.0], height_ratios=[1.0, 1.0],
                  left=0.025, right=0.98, top=0.895, bottom=0.095, wspace=0.14, hspace=0.22)

    ev = cap["devices"][dk]["Current_Full_CoDesign"]
    ev_p = cap["devices"][dk]["Paper_Original"]
    m25 = rd["r1_m25_grid_convergence"]["devices"][dk]["M25"]
    tol = rd["r2_fabrication_tolerance"]["devices"][dk]
    zb = ZOOM_BOXES[dk]
    zx_lim, zy_lim = (zb[0], zb[1]), (zb[2], zb[3])

    fig.suptitle(
        f"{DEV_FULL_NAMES[dk]} — Final Strict ≥8.0 μm Multi-Family Super-Shape Blueprint (50×50 Array, 4.0 × 4.0 mm)",
        fontsize=11.0, fontweight="bold", y=0.962, color=PAL["dark"],
    )

    # Left spanning both rows: Giant Full 50x50 Shape-Coded CAD Blueprint
    ax_main = fig.add_subplot(gs[:, 0])
    _draw_tomas_device(
        ax_main, des, XC, YC, x_lim=(-2.0, 2.0), y_lim=(-2.0, 2.0),
        mode="shape_family", show_curves=True, curve_lw=0.95,
        n_pts_curve=48, edge_lw=0.22, zoom_box=zb,
        scale_bar_mm=1.0, scale_label="1.0 mm", scale_fs=7.5,
    )
    ax_main.set_title("Complete 50×50 Assembled Microstructure (Color = Shape Family)", fontsize=8.6, pad=5)

    # Top-Mid: 5x Zoomed Current Shell
    ax_zc = fig.add_subplot(gs[0, 1])
    _draw_tomas_device(
        ax_zc, des, XC, YC, x_lim=zx_lim, y_lim=zy_lim,
        mode="shape_family", show_curves=True, curve_lw=1.05,
        n_pts_curve=72, edge_lw=0.55, zoom_box=None,
        scale_bar_mm=0.20, scale_label="200 μm", scale_fs=6.8,
    )
    ax_zc.set_title("5× Zoom: Current Final (800×800 μm)", fontsize=8.0, color=PAL["curr"], pad=4)

    # Top-Right: 5x Zoomed Original Paper Shell
    ax_zp = fig.add_subplot(gs[0, 2])
    _draw_paper_device(
        ax_zp, pdes, x_lim=zx_lim, y_lim=zy_lim,
        show_curves=True, curve_lw=1.05, edge_lw=0.55,
        scale_bar_mm=0.20, scale_label="200 μm", scale_fs=6.8,
    )
    ax_zp.set_title("5× Zoom: Original Paper (Rect Only)", fontsize=8.0, color=PAL["paper"], pad=4)

    # Bottom-Mid: Full 50x50 Binary Photomask
    ax_mask = fig.add_subplot(gs[1, 1])
    _draw_tomas_device(
        ax_mask, des, XC, YC, x_lim=(-2.0, 2.0), y_lim=(-2.0, 2.0),
        mode="photomask", show_curves=True, curve_lw=0.65,
        n_pts_curve=36, edge_lw=0.0, zoom_box=None,
        scale_bar_mm=1.0, scale_label="1.0 mm", scale_fs=6.5,
    )
    ax_mask.set_title("Lithography Photomask (Solid/Fluid)", fontsize=8.0, pad=4)

    # Bottom-Right: Shape Composition Breakdown + Quantitative Spec Card
    ax_stat = fig.add_subplot(gs[1, 2])
    counts = ev["shape_counts"]
    n_sh = int(des["shell_mask"].sum())
    names = ["Rect", "Ellipse", "Capsule", "Superell.", "Fish", "Gielis/9D"]
    vals = [counts.get(SHAPE_NAMES[k], 0) / max(n_sh, 1) * 100.0 for k in range(6)]
    cols = [DEV_SHAPE_PAL[k] for k in range(6)]
    y_pos = np.arange(6)
    bars = ax_stat.barh(y_pos, vals, color=cols, edgecolor="#1B2631", lw=0.45, height=0.65)
    for b, v, k in zip(bars, vals, range(6)):
        cnt = counts.get(SHAPE_NAMES[k], 0)
        ax_stat.text(v + 1.2, b.get_y() + b.get_height() / 2.0, f"{v:.1f}% ({cnt})",
                     va="center", ha="left", fontsize=6.5, color="#1C2833")
    ax_stat.set_yticks(y_pos)
    ax_stat.set_yticklabels(names, fontsize=6.8)
    ax_stat.invert_yaxis()
    ax_stat.set_xlim(0, max(vals) * 1.48 + 5)
    ax_stat.set_xlabel("Shell unit share (%)", fontsize=7.0)
    ax_stat.set_title(f"Shell Composition ({n_sh} Units, {ev['frac_unlocked_9d_cells']*100:.1f}% 9D)", fontsize=7.8, pad=4)
    ax_stat.grid(axis="x", ls=":", alpha=0.45)

    # Compact verified performance banner along bottom
    if "rot" in dk:
        core_str = (f"Core Rot: {ev_p['polar_rot_deg']:+.1f}° → {m25['polar_rot_deg']:+.2f}° "
                    f"(Target +{m25['target_rot_deg']:.1f}°) | Gain: {m25['polar_iso_gain']:.3f}")
    else:
        core_str = (f"Core Gain: {ev_p['polar_iso_gain']:.3f} → {m25['polar_iso_gain']:.4f} "
                    f"(Target {m25['target_gain']:.4f}) | Rot: {m25['polar_rot_deg']:+.2f}°")
    banner = (
        f"M25 (1250×1250, {m25['ndof']/1e6:.2f}M DOFs):  L = {m25['L_comb']:.4f} (Paper {ev_p['L_comb']:.4f})  |  "
        f"{core_str}  |  h_eff ≥ {ev['h_eff_min_um']:.1f} μm, g_min = {ev['min_clearance_um']:.1f} μm, 0 overlaps  |  "
        f"±0.5 μm Etch Tol: worst L = {tol['worst_L_within_pm0p5']:.4f} (-{tol['worst_beats_paper_pct_pm0p5']:.1f}% vs Paper)"
    )
    fig.text(0.50, 0.015, banner, ha="center", va="bottom", fontsize=7.0, fontweight="bold",
             color="#154360",
             bbox=dict(boxstyle="round,pad=0.35", fc="#EBF5FB", ec=PAL["curr"], lw=0.7))

    os.makedirs(DEV_DIR, exist_ok=True)
    out_png = os.path.join(DEV_DIR, f"{DEV_FILE_STEMS[dk]}.png")
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def main():
    t0 = time.time()
    print("=== Building Complete CAD Blueprints & Lithography Masks for ALL 6 Devices ===", flush=True)
    designs, cap = reconstruct_all6_final_designs(DATA_DIR)
    rd = json.load(open(os.path.join(DATA_DIR, "reviewer_defense_results.json"), encoding="utf-8"))
    paper50_db = build_or_load_database(PAPER50_PATH, N=50)
    paper_designs = {dk: design_device_units(dk, paper50_db) for dk in ALL_SIX_DEVICES}
    XC, YC = unit_centroids_mm(N_UNITS)

    p1 = build_figS1_all6_gallery(designs, cap, rd, XC, YC)
    print(f"  [1/3] FigS1_all6_device_blueprints -> {p1[1]}", flush=True)

    p2 = build_trio_cad_plate(
        ["circ_cloak", "circ_conc", "circ_rot"],
        "FigS2_circular_trio_cad_detail",
        designs, paper_designs, cap, rd, XC, YC,
    )
    print(f"  [2/3] FigS2_circular_trio_cad_detail -> {p2[1]}", flush=True)

    p3 = build_trio_cad_plate(
        ["comp_cloak", "comp_conc", "comp_rot"],
        "FigS3_complex_trio_cad_detail",
        designs, paper_designs, cap, rd, XC, YC,
    )
    print(f"  [3/3] FigS3_complex_trio_cad_detail -> {p3[1]}", flush=True)

    for dk in ALL_SIX_DEVICES:
        out_p = build_standalone_device_plate(dk, designs[dk], paper_designs[dk], cap, rd, XC, YC)
        print(f"  [Standalone] {dk:10s} -> {out_p}", flush=True)

    print(f"=== Done in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
