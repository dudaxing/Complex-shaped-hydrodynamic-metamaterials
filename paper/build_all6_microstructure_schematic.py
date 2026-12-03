"""Build a Single-Sheet Publication-Grade Microstructure Schematic of ALL 6 Devices:
  paper/figures/all6_devices_microstructure_schematic.{png,pdf}

Features in ONE unified figure:
  - Top visual silhouette legend rendering the actual micro-pillar geometries (BG + S0-S5).
  - 2x3 card layout (Row 1: Circular Cloak / Concentrator / 60-deg Rotator;
    Row 2: Complex Cloak / Concentrator / 22.5-deg Rotator).
  - Each card pairs:
      (1) Full 50x50 (4x4 mm) exact vector CAD device blueprint (R1/R2 boundaries + 1.0 mm scale bar),
      (2) Connected 6x magnified 8x8-cell (640x640 um) microstructure zoom with 80 um lattice grid
          and 200 um scale bar clearly exposing every individual pillar shape & fluid channel,
      (3) Shape-family composition bar + key manufacturability & M25 performance specs.
"""

import os
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Polygon as MplPolygon, Rectangle, ConnectionPatch
from matplotlib.collections import PatchCollection

from reproduction.geometry import DOMAIN_SIZE_MM, N_UNITS, UNIT_SIZE_MM, unit_centroids_mm
from reproduction.plotting import _plot_shape_curves
from verification.study_v6_tomas_micro import shape_local_polygon
from verification.study_ellipse_reachability import ALL_SIX_DEVICES
from verification.study_reviewer_defense import reconstruct_all6_final_designs
from .build_device_gallery import DEV_SHAPE_PAL, DEV_FULL_NAMES, _add_scale_bar


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "verification", "data")
OUT_DIR = os.path.join(os.path.dirname(__file__), "figures")

# 8x8-cell (640 x 640 um) zoom boxes capturing Core -> R1 -> Oblique Shell -> R2 -> Background
SCHEM_ZOOM = {
    "circ_cloak": (0.40, 1.04, 0.40, 1.04),
    "circ_conc":  (0.40, 1.04, 0.40, 1.04),
    "circ_rot":   (0.40, 1.04, 0.40, 1.04),
    "comp_cloak": (0.32, 0.96, 0.16, 0.80),
    "comp_conc":  (0.32, 0.96, 0.16, 0.80),
    "comp_rot":   (0.32, 0.96, 0.16, 0.80),
}

SHAPE_SHORT = {
    0: "S0 Rect",
    1: "S1 Ellipse",
    2: "S2 Capsule",
    3: "S3 Superell.",
    4: "S4 Fish",
    5: "S5 Gielis-9D",
}


def _draw_device_polygons(ax, des, XC, YC, x_lim, y_lim, show_grid=False,
                          edge_lw=0.22, curve_lw=0.85, n_pts_curve=48, zoom_box=None):
    pitch = UNIT_SIZE_MM  # 0.08 mm = 80 um
    sh = des["shell_mask"]
    u_sid = des["unit_shape_id"]
    u_prm = des["unit_params"]
    x0, x1 = x_lim
    y0, y1 = y_lim
    pad = 0.10

    ax.set_facecolor("#EDF2F7")

    if show_grid:
        for g in np.arange(-2.0, 2.001, pitch):
            if x0 <= g <= x1:
                ax.axvline(g, color="#BDC7D1", ls=":", lw=0.55, zorder=1)
            if y0 <= g <= y1:
                ax.axhline(g, color="#BDC7D1", ls=":", lw=0.55, zorder=1)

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
            if not sh[i, j]:
                bg_polys.append(poly)
            else:
                by_shape[sid].append(poly)

    if bg_polys:
        ax.add_collection(PatchCollection(
            bg_polys, facecolor="#C7D4E2", edgecolor="#8A9FB2",
            linewidth=max(edge_lw * 0.75, 0.12), zorder=2,
        ))
    for sid in range(6):
        if by_shape[sid]:
            ax.add_collection(PatchCollection(
                by_shape[sid], facecolor=DEV_SHAPE_PAL[sid], edgecolor="#16202A",
                linewidth=edge_lw, zorder=3 + 0.05 * sid,
            ))

    _plot_shape_curves(ax, des["device_key"], color="#111111", lw=curve_lw, ls="--")

    if zoom_box is not None:
        zx0, zx1, zy0, zy1 = zoom_box
        ax.add_patch(Rectangle(
            (zx0, zy0), zx1 - zx0, zy1 - zy0,
            fill=False, edgecolor="#D62728", linewidth=1.25, zorder=14,
        ))

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])


def _draw_silhouette_legend_bar(fig):
    """Draw a sleek horizontal top legend strip with actual drawn vector icons of BG + S0-S5."""
    ax_leg = fig.add_axes([0.04, 0.892, 0.92, 0.044])
    ax_leg.set_xlim(0, 7.0)
    ax_leg.set_ylim(0, 1.0)
    ax_leg.axis("off")

    # Subtle rounded strip background
    ax_leg.add_patch(Rectangle(
        (0.02, 0.04), 6.96, 0.92, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        linewidth=0.9, zorder=0,
    ))

    # 7 building blocks: (sid, pvec, fc, ec, label)
    items = [
        (-1, np.array([0.56, 0.56, 0.0, 0, 0, 0, 0, 0, 0]), "#C7D4E2", "#64748B", "Background Square\n(44.8 μm, $K_0$)"),
        (0,  np.array([0.86, 0.30, np.radians(22), 0, 0, 0, 0, 0, 0]), DEV_SHAPE_PAL[0], "#16202A", "S0 Rectangle\n(Flat-Walled)"),
        (1,  np.array([0.92, 0.34, np.radians(22), 0, 0, 0, 0, 0, 0]), DEV_SHAPE_PAL[1], "#16202A", "S1 Ellipse\n($L_2$ Cornerless)"),
        (2,  np.array([0.92, 0.28, np.radians(22), 0, 0, 0, 0, 0, 0]), DEV_SHAPE_PAL[2], "#16202A", "S2 Capsule\n(0% Tip Pinch)"),
        (3,  np.array([0.86, 0.34, np.radians(22), 4.0, 0, 0, 0, 0, 0]), DEV_SHAPE_PAL[3], "#16202A", "S3 Superellipse\n($n \\neq 2$ Squircle)"),
        (4,  np.array([0.92, 0.34, np.radians(22), 0.45, 0, 0, 0, 0, 0]), DEV_SHAPE_PAL[4], "#16202A", "S4 Fish\n(Tapered Asym.)"),
        (5,  np.array([0.94, 0.34, np.radians(22), 1.0, 0.72, 4.0, 2.2, 4.8, 7.0]), DEV_SHAPE_PAL[5], "#16202A", "S5 Gielis / Active-9D\n(9D Morphospace)"),
    ]

    # Aspect ratio correction so icons are true geometric aspect in data coords
    fig_w, fig_h = fig.get_size_inches()
    ax_w_in = 0.92 * fig_w
    ax_h_in = 0.044 * fig_h
    x_per_in = 7.0 / ax_w_in
    y_per_in = 1.0 / ax_h_in
    icon_h_in = 0.34  # physical height of icon box in inches

    for k, (sid, pv, fc, ec, lbl) in enumerate(items):
        cx = k + 0.22
        cy = 0.50
        sid_eval = 0 if sid == -1 else sid
        npts = 4 if sid_eval == 0 else 64
        pl = shape_local_polygon(sid_eval, pv, n_pts=npts)
        th = float(pv[2])
        c, s = np.cos(th), np.sin(th)
        px = pl[:, 0] * c - pl[:, 1] * s
        py = pl[:, 0] * s + pl[:, 1] * c
        # Scale cleanly into physical inches then back to axes coordinates
        scale_in = icon_h_in * 0.92
        pts_x = cx + px * scale_in * x_per_in
        pts_y = cy + py * scale_in * y_per_in
        # Draw subtle 80 um unit-cell dashed frame around each icon
        hw = 0.5 * scale_in * x_per_in
        hh = 0.5 * scale_in * y_per_in
        ax_leg.add_patch(Rectangle((cx - hw, cy - hh), 2 * hw, 2 * hh,
                                   facecolor="#EDF2F7", edgecolor="#94A3B8", ls=":", lw=0.65, zorder=1))
        ax_leg.add_patch(MplPolygon(np.column_stack([pts_x, pts_y]), closed=True,
                                    facecolor=fc, edgecolor=ec, lw=0.8, zorder=2))
        ax_leg.text(cx + hw + 0.055, cy, lbl, ha="left", va="center",
                    fontsize=7.7, fontweight="bold", color="#1E293B", linespacing=1.18, zorder=3)


def build_all6_microstructure_schematic():
    t0 = time.time()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.4,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    designs, cap = reconstruct_all6_final_designs(DATA_DIR)
    with open(os.path.join(DATA_DIR, "reviewer_defense_results.json"), "r", encoding="utf-8") as f:
        rev = json.load(f)
    XC, YC = unit_centroids_mm(N_UNITS)

    fig = plt.figure(figsize=(19.6, 12.2), dpi=240)
    fig.suptitle(
        "Microstructure Schematic of All Six Hydrodynamic Metamaterial Devices (Strict Dual $\\geq 8.0\\,\\mu\\mathrm{m}$, Zero Overlaps)\n"
        "Full $50\\times 50$ ($4\\times 4\\,\\mathrm{mm}$) Multi-Family Super-Shape Layouts Paired with $6\\times$ Magnified Shell Details ($8\\times 8$ Unit Cells, $a=80\\,\\mu\\mathrm{m}$) & Family Composition",
        fontsize=12.0, fontweight="bold", y=0.980, color="#0F172A",
    )
    _draw_silhouette_legend_bar(fig)

    outer = GridSpec(2, 3, figure=fig, left=0.018, right=0.985, top=0.868, bottom=0.022,
                     wspace=0.085, hspace=0.175)

    panel_letters = ["a", "b", "c", "d", "e", "f"]
    for idx, dk in enumerate(ALL_SIX_DEVICES):
        r, c = idx // 3, idx % 3
        des = designs[dk]
        rec = cap["devices"][dk]["Current_Full_CoDesign"]
        m25 = rev["r1_m25_grid_convergence"]["devices"][dk]["M25"]
        zb = SCHEM_ZOOM[dk]

        # Inner 2x2 sub-grid per device card:
        # Left column: Full 50x50 device blueprint (spans both rows)
        # Right top: 6x magnified 8x8-cell microstructure zoom
        # Right bottom: Stacked shape-family bar + concise quantitative spec card
        sub = GridSpecFromSubplotSpec(
            2, 2, subplot_spec=outer[r, c],
            width_ratios=[1.68, 1.02], height_ratios=[1.48, 0.72],
            wspace=0.055, hspace=0.14,
        )

        # --- 1) Full 50x50 Blueprint ---
        ax_full = fig.add_subplot(sub[:, 0])
        _draw_device_polygons(
            ax_full, des, XC, YC, x_lim=(-2.0, 2.0), y_lim=(-2.0, 2.0),
            show_grid=False, edge_lw=0.17, curve_lw=0.85, n_pts_curve=36, zoom_box=zb,
        )
        _add_scale_bar(ax_full, 1.0, "1.0 mm", loc="lower right", fontsize=6.4)
        for sp_k in ("top", "right", "bottom", "left"):
            ax_full.spines[sp_k].set_color("#475569")
            ax_full.spines[sp_k].set_linewidth(0.95)

        # Clean inflow cue arrow on left margin inside fluid zone (bottom-left corner)
        ax_full.annotate("", xy=(-1.55, -1.78), xytext=(-1.92, -1.78),
                         arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=1.25), zorder=16)
        ax_full.text(-1.74, -1.70, "$\\mathbf{u}_\\infty$", ha="center", va="bottom",
                     fontsize=6.8, fontweight="bold", color="#0F172A",
                     bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.82), zorder=16)

        # --- 2) 6x Magnified 8x8-Cell Microstructure Zoom ---
        ax_zoom = fig.add_subplot(sub[0, 1])
        _draw_device_polygons(
            ax_zoom, des, XC, YC, x_lim=(zb[0], zb[1]), y_lim=(zb[2], zb[3]),
            show_grid=True, edge_lw=0.58, curve_lw=1.15, n_pts_curve=64, zoom_box=None,
        )
        _add_scale_bar(ax_zoom, 0.20, "200 μm", loc="lower right", fontsize=6.1)
        for sp_k in ("top", "right", "bottom", "left"):
            ax_zoom.spines[sp_k].set_color("#D62728")
            ax_zoom.spines[sp_k].set_linewidth(1.35)
        ax_zoom.set_title("6× Zoom ($8\\times 8$ cells, $a=80\\,\\mu\\mathrm{m}$)",
                          fontsize=7.4, fontweight="bold", color="#B91C1C", pad=3)

        # Crisp red leader lines connecting the zoom box on ax_full to ax_zoom!
        for (xy_a, xy_b) in [((zb[1], zb[3]), (zb[0], zb[3])),
                             ((zb[1], zb[2]), (zb[0], zb[2]))]:
            con = ConnectionPatch(
                xyA=xy_a, coordsA=ax_full.transData,
                xyB=xy_b, coordsB=ax_zoom.transData,
                color="#D62728", lw=0.85, ls="--", alpha=0.85, zorder=20,
            )
            fig.add_artist(con)

        # --- 3) Composition Bar + Spec Card ---
        ax_info = fig.add_subplot(sub[1, 1])
        ax_info.set_xlim(0, 100)
        ax_info.set_ylim(0, 1.0)
        ax_info.axis("off")

        sh_mask = des["shell_mask"]
        sids_sh = des["unit_shape_id"][sh_mask]
        n_sh = int(sh_mask.sum())
        counts = [int(np.sum(sids_sh == k)) for k in range(6)]
        pcts = [100.0 * cnt / max(n_sh, 1) for cnt in counts]

        # Horizontal 100% stacked composition bar at top of info card
        non_rect_pct = 100.0 * float(np.mean(sids_sh != 0))
        ax_info.text(0, 0.96, f"Shell Composition ({n_sh} units, {non_rect_pct:.0f}% non-Rect):",
                     ha="left", va="top", fontsize=6.8, fontweight="bold", color="#1E293B")
        left_x = 0.0
        for sid_k, pct in enumerate(pcts):
            if pct <= 0.1:
                continue
            ax_info.add_patch(Rectangle(
                (left_x, 0.64), pct, 0.19,
                facecolor=DEV_SHAPE_PAL[sid_k], edgecolor="white", linewidth=0.6, zorder=2,
            ))
            if pct >= 12.0:
                ax_info.text(left_x + 0.5 * pct, 0.735, f"{pct:.0f}%",
                             ha="center", va="center", fontsize=6.1, fontweight="bold",
                             color="white" if sid_k != 4 else "#1E293B", zorder=3)
            left_x += pct

        # Crisp spec summary text directly underneath bar
        if "rot" in dk:
            tgt_ang = 60.0 if dk == "circ_rot" else 22.5
            perf_line = f"Rot: {m25['polar_rot_deg']:+.1f}° (tgt +{tgt_ang:.1f}°)"
        else:
            tgt_g = 0.368 if "cloak" in dk else (1.500 if dk == "circ_conc" else 1.649)
            perf_line = f"Gain: {m25['polar_iso_gain']:.3f} (tgt {tgt_g:.3f})"

        spec_txt = (
            f"• $h_{{\\mathrm{{eff}}}}\\geq{rec['h_eff_min_um']:.1f}\\,\\mu\\mathrm{{m}}$, "
            f"$g_{{\\min}}={rec['min_clearance_um']:.1f}\\,\\mu\\mathrm{{m}}$, 0 ovlp\n"
            f"• {perf_line}\n"
            f"• $L_{{M25}}={m25['L_comb']:.3f}$ ($L_{{M20}}$: {rec['L_comb']:.3f}, "
            f"{(rec['L_comb']/cap['devices'][dk]['Paper_Original']['L_comb']-1)*100:+.1f}% vs Paper)"
        )
        ax_info.text(0, 0.56, spec_txt, ha="left", va="top", fontsize=6.6,
                     color="#1E293B", linespacing=1.35,
                     bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.65))

        # --- Card Title spanning over full + zoom cleanly ---
        fig.canvas.draw()
        p_full = ax_full.get_position()
        p_zoom = ax_zoom.get_position()
        card_cx = 0.5 * (p_full.x0 + p_zoom.x1)
        card_top = max(p_full.y1, p_zoom.y1) + 0.017
        fig.text(
            p_full.x0, card_top, f"({panel_letters[idx]}) {DEV_FULL_NAMES[dk]}",
            ha="left", va="bottom", fontsize=10.3, fontweight="bold", color="#0F172A",
        )

    out_png = os.path.join(OUT_DIR, "all6_devices_microstructure_schematic.png")
    out_pdf = os.path.join(OUT_DIR, "all6_devices_microstructure_schematic.pdf")
    fig.savefig(out_png, dpi=240)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} & .pdf ({time.time() - t0:.1f}s)", flush=True)
    return out_png


if __name__ == "__main__":
    build_all6_microstructure_schematic()
