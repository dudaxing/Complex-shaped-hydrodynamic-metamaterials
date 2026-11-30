"""Paper-Aligned 1-to-1 Visual Comparison Figures (figV34 - figV37):
Follows the EXACT figure lineup, boundary conditions (1.0 Pa no-slip walls), observation lines,
and colormaps of Zhu et al. (Int. J. Heat Mass Transfer 269, 2026, 129131):

  - figV34_paper_fig3_db_and_errors_cmp.png    : Mirrors Paper Fig. 3 (all 6 devices pixel-wise
                                                  TRUE fixed-lattice d_SPD error maps: Paper vs Current)
  - figV35_paper_fig4_unit_validation_cmp.png  : Mirrors Paper Fig. 4 (kappa_1, kappa_2, kappa_3
                                                  Continuum vs Paper Fixed-Lat vs Current Fixed-Lat + diagonal)
  - figV36_paper_fig5_circular_all3_cmp.png    : Mirrors Paper Fig. 5 (all 3 circular L->R cases:
                                                  Pressure+Isobars, Streamlines, & Fig. 5m-o obs lines)
  - figV37_paper_fig7_complex_all6_cmp.png     : Mirrors Paper Fig. 7 (all 6 complex L->R AND T->B cases:
                                                  Pressure+Isobars, Streamlines, & Fig. 7d-f,j-l obs lines)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Rectangle
from matplotlib.gridspec import GridSpec

from reproduction.geometry import DOMAIN_SIZE_MM, N_UNITS, get_device_boundaries
from reproduction.plotting import (
    WAVELIGHT_CMAP, PARULA_CMAP, _plot_shape_curves, _add_flow_arrow,
)
from .study_v6_tomas_micro import shape_world_polygon
from .study_ellipse_reachability import ALL_SIX_DEVICES


DEV_NAMES = {
    "circ_cloak": "Circular Cloak",
    "circ_conc":  "Circular Concentrator",
    "circ_rot":   "Circular 60° Rotator",
    "comp_cloak": "Complex Cloak",
    "comp_conc":  "Complex Concentrator",
    "comp_rot":   "Complex 22.5° Rotator",
}


def _pub_rc():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


# ==============================================================================
# figV34: Paper Fig. 3 Comparison — All 6 Devices Pixel-Wise TRUE d_SPD Error Maps
# ==============================================================================
def plot_figV34_paper_fig3_cmp(data, npz, out_path):
    _pub_rc()
    fig = plt.figure(figsize=(17.6, 13.0), dpi=220)
    gs = GridSpec(3, 6, figure=fig, height_ratios=[0.95, 1.0, 1.0],
                  left=0.04, right=0.955, top=0.895, bottom=0.055, wspace=0.34, hspace=0.35)

    fig.suptitle(
        "Paper Fig. 3 (1-to-1 Audit): Apparent vs. TRUE Fixed-Lattice Unit Matching Error Across All 6 Devices\n"
        "Paper 50×50 Rectangular DB (Hidden Fixed-Lattice Coupling Error)  vs.  Current Unified Strict ≥8 μm Library (100,741 Entries)",
        fontsize=12.6, fontweight="bold", y=0.965,
    )

    # Top row: (left) 6-device bar comparison Paper Apparent vs Paper TRUE vs Current TRUE; (right) 3D Vol progression
    ax_bar = fig.add_subplot(gs[0, 0:4])
    x = np.arange(6)
    f3 = data["fig3_unit_errors"]
    p_app = [f3[dk]["paper_repro_apparent_sigma_pct"] for dk in ALL_SIX_DEVICES]
    p_tru = [f3[dk]["paper_true_fixed_lattice_mean_sigma_pct"] for dk in ALL_SIX_DEVICES]
    c_tru = [f3[dk]["curr_on_paper_field_mean_sigma_pct"] for dk in ALL_SIX_DEVICES]
    p_d   = [f3[dk]["paper_true_fixed_lattice_mean_dspd"] for dk in ALL_SIX_DEVICES]
    c_d   = [f3[dk]["curr_on_paper_field_mean_dspd"] for dk in ALL_SIX_DEVICES]

    w = 0.25
    ax_bar.bar(x - w, p_app, w, color="#f5b7b1", edgecolor="#c0392b", lw=0.8, hatch="//",
               label="Paper Apparent σ (Flawed R·K(0)·Rᵀ, Fig. 3c–d)")
    ax_bar.bar(x,     p_tru, w, color="#c0392b", label="Paper TRUE Fixed-Lattice σ (Actual Physical Error)")
    ax_bar.bar(x + w, c_tru, w, color="#1f4e79", label="Current Strict ≥8 μm TRUE σ (Same Target Field)")

    for i, dk in enumerate(ALL_SIX_DEVICES):
        red = f3[dk]["dspd_reduction_on_paper_field_pct"]
        ax_bar.text(x[i] - w, p_app[i] + 1.2, f"{p_app[i]:.1f}%", ha="center", va="bottom", fontsize=7.3, color="#922b21")
        ax_bar.text(x[i],     p_tru[i] + 1.2, f"{p_tru[i]:.1f}%\n(d={p_d[i]:.2f})", ha="center", va="bottom", fontsize=7.2, color="#78281f", fontweight="bold")
        ax_bar.text(x[i] + w, c_tru[i] + 1.2, f"{c_tru[i]:.1f}%\n(d={c_d[i]:.2f})", ha="center", va="bottom", fontsize=7.2, color="#154360", fontweight="bold")
        ax_bar.text(x[i] + 0.12, max(p_tru[i], c_tru[i]) + 11.5, f"d_SPD -{red:.0f}%",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1e8449")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([DEV_NAMES[dk].replace(" ", "\n") for dk in ALL_SIX_DEVICES], fontsize=8.2)
    ax_bar.set_ylabel("Mean Shell Permeability Error σ (%)")
    ax_bar.set_ylim(0, max(p_tru) * 1.32)
    ax_bar.spines["top"].set_visible(False); ax_bar.spines["right"].set_visible(False)
    ax_bar.grid(axis="y", ls=":", alpha=0.45)
    ax_bar.legend(loc="upper right", frameon=True, fontsize=7.7)
    ax_bar.set_title("(a) Paper Fig. 3 Reality Check: Claimed Apparent σ (3.4–7.4%) vs. True Fixed-Lattice σ (22.0–72.6%) vs. Current (2.5–36.1%)", pad=6)

    # Top-right: 3D SPD(2) Reachable Volume Summary
    ax_vol = fig.add_subplot(gs[0, 4:6])
    cats = ["Paper\nApparent*", "Paper True\nFixed-Lat", "V3 Ext\nRect", "S1 Ell\nDense", "Active-9D\nGielis"]
    vols = [454.6, 40.1, 49.3, 77.6, 92.84]
    cols = ["#d7bde2", "#c0392b", "#f39c12", "#2980b9", "#1f4e79"]
    bx = np.arange(len(cats))
    ax_vol.bar(bx, vols, width=0.55, color=cols, edgecolor="#2c3e50", lw=0.7)
    ax_vol.set_yscale("log")
    ax_vol.set_ylim(15, 1100)
    for i, v in enumerate(vols):
        tag = f"{v:.1f}" if i != 1 else f"{v:.1f}\n(-91%)"
        if i == 4:
            tag = f"{v:.1f}\n(+132%)"
        ax_vol.text(bx[i], v * 1.12, tag, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1b2631")
    ax_vol.set_xticks(bx)
    ax_vol.set_xticklabels(cats, fontsize=7.5)
    ax_vol.set_ylabel("3D SPD(2) Vol. V (log)")
    ax_vol.spines["top"].set_visible(False); ax_vol.spines["right"].set_visible(False)
    ax_vol.grid(axis="y", ls=":", alpha=0.45)
    ax_vol.set_title("(b) True 3D Reachable Space\n(*Apparent = unphysical R·K·Rᵀ)", pad=6, fontsize=9.2)

    # Rows 1 & 2: All 6 devices pixel-wise TRUE fixed-lattice d_SPD maps [Paper | Current] on SHARED colorbar!
    row_specs = [
        (1, ["circ_cloak", "circ_conc", "circ_rot"]),
        (2, ["comp_cloak", "comp_conc", "comp_rot"]),
    ]
    for r_idx, devs in row_specs:
        for d_idx, dk in enumerate(devs):
            c0 = d_idx * 2
            mp = npz[f"fig3_paper_true_dspd_{dk}"]
            mc = npz[f"fig3_curr_paperfld_dspd_{dk}"]
            vmax = 1.60 if dk == "circ_rot" else 1.20

            for sub, (arr, tag, mean_d, col) in enumerate([
                (mp, "Paper True", f3[dk]["paper_true_fixed_lattice_mean_dspd"], "#922b21"),
                (mc, "Curr ≥8μm", f3[dk]["curr_on_paper_field_mean_dspd"], "#154360"),
            ]):
                ax = fig.add_subplot(gs[r_idx, c0 + sub])
                im = ax.imshow(arr.T, origin="lower", cmap=PARULA_CMAP, vmin=0.0, vmax=vmax)
                ax.set_xticks([]); ax.set_yticks([])
                for spn in ax.spines.values():
                    spn.set_edgecolor(col); spn.set_linewidth(1.3)
                ax.set_title(f"{DEV_NAMES[dk].replace('Circular ', 'Circ ').replace('Complex ', 'Comp ')}\n{tag} (mean d={mean_d:.3f})",
                             fontsize=8.3, color=col, pad=4)
                if sub == 1:
                    pos = ax.get_position()
                    cax = fig.add_axes([pos.x1 + 0.004, pos.y0, 0.0065, pos.height])
                    cb = fig.colorbar(im, cax=cax)
                    cb.ax.tick_params(labelsize=6.8)
                    cb.set_ticks([0.0, vmax * 0.5, vmax])
                    cb.ax.set_title("d_SPD", fontsize=6.8, pad=3)

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


# ==============================================================================
# figV35: Paper Fig. 4 Comparison — All 3 Functional Units (kappa_1, kappa_2, kappa_3)
# ==============================================================================
def plot_figV35_paper_fig4_cmp(data, npz, out_path):
    _pub_rc()
    fig, axes = plt.subplots(3, 4, figsize=(16.8, 11.4), dpi=220,
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.48]})
    fig.subplots_adjust(left=0.035, right=0.97, top=0.895, bottom=0.055, wspace=0.26, hspace=0.28)

    fig.suptitle(
        "Paper Fig. 4 (1-to-1 Audit): Functional Unit Validation (κ₁, κ₂, κ₃) on Exact 1.0 Pa 50×50 Periodic Plate\n"
        "Continuum Ideal  vs.  Paper Matched Rect on Real Fixed Lattice  vs.  Current Strict ≥8 μm Super-Shape on Fixed Lattice",
        fontsize=12.4, fontweight="bold", y=0.968,
    )

    f4 = data["fig4_unit_validation"]
    keys = ["k1", "k2", "k3"]
    tex_k = [
        "κ₁ / κ₀ = [[0.653, -0.570], [-0.570, 2.030]]",
        "κ₂ / κ₀ = [[1.122, +0.742], [+0.742, 1.382]]",
        "κ₃ / κ₀ = [[1.950, +0.219], [+0.219, 0.538]]",
    ]
    ext = [-2.0, 2.0, -2.0, 2.0]
    xc_c = np.linspace(-2.0, 2.0, 241)
    XC_c, YC_c = np.meshgrid(xc_c, xc_c, indexing="ij")
    xc_e = np.linspace(-2.0, 2.0, 200)
    XC_e, YC_e = np.meshgrid(xc_e, xc_e, indexing="ij")

    for row, key in enumerate(keys):
        d = f4[key]
        Pc = npz[f"fig4_cont_P_{key}"]
        Ppf = npz[f"fig4_pf_P_{key}"]
        Pcf = npz[f"fig4_cf_P_{key}"]

        # Col 0: Continuum Ideal
        ax0 = axes[row, 0]
        im0 = ax0.imshow(Pc.T, origin="lower", extent=ext, cmap=WAVELIGHT_CMAP, vmin=0.0, vmax=1.0)
        ax0.contour(XC_c, YC_c, Pc, levels=np.linspace(0.1, 0.9, 9), colors="white", linewidths=0.9)
        ax0.plot([-2.0, 2.0], [-2.0, 2.0], color="#ffeb3b", lw=1.5, ls="--")
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_ylabel(f"Unit {key.upper()}\n({d['continuum_flow_angle_deg']:+.1f}° flow)", fontsize=9.8, fontweight="bold")
        if row == 0:
            ax0.set_title("Continuum Ideal\n(Exact Target κ)", fontsize=10.2, pad=7)
        cb0 = plt.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03)
        cb0.set_ticks([0.0, 0.5, 1.0]); cb0.set_ticklabels(["0", "0.5", "1 Pa"]); cb0.ax.tick_params(labelsize=7.4)

        # Col 1: Paper Matched Rect on Fixed 50x50 Lattice (actual device physics!)
        ax1 = axes[row, 1]
        im1 = ax1.imshow(Ppf.T, origin="lower", extent=ext, cmap=WAVELIGHT_CMAP, vmin=0.0, vmax=1.0)
        ax1.contour(XC_e, YC_e, Ppf, levels=np.linspace(0.1, 0.9, 9), colors="black", linewidths=0.85)
        ax1.plot([-2.0, 2.0], [-2.0, 2.0], color="red", lw=1.4)
        ax1.set_xticks([]); ax1.set_yticks([])
        for spn in ax1.spines.values():
            spn.set_edgecolor("#c0392b"); spn.set_linewidth(1.5)
        if row == 0:
            ax1.set_title("Paper EM (Fixed Lattice)\nActual Unit Behavior in Figs. 5 & 7", fontsize=10.0, color="#922b21", pad=7)
        # Unit geometry inset (lower-right)
        pm = d["paper_match"]
        ins1 = ax1.inset_axes([0.65, 0.03, 0.32, 0.32])
        ins1.set_facecolor("#e8eef7")
        poly_p = shape_world_polygon(0, [pm["w"], pm["h"], np.radians(pm["theta_deg"]), 0, 0, 0, 0, 0, 0], 0.0, 0.0, n_pts=40)
        ins1.add_patch(MplPolygon(poly_p, closed=True, facecolor="#c0392b", edgecolor="#1b2631", lw=0.7))
        ins1.set_xlim(-0.5, 0.5); ins1.set_ylim(-0.5, 0.5); ins1.set_aspect("equal")
        ins1.set_xticks([]); ins1.set_yticks([])
        ax1.text(0.03, 0.97,
                 f"Rect {pm['nx']}×{pm['ny']}, θ={pm['theta_deg']:+.1f}°\nd_SPD={pm['true_fixed_lattice_d_spd']:.3f}\nRMS={d['paper_fixed_lattice']['diag_rms_mPa']:.1f} mPa",
                 transform=ax1.transAxes, va="top", ha="left", fontsize=7.3, fontweight="bold", color="#78281f",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#c0392b", alpha=0.90, lw=0.8))

        # Col 2: Current Strict 8 um Super-Shape on Fixed 50x50 Lattice!
        ax2 = axes[row, 2]
        im2 = ax2.imshow(Pcf.T, origin="lower", extent=ext, cmap=WAVELIGHT_CMAP, vmin=0.0, vmax=1.0)
        ax2.contour(XC_e, YC_e, Pcf, levels=np.linspace(0.1, 0.9, 9), colors="black", linewidths=0.85)
        ax2.plot([-2.0, 2.0], [-2.0, 2.0], color="red", lw=1.4)
        ax2.set_xticks([]); ax2.set_yticks([])
        for spn in ax2.spines.values():
            spn.set_edgecolor("#1f4e79"); spn.set_linewidth(1.5)
        if row == 0:
            ax2.set_title("Current EM (Fixed Lattice, ≥8 μm)\nUnified Full-Tensor Super-Shape", fontsize=10.0, color="#154360", pad=7)
        cm = d["curr_match"]
        ins2 = ax2.inset_axes([0.65, 0.03, 0.32, 0.32])
        ins2.set_facecolor("#e8eef7")
        poly_c = shape_world_polygon(cm["shape_id"], cm["params"], 0.0, 0.0, n_pts=56)
        ins2.add_patch(MplPolygon(poly_c, closed=True, facecolor="#1f4e79", edgecolor="#1b2631", lw=0.7))
        ins2.set_xlim(-0.5, 0.5); ins2.set_ylim(-0.5, 0.5); ins2.set_aspect("equal")
        ins2.set_xticks([]); ins2.set_yticks([])
        red_rms = d["curr_fixed_lattice"]["rms_reduction_vs_paper_fixed_pct"]
        ax2.text(0.03, 0.97,
                 f"{cm['shape_name']} (h={cm['h_eff_um']:.1f}, g={cm['g_per_um']:.1f}μm)\nd_SPD={cm['true_fixed_lattice_d_spd']:.4f}\nRMS={d['curr_fixed_lattice']['diag_rms_mPa']:.2f} mPa (-{red_rms:.0f}%)",
                 transform=ax2.transAxes, va="top", ha="left", fontsize=7.2, fontweight="bold", color="#154360",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#1f4e79", alpha=0.90, lw=0.8))

        # Col 3: Diagonal Pressure Profile Comparison (Fig. 4j-l)
        ax3 = axes[row, 3]
        pr = d["profiles"]
        ax3.plot(pr["Lc_fine"], pr["Pc_fine"], color="#ff8c00", lw=3.0, label="Continuum Ideal (Target)", zorder=2)
        ax3.plot(pr["Le"], pr["Pe_paper_rot"], ":", color="#7f8c8d", lw=1.6,
                 label=f"Paper Rot-Slab (RMS={d['paper_rotated_slab']['diag_rms_mPa']:.2f} mPa)", zorder=3)
        ax3.scatter(pr["Le"], pr["Pe_paper_fixed"], s=28, marker="x", color="#c0392b", lw=1.4,
                    label=f"Paper Fixed-Lat (RMS={d['paper_fixed_lattice']['diag_rms_mPa']:.1f} mPa)", zorder=4)
        ax3.scatter(pr["Le"], pr["Pe_curr_fixed"], s=26, marker="o", color="#1f4e79", edgecolors="white", lw=0.45,
                    label=f"Current Fixed-Lat ≥8μm (RMS={d['curr_fixed_lattice']['diag_rms_mPa']:.2f} mPa)", zorder=5)

        ax3.set_xlim(-0.1, 5.85); ax3.set_ylim(-0.04, 1.08)
        ax3.set_ylabel("Diagonal Pressure (Pa)")
        if row == 2:
            ax3.set_xlabel("Diagonal Coordinate L (mm)")
        if row == 0:
            ax3.set_title("Fig. 4(j–l) Diagonal Pressure Profile Comparison", fontsize=10.0, pad=7)
        ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)
        ax3.grid(True, ls=":", alpha=0.4)
        ax3.legend(loc="upper right", frameon=True, fontsize=7.2, framealpha=0.92)
        ax3.text(0.03, 0.05,
                 f"{tex_k[row]}\nFlow angle err: Paper Fixed {d['paper_fixed_lattice']['angle_err_deg']:.2f}° → Curr {d['curr_fixed_lattice']['angle_err_deg']:.2f}°",
                 transform=ax3.transAxes, va="bottom", ha="left", fontsize=7.2, family="monospace",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#f8f9fa", ec="#bdc3c7", lw=0.7))

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


# ==============================================================================
# Shared Row Renderer for Fig. 5 (3 Circular L->R) & Fig. 7 (6 Complex L->R & T->B)
# ==============================================================================
def _render_paper_em_comparison_grid(data, npz, case_specs, suptitle, out_path, figsize):
    _pub_rc()
    nrows = len(case_specs)
    fig, axes = plt.subplots(nrows, 5, figsize=figsize, dpi=220,
                             gridspec_kw={"width_ratios": [1.0, 1.0, 0.92, 0.92, 1.55]})
    top_m = 0.892 if nrows == 3 else 0.932
    bot_m = 0.055 if nrows == 3 else 0.032
    fig.subplots_adjust(left=0.042, right=0.978, top=top_m, bottom=bot_m, wspace=0.33, hspace=0.28)
    fig.suptitle(suptitle, fontsize=12.4, fontweight="bold", y=0.975 if nrows == 3 else 0.984)

    ext = [-2.0, 2.0, -2.0, 2.0]
    q_ext = [-2.0, 0.0, -2.0, 0.0]
    xc200 = np.linspace(-2.0, 2.0, 200)
    X200, Y200 = np.meshgrid(xc200, xc200, indexing="ij")
    xq250 = np.linspace(-2.0, 0.0, 250)
    Xq250, Yq250 = np.meshgrid(xq250, xq250, indexing="ij")

    cases = data["figs5_7_all9_cases"]

    for r, (dk, direction, row_title, fig_ref) in enumerate(case_specs):
        ckey = f"{dk}_{direction}"
        c = cases[ckey]
        cm, mp, mc = c["continuum"], c["paper_em"], c["curr_em"]

        # Col 0 & 1: EM Pressure Field + Black Isobars (Paper vs Current)
        for sub, (prefix, border_col, col_hdr, m_dict) in enumerate([
            ("paper", "#c0392b", "Paper Original EM\nPressure & Isobars", mp),
            ("curr",  "#1f4e79", "Current Final EM (≥8 μm)\nPressure & Isobars", mc),
        ]):
            ax = axes[r, sub]
            P200 = npz[f"{ckey}_{prefix}_P200"]
            im = ax.imshow(P200.T, origin="lower", extent=ext, cmap=WAVELIGHT_CMAP, vmin=0.0, vmax=1.0)
            ax.contour(X200, Y200, P200, levels=np.linspace(0.1, 0.9, 9), colors="black", linewidths=0.85)
            _plot_shape_curves(ax, dk, color="#111111", lw=0.75)
            _add_flow_arrow(ax, direction)
            ax.set_xticks([]); ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_edgecolor(border_col); spn.set_linewidth(1.5)
            if r == 0:
                ax.set_title(col_hdr, fontsize=9.8, color=border_col, pad=7)
            if sub == 0:
                ax.set_ylabel(f"{row_title}\n({fig_ref})", fontsize=9.4, fontweight="bold")
            if sub == 1:
                cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
                cb.set_ticks([0.0, 0.5, 1.0]); cb.set_ticklabels(["0", "0.5", "1 Pa"]); cb.ax.tick_params(labelsize=7.0)
            ax.text(0.97, 0.03, f"ext={m_dict['ext_p_rms_mPa']:.1f} mPa",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2, fontweight="bold",
                    color=border_col, bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=border_col, alpha=0.88, lw=0.7))

        # Col 2 & 3: Quadrant Velocity Field + Exact Streamfunction Streamlines (Paper vs Current)
        for sub, (prefix, border_col, col_hdr) in enumerate([
            ("paper", "#c0392b", "Paper Original EM\nQuadrant Flow & ψ"),
            ("curr",  "#1f4e79", "Current Final EM (≥8 μm)\nQuadrant Flow & ψ"),
        ]):
            ax = axes[r, 2 + sub]
            V250 = npz[f"{ckey}_{prefix}_V250"]
            psi250 = npz[f"{ckey}_{prefix}_psi250"]
            cmap_v = WAVELIGHT_CMAP.copy()
            cmap_v.set_bad("white")
            im_v = ax.imshow(np.ma.masked_invalid(V250).T, origin="lower", extent=q_ext,
                             cmap=cmap_v, vmin=0.0, vmax=2.0, alpha=0.82)
            pmin, pmax = float(np.nanmin(psi250)), float(np.nanmax(psi250))
            lvls = np.linspace(pmin + 0.04 * (pmax - pmin), pmax - 0.04 * (pmax - pmin), 20)
            ax.contour(Xq250, Yq250, psi250, levels=lvls, colors="#0b1f3a", linewidths=0.75)
            _plot_shape_curves(ax, dk, color="black", lw=0.95)
            ax.set_xlim(q_ext[0], q_ext[1]); ax.set_ylim(q_ext[2], q_ext[3])
            ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_edgecolor(border_col); spn.set_linewidth(1.4)
            if r == 0:
                ax.set_title(col_hdr, fontsize=9.6, color=border_col, pad=7)
            if sub == 1:
                cbv = plt.colorbar(im_v, ax=ax, fraction=0.046, pad=0.025)
                cbv.set_ticks([0.0, 1.0, 2.0]); cbv.set_ticklabels(["0", "1", "2"])
                cbv.ax.tick_params(labelsize=7.0)
                cbv.ax.set_title("v/v_b", fontsize=7.2, pad=7)

        # Col 4: Exact Paper Observation-Line Pressure Profile (Figs. 5m-o, 7d-f, 7j-l)
        ax_o = axes[r, 4]
        obs = c["obs_line"]
        r1_fn, r2_fn, _, _ = get_device_boundaries(dk)
        is_rot = "rot" in dk
        horiz = (direction == "LR" and not is_rot) or (direction == "TB" and is_rot)
        if horiz:
            l_sh1, l_c1 = 2.0 - float(r2_fn(np.pi)), 2.0 - float(r1_fn(np.pi))
            l_c2, l_sh2 = 2.0 + float(r1_fn(0.0)),   2.0 + float(r2_fn(0.0))
        elif direction == "LR" and is_rot:
            l_sh1, l_c1 = 2.0 - float(r2_fn(-0.5 * np.pi)), 2.0 - float(r1_fn(-0.5 * np.pi))
            l_c2, l_sh2 = 2.0 + float(r1_fn(0.5 * np.pi)),  2.0 + float(r2_fn(0.5 * np.pi))
        else:
            l_sh1, l_c1 = 2.0 - float(r2_fn(0.5 * np.pi)),  2.0 - float(r1_fn(0.5 * np.pi))
            l_c2, l_sh2 = 2.0 + float(r1_fn(-0.5 * np.pi)), 2.0 + float(r2_fn(-0.5 * np.pi))

        ax_o.axvspan(0.0, l_sh1, color="#eef9fc", zorder=0)
        ax_o.axvspan(l_sh1, l_c1, color="#cef0fa", zorder=0)
        ax_o.axvspan(l_c1, l_c2, color="#a7e3f7", zorder=0)
        ax_o.axvspan(l_c2, l_sh2, color="#cef0fa", zorder=0)
        ax_o.axvspan(l_sh2, 4.0, color="#eef9fc", zorder=0)

        ax_o.plot(obs["Lc"], obs["Pbg"], "k--", lw=1.1, alpha=0.7, label="Background", zorder=2)
        ax_o.plot(obs["Lc"], obs["Pc"], color="#ff8c00", lw=2.6, label="Continuum Ideal", zorder=3)
        ax_o.scatter(obs["Le"], obs["Pe_paper"], s=24, marker="x", color="#c0392b", lw=1.35,
                     label=f"Paper EM (obs RMS={mp['obs_line_rms_mPa']:.1f} mPa)", zorder=4)
        ax_o.scatter(obs["Le"], obs["Pe_curr"], s=24, marker="o", color="#1f4e79", edgecolors="white", lw=0.4,
                     label=f"Current EM (obs RMS={mc['obs_line_rms_mPa']:.1f} mPa)", zorder=5)

        ax_o.set_xlim(0.0, 4.0)
        if is_rot:
            ax_o.set_ylim((0.28, 0.78) if "circ" in dk else (0.40, 0.62))
        else:
            ax_o.set_ylim(-0.04, 1.06)
        ax_o.set_ylabel("Pressure (Pa)")
        if r == nrows - 1:
            ax_o.set_xlabel("Observation Line L (mm)")
        if r == 0:
            ax_o.set_title("Exact Paper Observation-Line Profile\n(Background vs. Continuum vs. Paper vs. Current)", fontsize=9.6, pad=7)
        ax_o.spines["top"].set_visible(False); ax_o.spines["right"].set_visible(False)
        ax_o.grid(True, ls=":", alpha=0.35)
        ax_o.legend(loc="upper right", frameon=True, fontsize=7.0, framealpha=0.92)

        # Compact quantitative Paper-Metric KPI box in lower-left corner
        if is_rot:
            kpi = (f"Core Rot: Cont {cm['core_rot_deg']:+.1f}° | Paper {mp['core_rot_deg']:+.1f}° → Curr {mc['core_rot_deg']:+.1f}°\n"
                   f"Paper Perf Err: {mp['paper_perf_error_pct']:.1f}% → {mc['paper_perf_error_pct']:.1f}% "
                   f"(-{c['improvement_pct']['paper_perf_err_reduction_pct']:.0f}%)")
        else:
            kpi = (f"Core ∇p Ratio: Cont {cm['core_grad_ratio']:.3f} | Paper {mp['core_grad_ratio']:.3f} → Curr {mc['core_grad_ratio']:.3f}\n"
                   f"Paper Perf Err: {mp['paper_perf_error_pct']:.1f}% → {mc['paper_perf_error_pct']:.2f}% "
                   f"(-{c['improvement_pct']['paper_perf_err_reduction_pct']:.0f}%)")
        ax_o.text(
            0.02, 0.04, kpi, transform=ax_o.transAxes, va="bottom", ha="left", fontsize=7.0,
            fontweight="bold", color="#154360",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#1f4e79", alpha=0.92, lw=0.8),
        )

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_figV36_paper_fig5_cmp(data, npz, out_path):
    specs = [
        ("circ_cloak", "LR", "Circular Cloak\n(L→R)",        "Fig. 5g,j,m"),
        ("circ_conc",  "LR", "Circular Concentrator\n(L→R)", "Fig. 5h,k,n"),
        ("circ_rot",   "LR", "Circular 60° Rotator\n(L→R)",  "Fig. 5i,l,o"),
    ]
    _render_paper_em_comparison_grid(
        data, npz, specs,
        "Paper Fig. 5 (1-to-1 Audit): All 3 Circular Metadevices Under Exact Paper 1.0 Pa No-Slip-Wall BCs\n"
        "Paper Original EM (Zhu et al.)  vs.  Current Final EM (Unified S0–S5 + Active-Gielis-9D ≥8 μm + Full-Matrix MF-DCO)",
        out_path, figsize=(18.4, 11.4),
    )


def plot_figV37_paper_fig7_cmp(data, npz, out_path):
    specs = [
        ("comp_cloak", "LR", "Complex Cloak\n(L→R)",        "Fig. 7a,d"),
        ("comp_conc",  "LR", "Complex Concentrator\n(L→R)", "Fig. 7b,e"),
        ("comp_rot",   "LR", "Complex 22.5° Rot.\n(L→R)",   "Fig. 7c,f"),
        ("comp_cloak", "TB", "Complex Cloak\n(T→B)",        "Fig. 7g,j"),
        ("comp_conc",  "TB", "Complex Concentrator\n(T→B)", "Fig. 7h,k"),
        ("comp_rot",   "TB", "Complex 22.5° Rot.\n(T→B)",   "Fig. 7i,l"),
    ]
    _render_paper_em_comparison_grid(
        data, npz, specs,
        "Paper Fig. 7 (1-to-1 Audit): All 6 Complex-Shaped Omnidirectional Cases (Both L→R and T→B, Exact 1.0 Pa BCs)\n"
        "Paper Original EM (Zhu et al.)  vs.  Current Final EM (Unified S0–S5 + Active-Gielis-9D ≥8 μm + Full-Matrix MF-DCO)",
        out_path, figsize=(18.4, 21.2),
    )


def generate_all_paper_aligned_figures(data, npz, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    paths = {}
    p34 = os.path.join(fig_dir, "figV34_paper_fig3_db_and_errors_cmp.png")
    plot_figV34_paper_fig3_cmp(data, npz, p34)
    paths["figV34"] = p34

    p35 = os.path.join(fig_dir, "figV35_paper_fig4_unit_validation_cmp.png")
    plot_figV35_paper_fig4_cmp(data, npz, p35)
    paths["figV35"] = p35

    p36 = os.path.join(fig_dir, "figV36_paper_fig5_circular_all3_cmp.png")
    plot_figV36_paper_fig5_cmp(data, npz, p36)
    paths["figV36"] = p36

    p37 = os.path.join(fig_dir, "figV37_paper_fig7_complex_all6_cmp.png")
    plot_figV37_paper_fig7_cmp(data, npz, p37)
    paths["figV37"] = p37
    return paths
