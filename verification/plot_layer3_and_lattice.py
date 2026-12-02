"""Publication-Grade Figure Generator for Track B (figV43_layer3_and_lattice_breakthrough.png)."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon as MplPolygon, Rectangle
from matplotlib.collections import PatchCollection

from reproduction.geometry import DOMAIN_SIZE_MM, N_UNITS
from reproduction.plotting import _plot_shape_curves
from .study_v6_tomas_micro import shape_world_polygon


def plot_figV43_layer3_and_lattice(data, hex_layout_npz, out_path):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.6,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.7,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig = plt.figure(figsize=(17.2, 11.4), dpi=220)
    gs = GridSpec(2, 2, figure=fig, left=0.058, right=0.975, top=0.90, bottom=0.075,
                  wspace=0.25, hspace=0.35)
    fig.suptitle(
        "Track B: TOMAS Layer-3 Differentiable Continuous Field Co-Optimization & Breaking the Square-D4 Lattice Ceiling\n"
        "Exact Adjoint 9D Continuous Field Optimization (B1) + Square 2-Louver Split-Vanes vs. Equal-Area Hexagonal D6 Lattice (B2, Strict ≥8.0 μm)",
        fontsize=11.8, fontweight="bold", y=0.968,
    )

    env = data["b2_comparison_envelopes"]
    psi = np.asarray(env["psi_90"])

    # --- (a) Symmetry-Group Control Law: Unfolded [0, 90 deg] D4 (90-deg period) vs Hexagonal D6 (60-deg period!) ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axhline(float(np.log(3.61100664)), color="#2C3E50", ls="--", lw=1.1, label="60° Rotator Target $\\xi^*=1.284$")
    ax_a.plot(psi, env["sq_d4_int5_env"], "-o", ms=3.0, color="#5D6D7E", lw=1.7, label="Square $D_4$ Single-Pillar (90° period, ≥8 μm)")
    ax_a.plot(psi, env["sq_d4_2louver_env"], "-s", ms=3.0, color="#E69F00", lw=1.8, label="Square $D_4$ Staggered 2-Louver (≥8 μm)")
    ax_a.plot(psi, env["hex_d6_env"], "-^", ms=3.4, color="#009E73", lw=2.1, label="Hexagonal $D_6$ Lattice (60° period, ≥8 μm)")
    ax_a.axvline(22.5, color="#C0392B", ls=":", lw=0.95, alpha=0.7)
    ax_a.axvline(60.0, color="#009E73", ls=":", lw=0.95, alpha=0.7)
    ax_a.text(23.5, 2.08, "$D_4$ trough\n22.5°", fontsize=6.4, color="#C0392B", va="top")
    ax_a.text(61.0, 2.08, "$D_6$ peak\n60.0°", fontsize=6.4, color="#009E73", va="top")
    ax_a.set_xlabel("Unfolded Principal-Axis Orientation $\\psi$ (°)")
    ax_a.set_ylabel("Strict ≥8 μm Max Anisotropy $\\xi_{\\max}(\\psi)$ ($m=0$)")
    ax_a.set_xlim(0, 90); ax_a.set_ylim(0.45, 2.25)
    ax_a.grid(True, ls=":", alpha=0.45)
    ax_a.legend(loc="lower center", fontsize=6.5, frameon=True)
    ax_a.set_title("(a) Crystallographic Symmetry Law: $D_4$ (90° Period) vs. $D_6$ (60° Period)", pad=7)

    # --- (b) Unfolded [0, 90 deg] 60-deg Rotator Demand Line d_SPD(psi) ---
    ax_b = fig.add_subplot(gs[0, 1])
    r_d4 = env["sq_d4_int5_rot60"]
    r_lv = env["sq_d4_2louver_rot60"]
    r_hx = env["hex_d6_rot60"]
    ax_b.plot(psi, r_d4["d_spd"], "-o", ms=3.0, color="#5D6D7E", lw=1.7,
              label=f"Sq $D_4$ Single-Pillar (max {r_d4['max_d']:.3f}, mean {r_d4['mean_d']:.3f})")
    ax_b.plot(psi, r_lv["d_spd"], "-s", ms=3.0, color="#E69F00", lw=1.8,
              label=f"Sq $D_4$ 2-Louver (max {r_lv['max_d']:.3f}, mean {r_lv['mean_d']:.3f})")
    ax_b.plot(psi, r_hx["d_spd"], "-^", ms=3.4, color="#009E73", lw=2.1,
              label=f"Hex $D_6$ Lattice (max {r_hx['max_d']:.3f}, mean {r_hx['mean_d']:.3f})")
    ax_b.set_xlabel("Unfolded Principal-Axis Orientation $\\psi$ (°)")
    ax_b.set_ylabel("Strict ≥8 μm Min $d_{\\mathrm{SPD}}$ to 60° Rotator Line")
    ax_b.set_xlim(0, 90); ax_b.set_ylim(0.0, 0.96)
    ax_b.grid(True, ls=":", alpha=0.45)
    ax_b.legend(loc="upper right", fontsize=6.6, frameon=True)
    ax_b.set_title("(b) Unfolded 60° Rotator Demand Line ($D_4$ vs. 2-Louver vs. $D_6$)", pad=7)

    # --- (c) Full-Device M20 Comparison: Layer-3 Continuous Opt + 2-Louver + Hex-D6 Rotator ---
    ax_c = fig.add_subplot(gs[1, 0])
    b1 = data["b1_layer3_differentiable"]["devices"]
    lv_em = data["b2_2louver_m20_rotator"]
    hx_em = data["b2_hex_d6_m20_rotator"]

    cats = [
        "Circ Cloak\n(Disc vs L3)",
        "Comp Cloak\n(Disc vs L3)",
        "Circ 60° Rot\n(Log Pure)",
        "Circ 60° Rot\n(Co-Design)",
    ]
    # Show comparative bars cleanly for M20 L_comb across methods
    bar_labels = [
        "Cloak\nRef", "Cloak\nL3 Cont",
        "CompCl\nRef", "CompCl\nL3 Cont",
        "Rot Log\nSq D4", "Rot Log\n2-Louv", "Rot Log\nHex D6",
        "Rot CD\nSq D4", "Rot CD\nL3 Cont", "Rot CD\n2-Louv", "Rot CD\nHex D6",
    ]
    bar_vals = [
        b1["circ_cloak"]["ref_discrete_L"], b1["circ_cloak"]["layer3_continuous_M20"]["L_comb"],
        b1["comp_cloak"]["ref_discrete_L"], b1["comp_cloak"]["layer3_continuous_M20"]["L_comb"],
        0.2546, lv_em["Log_60deg_PureMicro"]["L_comb"], hx_em["Log_60deg_PureMicro"]["L_comb"],
        b1["circ_rot"]["ref_discrete_L"], b1["circ_rot"]["layer3_continuous_M20"]["L_comb"],
        lv_em["CoDesign_7D_Helical"]["L_comb"], hx_em["Helical_PreComp"]["L_comb"],
    ]
    bar_cols = [
        "#5D6D7E", "#005F99",
        "#5D6D7E", "#005F99",
        "#7F8C8D", "#E69F00", "#009E73",
        "#5D6D7E", "#005F99", "#E69F00", "#009E73",
    ]
    rot_tags = [
        "", "", "", "",
        "+46.5°", f"{lv_em['Log_60deg_PureMicro']['polar_rot_deg']:+.1f}°", f"{hx_em['Log_60deg_PureMicro']['polar_rot_deg']:+.1f}°",
        "+55.6°", f"{b1['circ_rot']['layer3_continuous_M20']['polar_rot_deg']:+.1f}°",
        f"{lv_em['CoDesign_7D_Helical']['polar_rot_deg']:+.1f}°", f"{hx_em['Helical_PreComp']['polar_rot_deg']:+.1f}°",
    ]
    xb = np.arange(len(bar_vals))
    ax_c.bar(xb, bar_vals, width=0.68, color=bar_cols, ec="#1C2833", lw=0.6)
    for i, (v, rt) in enumerate(zip(bar_vals, rot_tags)):
        txt = f"{v:.3f}\n{rt}" if rt else f"{v:.3f}"
        ax_c.text(xb[i], v + 0.006, txt, ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#1C2833")
    ax_c.axvline(3.5, color="#BDC3C7", ls="--", lw=0.9)
    ax_c.axvline(6.5, color="#BDC3C7", ls="--", lw=0.9)
    ax_c.set_xticks(xb); ax_c.set_xticklabels(bar_labels, fontsize=6.4)
    ax_c.set_ylabel("M20 (1000×1000) Combined Loss $L$")
    ax_c.set_ylim(0, max(bar_vals) * 1.28)
    ax_c.grid(axis="y", ls=":", alpha=0.45)
    ax_c.set_title(
        f"(c) M20 Pore-Scale EM: Layer-3 Continuous Opt (Adjoint FD {data['b1_layer3_differentiable']['adjoint_fd_rel_err']:.1e}) & Lattice Upgrades",
        pad=7,
    )

    # --- (d) Full Pore-Resolved Hexagonal-D6 60-deg Circular Rotator Blueprint (Zoom + Macro) ---
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor("#EBF1F6")
    hl = np.load(hex_layout_npz)
    sites, s_sid, s_prm, sh_idx = hl["sites"], hl["site_sid"], hl["site_prm"], set(int(k) for k in hl["sh_idx"])
    pitch_sq = DOMAIN_SIZE_MM / N_UNITS
    bg_p, sh_p = [], []
    # Show upper-right quadrant [0.0, 1.85] x [0.0, 1.85] mm so hexagonal lattice + rotated capsules are razor sharp!
    x0, x1, y0, y1 = -0.05, 1.80, -0.05, 1.80
    for k in range(len(sites)):
        cx, cy = float(sites[k, 0]), float(sites[k, 1])
        if cx < x0 - 0.1 or cx > x1 + 0.1 or cy < y0 - 0.1 or cy > y1 + 0.1:
            continue
        pv = s_prm[k].copy(); pv[0] *= pitch_sq; pv[1] *= pitch_sq
        poly = MplPolygon(shape_world_polygon(int(s_sid[k]), pv, cx, cy, n_pts=40), closed=True)
        if k in sh_idx:
            sh_p.append(poly)
        else:
            bg_p.append(poly)
    if bg_p:
        ax_d.add_collection(PatchCollection(bg_p, fc="#C5D2DF", ec="#7F8C8D", lw=0.35, zorder=2))
    if sh_p:
        ax_d.add_collection(PatchCollection(sh_p, fc="#009E73", ec="#1B2631", lw=0.45, zorder=3))
    _plot_shape_curves(ax_d, "circ_rot", color="#1B2631", lw=1.0, ls="--")
    # 500 um scale bar
    ax_d.add_patch(Rectangle((1.18, 0.03), 0.56, 0.15, fc="white", ec="#AAB7B8", lw=0.5, alpha=0.92, zorder=10))
    ax_d.plot([1.21, 1.71], [0.075, 0.075], color="#111111", lw=1.8, zorder=11)
    ax_d.text(1.46, 0.095, "500 μm", ha="center", va="bottom", fontsize=6.8, fontweight="bold", zorder=11)
    ax_d.set_xlim(x0, x1); ax_d.set_ylim(y0, y1); ax_d.set_aspect("equal")
    ax_d.set_xticks([]); ax_d.set_yticks([])
    ax_d.spines["top"].set_visible(True); ax_d.spines["right"].set_visible(True)
    hr = hx_em["Helical_PreComp"]
    ax_d.set_title(
        f"(d) Equal-Area Hexagonal $D_6$ 60° Rotator Quadrant (M20: rot={hr['polar_rot_deg']:+.2f}°, L={hr['L_comb']:.3f}, g={hr['min_clearance_um']:.1f} μm)",
        pad=7,
    )

    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path
