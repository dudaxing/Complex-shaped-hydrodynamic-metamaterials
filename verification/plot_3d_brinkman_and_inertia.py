"""Publication-Grade Figure Generator for Track A (figV42_hele_shaw_brinkman_and_reynolds.png)."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from .study_ellipse_reachability import ALL_SIX_DEVICES

DEV_SHORT = {
    "circ_cloak": "Circ\nCloak",
    "circ_conc":  "Circ\nConc",
    "circ_rot":   "Circ\n60° Rot",
    "comp_cloak": "Comp\nCloak",
    "comp_conc":  "Comp\nConc",
    "comp_rot":   "Comp\n22.5° Rot",
}


def plot_figV42_brinkman_and_reynolds(data, out_path):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.6,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig = plt.figure(figsize=(16.8, 11.2), dpi=220)
    gs = GridSpec(2, 2, figure=fig, left=0.06, right=0.935, top=0.90, bottom=0.075,
                  wspace=0.28, hspace=0.35)
    fig.suptitle(
        "Track A: Real 3D Microfluidic Physics — Finite-Depth 2.5D Hele-Shaw Brinkman & Finite-Reynolds Navier-Stokes\n"
        "Depth-Averaged Top/Bottom-Wall Drag (H = 30–160 μm) and Nonlinear Convective Inertia / Non-Reciprocity (Re_p = 0–10)",
        fontsize=12.0, fontweight="bold", y=0.968,
    )

    # --- (a) Microscale Brinkman Depth Scaling ---
    ax_a = fig.add_subplot(gs[0, 0])
    a1 = data["a1_micro_brinkman_depth"]["by_depth"]
    h_keys = ["30um", "50um", "80um", "160um", "inf"]
    h_lbls = ["30 μm\n(AR 3.8)", "50 μm\n(AR 6.3)", "80 μm\n(AR 10)", "160 μm\n(AR 20)", "∞\n(2D Stokes)"]
    xh = np.arange(len(h_keys))
    k0_rat = [a1[hk]["K0_over_K0_2d"] for hk in h_keys]
    d_r = [a1[hk]["units"]["S0_Rect"]["d_cpl45"] for hk in h_keys]
    d_c = [a1[hk]["units"]["S2_Capsule"]["d_cpl45"] for hk in h_keys]
    d_s = [a1[hk]["units"]["S3_Superellipse"]["d_cpl45"] for hk in h_keys]

    l1, = ax_a.plot(xh, d_r, "-s", color="#C0392B", lw=1.8, ms=5.5, label="45° Coupling Err $d_{\\mathrm{SPD}}$ (S0 Rect)")
    l2, = ax_a.plot(xh, d_c, "-^", color="#009E73", lw=1.7, ms=5.5, label="45° Coupling Err $d_{\\mathrm{SPD}}$ (S2 Capsule)")
    l3, = ax_a.plot(xh, d_s, "-v", color="#6C5CE7", lw=1.7, ms=5.5, label="45° Coupling Err $d_{\\mathrm{SPD}}$ (S3 Superell)")
    ax_a.set_xticks(xh); ax_a.set_xticklabels(h_lbls, fontsize=7.4)
    ax_a.set_ylabel("45° Analytical-Rotation Breakdown $d_{\\mathrm{SPD}}$")
    ax_a.set_ylim(0, max(d_r + d_c + d_s) * 1.25)
    ax_a.grid(True, ls=":", alpha=0.45)

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    l4, = ax_a2.plot(xh, k0_rat, "--o", color="#005F99", lw=1.8, ms=5.5, label="BG Permeability $K_0(H)/K_{0,\\mathrm{2D}}$")
    ax_a2.set_ylabel("Normalized BG Permeability $K_0(H)/K_{0,\\mathrm{2D}}$", color="#005F99")
    ax_a2.tick_params(axis="y", colors="#005F99")
    ax_a2.set_ylim(0.0, 1.15)
    ax_a.legend(handles=[l1, l2, l3, l4], loc="lower right", fontsize=6.7, frameon=True)
    ax_a.set_title("(a) Finite-Depth Hele-Shaw Brinkman Coupling Breakdown", pad=7)

    # --- (b) All 6 Devices M20 Brinkman (H=50, 80 um vs 2D) ---
    ax_b = fig.add_subplot(gs[0, 1])
    a2 = data["a2_all6_m20_brinkman"]["devices"]
    x6 = np.arange(6); bw = 0.20
    l_p50 = [a2[dk]["H50_Paper"]["L_comb"] for dk in ALL_SIX_DEVICES]
    l_c50 = [a2[dk]["H50_Curr_Direct"]["L_comb"] for dk in ALL_SIX_DEVICES]
    l_c80 = [a2[dk]["H80_Curr_Direct"]["L_comb"] for dk in ALL_SIX_DEVICES]
    l_c2d = [a2[dk]["2D_inf_Curr_L"] for dk in ALL_SIX_DEVICES]

    ax_b.bar(x6 - 1.5*bw, l_p50, bw, color="#C0392B", label="Paper Original ($H=50\\,\\mu$m)")
    ax_b.bar(x6 - 0.5*bw, l_c50, bw, color="#E69F00", label="Current Direct ($H=50\\,\\mu$m, AR 6.3)")
    ax_b.bar(x6 + 0.5*bw, l_c80, bw, color="#009E73", label="Current Direct ($H=80\\,\\mu$m, AR 10)")
    ax_b.bar(x6 + 1.5*bw, l_c2d, bw, color="#005F99", label="Current 2D Ref ($H\\to\\infty$)")
    for i, dk in enumerate(ALL_SIX_DEVICES):
        red = a2[dk]["H50_Curr_vs_Paper_L_red_pct"]
        ax_b.text(x6[i], max(l_p50[i], l_c50[i]) + 0.012, f"-{red:.0f}%",
                  ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#154360")
    ax_b.set_xticks(x6); ax_b.set_xticklabels([DEV_SHORT[dk] for dk in ALL_SIX_DEVICES], fontsize=7.5)
    ax_b.set_ylabel("M20 Combined Omnidirectional Loss $L$")
    ax_b.set_ylim(0, max(l_p50) * 1.22)
    ax_b.grid(axis="y", ls=":", alpha=0.45)
    ax_b.legend(loc="upper right", fontsize=6.9, frameon=True)
    ax_b.set_title("(b) All-6-Devices M20 Performance Inside Finite-Depth 3D Chips", pad=7)

    # --- (c) Unit Navier-Stokes: Inertial Drop & Asymmetric Non-Reciprocal Diode ---
    ax_c = fig.add_subplot(gs[1, 0])
    u_ns = data["a3_unit_navier_stokes"]
    re_u = np.asarray(u_ns["Re_p_grid"])
    u_styles = [
        ("S0_Rect_sym",     "#5D6D7E", "--s", "S0 Rect (Symmetric)"),
        ("S2_Capsule_sym",  "#009E73", "-.^", "S2 Capsule (Symmetric)"),
        ("S4_Fish_asym055", "#E69F00", "-o",  "S4 Fish (asym=0.55)"),
        ("S5_Gielis_m3",    "#C0392B", "-d",  "S5 Gielis ($m=3$ Polar)"),
    ]
    h_left = []
    for uk, col, sty, lbl in u_styles:
        vals = [abs(r["diode_asym_pct"]) for r in u_ns["units"][uk]]
        h, = ax_c.plot(re_u, vals, sty, color=col, lw=1.8, ms=5.0, label=f"Diode |$\\eta$| {lbl}")
        h_left.append(h)
    ax_c.set_xlabel("Pore Reynolds number $Re_p = \\rho U a / \\mu$")
    ax_c.set_ylabel("Non-Reciprocal Diode Asymmetry $|\\eta_{\\mathrm{diode}}|$ (%)")
    ax_c.grid(True, ls=":", alpha=0.45)

    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    drop_fish = [r["inertial_drop_pct"] for r in u_ns["units"]["S4_Fish_asym055"]]
    drop_cap  = [r["inertial_drop_pct"] for r in u_ns["units"]["S2_Capsule_sym"]]
    h_d1, = ax_c2.plot(re_u, drop_cap, ":", color="#005F99", lw=1.6, label="Inertial $K$ drop % (S2 Cap)")
    h_d2, = ax_c2.plot(re_u, drop_fish, ":", color="#7D3C98", lw=1.6, label="Inertial $K$ drop % (S4 Fish)")
    ax_c2.set_ylabel("Mean Inertial Permeability Drop $1 - \\bar{K}/K_0$ (%)", color="#005F99")
    ax_c2.tick_params(axis="y", colors="#005F99")
    ax_c.legend(handles=h_left + [h_d1, h_d2], loc="upper left", fontsize=6.4, frameon=True)
    ax_c.set_title("(c) Time-Reversibility Breaking & Non-Reciprocity at Finite $Re_p$", pad=7)

    # --- (d) Full-Device M10 Nonlinear Navier-Stokes Operational Window ---
    ax_d = fig.add_subplot(gs[1, 1])
    d_ns = data["a3_device_m10_navier_stokes"]
    re_d = np.asarray(d_ns["Re_p_grid"])
    d_specs = [
        ("circ_cloak", "#005F99", "-o", "Circ Cloak"),
        ("circ_conc",  "#009E73", "-s", "Circ Conc"),
        ("circ_rot",   "#C0392B", "-^", "Circ 60° Rot"),
    ]
    hd_l = []
    for dk, col, sty, lbl in d_specs:
        e_vals = [r["E_ext_LR"] for r in d_ns["devices"][dk]]
        h, = ax_d.plot(re_d, e_vals, sty, color=col, lw=1.9, ms=5.5, label=f"$E_{{\\mathrm{{ext}}}}$ {lbl}")
        hd_l.append(h)
    ax_d.axvspan(0.0, 0.5, color="#D5F5E3", alpha=0.35, zorder=0)
    ax_d.text(0.25, 0.142, "Linear\nStokes\nwindow", ha="center", va="top", fontsize=6.8,
              fontweight="bold", color="#145A32")
    ax_d.set_xlabel("Background Pore Reynolds Number $Re_p$")
    ax_d.set_ylabel("Full-Device External Scattering $E_{\\mathrm{ext}}$ (M10 NS)")
    ax_d.set_xlim(-0.05, 2.1); ax_d.set_ylim(0.0, 0.155)
    ax_d.grid(True, ls=":", alpha=0.45)

    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    rot_vals = [r["core_rot_deg"] for r in d_ns["devices"]["circ_rot"]]
    g_cl_err = [r["gain_err_pct"] for r in d_ns["devices"]["circ_cloak"]]
    hr, = ax_d2.plot(re_d, rot_vals, "--d", color="#D35400", lw=1.7, ms=5.0, label="Circ Rot Angle (°)")
    ax_d2.set_ylabel("Circ 60° Rotator Core Angle (°)", color="#D35400")
    ax_d2.tick_params(axis="y", colors="#D35400")
    ax_d2.set_ylim(45.0, 62.0)
    ax_d.legend(handles=hd_l + [hr], loc="center right", fontsize=6.8, frameon=True)
    ax_d.set_title("(d) Full-Device Pore-Resolved Nonlinear Navier-Stokes Window (M10)", pad=7)

    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path
