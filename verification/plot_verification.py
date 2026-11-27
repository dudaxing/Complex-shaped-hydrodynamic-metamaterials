"""Publication-quality figures for the 10-point critical verification study (Figs. V1–V6)."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from reproduction.geometry import (
    N_UNITS, COMP_ROT_ANGLE, unit_centroids_mm, device_region_masks,
    r1_complex_cloak, r2_complex, get_device_boundaries,
)
from reproduction.transforms import (
    _linear_cloak_tensor_shell, _exp_radial_tensor_shell,
)
from .study_theory import regularized_linear_cloak_field, _principal_eigs


plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelweight": "bold",
    "legend.fontsize": 8.2,
})


# ==============================================================================
# Fig. V1: Studies 8.1, 8.2, 8.3 (Eq. 5 typo, Cloak Regularization Pareto, DB Coverage)
# ==============================================================================
def plot_figV1_theory(res_8_1, res_8_2_3, db, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    # (a) 8.1 Concentrator Eq. (5) Boundary Mapping Error
    ax = axes[0]
    r_vals = np.linspace(1.0, 1.5, 100)
    R1, R2, R3 = 0.7, 1.5, 1.0
    rp_paper = (R2 - R1) / (R2 - R3) * r_vals + R1 * (R1 - R3) / (R2 - R3)
    rp_corr  = (R2 - R1) / (R2 - R3) * r_vals + R2 * (R1 - R3) / (R2 - R3)
    ax.plot(r_vals, rp_corr, color="#1f77b4", lw=2.4, label="Corrected Eq. (5): $\\beta = R_2(R_1-R_3)/(R_2-R_3)$")
    ax.plot(r_vals, rp_paper, color="#d62728", lw=2.2, ls="--", label="Paper literal Eq. (5): $\\beta = R_1(R_1-R_3)/(R_2-R_3)$")
    ax.scatter([R3, R2], [R1, R2], s=60, c="#2ca02c", zorder=5, label="Required BCs: $(R_3, R_1), (R_2, R_2)$")
    ax.scatter([R3, R2], [rp_paper[0], rp_paper[-1]], s=55, c="#d62728", marker="x", lw=2.0, zorder=5)
    ax.annotate("Paper Eq.(5): $r'(R_3)=1.18$\n(should be $0.70$)", xy=(1.0, 1.18), xytext=(1.07, 1.48),
                arrowprops=dict(arrowstyle="->", color="#d62728"), fontsize=8, color="#d62728")
    ax.annotate("Paper Eq.(5): $r'(R_2)=1.98$\n(should be $1.50$)", xy=(1.5, 1.98), xytext=(1.15, 1.85),
                arrowprops=dict(arrowstyle="->", color="#d62728"), fontsize=8, color="#d62728")
    ax.set_xlabel("Virtual radius $r$ (mm)")
    ax.set_ylabel("Physical radius $r'$ (mm)")
    ax.set_title("(a) 8.1 Concentrator Eq. (5) Typo Check")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(True, ls=":", alpha=0.5)

    # (b) 8.2 Regularized Linear Cloak vs Exponential Cloak Pareto Trade-off
    ax = axes[1]
    for dev, col, mk, lbl in [("circ_cloak", "#1f77b4", "o", "Circular"), ("comp_cloak", "#d62728", "s", "Complex")]:
        rows = res_8_2_3["sweep_8_2"][dev]
        lin = [r for r in rows if r["type"] == "regularized_linear"]
        exp = [r for r in rows if r["type"].startswith("exponential")]
        ax.plot([r["continuum_core_ratio"] for r in lin], [r["lam1_max"] for r in lin],
                color=col, marker=mk, lw=2.0, label=f"{lbl} $\\epsilon$-Reg. Linear")
        ax.scatter([r["continuum_core_ratio"] for r in exp], [r["lam1_max"] for r in exp],
                   color=col, marker="*", s=150, edgecolors="k", lw=0.7, zorder=6,
                   label=f"{lbl} Exponential ($\\alpha=-1,-2$)")
    ax.axhline(res_8_2_3["audit_8_3"]["db_slit_max_norm"], color="#ff7f0e", ls="--", lw=1.4, label="DB Slit Ceiling (9.04)")
    ax.axhline(res_8_2_3["audit_8_3"]["db_max_norm"], color="#9467bd", ls=":", lw=1.5, label="DB Max 1x1 Pillar (29.4)")
    ax.set_yscale("log")
    ax.set_xlabel("Core Pressure Gradient Ratio $G_{\\mathrm{core}}$")
    ax.set_ylabel("Peak Target Anisotropy $\\max(\\lambda_1 / \\kappa_0)$")
    ax.set_title("(b) 8.2 Cloak Singularity: Regularized vs Exp.")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.92)
    ax.grid(True, which="both", ls=":", alpha=0.45)

    # (c) 8.3 Target Principal Permeabilities vs 2500-DB Cloud (Log-Log)
    ax = axes[2]
    kx_db = db["kx_norm"].ravel()
    ky_db = db["ky_norm"].ravel()
    m_pos = (kx_db > 0) & (ky_db > 0)
    ax.scatter(kx_db[m_pos], ky_db[m_pos], s=3.5, c="#ffb366", alpha=0.55, label="2500-Unit Stokes DB", zorder=1)
    Xc, Yc = unit_centroids_mm(N_UNITS)
    for dev, col in [("circ_cloak", "#1f77b4"), ("comp_cloak", "#d62728")]:
        r1_fn, r2_fn, dr1_fn, dr2_fn = get_device_boundaries(dev)
        _, shell, _ = device_region_masks(Xc, Yc, dev)
        Rs, THs = np.hypot(Xc[shell], Yc[shell]), np.arctan2(Yc[shell], Xc[shell])
        l1_s, l2_s = _principal_eigs(*_linear_cloak_tensor_shell(Rs, THs, r1_fn, r2_fn, dr1_fn, dr2_fn, eps_reg=0.0))
        l1_e, l2_e = _principal_eigs(*_exp_radial_tensor_shell(Rs, THs, r1_fn, r2_fn, dr1_fn, dr2_fn, alpha=-1.0))
        ax.scatter(l1_s, l2_s, s=11, c=col, alpha=0.55, marker="x", label=f"{dev} Singular Eq.(3)")
        ax.scatter(l1_e, l2_e, s=12, facecolors="none", edgecolors=col, lw=0.9, label=f"{dev} Exp ($\\alpha=-1$)")
    ax.axvline(28.42, color="k", ls="--", lw=1.1, label="Paper Fig.3b Limit (~28.4)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.4, 900); ax.set_ylim(1e-3, 40)
    ax.set_xlabel("Max Principal Perm. $\\lambda_1 / \\kappa_0$")
    ax.set_ylabel("Min Principal Perm. $\\lambda_2 / \\kappa_0$")
    ax.set_title("(c) 8.3 Target Cloud vs Database Coverage")
    ax.legend(loc="lower left", fontsize=7.1, frameon=True, framealpha=0.92)
    ax.grid(True, which="both", ls=":", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# Fig. V2: Studies 8.4 & 8.5 (Mesh Convergence, Upper Bound, Scale Reconciliation, Brinkman)
# ==============================================================================
def plot_figV2_scale_and_pillar(res_8_4_5, res_8_9, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7))

    # (a) 8.5 Mesh convergence of 80um / 44.8um periodic Stokes unit cell
    ax = axes[0]
    mc = res_8_4_5["mesh_convergence"]
    Ns = [r["N"] for r in mc]
    k_cut = [r["k_phys_cutcell_m2"] * 1e11 for r in mc]
    k_st  = [r["k_phys_staircase_m2"] * 1e11 for r in mc]
    ub = res_8_4_5["poiseuille_upper_bound_m2"] * 1e11
    k_ex = res_8_4_5["converged_80um_k0_m2"] * 1e11
    ax.plot(Ns, k_cut, "o-", color="#1f77b4", lw=2.2, label="Cut-cell MAC Stokes")
    ax.plot(Ns, k_st, "s--", color="#ff7f0e", lw=1.8, label="Staircase MAC Stokes")
    ax.axhline(k_ex, color="#1f77b4", ls=":", lw=1.3, label=f"Richardson extrap. = {k_ex:.2f}$\\times 10^{{-11}}$ m$^2$")
    ax.axhline(ub, color="#d62728", ls="--", lw=1.8, label=f"Poiseuille bound $g^3/(12w)$ = {ub:.2f}$\\times 10^{{-11}}$ m$^2$")
    ax.set_xlabel("Unit-Cell Grid Resolution $N \\times N$")
    ax.set_ylabel("Permeability $K_x$ ($\\times 10^{-11}$ m$^2$)")
    ax.set_title("(a) 8.5 80 $\\mu$m / 44.8 $\\mu$m Pillar Convergence")
    ax.set_ylim(4.5, 8.8)
    ax.legend(loc="center right", fontsize=7.6, frameon=True)
    ax.grid(True, ls=":", alpha=0.5)

    # (b) 8.4 & 8.5 Log-scale comparison of permeabilities
    ax = axes[1]
    labels = [
        "True 2D Stokes\n(80 $\\mu$m cell)",
        "Poiseuille Bound\n$g^3/(12w)$",
        "Implied by Fig.2\n$v_b=2.5\\times 10^{-5}$",
        "Paper Stated\n$\\kappa_0$ (~1.05 mm cell)",
    ]
    vals = [
        res_8_4_5["converged_80um_k0_m2"],
        res_8_4_5["poiseuille_upper_bound_m2"],
        res_8_4_5["velocities_m_s"]["K0_backcalculated_from_vb_m2"],
        res_8_4_5["paper_K0_m2"],
    ]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    bars = ax.bar(range(len(vals)), vals, color=colors, width=0.58, edgecolor="k", lw=0.7)
    ax.set_yscale("log")
    ax.set_ylim(1e-11, 5e-8)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Permeability (m$^2$, log scale)")
    ax.set_title("(b) 8.4–8.5 Permeability Scale Discrepancy")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v:.2e}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.grid(True, axis="y", which="both", ls=":", alpha=0.45)

    # (c) 8.9 Darcy vs Brinkman no-slip wall boundary layer profiles
    ax = axes[2]
    y_mm = np.linspace(-2.0, 2.0, 600)
    H = 4.0e-3
    ax.plot(np.ones_like(y_mm), y_mm, "k--", lw=1.8, label="Pure Darcy (impermeable slip wall)")
    for key, col, lbl in [
        ("paper_K0_9p5e_9", "#d62728", "Brinkman at paper $\\kappa_0=9.5\\times10^{-9}$"),
        ("true_80um_K0",    "#1f77b4", "Brinkman at 80 $\\mu$m $K_0=5.5\\times10^{-11}$"),
    ]:
        info = res_8_9["darcy_vs_brinkman"][key]
        dB = info["bl_thickness_um"] * 1e-6
        u_prof = 1.0 - np.cosh((y_mm * 1e-3) / dB) / np.cosh(0.5 * H / dB)
        ax.plot(u_prof, y_mm, color=col, lw=2.0,
                label=f"{lbl}\n($\\delta_B={info['bl_thickness_um']:.1f}\\,\\mu$m, $\\Delta Q=-{info['flux_reduction_pct']:.2f}\\%$)")
    ax.set_xlim(-0.02, 1.08); ax.set_ylim(-2.0, 2.0)
    ax.set_xlabel("Normalized Velocity $u_x(y) / U_0$")
    ax.set_ylabel("Channel Cross-Section $y$ (mm)")
    ax.set_title("(c) 8.9 Side-Wall No-Slip: Darcy vs Brinkman")
    ax.legend(loc="center left", fontsize=7.6, frameon=True)
    ax.grid(True, ls=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# Fig. V3: Studies 8.6 & 8.8 (Lattice-Rotation Coupling + 4 Retrieval Metrics)
# ==============================================================================
def plot_figV3_lattice_and_metrics(res_8_6, res_8_8, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))

    # (a) Square pillar C4 scalar permeability variation vs theta
    ax = axes[0, 0]
    sq = res_8_6["bg_square_28x28"]["sweep"]
    angs = [r["theta_deg"] for r in sq]
    k_rat = [r["lam1_true"] / sq[0]["lam1_true"] for r in sq]
    ax.plot(angs, k_rat, "o-", color="#1f77b4", lw=2.3, ms=6)
    ax.axhline(1.0, color="k", ls="--", lw=1.0, label="Analytical Rotation Prediction (= 1.0)")
    ax.set_xlabel("Pillar Rotation Angle $\\theta$ (deg)")
    ax.set_ylabel("Scalar Permeability Ratio $K(\\theta) / K(0)$")
    ax.set_title("(a) 8.6 Square Pillar (28×28) in Fixed Square Lattice")
    ax.legend(frameon=True)
    ax.grid(True, ls=":", alpha=0.5)

    # (b) True vs Ideal Anisotropy Ratio lam1/lam2 vs theta
    ax = axes[0, 1]
    styles = [
        ("fig4_k1_35x20", "#1f77b4", "o", "Fig.4 $k_1$ (35×20)"),
        ("cloak_37x17",   "#2ca02c", "s", "Cloak (37×17)"),
        ("rotator_42x8",  "#d62728", "^", "Rotator (42×8)"),
    ]
    for key, col, mk, lbl in styles:
        sw = res_8_6[key]["sweep"]
        th = [r["theta_deg"] for r in sw]
        ax.plot(th, [r["aniso_true"] for r in sw], color=col, marker=mk, lw=2.2, label=f"{lbl} True Lattice")
        ax.axhline(sw[0]["aniso_ideal"], color=col, ls="--", lw=1.2, alpha=0.75, label=f"{lbl} Ideal $R K(0) R^T$")
    ax.set_yscale("log")
    ax.set_xlabel("Pillar Rotation Angle $\\theta$ (deg)")
    ax.set_ylabel("Anisotropy Ratio $\\lambda_1 / \\lambda_2$ (log scale)")
    ax.set_title("(b) 8.6 Anisotropy Attenuation Under Fixed-Grid Rotation")
    ax.legend(loc="lower left", fontsize=7.2, ncol=2, frameon=True, framealpha=0.94)
    ax.grid(True, which="both", ls=":", alpha=0.45)

    # (c) Principal-axis angular bias & Riemannian SPD distance vs theta
    ax = axes[1, 0]
    ax2 = ax.twinx()
    for key, col, mk, lbl in styles:
        sw = res_8_6[key]["sweep"]
        th = [r["theta_deg"] for r in sw]
        ax.plot(th, [r["d_spd"] for r in sw], color=col, marker=mk, lw=2.1, label=f"{lbl}: $d_{{\\mathrm{{SPD}}}}$")
        ax2.plot(th, [r["angle_bias_deg"] for r in sw], color=col, ls=":", marker=mk, ms=4, lw=1.6,
                 label=f"{lbl}: $\\Delta\\theta$")
    ax.set_xlabel("Pillar Rotation Angle $\\theta$ (deg)")
    ax.set_ylabel("Riemannian Discrepancy $d_{\\mathrm{SPD}}(\\mathbf{K}_{\\mathrm{true}}, \\mathbf{R}\\mathbf{K}_0\\mathbf{R}^T)$")
    ax2.set_ylabel("Principal-Axis Angular Bias $\\theta_{\\mathrm{true}} - \\theta$ (deg)")
    ax.set_title("(c) 8.6 SPD Tensor Error & Principal-Axis Lag")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.2, ncol=2, frameon=True)
    ax.grid(True, ls=":", alpha=0.5)

    # (d) 8.8 Retrieval metrics across all 6 devices (Low-eigenvalue max error & avg sigma)
    ax = axes[1, 1]
    devs = ["circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot"]
    short = ["Circ\nCloak", "Circ\nConc", "Circ\nRot", "Comp\nCloak", "Comp\nConc", "Comp\nRot"]
    x = np.arange(len(devs)); w = 0.25
    euc_low = [res_8_8["devices"][d]["euclidean"]["max_low_eig_err_pct"] for d in devs]
    rel_low = [res_8_8["devices"][d]["relative"]["max_low_eig_err_pct"] for d in devs]
    log_low = [res_8_8["devices"][d]["log"]["max_low_eig_err_pct"] for d in devs]
    ax.bar(x - w, euc_low, width=w, color="#d62728", label="Euclidean $\\varepsilon$ (Paper)")
    ax.bar(x,     rel_low, width=w, color="#1f77b4", label="Relative $\\sigma$")
    ax.bar(x + w, log_low, width=w, color="#2ca02c", label="Log / Coaxial $d_{\\mathrm{SPD}}$")
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylabel("Max Low-Permeability Eigenvalue Error (%)")
    ax.set_title("(d) 8.8 Worst-Case Low-Permeability Error by Metric")
    ax.legend(frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# Fig. V4: Study 8.7 (Complex Rotator Inner-Boundary Mismatch & Exact Inverse Models A-D)
# ==============================================================================
def plot_figV4_rotator_geometry(res_8_7, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    # (a) Geometry overlay R1(theta') vs R1(theta' - theta0)
    ax = axes[0]
    th = np.linspace(0.0, 2.0 * np.pi, 600)
    r1 = r1_complex_cloak(th)
    r1_rot = r1_complex_cloak(th - COMP_ROT_ANGLE)
    r2 = r2_complex(th)
    ax.plot(r2 * np.cos(th), r2 * np.sin(th), "k-", lw=1.2, alpha=0.65, label="Outer boundary $R_2(\\theta')$")
    ax.plot(r1 * np.cos(th), r1 * np.sin(th), color="#1f77b4", lw=2.3, label="Unrotated inner $R_1(\\theta')$")
    ax.plot(r1_rot * np.cos(th), r1_rot * np.sin(th), color="#d62728", lw=2.3, ls="--",
            label="Mapped inner $R_1(\\theta' - 22.5^\\circ)$")
    ax.set_aspect("equal"); ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6)
    ax.set_xlabel("$x$ (mm)"); ax.set_ylabel("$y$ (mm)")
    ax.set_title(f"(a) 8.7 Boundary Mismatch ($\\Delta R_{{\\max}}={res_8_7['delta_R1_max_um']:.1f}\\,\\mu$m)")
    ax.legend(loc="lower left", fontsize=7.6, frameon=True)
    ax.grid(True, ls=":", alpha=0.5)

    # (b) External scattering RMS (log scale) for Models A, B, C, D
    ax = axes[1]
    mods = ["A_paper_literal", "B_exact_forward_eq9", "C_exact_closed_inverse", "D_newton_wrong_bound"]
    mlbls = ["Model A\nPaper Eq.(10)\nat $(r',\\theta')$", "Model B\nExact Eq.(9)\n$R_1(\\theta'-\\theta_0)$",
             "Model C\nClosed Inverse\non $R_1(\\theta')$", "Model D\nNewton Tensor\nWrong $R_1(\\theta')$"]
    x = np.arange(len(mods)); w = 0.35
    lr_ext = [res_8_7["models"][m]["LR"]["ext_p_rms_Pa"] for m in mods]
    tb_ext = [res_8_7["models"][m]["TB"]["ext_p_rms_Pa"] for m in mods]
    ax.bar(x - w / 2, lr_ext, width=w, color="#1f77b4", label="L→R Inflow")
    ax.bar(x + w / 2, tb_ext, width=w, color="#ff7f0e", label="T→B Inflow")
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(mlbls, fontsize=7.8)
    ax.set_ylabel("External Pressure RMS Error (Pa, log)")
    ax.set_title("(b) 8.7 External Scattering Across 4 Models")
    ax.legend(frameon=True)
    ax.grid(True, axis="y", which="both", ls=":", alpha=0.45)

    # (c) Core Rotation Angle vs Target 22.5 deg
    ax = axes[2]
    lr_rot = [res_8_7["models"][m]["LR"]["core_rot_deg"] for m in mods]
    tb_rot = [res_8_7["models"][m]["TB"]["core_rot_deg"] for m in mods]
    ax.bar(x - w / 2, lr_rot, width=w, color="#1f77b4", label="L→R Inflow")
    ax.bar(x + w / 2, tb_rot, width=w, color="#ff7f0e", label="T→B Inflow")
    ax.axhline(22.5, color="#2ca02c", ls="--", lw=1.8, label="Exact Target $\\theta_0 = 22.5^\\circ$")
    ax.set_ylim(20.0, 24.5)
    ax.set_xticks(x); ax.set_xticklabels(mlbls, fontsize=7.8)
    ax.set_ylabel("Core Flow Rotation Angle (deg)")
    ax.set_title("(c) 8.7 Core Rotation Accuracy Across 4 Models")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# Fig. V5: Studies 8.9 (6-Metric Fig. 4 Audit) & 8.6+8.8 (End-to-End 1000x1000 EM Upgrade)
# ==============================================================================
def plot_figV5_multimetric_and_upgrade(res_8_9, res_upgrade, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6))

    # (a) 8.9 Diagonal pressure profiles: Continuum vs Rotated Lattice vs Cartesian In-Place (k1)
    ax = axes[0, 0]
    u1 = res_8_9["units"]["k1"]
    L = u1["continuum"]["L_diag"]
    ax.plot(L, u1["continuum"]["P_diag"], color="#333333", lw=2.8, label="Continuum Darcy")
    ax.scatter(L, u1["rotated_lattice_em"]["P_diag"], s=32, color="#1f77b4",
               label=f"Rotated Lattice EM (RMS={u1['rotated_lattice_em']['diag_p_rms_Pa']:.4f} Pa)")
    ax.scatter(L, u1["cartesian_grid_em"]["P_diag"], s=32, color="#d62728", marker="^",
               label=f"Cartesian In-Place EM (RMS={u1['cartesian_grid_em']['diag_p_rms_Pa']:.4f} Pa)")
    ax.set_xlabel("Diagonal Position $L$ (mm)")
    ax.set_ylabel("Pressure (Pa)")
    ax.set_title("(a) 8.9 Fig.4 $\\kappa_1$ Diagonal Pressure: Lattice vs Cartesian")
    ax.legend(frameon=True)
    ax.grid(True, ls=":", alpha=0.5)

    # (b) 8.9 Total Flux Error & Re-Homogenized SPD Error across k1, k2, k3
    ax = axes[0, 1]
    keys = ["k1", "k2", "k3"]
    x = np.arange(3); w = 0.20
    q_lat  = [abs(res_8_9["units"][k]["rotated_lattice_em"]["Q_rel_err_pct"]) for k in keys]
    q_cart = [abs(res_8_9["units"][k]["cartesian_grid_em"]["Q_rel_err_pct"]) for k in keys]
    s_lat  = [100.0 * res_8_9["units"][k]["rotated_lattice_em"]["rehomog_d_spd"] for k in keys]
    s_cart = [100.0 * res_8_9["units"][k]["cartesian_grid_em"]["rehomog_d_spd"] for k in keys]
    ax.bar(x - 1.5*w, q_lat,  width=w, color="#1f77b4", label="Rotated Lattice: $|\\Delta Q/Q|$ (%)")
    ax.bar(x - 0.5*w, q_cart, width=w, color="#d62728", label="Cartesian Grid: $|\\Delta Q/Q|$ (%)")
    ax.bar(x + 0.5*w, s_lat,  width=w, color="#6baed6", label="Rotated Lattice: $100\\,d_{\\mathrm{SPD}}$")
    ax.bar(x + 1.5*w, s_cart, width=w, color="#fc9272", label="Cartesian Grid: $100\\,d_{\\mathrm{SPD}}$")
    ax.set_xticks(x); ax.set_xticklabels(["$\\kappa_1$", "$\\kappa_2$", "$\\kappa_3$"])
    ax.set_ylabel("Error Magnitude (% / $\\times 100$)")
    ax.set_title("(b) 8.9 Multi-Metric Audit: Flux & Full-Tensor Error")
    ax.legend(fontsize=7.6, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # (c) 8.6+8.8 End-to-End 1000x1000 EM Core Performance (Original vs Direct 3D-SPD)
    ax = axes[1, 0]
    devs_gc = ["circ_cloak", "comp_cloak", "circ_conc", "comp_conc"]
    lbls_gc = ["Circ Cloak", "Comp Cloak", "Circ Conc", "Comp Conc"]
    x = np.arange(4); w = 0.26
    c_v = [res_upgrade[d]["continuum"]["core_grad_ratio"] for d in devs_gc]
    o_v = [res_upgrade[d]["orig_paper_euclid"]["em"]["core_grad_ratio"] for d in devs_gc]
    n_v = [res_upgrade[d]["direct_3d_spd"]["em"]["core_grad_ratio"] for d in devs_gc]
    ax.bar(x - w, c_v, width=w, color="#2ca02c", label="Ideal Continuum Target")
    ax.bar(x,     o_v, width=w, color="#ff7f0e", label="Original Paper Assembly (EM)")
    ax.bar(x + w, n_v, width=w, color="#1f77b4", label="Direct 3D $K_{\\mathrm{true}}$ + $d_{\\mathrm{SPD}}$ (EM)")
    ax.set_xticks(x); ax.set_xticklabels(lbls_gc)
    ax.set_ylabel("Core Pressure Gradient Ratio")
    ax.set_title("(c) 8.6+8.8 Full-Domain EM Cloak & Concentrator Benchmark")
    ax.legend(fontsize=7.8, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # (d) 8.6+8.8 End-to-End Rotator Deflection & External Scattering
    ax = axes[1, 1]
    devs_all = ["circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot"]
    lbls_all = ["Circ\nCloak", "Circ\nConc", "Circ\nRot", "Comp\nCloak", "Comp\nConc", "Comp\nRot"]
    x = np.arange(6); w = 0.34
    e_o = [res_upgrade[d]["orig_paper_euclid"]["em"]["ext_p_rms"] * 1000.0 for d in devs_all]
    e_n = [res_upgrade[d]["direct_3d_spd"]["em"]["ext_p_rms"] * 1000.0 for d in devs_all]
    ax.bar(x - w / 2, e_o, width=w, color="#ff7f0e", label="Original Paper Assembly")
    ax.bar(x + w / 2, e_n, width=w, color="#1f77b4", label="Direct 3D $K_{\\mathrm{true}}$ + $d_{\\mathrm{SPD}}$")
    ax.set_xticks(x); ax.set_xticklabels(lbls_all)
    ax.set_ylabel("External Pressure Disturbance RMS (mPa)")
    ax.set_title("(d) 8.6+8.8 Full-Domain EM External Scattering Comparison")
    # Annotate rotator deflection angles directly
    cr_o = res_upgrade["circ_rot"]["orig_paper_euclid"]["em"]["core_rot_deg"]
    cr_n = res_upgrade["circ_rot"]["direct_3d_spd"]["em"]["core_rot_deg"]
    mr_o = res_upgrade["comp_rot"]["orig_paper_euclid"]["em"]["core_rot_deg"]
    mr_n = res_upgrade["comp_rot"]["direct_3d_spd"]["em"]["core_rot_deg"]
    ax.text(0.98, 0.96,
            f"Rotator Deflection (EM):\nCirc: {cr_o:.1f}° → {cr_n:.1f}° (target 60°)\nComp: {mr_o:.1f}° → {mr_n:.1f}° (target 22.5°)",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.0,
            bbox=dict(fc="white", ec="#cccccc", alpha=0.92))
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# Fig. V6: Study 8.10 (True Omnidirectional Polar Sweeps: E_out(alpha) & Core Function)
# ==============================================================================
def plot_figV6_omnidirectional(res_8_10, out_path):
    fig = plt.figure(figsize=(15.8, 10.6))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.05, 0.95], wspace=0.28, hspace=0.50)

    def close_loop(ang_deg, vals):
        th = np.radians(list(ang_deg) + [ang_deg[0]])
        v = list(vals) + [vals[0]]
        return th, v

    # Top row: External velocity disturbance E_out(alpha) (Polar) for Cloak, Conc, Rotator
    top_specs = [
        ("Complex Cloak $E_{\\mathrm{out}}(\\alpha)$", "comp_cloak", "comp_cloak_orig", "comp_cloak_3d_spd"),
        ("Complex Concentrator $E_{\\mathrm{out}}(\\alpha)$", "comp_conc", "comp_conc_orig", "comp_conc_3d_spd"),
        ("Complex Rotator $E_{\\mathrm{out}}(\\alpha)$", "comp_rot_paper_A", "comp_rot_orig", "comp_rot_3d_spd"),
    ]
    for c, (title, ck, ek_o, ek_n) in enumerate(top_specs):
        ax = fig.add_subplot(gs[0, c], projection="polar")
        dc = res_8_10["continuum_24_angle"][ck]
        do = res_8_10["em_16_angle"][ek_o]
        dn = res_8_10["em_16_angle"][ek_n]

        th, v = close_loop(dc["angles_deg"], dc["E_out"])
        ax.plot(th, v, "k--", lw=1.6, label=f"Continuum ($E_{{\\max}}={dc['E_worst']:.4f}$)")
        if c == 2:
            db_m = res_8_10["continuum_24_angle"]["comp_rot_exact_B"]
            thb, vb = close_loop(db_m["angles_deg"], db_m["E_out"])
            ax.plot(thb, vb, color="#2ca02c", ls="-.", lw=1.6, label=f"Cont. Exact B ($E_{{\\max}}={db_m['E_worst']:.4f}$)")
        tho, vo = close_loop(do["angles_deg"], do["E_out"])
        ax.plot(tho, vo, "o-", color="#ff7f0e", lw=2.0, ms=4, label=f"EM Orig ($E_{{\\max}}={do['E_worst']:.4f}$)")
        thn, vn = close_loop(dn["angles_deg"], dn["E_out"])
        ax.plot(thn, vn, "s-", color="#1f77b4", lw=2.0, ms=4, label=f"EM 3D-SPD ($E_{{\\max}}={dn['E_worst']:.4f}$)")
        ax.set_title(title, pad=14)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7.5, frameon=True, framealpha=0.95)

    # Bottom row: Core Functionality vs Inflow Angle alpha
    bot_specs = [
        ("Cloak Core Speed Ratio $v_{\\mathrm{core}}/v_b$", "comp_cloak", "comp_cloak_orig", "comp_cloak_3d_spd", "core_speed_ratio", 0.368, "Target $e^{-1}=0.368$", (0.35, 0.65), "center left"),
        ("Concentrator Core Ratio $v_{\\mathrm{core}}/v_b$", "comp_conc", "comp_conc_orig", "comp_conc_3d_spd", "core_speed_ratio", 1.649, "Target $e^{0.5}=1.649$", (1.26, 1.68), "center left"),
        ("Rotator Deflection Angle $\\Delta\\theta$ (deg)", "comp_rot_paper_A", "comp_rot_orig", "comp_rot_3d_spd", "core_rot_deg", 22.5, "Target $22.5^\\circ$", (13.0, 24.2), "center right"),
    ]
    for c, (title, ck, ek_o, ek_n, field, targ, tlbl, ylim, lloc) in enumerate(bot_specs):
        ax = fig.add_subplot(gs[1, c])
        dc = res_8_10["continuum_24_angle"][ck]
        do = res_8_10["em_16_angle"][ek_o]
        dn = res_8_10["em_16_angle"][ek_n]

        ax.axhline(targ, color="#2ca02c", ls=":", lw=1.6, label=tlbl)
        ax.plot(dc["angles_deg"], dc[field], "k--", lw=1.8, label="Continuum")
        if c == 2:
            db_m = res_8_10["continuum_24_angle"]["comp_rot_exact_B"]
            ax.plot(db_m["angles_deg"], db_m[field], color="#2ca02c", ls="-.", lw=1.6, label="Cont. Exact Model B")
        ax.plot(do["angles_deg"], do[field], "o-", color="#ff7f0e", lw=2.0, ms=4, label="EM Orig")
        ax.plot(dn["angles_deg"], dn[field], "s-", color="#1f77b4", lw=2.0, ms=4, label="EM 3D-SPD")
        ax.set_xlim(0, 345); ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_ylim(ylim)
        ax.set_xlabel("Inflow Angle $\\alpha$ (deg)")
        ax.set_title(title, pad=8)
        ax.legend(loc=lloc, fontsize=7.4, frameon=True, framealpha=0.95)
        ax.grid(True, ls=":", alpha=0.5)

    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
