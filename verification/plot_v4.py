"""Publication-quality V4 figures (Fig. V13 – Fig. V15):
  - Fig. V13: Full Realizability Error Map D(xi, psi) + 4-Way DB Ablation + h_min Manufacturability EM Trade-off
  - Fig. V14: Fixed-300x300 Discretization Convergence + 2-Param (A,B) Pareto + Full M20/M25 EM Boundary-Aware Proof
  - Fig. V15: Repaired 4th-Harmonic Rotator (Darcy + M20/M25 EM) + Complex-Shape Boundary-Aware EM + Active Compensation
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 9.3,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.labelweight": "bold",
    "legend.fontsize": 7.7,
})


def plot_figV13_realizability_ablation_hmin(v4_res, v3_res, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.1))

    # (a) Full Realizability Error Map D(xi, psi) on V3 Extended DB
    ax = axes[0]
    rmap = v4_res["v4_3_realizability_maps"]["V3"]
    xi = np.array(rmap["xi_grid"])
    psi = np.array(rmap["psi_grid_deg"])
    D = np.array(rmap["D_map"])
    im = ax.pcolormesh(psi, xi, D, shading="auto", cmap="magma_r", vmin=0.0, vmax=1.2)
    env_v3 = v3_res["v3_2_centered_envelopes"]["V3"]
    ax.plot(env_v3["psi_grid_deg"], env_v3["xi_max_strict"], color="#00e5ff", lw=2.0,
            label=r"V3 $\xi_{\max}^{\mathrm{sampled}}(\psi)$ ($\min_\psi=0.75$)")
    ax.axhline(np.log(3.611), color="#ffffff", ls=":", lw=1.6, label=r"$60^\circ$ Log Rotator ($\xi=1.284$)")
    ax.axhline(np.log(2.312), color="#7cfc00", ls="-.", lw=1.5, label=r"Power-Law Cloak ($\xi=0.838$)")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(r"Min SPD Distance $D(\xi,\psi)$", fontsize=8.5)
    ax.set_xlim(-90, 90); ax.set_xticks([-90, -45, 0, 45, 90]); ax.set_ylim(0, 2.0)
    ax.set_xlabel(r"Principal Direction $\psi$ (deg)")
    ax.set_ylabel(r"Target Log-Anisotropy $\xi = \frac{1}{2}\ln(\lambda_1/\lambda_2)$")
    ax.set_title("(a) V4.3 Realizability Map $D(\\xi,\\psi)$ (V3 Ext DB)")
    ax.legend(loc="upper center", fontsize=7.0, facecolor="#222222", edgecolor="none", labelcolor="white", framealpha=0.82)

    # (b) 4-Way DB Ablation (A/B/C/D): Diagonal anisotropy vs Circ Rotator deflection
    ax = axes[1]
    abl = v4_res["v4_3_db_ablation_4way"]
    keys = ["A_V2_original", "C_angle_refine_only", "B_long_rect_only", "D_V3_full"]
    lbls = ["A: V2\nOrig", "C: Angle\nOnly", "B: Long\nRect Only", "D: Full\nV3 Ext"]
    x = np.arange(4)
    rots = [abl[k]["circ_rot_darcy"]["polar_rot_deg"] for k in keys]
    anis = [abl[k]["aniso_at_45deg"] for k in keys]
    bars = ax.bar(x - 0.18, rots, width=0.35, color="#1f77b4", label=r"60° Rotator Angle $\theta_C$ (deg)")
    ax.set_ylabel(r"Darcy Rotation Angle $\theta_C$ (deg)", color="#1f77b4")
    ax.set_ylim(0, 58)
    for b, v in zip(bars, rots):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}°", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1f77b4")
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + 0.18, anis, width=0.35, color="#ff7f0e", alpha=0.85, label=r"Diagonal $\lambda_1/\lambda_2$ at $45^\circ$")
    ax2.set_ylabel(r"45° Sampled Max Anisotropy $\lambda_1/\lambda_2$", color="#d94701")
    ax2.set_ylim(0, 21)
    for b, v in zip(bars2, anis):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}×", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#d94701")
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax.set_title("(b) V4.3 DB Ablation: Geometry vs Sampling")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.2, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.45)

    # (c) V4.2 Minimum Pillar Width h_min Trade-off (Darcy + M20 EM + M25 EM)
    ax = axes[2]
    hm = v4_res["v4_2_hmin_manufacturability"]
    d_rows = hm["circ_rot_darcy"]
    m20_rows = hm["circ_rot_em_m20"]
    m25_rows = hm["circ_rot_em_m25"]
    # Prepend M25 at 4.8 um from V4.0 beta=0.0
    m25_4p8 = v4_res["v4_0_repaired_harmonic4_rotator"]["em_m25"]["beta_+0.0"]
    m25_x = [4.8] + [r["h_min_constraint_um"] for r in m25_rows]
    m25_rot = [m25_4p8["polar_rot_deg"]] + [r["polar_rot_deg"] for r in m25_rows]
    m25_E = [m25_4p8["E_worst"]] + [r["E_worst"] for r in m25_rows]

    ax.plot([r["h_min_constraint_um"] for r in d_rows], [r["polar_rot_deg"] for r in d_rows],
            "o--", color="#6baed6", lw=1.6, label=r"Darcy 150×150 $\theta_C$")
    ax.plot([r["h_min_constraint_um"] for r in m20_rows], [r["polar_rot_deg"] for r in m20_rows],
            "s-", color="#08519c", lw=2.2, label=r"EM $M_{20}$ (1000²) $\theta_C$")
    ax.plot(m25_x, m25_rot, "*-", color="#2ca02c", ms=9, lw=2.0, label=r"EM $M_{25}$ (1250²) $\theta_C$")
    ax.set_xlabel(r"Minimum Pillar Width Constraint $h_{\min}$ ($\mu$m)")
    ax.set_ylabel(r"Polar Rotation Angle $\theta_C$ (deg)", color="#08519c")
    ax.set_ylim(38, 51)
    ax_r = ax.twinx()
    ax_r.plot([r["h_min_constraint_um"] for r in m20_rows], [r["E_worst"] for r in m20_rows],
              "^:", color="#d62728", lw=1.8, label=r"EM $M_{20}$ $E_{\mathrm{worst}}$")
    ax_r.plot(m25_x, m25_E, "D-", color="#8c1515", ms=5, lw=1.6, label=r"EM $M_{25}$ $E_{\mathrm{worst}}$")
    ax_r.set_ylabel(r"External Worst Error $E_{\mathrm{worst}}$", color="#d62728")
    ax_r.set_ylim(0.06, 0.125)
    ax.set_title(r"(c) V4.2 $h_{\min}$ Manufacturability in Full EM")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6.9, frameon=True, framealpha=0.92)
    ax.grid(True, ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_figV14_boundary_aware_and_em(v4_res, v3_res, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2))

    # (a) Fixed-300x300 Tensor Sampling Convergence (N_cell = 50 -> 300) + Zero-DB Double-Smooth
    ax = axes[0]
    conv = v4_res["v4_3_fixed300_sampling_convergence"]
    nc = conv["N_cells"]
    for dev, col, mk, lbl in [("circ_cloak", "#1f77b4", "o", "Circ Cloak"), ("circ_conc", "#d62728", "s", "Circ Conc")]:
        e_exp = [r["E_worst_fixed_roi"] for r in conv["devices"][dev]["exponential"]]
        e_pow = [r["E_worst_fixed_roi"] for r in conv["devices"][dev]["power_law"]]
        ax.plot(nc, e_exp, color=col, ls="-", marker=mk, lw=2.0, label=f"{lbl} Exp (Zero-DB)")
        ax.plot(nc, e_pow, color=col, ls="--", marker=mk, ms=4.5, lw=1.7, alpha=0.8, label=f"{lbl} Pow (Zero-DB)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(nc)
    ax.xaxis.set_major_formatter(plt.ScalarFormatter())
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel(r"Tensor Sampling Resolution $N_{\mathrm{cell}}$ (Fixed $300^2$ Mesh)")
    ax.set_ylabel(r"Fixed-ROI External Error $E_{\mathrm{worst}}$")
    ax.set_title("(a) V4.3 Spatial Discretization Convergence")
    ax.legend(fontsize=7.3, frameon=True)
    ax.grid(True, which="both", ls=":", alpha=0.45)

    # (b) V4.1 2-Parameter (A, B) Darcy Pareto Landscape (Circ Cloak & Circ Conc on V3 Real DB)
    ax = axes[1]
    zdb = v4_res["v4_1_boundary_aware_radial"]["zero_db_50x50_baseline"]
    for dev, col, mk, lbl in [("circ_cloak", "#1f77b4", "o", "Circ Cloak"), ("circ_conc", "#d62728", "s", "Circ Conc")]:
        sw = v4_res["v4_1_boundary_aware_radial"]["ab_sweeps"][dev]
        pts = sw["all_points"]
        nd = sw["nondominated"]
        ax.scatter([p["E_worst"] for p in pts], [p["J_core_spectral"] for p in pts],
                   c=col, s=16, alpha=0.22, edgecolors="none")
        ax.plot([p["E_worst"] for p in nd], [p["J_core_spectral"] for p in nd],
                color=col, marker=mk, lw=2.1, ms=5.5, label=f"{lbl} $(A,B)$ Non-Dominated")
        # Mark Exp, Pow, and Double-Smooth on V3 DB
        e_pt = zdb[dev]["exponential"]["v3_db_darcy"]
        p_pt = zdb[dev]["power_law"]["v3_db_darcy"]
        ax.scatter([e_pt["E_worst"]], [e_pt["J_core_spectral"]], marker="^", s=70, c=col, edgecolors="k", zorder=6,
                   label=f"{lbl} V3 Exp/Pow ($\\triangle/\\bigtriangledown$)")
        ax.scatter([p_pt["E_worst"]], [p_pt["J_core_spectral"]], marker="v", s=70, c=col, edgecolors="k", zorder=6)
    # Annotate (0,-0.4) and (0,-1) on circ_cloak
    nd_cc = v4_res["v4_1_boundary_aware_radial"]["ab_sweeps"]["circ_cloak"]["all_points"]
    for a_t, b_t, txt, off in [(0.0, -0.4, "(0,-0.4)", (5, -10)), (-0.2, -0.6, "(-0.2,-0.6)", (4, 5)), (0.0, -1.0, "(0,-1)", (5, 4))]:
        match = [p for p in nd_cc if abs(p["A"] - a_t) < 1e-6 and abs(p["B"] - b_t) < 1e-6]
        if match:
            ax.annotate(txt, xy=(match[0]["E_worst"], match[0]["J_core_spectral"]), xytext=off,
                        textcoords="offset points", fontsize=7.0, color="#08519c", fontweight="bold")
    ax.set_xlabel(r"Darcy External Worst Error $E_{\mathrm{worst}}$")
    ax.set_ylabel(r"Darcy Core Spectral Error $\|\mathbf{C}-\mathbf{C}^*\|_2$")
    ax.set_title(r"(b) V4.1 $(A,B)$ Boundary-Aware Landscape (V3 DB)")
    ax.legend(fontsize=6.9, frameon=True, loc="upper right")
    ax.grid(True, ls=":", alpha=0.45)

    # (c) Full Pore-Resolved 1250x1250 (M25) & 1000x1000 (M20) Stokes EM Verification!
    ax = axes[2]
    m25_cc = v4_res["v4_1_boundary_aware_radial"]["em_m25"]["circ_cloak"]
    m25_cn = v4_res["v4_1_boundary_aware_radial"]["em_m25"]["circ_conc"]
    comp_cc = v4_res["v4_3_macro_feedback_compensation"]["circ_cloak"]["em_m25"]
    comp_cn = v4_res["v4_3_macro_feedback_compensation"]["circ_conc"]["em_m25"]

    # Plot M25 (E_worst, J_core) scatter with arrows from Exp/Pow -> Boundary-Aware -> Active Comp!
    cc_items = [
        ("Cloak Exp", m25_cc["V3_Exp"], "^", "#fd8d3c", (4, 3)),
        ("Cloak Pow", m25_cc["V3_Pow"], "v", "#d94701", (-48, 5)),
        ("Cloak (0,-0.4)", m25_cc["BA_A0p0_Bm0p4"], "o", "#1f77b4", (5, 3)),
        ("Cloak (-0.2,-0.6)", m25_cc["BA_Am0p2_Bm0p6"], "D", "#08519c", (5, -2)),
        ("Cloak (0,-1)", m25_cc["BA_A0p0_Bm1p0"], "P", "#6a51a3", (5, -2)),
        ("Cloak Comp", comp_cc, "*", "#2ca02c", (6, -3)),
    ]
    for lbl, m, mk, col, off in cc_items:
        ax.scatter([m["E_worst"]], [m["J_core_spectral"]], marker=mk, s=105 if mk == "*" else 65,
                   c=col, edgecolors="k", linewidths=0.6, zorder=6)
        ax.annotate(lbl, xy=(m["E_worst"], m["J_core_spectral"]), xytext=off, textcoords="offset points", fontsize=6.9, color=col, fontweight="bold")

    cn_best_k = [k for k in m25_cn.keys() if k.startswith("BA_")][0]
    cn_items = [
        ("Conc Exp", m25_cn["V3_Exp"], "^", "#fb6a4a", (5, -2)),
        ("Conc Pow", m25_cn["V3_Pow"], "v", "#a50f15", (-46, -10)),
        ("Conc BA*", m25_cn[cn_best_k], "s", "#e31a1c", (5, -9)),
        ("Conc Comp", comp_cn, "*", "#006d2c", (6, -3)),
    ]
    for lbl, m, mk, col, off in cn_items:
        ax.scatter([m["E_worst"]], [m["J_core_spectral"]], marker=mk, s=105 if mk == "*" else 65,
                   c=col, edgecolors="k", linewidths=0.6, zorder=6)
        ax.annotate(lbl, xy=(m["E_worst"], m["J_core_spectral"]), xytext=off, textcoords="offset points", fontsize=6.9, color=col, fontweight="bold")

    ax.set_xlim(0.019, 0.0515)
    ax.set_ylim(0.011, 0.077)
    ax.set_xlabel(r"$1250\times 1250$ ($M_{25}$) EM $E_{\mathrm{worst}}$")
    ax.set_ylabel(r"$1250\times 1250$ ($M_{25}$) EM $\|\mathbf{C}-\mathbf{C}^*\|_2$")
    ax.set_title(r"(c) Full $1250^2$ ($M_{25}$) EM Proof (Lower-Left Better)")
    ax.grid(True, ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_figV15_repaired_harmonic4_complex_comp(v4_res, v3_res, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))

    # (a) V4.0 Repaired 4th-Harmonic Circular Rotator (Darcy Sweep + M20/M25 EM Verification)
    ax = axes[0]
    h4r = v4_res["v4_0_repaired_harmonic4_rotator"]
    rows = h4r["darcy_sweep"]
    bs = [r["beta"] for r in rows]
    j_d = [np.hypot(r["E_worst"], r["J_core_spectral"]) for r in rows]
    ax.plot(bs, [r["E_worst"] for r in rows], "o-", color="#1f77b4", lw=2.0, label=r"Repaired Darcy $E_{\mathrm{worst}}$")
    ax.axvline(0.0, color="k", ls=":", lw=1.0)
    # Overlay M20 and M25 EM E_worst at beta = 0, -0.3, -0.4
    b_em = [0.0, -0.3, -0.4]
    e20 = [h4r["em_m20"][f"beta_{b:+.1f}"]["E_worst"] for b in b_em]
    e25 = [h4r["em_m25"][f"beta_{b:+.1f}"]["E_worst"] for b in b_em]
    ax.plot(b_em, e20, "s-", color="#d94701", ms=6.5, lw=1.9, label=r"Repaired EM $M_{20}$ $E_{\mathrm{worst}}$")
    ax.plot(b_em, e25, "*-", color="#2ca02c", ms=9.5, lw=2.0, label=r"Repaired EM $M_{25}$ $E_{\mathrm{worst}}$")
    ax.set_xlabel(r"Repaired 4th-Harmonic Amplitude $\beta$ ($\sin 4\theta'$)")
    ax.set_ylabel(r"External Worst Error $E_{\mathrm{worst}}$")
    ax.set_title("(a) V4.0 Repaired 4th-Harmonic Rotator")
    ax.legend(fontsize=7.3, frameon=True, loc="upper right")
    ax.grid(True, ls=":", alpha=0.45)

    # (b) Complex-Shaped Cloak & Concentrator: Full 1000x1000 EM (Exp vs Pow vs BA* vs Smooth(0,-1))
    ax = axes[1]
    v3_em = v3_res["v3_3_full_1000x1000_em"]["devices"]
    v4_m20 = v4_res["v4_1_boundary_aware_radial"]["em_m20"]
    groups = ["Complex Cloak\n($E_{\\mathrm{worst}}$)", "Complex Cloak\n($\\|\\mathbf{C}-\\mathbf{C}^*\\|_2$)",
              "Complex Conc\n($E_{\\mathrm{worst}}$)", "Complex Conc\n($\\|\\mathbf{C}-\\mathbf{C}^*\\|_2$)"]
    ck_b = [k for k in v4_m20["comp_cloak"] if k.startswith("BA_best")][0]
    cn_b = [k for k in v4_m20["comp_conc"] if k.startswith("BA_best")][0]
    s_exp = [v3_em["comp_cloak"]["V3_ext_exp_or_eq10"]["E_worst"], v3_em["comp_cloak"]["V3_ext_exp_or_eq10"]["J_core_spectral"],
             v3_em["comp_conc"]["V3_ext_exp_or_eq10"]["E_worst"],  v3_em["comp_conc"]["V3_ext_exp_or_eq10"]["J_core_spectral"]]
    s_pow = [v3_em["comp_cloak"]["V3_ext_mindist"]["E_worst"], v3_em["comp_cloak"]["V3_ext_mindist"]["J_core_spectral"],
             v3_em["comp_conc"]["V3_ext_mindist"]["E_worst"],  v3_em["comp_conc"]["V3_ext_mindist"]["J_core_spectral"]]
    s_ba =  [v4_m20["comp_cloak"][ck_b]["E_worst"], v4_m20["comp_cloak"][ck_b]["J_core_spectral"],
             v4_m20["comp_conc"][cn_b]["E_worst"],  v4_m20["comp_conc"][cn_b]["J_core_spectral"]]
    s_sm =  [v4_m20["comp_cloak"]["BA_A0p0_Bm1p0"]["E_worst"], v4_m20["comp_cloak"]["BA_A0p0_Bm1p0"]["J_core_spectral"],
             v4_m20["comp_conc"]["BA_A0p0_Bm1p0"]["E_worst"],  v4_m20["comp_conc"]["BA_A0p0_Bm1p0"]["J_core_spectral"]]
    xg = np.arange(4); w = 0.19
    ax.bar(xg - 1.5*w, s_exp, w, color="#fd8d3c", label="V3 Exp")
    ax.bar(xg - 0.5*w, s_pow, w, color="#d94701", label="V3 Pow")
    ax.bar(xg + 0.5*w, s_ba,  w, color="#08519c", label="V4 Best $(A^*, B^*)$")
    ax.bar(xg + 1.5*w, s_sm,  w, color="#6a51a3", label="V4 Double-Smooth (0,-1)")
    ax.set_xticks(xg); ax.set_xticklabels(groups, fontsize=8.3)
    ax.set_ylabel("1000×1000 ($M_{20}$) EM Error")
    ax.set_title("(b) V4.1 Complex-Shape Boundary-Aware EM")
    ax.legend(fontsize=7.3, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.45)

    # (c) Combined Error sqrt(E^2 + J^2) Progression from V2 -> V3 -> V4 Boundary-Aware -> V4 Active Comp (EM)
    ax = axes[2]
    m25_cc = v4_res["v4_1_boundary_aware_radial"]["em_m25"]["circ_cloak"]
    m25_cn = v4_res["v4_1_boundary_aware_radial"]["em_m25"]["circ_conc"]
    comp = v4_res["v4_3_macro_feedback_compensation"]
    cn_bk = [k for k in m25_cn if k.startswith("BA_")][0]

    stages = ["V3 Exp\n($M_{25}$)", "V3 Pow\n($M_{25}$)", "V4 BA*\n($M_{25}$)", "V4 Comp\n($M_{25}$)"]
    xc = np.arange(4); wc = 0.34
    y_cc = [
        np.hypot(m25_cc["V3_Exp"]["E_worst"], m25_cc["V3_Exp"]["J_core_spectral"]),
        np.hypot(m25_cc["V3_Pow"]["E_worst"], m25_cc["V3_Pow"]["J_core_spectral"]),
        np.hypot(m25_cc["BA_A0p0_Bm0p4"]["E_worst"], m25_cc["BA_A0p0_Bm0p4"]["J_core_spectral"]),
        np.hypot(comp["circ_cloak"]["em_m25"]["E_worst"], comp["circ_cloak"]["em_m25"]["J_core_spectral"]),
    ]
    y_cn = [
        np.hypot(m25_cn["V3_Exp"]["E_worst"], m25_cn["V3_Exp"]["J_core_spectral"]),
        np.hypot(m25_cn["V3_Pow"]["E_worst"], m25_cn["V3_Pow"]["J_core_spectral"]),
        np.hypot(m25_cn[cn_bk]["E_worst"], m25_cn[cn_bk]["J_core_spectral"]),
        np.hypot(comp["circ_conc"]["em_m25"]["E_worst"], comp["circ_conc"]["em_m25"]["J_core_spectral"]),
    ]
    b1 = ax.bar(xc - wc/2, y_cc, wc, color="#1f77b4", label="Circular Cloak")
    b2 = ax.bar(xc + wc/2, y_cn, wc, color="#d62728", label="Circular Concentrator")
    for bars, col in ((b1, "#08519c"), (b2, "#a50f15")):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width()/2, h + 0.0012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)
    ax.set_xticks(xc); ax.set_xticklabels(stages)
    ax.set_ylabel(r"Combined $M_{25}$ EM Error $\sqrt{E_{\mathrm{worst}}^2 + \|\mathbf{C}-\mathbf{C}^*\|_2^2}$")
    ax.set_title("(c) Discretization-Aware Co-Design Gain ($1250^2$ EM)")
    ax.legend(fontsize=7.6, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
