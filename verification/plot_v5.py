"""Publication-quality V5 figures (Fig. V16 – Fig. V18):
  - Fig. V16: Parameter Parsimony (3 vs 4 vs 5 vs 6 params at M25 EM) + h_min >= 8.0 um M25 EM Trade-off
  - Fig. V17: Multi-Fidelity Discrepancy-Corrected Optimization (MF-DCO) Convergence & M25 EM + Complex-Shape M20 EM
  - Fig. V18: Local 3x3 Non-Periodic Neighborhood Stokes Homogenization Coupling (Smooth vs Sharp Interfaces)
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
    "legend.fontsize": 7.6,
})


def plot_figV16_parsimony_and_hmin8(v5_1, v5_2, v4_res, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.1))

    # (a) V5.1 Parameter Parsimony at 1250x1250 (M25) EM: 3 vs 4 vs 5 vs 6 params
    ax = axes[0]
    labels = ["3-param\nBA*", "4-param\nPre-Comp", "5-param\nRing (m=0)", "6-param\nFull (V4.3)"]
    x = np.arange(4); w = 0.34
    for i, (dev, col, dcol, lbl) in enumerate([
        ("circ_cloak", "#1f77b4", "#08519c", "Circular Cloak ($M_{25}$)"),
        ("circ_conc",  "#d62728", "#a50f15", "Circular Conc ($M_{25}$)"),
    ]):
        d = v5_1[dev]
        vals = [
            np.hypot(d["3param_BA_ref"]["em_m25"]["E_worst"], d["3param_BA_ref"]["em_m25"]["J_core_spectral"]),
            d["4param_precomp"]["em_m25"]["combined_L"],
            d["5param_ring_ms0"]["em_m25"]["combined_L"],
            np.hypot(d["6param_V4_3_ref"]["em_m25"]["E_worst"], d["6param_V4_3_ref"]["em_m25"]["J_core_spectral"]),
        ]
        bars = ax.bar(x + (i - 0.5) * w, vals, w, color=col, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.001, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=7.3, fontweight="bold", color=dcol)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylabel(r"Combined $M_{25}$ EM Error $\sqrt{E_{\mathrm{worst}}^2 + \|\mathbf{C}-\mathbf{C}^*\|_2^2}$")
    ax.set_title("(a) V5.1 Parsimony: 4-Param Pre-Comp vs 6-Param")
    ax.set_ylim(0, 0.070)
    ax.legend(fontsize=7.5, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.45)

    # (b) V5.2 Fabrication-Ready h_min >= 8.0 um at M25 EM (Circ Cloak & Conc)
    ax = axes[1]
    lbl2 = ["V3 Best\n(Pow/Exp)", "4-param\n($h\\geq 8\\mu$m)", "5-param\n($h\\geq 8\\mu$m)", "6-param\n($h\\geq 8\\mu$m)", "6-param\n(4.8$\\mu$m)"]
    x2 = np.arange(5); w2 = 0.34
    for i, (dev, col, dcol, lbl) in enumerate([
        ("circ_cloak", "#1f77b4", "#08519c", "Circular Cloak ($M_{25}$)"),
        ("circ_conc",  "#d62728", "#a50f15", "Circular Conc ($M_{25}$)"),
    ]):
        v4_p = v4_res["v4_1_boundary_aware_radial"]["em_m25"][dev]["V3_Pow"]
        v4_6 = v4_res["v4_3_macro_feedback_compensation"][dev]["em_m25"]
        d8 = v5_2["devices"][dev]
        vals = [
            np.hypot(v4_p["E_worst"], v4_p["J_core_spectral"]),
            d8["4param_hmin8"]["em_m25"]["combined_L"],
            d8["5param_hmin8"]["em_m25"]["combined_L"],
            d8["6param_hmin8"]["em_m25"]["combined_L"],
            np.hypot(v4_6["E_worst"], v4_6["J_core_spectral"]),
        ]
        bars = ax.bar(x2 + (i - 0.5) * w2, vals, w2, color=col, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.001, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=7.1, fontweight="bold", color=dcol)
    ax.set_xticks(x2); ax.set_xticklabels(lbl2, fontsize=8.0)
    ax.set_ylabel(r"Combined $M_{25}$ EM Error $L$")
    ax.set_title(r"(b) V5.2 Fabrication-Ready $h_{\min}\geq 8\,\mu$m ($1250^2$ EM)")
    ax.set_ylim(0, 0.076)
    ax.legend(fontsize=7.5, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.45)

    # (c) Transfer-Matrix Analytic Core Gain eta_pre vs Realized M25 EM Gain
    ax = axes[2]
    devs = ["circ_cloak", "circ_conc"]
    x3 = np.arange(2); w3 = 0.22
    ideal_g = [np.exp(-1.0), 1.5]
    pre_g = [v5_1[d]["4param_precomp"]["params"]["eta_pre"] for d in devs]
    m25_4g = [v5_1[d]["4param_precomp"]["em_m25"]["polar_iso_gain"] for d in devs]
    m25_6g = [v5_1[d]["6param_V4_3_ref"]["em_m25"]["polar_iso_gain"] for d in devs]
    # Plot relative deviation from ideal target (%) so cloak and concentrator share a clean scale!
    dev_pre = [100.0 * (p - t) / t for p, t in zip(pre_g, ideal_g)]
    dev_4m = [100.0 * (g - t) / t for g, t in zip(m25_4g, ideal_g)]
    dev_6m = [100.0 * (g - t) / t for g, t in zip(m25_6g, ideal_g)]
    b0 = ax.bar(x3 - w3, dev_pre, w3, color="#9e9ac8", label=r"Pre-Comp Target $\eta_{\mathrm{pre}}$ vs $\eta^*$")
    b1 = ax.bar(x3,      dev_4m,  w3, color="#2ca02c", label=r"Realized 4-Param $M_{25}$ Gain")
    b2 = ax.bar(x3 + w3, dev_6m,  w3, color="#08519c", label=r"Realized 6-Param $M_{25}$ Gain")
    for bars in (b0, b1, b2):
        for b in bars:
            v = b.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 0.5 if v >= 0 else -0.6
            ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.1f}%", ha="center", va=va, fontsize=7.4, fontweight="bold")
    ax.axhline(0.0, color="k", lw=1.1, ls="--")
    ax.set_xticks(x3); ax.set_xticklabels(["Circular Cloak\n($\\eta^*=0.368$)", "Circular Conc\n($\\eta^*=1.500$)"])
    ax.set_ylabel("Core Gain Offset vs Ideal Target (%)")
    ax.set_title("(c) Active Over-Design & Pore-Scale Recovery")
    ax.set_ylim(-28, 15)
    ax.legend(fontsize=7.3, frameon=True, loc="lower right")
    ax.grid(True, axis="y", ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_figV17_mfdco_and_complex(v5_3, v5_5, v3_res, v4_res, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.1))

    # (a) V5.3 MF-DCO Iteration Trajectory at M20 & M25 EM (h_min >= 8.0 um)
    ax = axes[0]
    for dev, col, mk, lbl in [("circ_cloak", "#1f77b4", "o", "Circ Cloak"), ("circ_conc", "#d62728", "s", "Circ Conc")]:
        its = v5_3[dev]["iterations"]
        xs = [r["iter"] for r in its]
        ls = [r["em_m20"]["combined_L"] for r in its]
        js = [r["em_m20"]["J_core_spectral"] for r in its]
        ax.plot(xs, ls, color=col, marker=mk, lw=2.2, ms=6.5, label=f"{lbl} $M_{{20}}$ Combined $L$")
        ax.plot(xs, js, color=col, marker=mk, ls="--", lw=1.6, ms=4.5, alpha=0.8, label=f"{lbl} $M_{{20}}$ Core $J$")
        # Star for best M25 verification
        m25 = v5_3[dev]["best_em_m25"]
        bi = v5_3[dev]["best_iter"]
        ax.scatter([bi], [m25["combined_L"]], marker="*", s=130, c=col, edgecolors="k", linewidths=0.7, zorder=7)
        off = (-54, 4) if bi == 2 else (6, -12)
        ax.annotate(f"$M_{{25}}$: {m25['combined_L']:.3f}", xy=(bi, m25["combined_L"]), xytext=off,
                    textcoords="offset points", fontsize=7.3, fontweight="bold", color=col)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Iter 0\n(Pure Darcy)", "Iter 1\n(MF-DCO #1)", "Iter 2\n(MF-DCO #2)"])
    ax.set_ylim(0.0, 0.053)
    ax.set_ylabel(r"Full Stokes EM Error ($h_{\min}\geq 8\,\mu$m)")
    ax.set_title("(a) V5.3 Multi-Fidelity Darcy+EM Feedback Loop")
    ax.legend(fontsize=7.2, frameon=True, loc="upper right")
    ax.grid(True, ls=":", alpha=0.45)

    # (b) Complete M25 EM Evolution (V3 Exp -> V3 Pow -> V4 BA* -> V5 MF-DCO 8um)
    ax = axes[1]
    stages = ["V3 Exp\n($M_{25}$)", "V3 Pow\n($M_{25}$)", "V4 BA*\n($M_{25}$)", "V5 MF-DCO\n($h\\geq 8\\mu$m, $M_{25}$)"]
    xs = np.arange(4); w = 0.34
    for i, (dev, col, dcol, lbl) in enumerate([
        ("circ_cloak", "#1f77b4", "#08519c", "Circular Cloak"),
        ("circ_conc",  "#d62728", "#a50f15", "Circular Conc"),
    ]):
        v4_m = v4_res["v4_1_boundary_aware_radial"]["em_m25"][dev]
        bak = "BA_A0p0_Bm0p4" if dev == "circ_cloak" else [k for k in v4_m if k.startswith("BA_")][0]
        vals = [
            np.hypot(v4_m["V3_Exp"]["E_worst"], v4_m["V3_Exp"]["J_core_spectral"]),
            np.hypot(v4_m["V3_Pow"]["E_worst"], v4_m["V3_Pow"]["J_core_spectral"]),
            np.hypot(v4_m[bak]["E_worst"], v4_m[bak]["J_core_spectral"]),
            v5_3[dev]["best_em_m25"]["combined_L"],
        ]
        bars = ax.bar(xs + (i - 0.5) * w, vals, w, color=col, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.0012, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=7.3, fontweight="bold", color=dcol)
    ax.set_xticks(xs); ax.set_xticklabels(stages, fontsize=8.2)
    ax.set_ylabel(r"Combined $1250^2$ ($M_{25}$) EM Error $L$")
    ax.set_title("(b) End-to-End $M_{25}$ EM Gain (4-Param, $h_{\\min}\\geq 8\\mu$m)")
    ax.set_ylim(0, 0.088)
    ax.legend(fontsize=7.5, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.45)

    # (c) V5.5 Complex-Shaped Pre-Comp + MF-DCO at 1000x1000 (M20) EM (h_min >= 8.0 um)
    ax = axes[2]
    v3_em = v3_res["v3_3_full_1000x1000_em"]["devices"]
    v4_m20 = v4_res["v4_1_boundary_aware_radial"]["em_m20"]
    c_stages = ["V3 Exp\n($M_{20}$)", "V3 Pow\n($M_{20}$)", "V4 BA*\n($M_{20}$)", "V5 Pre-Comp\n($h\\geq 8\\mu$m)", "V5 MF-DCO\n($h\\geq 8\\mu$m)"]
    xc = np.arange(5); wc = 0.34
    for i, (dev, col, dcol, lbl) in enumerate([
        ("comp_cloak", "#1f77b4", "#08519c", "Complex Cloak"),
        ("comp_conc",  "#d62728", "#a50f15", "Complex Conc"),
    ]):
        bak = [k for k in v4_m20[dev] if k.startswith("BA_best")][0]
        vals = [
            np.hypot(v3_em[dev]["V3_ext_exp_or_eq10"]["E_worst"], v3_em[dev]["V3_ext_exp_or_eq10"]["J_core_spectral"]),
            np.hypot(v3_em[dev]["V3_ext_mindist"]["E_worst"], v3_em[dev]["V3_ext_mindist"]["J_core_spectral"]),
            np.hypot(v4_m20[dev][bak]["E_worst"], v4_m20[dev][bak]["J_core_spectral"]),
            v5_5[dev]["iter0_darcy_opt"]["em_m20"]["combined_L"],
            v5_5[dev]["iter1_mf_dco"]["em_m20"]["combined_L"],
        ]
        bars = ax.bar(xc + (i - 0.5) * wc, vals, wc, color=col, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.0015, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=7.0, fontweight="bold", color=dcol)
    ax.set_xticks(xc); ax.set_xticklabels(c_stages, fontsize=7.8)
    ax.set_ylabel(r"Combined $1000^2$ ($M_{20}$) EM Error $L$")
    ax.set_title("(c) V5.5 Complex-Shape Pre-Comp & MF-DCO ($h_{\\min}\\geq 8\\mu$m)")
    ax.set_ylim(0, 0.128)
    ax.legend(fontsize=7.5, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_figV18_3x3_nonperiodic(v5_4, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    patches = v5_4["patches"]
    cases = ["circ_cloak_Pow", "circ_cloak_Smooth", "circ_conc_Pow", "circ_rot_Log"]
    c_lbls = ["Circ Cloak\n(Sharp Pow)", "Circ Cloak\n(Smooth 0,-1)", "Circ Conc\n(Sharp Pow)", "Circ Rot\n(60° Log)"]
    locs = ["inner_R1", "mid_shell", "outer_R2"]
    l_lbls = ["Inner Rim ($R_1$)", "Mid-Shell", "Outer Rim ($R_2$)"]
    cols = ["#d62728", "#1f77b4", "#2ca02c"]
    x = np.arange(len(cases)); w = 0.25

    # (a) Non-periodic coupling SPD distance d_SPD(K_3x3_local, K_1x1_periodic)
    ax = axes[0]
    for j, (loc, llbl, col) in enumerate(zip(locs, l_lbls, cols)):
        vals = [next(p["d_spd_nonperiodic"] for p in patches if p["case"] == c and p["location"] == loc) for c in cases]
        bars = ax.bar(x + (j - 1) * w, vals, w, color=col, label=llbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(c_lbls, fontsize=8.6)
    ax.set_ylabel(r"Non-Periodic Deviation $d_{\mathrm{SPD}}(\mathbf{K}_{3\times 3}^{\mathrm{local}}, \mathbf{K}_{1\times 1}^{\mathrm{periodic}})$")
    ax.set_title("(a) V5.4 Non-Periodic 3×3 Coupling (N=40/cell Stokes)")
    ax.legend(fontsize=7.7, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.45)

    # (b) Local anisotropy shift (%) induced by non-periodic neighbors
    ax = axes[1]
    for j, (loc, llbl, col) in enumerate(zip(locs, l_lbls, cols)):
        vals = [next(p["aniso_rel_change_pct"] for p in patches if p["case"] == c and p["location"] == loc) for c in cases]
        bars = ax.bar(x + (j - 1) * w, vals, w, color=col, label=llbl)
        for b, v in zip(bars, vals):
            va = "bottom" if v >= 0 else "top"
            off = 0.6 if v >= 0 else -0.7
            ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.1f}%", ha="center", va=va, fontsize=7.0, fontweight="bold")
    ax.axhline(0.0, color="k", lw=1.0, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(c_lbls, fontsize=8.6)
    ax.set_ylabel("Effective Anisotropy Shift vs Isolated Periodic Cell (%)")
    ax.set_title("(b) Neighbor-Induced Anisotropy Shift at Interfaces")
    ax.legend(fontsize=7.7, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
