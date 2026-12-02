"""Publication-Grade Figure Generator for Track C (figV44_nonperiodic_3x3_surrogate.png)."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def plot_figV44_nonperiodic_surrogate(data, out_path):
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
        "legend.fontsize": 7.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig = plt.figure(figsize=(16.8, 10.6), dpi=220)
    gs = GridSpec(2, 2, figure=fig, left=0.06, right=0.975, top=0.90, bottom=0.08,
                  wspace=0.25, hspace=0.35)
    fig.suptitle(
        "Track C: Exact D4-Equivariant 3×3 Non-Periodic Neighborhood Coupling Surrogate & Interfacial Tuning\n"
        "Predicting & Compensating R1/R2 Interfacial Permeability Shifts Directly from 90×90 Cut-Cell Supercell Stokes Physics",
        fontsize=11.8, fontweight="bold", y=0.968,
    )

    c2 = data["c2_equivariant_surrogate"]
    c3 = data["c3_interface_refinement"]

    # --- (a) Held-out Parity Scatter: 1x1 Periodic Error vs 3x3 Equivariant Surrogate Error ---
    ax_a = fig.add_subplot(gs[0, 0])
    ep = np.asarray(c2["scatter_err_periodic"])
    eg = np.asarray(c2["scatter_err_surrogate"])
    is_if = np.asarray(c2["scatter_is_iface"]) == 1
    lim = max(float(np.percentile(ep, 98)), 0.35) * 1.15
    ax_a.plot([0, lim], [0, lim], "--", color="#7F8C8D", lw=1.1, label="No improvement ($y=x$)")
    ax_a.scatter(ep[~is_if], eg[~is_if], s=18, alpha=0.65, color="#009E73", edgecolors="none", label="Mid-shell patches")
    ax_a.scatter(ep[is_if], eg[is_if], s=22, alpha=0.72, color="#005F99", edgecolors="white", lw=0.25, label="$R_1/R_2$ interface patches")
    ax_a.set_xlim(0, lim); ax_a.set_ylim(0, lim)
    ax_a.set_xlabel("1×1 Periodic Assumption Error $d_{\\mathrm{SPD}}(K_{\\mathrm{per}}, K_{3\\times 3})$")
    ax_a.set_ylabel("3×3 Equivariant Surrogate Error $d_{\\mathrm{SPD}}(\\hat{K}_{\\mathrm{np}}, K_{3\\times 3})$")
    ax_a.grid(True, ls=":", alpha=0.45)
    ax_a.legend(loc="upper left", fontsize=7.0, frameon=True)
    ax_a.text(0.96, 0.06,
              f"Interface Error: {c2['test_iface_periodic_mean']:.3f} → {c2['test_iface_surrogate_mean']:.3f} (-{c2['test_iface_reduction_pct']:.1f}%)\n"
              f"Uniform residual: {c2['uniform_patch_residual']:.1e} | $D_4$ eq err: {c2['d4_equivariance_err']:.1e}",
              transform=ax_a.transAxes, ha="right", va="bottom", fontsize=7.0, fontweight="bold",
              color="#154360", bbox=dict(boxstyle="round,pad=0.28", fc="#EBF5FB", ec="#005F99", lw=0.6))
    ax_a.set_title("(a) Held-Out 3×3 Non-Periodic Coupling Prediction Accuracy", pad=7)

    # --- (b) Error Distribution Histogram: 1x1 Periodic vs 3x3 Surrogate on R1/R2 Interfaces ---
    ax_b = fig.add_subplot(gs[0, 1])
    bins = np.linspace(0, lim, 26)
    ax_b.hist(ep[is_if], bins=bins, alpha=0.55, color="#C0392B", ec="#78281F", lw=0.5,
              label=f"1×1 Periodic (mean {c2['test_iface_periodic_mean']:.3f})")
    ax_b.hist(eg[is_if], bins=bins, alpha=0.70, color="#005F99", ec="#154360", lw=0.5,
              label=f"3×3 Equivariant Surrogate (mean {c2['test_iface_surrogate_mean']:.3f})")
    ax_b.axvline(c2["test_iface_periodic_mean"], color="#C0392B", ls="--", lw=1.4)
    ax_b.axvline(c2["test_iface_surrogate_mean"], color="#005F99", ls="--", lw=1.4)
    ax_b.set_xlabel("True $3\\times 3$ Non-Periodic Error $d_{\\mathrm{SPD}}$ on $R_1/R_2$ Interface Patches")
    ax_b.set_ylabel("Patch Count")
    ax_b.grid(axis="y", ls=":", alpha=0.45)
    ax_b.legend(loc="upper right", fontsize=7.2, frameon=True)
    ax_b.set_title("(b) Collapse of Interfacial Homogenization Error Tail", pad=7)

    # --- (c) Predicted Interfacial Non-Periodic Target Error Before vs After Tuning ---
    ax_c = fig.add_subplot(gs[1, 0])
    dkeys = list(c3.keys())
    dlbls = [k.replace("circ_", "Circ\n").replace("comp_", "Comp\n").replace("cloak", "Cloak").replace("conc", "Conc").replace("rot", "60° Rot") for k in dkeys]
    x = np.arange(len(dkeys)); bw = 0.34
    db = [c3[k]["pred_iface_d_before"] for k in dkeys]
    da = [c3[k]["pred_iface_d_after"] for k in dkeys]
    ax_c.bar(x - bw/2, db, bw, color="#C0392B", label="Before (1×1 Periodic Interface Matching)")
    ax_c.bar(x + bw/2, da, bw, color="#009E73", label="After (3×3 Surrogate Interface Refinement)")
    for i, (vb, va) in enumerate(zip(db, da)):
        red = (1.0 - va / max(vb, 1e-12)) * 100.0
        ax_c.text(x[i], max(vb, va) + 0.008, f"-{red:.0f}%", ha="center", va="bottom",
                  fontsize=7.4, fontweight="bold", color="#0B5345")
    ax_c.set_xticks(x); ax_c.set_xticklabels(dlbls, fontsize=7.6)
    ax_c.set_ylabel("Mean $R_1/R_2$ Interface Non-Periodic $d_{\\mathrm{SPD}}$")
    ax_c.set_ylim(0, max(db) * 1.24)
    ax_c.grid(axis="y", ls=":", alpha=0.45)
    ax_c.legend(loc="upper left", fontsize=7.1, frameon=True)
    ax_c.set_title("(c) Closed-Loop $R_1/R_2$ Interfacial Coupling Reduction", pad=7)

    # --- (d) Full M20 Stokes EM Impact: External Scattering E_worst & Core Velocity CV ---
    ax_d = fig.add_subplot(gs[1, 1])
    eb = [c3[k]["before_M20"]["E_worst"] for k in dkeys]
    ea = [c3[k]["after_M20"]["E_worst"] for k in dkeys]
    cvb = [c3[k]["before_M20"]["core_vel_cv"] for k in dkeys]
    cva = [c3[k]["after_M20"]["core_vel_cv"] for k in dkeys]
    bw4 = 0.19
    ax_d.bar(x - 1.5*bw4, eb,  bw4, color="#E74C3C", label="$E_{\\mathrm{worst}}$ Before")
    ax_d.bar(x - 0.5*bw4, ea,  bw4, color="#005F99", label="$E_{\\mathrm{worst}}$ After 3×3 Tuning")
    ax_d.bar(x + 0.5*bw4, cvb, bw4, color="#F5B041", label="Core CV Before")
    ax_d.bar(x + 1.5*bw4, cva, bw4, color="#009E73", label="Core CV After 3×3 Tuning")
    for i, k in enumerate(dkeys):
        ax_d.text(x[i] - 0.5*bw4, ea[i] + 0.003, f"{c3[k]['dE_pct']:+.1f}%", ha="center", va="bottom",
                  fontsize=6.3, fontweight="bold", color="#005F99", rotation=90)
    ax_d.set_xticks(x); ax_d.set_xticklabels(dlbls, fontsize=7.6)
    ax_d.set_ylabel("Full M20 (1000×1000) External $E_{\\mathrm{worst}}$ & Core CV")
    ax_d.set_ylim(0, max(eb + cvb) * 1.28)
    ax_d.grid(axis="y", ls=":", alpha=0.45)
    ax_d.legend(loc="upper left", ncol=2, fontsize=6.9, frameon=True)
    ax_d.set_title("(d) Full-Domain M20 Stokes EM Verification (Strict ≥8.0 μm, 0 Overlaps)", pad=7)

    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path
