"""Publication-quality V2 verification figures (Fig. V7 – Fig. V9):
  - Fig. V7: Controlled 4-way ablation (A/B/C/D) + Direction-dependent realizable envelope xi_max(psi)
  - Fig. V8: Three-generation 1000x1000 continuous omnidirectional EM comparison
             (Gen 1 Baseline -> Gen 2 Fixed-Lattice+SPD -> Gen 3 Min-Distortion+Lattice+SPD)
  - Fig. V9: P0-2 fixed mtype=11 background convergence + multi-fidelity N=40->150 candidate audit
             + apples-to-apples 3-map cloak Pareto (Linear vs Exponential vs Power-Law)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelweight": "bold",
    "legend.fontsize": 8.0,
})


def plot_figV7_ablation_and_envelope(res_ablation, res_env, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1))
    devs = ["circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot"]
    short = ["Circ\nCloak", "Circ\nConc", "Circ\nRot", "Comp\nCloak", "Comp\nConc", "Comp\nRot"]
    x = np.arange(len(devs)); w = 0.20

    # (a) 4-way ablation: Local True SPD error
    ax = axes[0]
    cols = ["#d62728", "#ff9896", "#ff7f0e", "#1f77b4"]
    keys = ["A_approx_frob", "B_approx_spd", "C_true_frob", "D_true_spd"]
    lbls = ["A: Approx + Frob", "B: Approx + SPD", "C: True + Frob", "D: True + SPD"]
    for i, (k, c, l) in enumerate(zip(keys, cols, lbls)):
        vals = [res_ablation[d][k]["avg_true_d_spd"] for d in devs]
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=c, label=l)
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylabel("Mean Local True $d_{\\mathrm{SPD}}$")
    ax.set_title("(a) Controlled 4-Way Ablation: Local SPD Error")
    ax.legend(fontsize=7.6, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # (b) 4-way ablation: Macroscopic external pressure RMS
    ax = axes[1]
    for i, (k, c, l) in enumerate(zip(keys, cols, lbls)):
        vals = [res_ablation[d][k]["macro_ext_p_rms_mPa"] for d in devs]
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=c, label=l)
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylabel("Macro External Pressure RMS (mPa)")
    ax.set_title("(b) Controlled 4-Way Ablation: External Scattering")
    ax.legend(fontsize=7.6, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # (c) Direction-dependent realizable anisotropy envelope xi_max(psi)
    ax = axes[2]
    psi = np.array(res_env["psi_centers_deg"])
    xi_s = np.array(res_env["xi_max_strict"])
    xi_r = np.array(res_env["xi_max_relaxed_0p35"])
    ax.fill_between(psi, 0, xi_r, color="#cfe2f3", alpha=0.55, label="Realizable ($|m|\\leq 0.35$)")
    ax.fill_between(psi, 0, xi_s, color="#6fa8dc", alpha=0.65, label=f"Strict Realizable ($|m|\\leq {res_env['eps_m_strict']}$)")
    ax.plot(psi, xi_s, color="#0b5394", lw=2.2)

    for k, col, mk, lbl in [
        ("circ_rot_linear", "#d62728", "x", "Circ Rot 60° (Linear, max $\\xi$=1.74)"),
        ("circ_rot_log",    "#ff7f0e", "o", "Circ Rot 60° (Log, const $\\xi$=1.27)"),
        ("circ_cloak_pow",  "#2ca02c", "^", "Circ Cloak (Power-Law, const $\\xi$=0.84)"),
    ]:
        dm = res_env["demands"][k]
        ax.scatter(dm["psi_deg"], dm["xi"], s=10, color=col, marker=mk, alpha=0.7, label=lbl)

    ax.set_xlim(-90, 90); ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_ylim(0, 2.2)
    ax.set_xlabel("Principal Permeability Direction $\\psi$ (deg)")
    ax.set_ylabel("Log-Anisotropy $\\xi = \\frac{1}{2}\\ln(\\lambda_{\\max}/\\lambda_{\\min})$")
    ax.set_title("(c) Direction-Dependent Realizable Envelope $\\xi_{\\max}(\\psi)$")
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.94)
    ax.grid(True, ls=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_figV8_three_gen_1000x1000_em(res_em, out_path):
    fig = plt.figure(figsize=(16.0, 9.8))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.05, 0.95], wspace=0.28, hspace=0.45)

    # Top row: Exact continuous E_out(alpha) polar plots at 1000x1000 EM for the 3 complex devices
    for c, (dev, title) in enumerate([
        ("comp_cloak", "Complex Cloak $E_{\\mathrm{out}}(\\alpha)$ (1000×1000 EM)"),
        ("comp_conc",  "Complex Concentrator $E_{\\mathrm{out}}(\\alpha)$ (1000×1000 EM)"),
        ("comp_rot",   "Complex Rotator $E_{\\mathrm{out}}(\\alpha)$ (1000×1000 EM)"),
    ]):
        ax = fig.add_subplot(gs[0, c], projection="polar")
        for gkey, col, ls, lbl in [
            ("Gen1_baseline_analytic_euc", "#d62728", "--", "Gen 1 Baseline"),
            ("Gen2_fixed_lattice_spd",     "#ff7f0e", "-.", "Gen 2 Lattice+SPD"),
            ("Gen3_mindist_lattice_spd",   "#1f77b4", "-",  "Gen 3 MinDist+Lattice+SPD"),
        ]:
            m = res_em["devices"][dev][gkey]
            th = np.radians(m["angles_deg"] + [m["angles_deg"][0]])
            v  = m["E_out_curve"] + [m["E_out_curve"][0]]
            ax.plot(th, v, color=col, ls=ls, lw=2.1, label=f"{lbl} ($E_{{\\max}}={m['E_worst']:.4f}$)")
        ax.set_title(title, pad=14)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7.5, frameon=True, framealpha=0.95)

    devs = ["circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot"]
    short = ["Circ\nCloak", "Circ\nConc", "Circ\nRot", "Comp\nCloak", "Comp\nConc", "Comp\nRot"]
    x = np.arange(6); w = 0.26

    # Bottom-left: Continuous E_worst across all 6 devices (1000x1000 EM)
    ax = fig.add_subplot(gs[1, 0])
    for i, (gkey, col, lbl) in enumerate([
        ("Gen1_baseline_analytic_euc", "#d62728", "Gen 1 Baseline"),
        ("Gen2_fixed_lattice_spd",     "#ff7f0e", "Gen 2 Lattice+SPD"),
        ("Gen3_mindist_lattice_spd",   "#1f77b4", "Gen 3 MinDist+Lattice+SPD"),
    ]):
        vals = [res_em["devices"][d][gkey]["E_worst"] for d in devs]
        ax.bar(x + (i - 1) * w, vals, width=w, color=col, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylabel("Exact Continuous $E_{\\mathrm{worst}}$")
    ax.set_title("(d) All-Angle Worst External Error (1000×1000 EM)")
    ax.legend(fontsize=7.4, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # Bottom-middle: Core Response Spectral Error ||C - C*||_2 across all 6 devices
    ax = fig.add_subplot(gs[1, 1])
    for i, (gkey, col, lbl) in enumerate([
        ("Gen1_baseline_analytic_euc", "#d62728", "Gen 1 Baseline"),
        ("Gen2_fixed_lattice_spd",     "#ff7f0e", "Gen 2 Lattice+SPD"),
        ("Gen3_mindist_lattice_spd",   "#1f77b4", "Gen 3 MinDist+Lattice+SPD"),
    ]):
        vals = [res_em["devices"][d][gkey]["J_core_spectral"] for d in devs]
        ax.bar(x + (i - 1) * w, vals, width=w, color=col, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylabel("Core Matrix Spectral Error $\\|\\mathbf{C} - \\mathbf{C}^*\\|_2$")
    ax.set_title("(e) Omnidirectional Core Response Error $\\|\\mathbf{C} - \\mathbf{C}^*\\|_2$")
    ax.legend(fontsize=7.4, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # Bottom-right: Circular & Complex Rotator Polar Rotation Angle Jump
    ax = fig.add_subplot(gs[1, 2])
    rdevs = ["circ_rot", "comp_rot"]
    xr = np.arange(2); wr = 0.24
    for i, (gkey, col, lbl) in enumerate([
        ("Gen1_baseline_analytic_euc", "#d62728", "Gen 1 Baseline"),
        ("Gen2_fixed_lattice_spd",     "#ff7f0e", "Gen 2 Lattice+SPD"),
        ("Gen3_mindist_lattice_spd",   "#1f77b4", "Gen 3 MinDist+Lattice+SPD"),
    ]):
        vals = [res_em["devices"][d][gkey]["polar_rot_deg"] for d in rdevs]
        bars = ax.bar(xr + (i - 1) * wr, vals, width=wr, color=col, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}°", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.plot([-0.4, 0.4], [60.0, 60.0], "g--", lw=1.8, label="Ideal Target (60° / 22.5°)")
    ax.plot([0.6, 1.4], [22.5, 22.5], "g--", lw=1.8)
    ax.set_xticks(xr); ax.set_xticklabels(["Circular Rotator\n(Target 60°)", "Complex Rotator\n(Target 22.5°)"])
    ax.set_ylim(0, 68)
    ax.set_ylabel("Polar-Decomposition Rotation $\\theta_C$ (deg)")
    ax.set_title("(f) Rotator Deflection Breakthrough (1000×1000 EM)")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_figV9_convergence_and_pareto(res_audit, res_mf, res_8_2, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # (a) P0-2 Fixed mtype=11 background pillar convergence (matching SciPy to 12+ digits!)
    ax = axes[0]
    mc = res_audit["pillar_convergence_v2"]["mesh_convergence"]
    Ns = [r["N"] for r in mc]
    kc = [r["k_phys_cutcell_m2"] * 1e11 for r in mc]
    ks = [r["k_phys_staircase_m2"] * 1e11 for r in mc]
    ax.plot(Ns, kc, "o-", color="#1f77b4", lw=2.2, label=f"Cut-cell (mtype=11, $p_{{\\mathrm{{obs}}}}={res_audit['pillar_convergence_v2']['observed_order_cutcell']:.2f}$)")
    ax.plot(Ns, ks, "s--", color="#ff7f0e", lw=2.0, label=f"Staircase (mtype=11, $p_{{\\mathrm{{obs}}}}={res_audit['pillar_convergence_v2']['observed_order_staircase']:.2f}$)")
    ax.axhline(res_audit["pillar_convergence_v2"]["extrapolated_cutcell_m2"] * 1e11, color="#1f77b4", ls=":", lw=1.4,
               label=f"Extrap. Cut-cell = {res_audit['pillar_convergence_v2']['extrapolated_cutcell_m2']*1e11:.3f}$\\times 10^{{-11}}$")
    ax.axhline(res_audit["pillar_convergence_v2"]["extrapolated_staircase_m2"] * 1e11, color="#ff7f0e", ls=":", lw=1.4,
               label=f"Extrap. Staircase = {res_audit['pillar_convergence_v2']['extrapolated_staircase_m2']*1e11:.3f}$\\times 10^{{-11}}$")
    ax.set_xlabel("Unit-Cell Grid Resolution $N \\times N$")
    ax.set_ylabel("Permeability $K_x$ ($\\times 10^{-11}$ m$^2$)")
    ax.set_title("(a) P0-2 Fixed mtype=11 Background Convergence")
    ax.set_ylim(5.48, 5.68)
    ax.legend(fontsize=7.3, frameon=True)
    ax.grid(True, ls=":", alpha=0.5)

    # (b) P1-2 Multi-fidelity N=40 -> 100 -> 150 re-evaluation of top selected shell units
    ax = axes[1]
    lbls = [f"({r['w']:.2f},{r['h']:.2f})\n{r['theta_deg']:.0f}°" for r in res_mf]
    x = np.arange(len(res_mf)); w = 0.26
    a40  = [r["resolutions"]["40"]["aniso"] for r in res_mf]
    a100 = [r["resolutions"]["100"]["aniso"] for r in res_mf]
    a150 = [r["resolutions"]["150"]["aniso"] for r in res_mf]
    ax.bar(x - w, a40,  width=w, color="#ff7f0e", label="N=40 (DB)")
    ax.bar(x,     a100, width=w, color="#6baed6", label="N=100 (Re-eval)")
    ax.bar(x + w, a150, width=w, color="#08519c", label="N=150 (Ref)")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.6)
    ax.set_ylabel("Anisotropy Ratio $\\lambda_{\\max} / \\lambda_{\\min}$")
    ax.set_title("(b) P1-2 Multi-Fidelity Re-Eval of Top Used Units")
    ax.legend(fontsize=7.6, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # (c) Apples-to-apples 3-family cloak Pareto (Linear vs Exponential vs Power-Law)
    ax = axes[2]
    for dev, mk, ls in [("circ_cloak", "o", "-"), ("comp_cloak", "s", "--")]:
        rows = res_8_2["sweep_8_2"][dev]
        for fam, col, flbl in [
            ("regularized_linear", "#d62728", "Reg. Linear"),
            ("exponential",        "#ff7f0e", "Exponential"),
            ("power_law",          "#1f77b4", "Power-Law (Min-Dist)"),
        ]:
            sub = [r for r in rows if r["type"] == fam]
            prefix = "Circ " if dev == "circ_cloak" else "Comp "
            ax.plot([r["target_core_ratio"] for r in sub], [r["lam1_max"] for r in sub],
                    color=col, marker=mk, ls=ls, lw=1.9, ms=4.5, label=prefix + flbl)
    ax.set_yscale("log")
    ax.set_xlabel("Matched Core Velocity Ratio $\\eta = G_{\\mathrm{core}}$")
    ax.set_ylabel("Peak Target Anisotropy $\\max(\\lambda_1 / \\kappa_0)$")
    ax.set_title("(c) Apples-to-Apples 3-Map Cloak Distortion Pareto")
    ax.legend(loc="upper right", fontsize=7.0, ncol=2, frameon=True, framealpha=0.94)
    ax.grid(True, which="both", ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
