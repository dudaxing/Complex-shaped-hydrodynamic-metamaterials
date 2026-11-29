"""Publication-quality V3 figures (Fig. V10 – Fig. V12):
  - Fig. V10: Sampled directional envelope xi_max^sampled(psi) V2 vs V3 Extended + SPD matching drop
  - Fig. V11: Full 1000x1000 continuous omnidirectional EM — V2 vs V3 Extended & Exp vs Power-Law Reversal!
  - Fig. V12: Continuous tau-interpolation Pareto frontiers + 4th-harmonic lattice-symmetry-aware co-design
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


def plot_figV10_extended_envelope(env_v2, env_v3, v3_em, v2_em, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1))

    # (a) Sampled directional envelope V2 (w<=0.94a) vs V3 Extended (max_box<=0.95a)
    ax = axes[0]
    psi = np.array(env_v3["psi_grid_deg"])
    x2 = np.array(env_v2["xi_max_strict"])
    x3 = np.array(env_v3["xi_max_strict"])
    ax.fill_between(psi, 0, x3, color="#9ecae1", alpha=0.55, label=f"V3 Extended DB ($b_x,b_y\\leq 0.95a$, $\\xi(45^\\circ)={env_v3['xi_at_45deg']:.2f}$)")
    ax.fill_between(psi, 0, x2, color="#fdbe85", alpha=0.65, label=f"V2 Truncated DB ($w\\leq 0.94a$, $\\xi(45^\\circ)={env_v2['xi_at_45deg']:.2f}$)")
    ax.plot(psi, x3, color="#08519c", lw=2.2)
    ax.plot(psi, x2, color="#d94701", lw=1.8, ls="--")
    ax.axhline(np.log(3.611), color="#d62728", ls=":", lw=1.7, label="60° Log Rotator demand ($\\xi=1.284$)")
    ax.axhline(np.log(2.312), color="#2ca02c", ls="-.", lw=1.6, label="Power-Law Cloak demand ($\\xi=0.838$)")
    ax.set_xlim(-90, 90); ax.set_xticks([-90, -45, 0, 45, 90]); ax.set_ylim(0, 2.35)
    ax.set_xlabel("Principal Direction $\\psi$ (deg)")
    ax.set_ylabel("Sampled Realizable $\\xi_{\\max}^{\\mathrm{sampled}}(\\psi)$ ($|m|\\leq 0.15$)")
    ax.set_title("(a) V3.2 Unlocking the Diagonal Envelope")
    ax.legend(loc="upper center", fontsize=7.0, frameon=True, framealpha=0.94)
    ax.grid(True, ls=":", alpha=0.5)

    # (b) Local Mean SPD Matching Error Drop across all 6 devices (Min-Distortion)
    ax = axes[1]
    devs = ["circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot"]
    short = ["Circ\nCloak", "Circ\nConc", "Circ\nRot", "Comp\nCloak", "Comp\nConc", "Comp\nRot"]
    x = np.arange(6); w = 0.20
    s_v2_e = [v2_em["devices"][d]["Gen2_fixed_lattice_spd"]["avg_unit_d_spd"] for d in devs]
    s_v2_m = [v2_em["devices"][d]["Gen3_mindist_lattice_spd"]["avg_unit_d_spd"] for d in devs]
    s_v3_e = [v3_em["devices"][d]["V3_ext_exp_or_eq10"]["avg_unit_d_spd"] for d in devs]
    s_v3_m = [v3_em["devices"][d]["V3_ext_mindist"]["avg_unit_d_spd"] for d in devs]
    ax.bar(x - 1.5*w, s_v2_e, width=w, color="#fd8d3c", label="V2 DB + Exp/Eq10")
    ax.bar(x - 0.5*w, s_v2_m, width=w, color="#d94701", label="V2 DB + PowerLaw/Log")
    ax.bar(x + 0.5*w, s_v3_e, width=w, color="#6baed6", label="V3 Ext DB + Exp/Eq10")
    ax.bar(x + 1.5*w, s_v3_m, width=w, color="#08519c", label="V3 Ext DB + PowerLaw/Log")
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylabel("Mean Local True $d_{\\mathrm{SPD}}$")
    ax.set_title("(b) V3.1 Mean Local Matching Error (V2 vs V3)")
    ax.legend(fontsize=7.3, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # (c) Minimum Polygon Inter-Pillar Clearance (um) & Count of Extended Pillars
    ax = axes[2]
    g_v3_e = [v3_em["devices"][d]["V3_ext_exp_or_eq10"]["clearance"]["min_clearance_um"] for d in devs]
    g_v3_m = [v3_em["devices"][d]["V3_ext_mindist"]["clearance"]["min_clearance_um"] for d in devs]
    ax.bar(x - 0.18, g_v3_e, width=0.35, color="#6baed6", label="V3 Ext + Exp/Eq10")
    ax.bar(x + 0.18, g_v3_m, width=0.35, color="#08519c", label="V3 Ext + PowerLaw/Log")
    ax.axhline(4.0, color="#d62728", ls="--", lw=1.2, label="$1\\times\\Delta x_{\\mathrm{EM}}$ (4 $\\mu$m)")
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylabel("Exact Polygon Min Clearance $g_{\\min}$ ($\\mu$m)")
    ax.set_title("(c) V3.2 Zero-Collision Geometry Verification")
    ax.legend(fontsize=7.6, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_figV11_v3_1000x1000_em(v2_em, v3_em, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.8))
    devs = ["circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot"]
    short = ["Circ\nCloak", "Circ\nConc", "Circ\nRot", "Comp\nCloak", "Comp\nConc", "Comp\nRot"]
    x = np.arange(6); w = 0.20

    series = [
        ("V2 Exp/Eq10",      "#fd8d3c", lambda d: v2_em["devices"][d]["Gen2_fixed_lattice_spd"]),
        ("V2 PowerLaw/Log",  "#d94701", lambda d: v2_em["devices"][d]["Gen3_mindist_lattice_spd"]),
        ("V3 Ext Exp/Eq10",  "#6baed6", lambda d: v3_em["devices"][d]["V3_ext_exp_or_eq10"]),
        ("V3 Ext PowerLaw/Log", "#08519c", lambda d: v3_em["devices"][d]["V3_ext_mindist"]),
    ]

    # (a) Exact continuous E_worst at 1000x1000 EM
    ax = axes[0, 0]
    for i, (lbl, col, fn) in enumerate(series):
        ax.bar(x + (i - 1.5)*w, [fn(d)["E_worst"] for d in devs], width=w, color=col, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylabel("Exact Continuous $E_{\\mathrm{worst}}$ (1000×1000 EM)")
    ax.set_title("(a) All-Angle Worst External Error: V2 vs V3 Extended")
    ax.legend(fontsize=7.5, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # (b) Core Response Spectral Error ||C - C*||_2 at 1000x1000 EM
    ax = axes[0, 1]
    for i, (lbl, col, fn) in enumerate(series):
        ax.bar(x + (i - 1.5)*w, [fn(d)["J_core_spectral"] for d in devs], width=w, color=col, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylabel("Core Spectral Error $\\|\\mathbf{C} - \\mathbf{C}^*\\|_2$ (1000×1000 EM)")
    ax.set_title("(b) Omnidirectional Core Fidelity: V2 vs V3 Extended")
    ax.legend(fontsize=7.5, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # (c) Circular & Complex Rotator Polar Rotation Jump (incl. M25 check!)
    ax = axes[1, 0]
    rdevs = ["circ_rot", "comp_rot"]
    xr = np.arange(2); wr = 0.18
    for i, (lbl, col, fn) in enumerate(series):
        vals = [fn(d)["polar_rot_deg"] for d in rdevs]
        bars = ax.bar(xr + (i - 1.5)*wr, vals, width=wr, color=col, label=lbl)
        txt_col = "white" if i in (1, 3) else "#111111"
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v - 1.4, f"{v:.1f}°", ha="center", va="top",
                    fontsize=7.4, fontweight="bold", color=txt_col)
    m25 = v3_em["circ_rot_M25_grid_check"]
    ax.scatter([0 + 1.5*wr], [m25["polar_rot_deg"]], s=105, c="#2ca02c", edgecolors="#111111", linewidths=0.6,
               marker="*", zorder=6, label=f"1250×1250 ($M_{{25}}$) check: {m25['polar_rot_deg']:.1f}°")
    ax.annotate(f"{m25['polar_rot_deg']:.1f}° ($M_{{25}}$)", xy=(0 + 1.5*wr, m25["polar_rot_deg"]),
                xytext=(0 + 1.5*wr + 0.04, m25["polar_rot_deg"] + 3.2),
                fontsize=7.4, fontweight="bold", color="#1b7837", ha="center",
                arrowprops=dict(arrowstyle="->", color="#1b7837", lw=0.9))
    ax.plot([-0.42, 0.42], [60.0, 60.0], "k--", lw=1.5, label="Ideal Target (60° / 22.5°)")
    ax.plot([0.58, 1.42], [22.5, 22.5], "k--", lw=1.5)
    ax.set_xticks(xr); ax.set_xticklabels(["Circular Rotator (Target 60°)", "Complex Rotator (Target 22.5°)"])
    ax.set_ylim(0, 67); ax.set_ylabel("Polar Rotation Angle $\\theta_C$ (deg)")
    ax.set_title("(c) Full 1000×1000 EM Rotator Breakthrough")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # (d) Cloak & Concentrator Core Gain at 1000x1000 EM (Ideal vs V2 vs V3)
    ax = axes[1, 1]
    gc_devs = ["circ_cloak", "comp_cloak", "circ_conc", "comp_conc"]
    gc_lbls = ["Circ Cloak\n(0.368)", "Comp Cloak\n(0.368)", "Circ Conc\n(1.500)", "Comp Conc\n(1.649)"]
    xg = np.arange(4); wg = 0.20
    for i, (lbl, col, fn) in enumerate(series):
        ax.bar(xg + (i - 1.5)*wg, [fn(d)["polar_iso_gain"] for d in gc_devs], width=wg, color=col, label=lbl)
    for k, targ in enumerate([np.exp(-1), np.exp(-1), 1.5, np.exp(0.5)]):
        ax.plot([k - 0.42, k + 0.42], [targ, targ], "k--", lw=1.6, label="Ideal Target" if k == 0 else None)
    ax.set_xticks(xg); ax.set_xticklabels(gc_lbls)
    ax.set_ylabel("Polar Isotropic Core Gain $\\sqrt{\\det\\mathbf{S}_C}$")
    ax.set_title("(d) Full 1000×1000 EM Cloak & Concentrator Gain")
    ax.legend(fontsize=7.3, frameon=True)
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_figV12_tau_and_harmonic4(res_tau, res_h4, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # (a) V3.4 Continuous tau-interpolation Pareto on V2 vs V3 DB (Circular Cloak & Concentrator)
    ax = axes[0]
    for dev, col, mk, lbl in [("circ_cloak", "#1f77b4", "o", "Circ Cloak"), ("circ_conc", "#d62728", "s", "Circ Conc")]:
        r2 = res_tau[dev]["V2_db"]
        r3 = res_tau[dev]["V3_db"]
        ax.plot([r["E_worst"] for r in r2], [r["J_core_spectral"] for r in r2],
                color=col, ls="--", marker=mk, ms=4, alpha=0.65, label=f"{lbl} V2 DB ($\\tau:0\\to 1$)")
        ax.plot([r["E_worst"] for r in r3], [r["J_core_spectral"] for r in r3],
                color=col, ls="-", marker=mk, ms=5.5, lw=2.2, label=f"{lbl} V3 Ext ($\\tau:0\\to 1$)")
        # Annotate tau=0 (Exp) and tau=1 (Pow) on V3 curve
        ax.annotate("$\\tau=0$", xy=(r3[0]["E_worst"], r3[0]["J_core_spectral"]), xytext=(4, 4),
                    textcoords="offset points", fontsize=7.5, color=col)
        ax.annotate("$\\tau=1$", xy=(r3[-1]["E_worst"], r3[-1]["J_core_spectral"]), xytext=(5, -3),
                    textcoords="offset points", fontsize=7.5, color=col, fontweight="bold")
    ax.set_ylim(0.013, 0.138)
    ax.set_xlabel("External Worst Error $E_{\\mathrm{worst}}$")
    ax.set_ylabel("Core Spectral Error $\\|\\mathbf{C} - \\mathbf{C}^*\\|_2$")
    ax.set_title("(a) V3.4 $\\tau$-Pareto: Exp ($\\tau=0$) $\\to$ Power-Law ($\\tau=1$)")
    ax.legend(fontsize=7.3, frameon=True)
    ax.grid(True, ls=":", alpha=0.5)

    # (b) V3.4 Circular & Complex Rotator tau-sweep (Linear tau=0 -> Log tau=1) on V3 DB
    ax = axes[1]
    for dev, col, mk, lbl in [("circ_rot", "#1f77b4", "o", "Circ Rot (60°)"), ("comp_rot", "#2ca02c", "s", "Comp Rot (22.5°)")]:
        r3 = res_tau[dev]["V3_db"]
        taus = [r["tau"] for r in r3]
        ax.plot(taus, [r["E_worst"] for r in r3], color=col, marker=mk, lw=2.1, label=f"{lbl}: $E_{{\\mathrm{{worst}}}}$")
        ax.plot(taus, [r["J_core_spectral"] for r in r3], color=col, ls="--", marker=mk, ms=4, lw=1.6,
                label=f"{lbl}: $\\|\\mathbf{{C}}-\\mathbf{{C}}^*\\|_2$")
    ax.set_xlabel("Inverse-Map Blend $\\tau$ (0 = Linear Model C, 1 = Logarithmic)")
    ax.set_ylabel("Error Magnitude")
    ax.set_title("(b) V3.4 Rotator Continuous $\\tau$-Sweep (V3 Ext DB)")
    ax.legend(fontsize=7.4, frameon=True)
    ax.grid(True, ls=":", alpha=0.5)

    # (c) V3.5 4th-Harmonic Lattice-Symmetry-Aware Co-Design Sweep (beta)
    ax = axes[2]
    for dev, col, mk, lbl in [
        ("circ_cloak", "#1f77b4", "o", "Circ Cloak ($\\cos 4\\theta'$)"),
        ("circ_conc",  "#2ca02c", "s", "Circ Conc ($\\cos 4\\theta'$)"),
        ("circ_rot",   "#d62728", "^", "Circ Rot ($\\sin 4\\theta'$)"),
    ]:
        rows = res_h4["darcy_sweeps"][dev]
        bs = [r["beta"] for r in rows]
        jtot = [np.hypot(r["E_worst"], r["J_core_spectral"]) for r in rows]
        ax.plot(bs, jtot, color=col, marker=mk, lw=2.1, label=lbl)
    ax.axvline(0.0, color="k", ls=":", lw=1.1, label="Unperturbed ($\\beta=0$)")
    ax.set_xlabel("4th-Harmonic Perturbation Amplitude $\\beta$")
    ax.set_ylabel("Combined Error $\\sqrt{E_{\\mathrm{worst}}^2 + \\|\\mathbf{C}-\\mathbf{C}^*\\|_2^2}$")
    ax.set_title("(c) V3.5 Lattice-Symmetry-Aware $4\\theta'$ Map Sweep")
    ax.legend(fontsize=7.4, frameon=True)
    ax.grid(True, ls=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
