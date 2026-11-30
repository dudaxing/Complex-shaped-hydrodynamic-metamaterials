"""Publication-quality plotting suite for V6 Multi-Topology Microstructures, PyTorch CUDA
VAE-TuRBO Controlled Benchmark, ARD-GP TuRBO & Multi-Output Co-Kriging MF-TuRBO:
  - figV19_v6_multitopo_and_vae.png:
      (a) Exact Poiseuille (p,q) lattice-scaling bound + D(xi*=1.284, psi) realizability across V3 & V6
      (b) Representative T1/T2/T3 unit cells + N=40 vs N=100 PARDISO homogenization audit
      (c) PyTorch CUDA Conv-VAE 2D PCA latent topology clustering + validation reconstructions
      (d) Controlled 80-eval unit-cell inverse-design benchmark: VAE-GlobalBO vs VAE-TuRBO-1 vs Direct Parametric SDF TuRBO-1
  - figV20_v6_turbo_ablation_and_rotator.png:
      (a) V6.2 8D Convergence curves (Nelder-Mead vs TuRBO-1 vs TuRBO-3, mean +/- std over 3 seeds)
      (b) V6.2 ARD-GP Feature-Relevance Spectrum (1/lambda_i) for circ_cloak & circ_conc
      (c) V6.3 60-deg Circular Rotator Evolution: V1 (33.8 deg) -> V2 (37.1 deg) -> V3 (47.7 deg) -> V6 7D Helical MF-TuRBO (M20 & M25 EM!)
      (d) V6.3 MF-TuRBO HF Trajectory (M20 EM iterations + M25 validation)
  - figV21_v6_complex_10d_and_scorecard.png:
      (a) V6.4 10D Azimuthal-Harmonic MF-TuRBO on comp_cloak & comp_conc (fixing g_min & parasitic rotation!)
      (b) Polar 360-deg E_out(alpha) comparison on comp_cloak & circ_rot (V3 -> V5 -> V6)
      (c) V6.5 Multi-Output MF-TuRBO vs V5.3 Scalar MF-DCO on circ_cloak & circ_conc (M25 EM)
      (d) End-to-End V1 -> V6 Fabrication-Ready Performance Scorecard (L_combined across key devices)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 220,
})


def _draw_bars_on_ax(ax, bars, color="#1f4e79", title="", sub=""):
    ax.set_xlim(0.0, 1.0); ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.add_patch(patches.Rectangle((0, 0), 1, 1, facecolor="#eef3f7", edgecolor="#555555", lw=0.9))
    for (cx, cy, w, h, th) in bars:
        if w <= 0 or h <= 0:
            continue
        co, si = np.cos(th), np.sin(th)
        R = np.array([[co, -si], [si, co]])
        pts = np.array([[-0.5*w, -0.5*h], [0.5*w, -0.5*h], [0.5*w, 0.5*h], [-0.5*w, 0.5*h]]) @ R.T
        pts[:, 0] += cx; pts[:, 1] += cy
        ax.add_patch(patches.Polygon(pts, closed=True, facecolor=color, edgecolor="#0f2537", lw=0.7))
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8.5, pad=3)
    if sub:
        ax.set_xlabel(sub, fontsize=7.5, labelpad=2)


def plot_figV19_multitopo_and_vae(v6, out_path):
    v61 = v6["v6_1_multitopo_audit"]
    v61b = v6["v6_1b_vae_turbo_benchmark"]

    fig = plt.figure(figsize=(14.5, 9.6))
    gs = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.34)

    # --- Panel (a): Target-Line Realizability D(xi*=1.284, psi) & Poiseuille (p,q) Bound ---
    ax = fig.add_subplot(gs[0, 0])
    tl = v61["target_lines_xi_1p284"]
    psi = np.array(tl["V3_T1_h8_box90"]["psi_deg"])
    mask = (psi >= -45.0) & (psi <= 45.0)
    ax.plot(psi[mask], np.array(tl["V3_T1_h8_box90"]["D_line"])[mask],
            color="#d62728", ls="--", lw=1.8, label=f"V3 T1 h≥8µm, box≤0.90 (max={tl['V3_T1_h8_box90']['max_D']:.3f})")
    ax.plot(psi[mask], np.array(tl["V6_T123_h8_box90"]["D_line"])[mask],
            color="#1f77b4", lw=2.1, label=f"V6 T1+T2+T3 h≥8µm, box≤0.90 (max={tl['V6_T123_h8_box90']['max_D']:.3f})")
    ax.plot(psi[mask], np.array(tl["V3_T1_h8_box95"]["D_line"])[mask],
            color="#ff7f0e", ls=":", lw=1.7, label=f"V3 T1 h≥8µm, box≤0.95 (max={tl['V3_T1_h8_box95']['max_D']:.3f})")
    ax.plot(psi[mask], np.array(tl["V6_T123_h8_box95"]["D_line"])[mask],
            color="#2ca02c", lw=1.7, alpha=0.85, label=f"V6 T1+T2+T3 h≥8µm, box≤0.95 (max={tl['V6_T123_h8_box95']['max_D']:.3f})")
    for ang_v, txt, ha_v, x_off in [
        (0.0, "(1,0)\n6.80 K₀", "center", 0.0),
        (26.57, "(2,1)\n0.87 K₀", "center", 0.0),
        (45.0, "(1,1)\n2.95 K₀", "right", -0.8),
    ]:
        ax.axvline(ang_v, color="#888888", ls="-.", lw=0.8, alpha=0.7)
        ax.text(ang_v + x_off, 0.96, txt, ha=ha_v, va="top", fontsize=7.5, color="#333333",
                transform=ax.get_xaxis_transform(),
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.88, edgecolor="#cccccc"))
    ax.set_xlabel(r"Principal Fast-Axis Angle $\psi$ (deg)")
    ax.set_ylabel(r"Min SPD Distance $D(\xi^*=1.284, \psi)$")
    ax.set_title("(a) Exact 60° Rotator Demand Line & Poiseuille (p,q) Ceiling (h=8 µm)")
    ax.set_xlim(-45, 45); ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower center", frameon=True, framealpha=0.92, fontsize=7.5)

    # --- Panel (b): Representative T2/T3 Geometries + N=40 vs N=100 Audit ---
    gs_b = gs[0, 1].subgridspec(2, 3, wspace=0.22, hspace=0.45)
    audit = v61["n100_top_unit_audit"]
    for idx_u in range(min(6, len(audit))):
        rec = audit[idx_u]
        ax_u = fig.add_subplot(gs_b[idx_u // 3, idx_u % 3])
        col = "#1f77b4" if rec["topo_id"] == 1 else "#2ca02c"
        short = "T2 Twin/Stag" if rec["topo_id"] == 1 else "T3 Z-Vane"
        _draw_bars_on_ax(
            ax_u, rec["bars"], color=col,
            title=f"{short} #{(idx_u % 3) + 1}",
            sub=f"aniso={rec['aniso_N100']:.2f}× | d40-100={rec['d_spd_N40_vs_N100']:.3f}"
        )
    # Panel (b) outer title via invisible axes
    ax_b_title = fig.add_subplot(gs[0, 1], frameon=False)
    ax_b_title.set_xticks([]); ax_b_title.set_yticks([])
    ax_b_title.set_title(
        f"(b) Top V6 T2/T3 Unit Cells (h≥8µm, g≥8µm) & N=40→100 Audit (max d={v61['max_d_spd_N40_vs_N100']:.3f})",
        pad=14, fontsize=10.2,
    )

    # --- Panel (c): PyTorch CUDA Conv-VAE 2D PCA Latent Clustering & Reconstructions ---
    gs_c = gs[1, 0].subgridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.18)
    ax_pca = fig.add_subplot(gs_c[0, 0])
    pca = v61b["latent_pca2_sample"]
    px = np.array(pca["x"]); py = np.array(pca["y"]); pt = np.array(pca["topo_id"])
    for tid, lbl, col in [(0, "T1 Single Rect", "#7f7f7f"), (1, "T2 Twin/Stag", "#1f77b4"), (2, "T3 Z-Vane", "#2ca02c")]:
        m = pt == tid
        ax_pca.scatter(px[m], py[m], s=14, alpha=0.68, color=col, label=lbl, edgecolors="none")
    vm = v61b["val_metrics"]
    ax_pca.set_xlabel("VAE Latent PC-1"); ax_pca.set_ylabel("VAE Latent PC-2")
    ax_pca.set_title(f"(c) CUDA Conv-VAE Latent Space\n(SSIM={vm['ssim']:.3f}, PSNR={vm['psnr_db']:.1f}dB, IoU={vm['binary_iou']:.3f})", fontsize=9.2)
    ax_pca.grid(True, alpha=0.25)
    ax_pca.legend(loc="best", markerscale=1.4, frameon=True, fontsize=7.5)

    # Validation reconstruction grid (3 topologies x orig/recon)
    gs_rec = gs_c[0, 1].subgridspec(3, 2, wspace=0.08, hspace=0.28)
    pairs = v61b["sample_reconstructions"]
    picked_p = [pairs[0], pairs[2], pairs[4]] if len(pairs) >= 5 else pairs[:3]
    for r_i, spair in enumerate(picked_p):
        tname = ["T1", "T2", "T3"][spair["topo_id"]]
        for c_i, key, clbl in [(0, "orig_32", "Orig"), (1, "recon_32", "VAE")]:
            ax_im = fig.add_subplot(gs_rec[r_i, c_i])
            ax_im.imshow(np.array(spair[key]).T, origin="lower", cmap="Blues", vmin=0.0, vmax=1.0)
            ax_im.set_xticks([]); ax_im.set_yticks([])
            if r_i == 0:
                ax_im.set_title(clbl, fontsize=8.0, pad=2)
            if c_i == 0:
                ax_im.set_ylabel(tname, fontsize=8.0, rotation=0, labelpad=12, va="center")

    # --- Panel (d): Controlled 80-eval Inverse Design Benchmark (VAE vs Direct Parametric SDF) ---
    ax_d = fig.add_subplot(gs[1, 1])
    iters = np.arange(1, len(v61b["vae_global_bo"]["curve"]) + 1)
    ax_d.plot(iters, v61b["vae_global_bo"]["curve"], color="#9467bd", ls="--", lw=1.9,
              label=f"VAE-Latent Global BO (best={v61b['vae_global_bo']['best_d_spd']:.3f}, {v61b['vae_global_bo']['t_total_with_vae_s']:.1f}s)")
    ax_d.plot(iters, v61b["vae_turbo1"]["curve"], color="#d62728", lw=2.0,
              label=f"VAE-Latent TuRBO-1 + Snap (best={v61b['vae_turbo1']['best_d_spd']:.3f}, {v61b['vae_turbo1']['t_total_with_vae_s']:.1f}s)")
    ax_d.plot(iters, v61b["direct_parametric_turbo1"]["curve"], color="#2ca02c", lw=2.3,
              label=f"Direct Parametric SDF TuRBO-1 (best={v61b['direct_parametric_turbo1']['best_d_spd']:.3f}, {v61b['direct_parametric_turbo1']['t_total_s']:.1f}s)")
    oracle = v61b["benchmark_target"]["library_oracle_d_spd"]
    ax_d.axhline(oracle, color="#333333", ls=":", lw=1.2, label=f"Library Oracle Best ({oracle:.3f})")
    ra = v61b["vae_turbo1"]["raw_decode_audit"]
    note_txt = (f"VAE Raw-Decode Audit:\n"
                f"• Mean Snap Gap: {ra['mean_snap_gap_spd']:.3f} SPD\n"
                f"• Invalid Pixels: {ra['n_invalid_disconnected']}/{ra['n_checked']}\n"
                f"• Direct SDF Snap Gap: 0.000")
    ax_d.text(0.97, 0.56, note_txt, transform=ax_d.transAxes, ha="right", va="top", fontsize=7.8,
              bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff9e6", edgecolor="#d9a84e", lw=0.9))
    ax_d.set_xlabel("Objective Evaluations (Budget = 80)")
    ax_d.set_ylabel(r"Best SPD Distance $d_{\mathrm{SPD}}$ to ($\xi^*=1.284, \psi=22.5^\circ$)")
    ax_d.set_title("(d) V6.1b Controlled Benchmark: Image-VAE TuRBO vs Direct SDF TuRBO")
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.suptitle("V6.1 & V6.1b: Multi-Topology Unit-Cell Physics, Poiseuille Lattice Limit & CUDA VAE-TuRBO Benchmark",
                 fontsize=12.5, fontweight="bold", y=0.985)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


def plot_figV20_turbo_and_rotator(v6, out_path):
    v62 = v6["v6_2_8d_optimizer_ablation"]
    v63 = v6["v6_3_rotator_breakthrough"]

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2))
    plt.subplots_adjust(wspace=0.26, hspace=0.34)

    # --- Panel (a): 8D Convergence Curves (circ_cloak & circ_conc) ---
    ax = axes[0, 0]
    ev = np.arange(1, 101)
    for dev, ls_dev, tag in [("circ_cloak", "-", "Cloak"), ("circ_conc", "--", "Conc")]:
        sm = v62[dev]["summary"]
        for mname, col, mlbl in [("NelderMead", "#7f7f7f", "Nelder-Mead"),
                                 ("TuRBO_1", "#1f77b4", "TuRBO-1"),
                                 ("TuRBO_3", "#2ca02c", "TuRBO-3")]:
            mu = np.array(sm[mname]["mean_curve"])
            sd = np.array(sm[mname]["std_curve"])
            ax.plot(ev, mu, color=col, ls=ls_dev, lw=1.9,
                    label=f"{tag} {mlbl} ({sm[mname]['mean_best_L']:.4f}±{sm[mname]['std_best_L']:.4f})")
            if dev == "circ_cloak":
                ax.fill_between(ev, np.maximum(mu - sd, 0.0), mu + sd, color=col, alpha=0.12)
    ax.set_xlabel("Darcy Function Evaluations (8D Space, h≥8µm, g≥8µm)")
    ax.set_ylabel(r"Best Combined Error $L = \sqrt{E_{\mathrm{worst}}^2 + J_{\mathrm{core}}^2}$")
    ax.set_title("(a) V6.2 8D Convergence: Nelder-Mead vs TuRBO-1 vs TuRBO-3 (3 Seeds)")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.92)

    # --- Panel (b): ARD-GP Feature-Relevance Spectrum (1 / lambda_i) ---
    ax = axes[0, 1]
    pnames = v62["circ_cloak"]["summary"]["ard_mean_relevance"]["param_names"]
    x_pos = np.arange(len(pnames))
    w_bar = 0.36
    r_clk = np.array(v62["circ_cloak"]["summary"]["ard_mean_relevance"]["mean_relevance"])
    s_clk = np.array(v62["circ_cloak"]["summary"]["ard_mean_relevance"]["std_relevance"])
    r_cnc = np.array(v62["circ_conc"]["summary"]["ard_mean_relevance"]["mean_relevance"])
    s_cnc = np.array(v62["circ_conc"]["summary"]["ard_mean_relevance"]["std_relevance"])
    ax.bar(x_pos - w_bar/2, r_clk, w_bar, yerr=s_clk, capsize=3, color="#1f77b4", alpha=0.88, label="circ_cloak (8D)")
    ax.bar(x_pos + w_bar/2, r_cnc, w_bar, yerr=s_cnc, capsize=3, color="#ff7f0e", alpha=0.88, label="circ_conc (8D)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([r"$A$", r"$B$", r"$C$", r"$\eta_{\mathrm{pre}}$", r"$\beta_{4c}$", r"$d_{\mathrm{in}}$", r"$d_{\mathrm{out}}$", r"$s_{\mathrm{split}}$"], fontsize=9.0)
    ax.set_ylabel(r"Normalized ARD Relevance $(1/\lambda_i) / \sum_j (1/\lambda_j)$")
    ax.set_title("(b) V6.2 ARD-GP Automatic Parameter Relevance Spectrum")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True)

    # --- Panel (c): 60-deg Circular Rotator Evolution Across Generations (V1 -> V6 M25 EM!) ---
    ax = axes[1, 0]
    m25_t1 = v63["V3_T1_h8_g8"]["final_em_m25"]
    m25_mt = v63["V6_MultiTopo_T123_h8_g8"]["final_em_m25"]
    labels = [
        "V1 Paper\n(4.8µm)",
        "V2 Fixed\n(4.8µm)",
        "V3 Ext-Rect\n(4.8µm)",
        "V4.2 Manuf\n(8.0µm)",
        "V6 Helical T1\n(M25, ≥8µm)",
        "V6 Helical MT\n(M25, ≥8µm)",
    ]
    rots = [33.8, 37.1, 47.68, 45.77, m25_t1["polar_rot_deg"], m25_mt["polar_rot_deg"]]
    gains = [0.95, 0.92, 0.903, 0.900, m25_t1["polar_iso_gain"], m25_mt["polar_iso_gain"]]
    Ls = [0.46, 0.39, 0.242, 0.270, m25_t1["combined_L"], m25_mt["combined_L"]]
    cols = ["#8c8c8c", "#a8a820", "#e67300", "#c92a2a", "#1f77b4", "#238b45"]
    xs = np.arange(len(labels))
    bars = ax.bar(xs, rots, width=0.62, color=cols, edgecolor="#222222", lw=0.8)
    ax.axhline(60.0, color="#111111", ls="--", lw=1.4, label="Ideal Target Rotation (60.0°)")
    for b, rv, gv, lv in zip(bars, rots, gains, Ls):
        cx = b.get_x() + b.get_width() / 2
        y_top = rv + (1.2 if rv < 53.0 else 4.6)
        ax.text(cx, rv + 1.0, f"{rv:.1f}°", ha="center", va="bottom", fontsize=8.4, fontweight="bold",
                color="#111111", bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.82, edgecolor="none"))
        ax.text(cx, rv * 0.50, f"g={gv:.2f}\nL={lv:.3f}", ha="center", va="center", fontsize=7.4,
                fontweight="bold", color="white")
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7.9)
    ax.set_ylabel("Measured EM Core Rotation Angle (deg)")
    ax.set_ylim(0, 74)
    ax.set_title("(c) V6.3 Breaking the 60° Circular Rotator Ceiling (Stokes EM)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True)

    # --- Panel (d): V6.3 Multi-Fidelity HF Trajectory (M20 -> M25) ---
    ax = axes[1, 1]
    for db_tag, col, lbl in [("V3_T1_h8_g8", "#1f77b4", "V6 Helical (T1, h/g≥8µm)"),
                             ("V6_MultiTopo_T123_h8_g8", "#2ca02c", "V6 Helical (T1+T2+T3, h/g≥8µm)")]:
        hist = v63[db_tag]["mf_turbo"]["hf_history"]
        its = [h["iter"] + 1 for h in hist]
        L_em = [h["hf_em_m20"]["combined_L"] for h in hist]
        E_em = [h["hf_em_m20"]["E_worst"] for h in hist]
        J_em = [h["hf_em_m20"]["J_core_spectral"] for h in hist]
        ax.plot(its, L_em, "o-", color=col, lw=2.0, ms=6, label=f"{lbl}: M20 L")
        ax.plot(its, J_em, "s--", color=col, lw=1.3, ms=4.5, alpha=0.7, label=f"{lbl}: M20 J_core")
        m25 = v63[db_tag]["final_em_m25"]
        ax.scatter([its[-1] + 0.45], [m25["combined_L"]], marker="*", s=160, color=col, edgecolors="#111111", zorder=6)
    ax.scatter([], [], marker="*", s=130, color="#333333", label="Independent 1250×1250 (M25) Validation")
    ax.set_xlabel("MF-TuRBO High-Fidelity M20 EM Iteration")
    ax.set_ylabel("Stokes EM Error Metric (L, J_core)")
    ax.set_title("(d) V6.3 Multi-Output Co-Kriging MF-TuRBO Trajectory (circ_rot)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.suptitle("V6.2 & V6.3: 8D ARD-GP TuRBO Ablation & 60° Helical Pre-Compensated Rotator Breakthrough",
                 fontsize=12.5, fontweight="bold", y=0.985)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


def plot_figV21_complex_and_scorecard(v6, v5_res, v3_res, out_path):
    v64 = v6["v6_4_complex_10d_mfturbo"]
    v65 = v6["v6_5_circular_mfturbo_vs_v53"]
    v63 = v6["v6_3_rotator_breakthrough"]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.4))
    plt.subplots_adjust(wspace=0.28, hspace=0.36)

    # --- Panel (a): V6.4 Complex Shapes (V3 -> V5.5 -> V6.4 10D MF-TuRBO M25) ---
    ax = axes[0, 0]
    v3_cc = v3_res["v3_3_full_1000x1000_em"]["devices"]["comp_cloak"]["V3_ext_mindist"]
    v3_cn = v3_res["v3_3_full_1000x1000_em"]["devices"]["comp_conc"]["V3_ext_mindist"]
    v5_cc = v5_res["v5_5_complex_precomp_mfdco"]["comp_cloak"]["best_em_m20"]
    v5_cn = v5_res["v5_5_complex_precomp_mfdco"]["comp_conc"]["best_em_m20"]
    v6_cc = v64["comp_cloak"]["final_em_m25"]
    v6_cn = v64["comp_conc"]["final_em_m25"]

    cats = ["comp_cloak\nE_worst", "comp_cloak\nJ_core", "comp_cloak\nCombined L",
            "comp_conc\nE_worst", "comp_conc\nJ_core", "comp_conc\nCombined L"]
    v3_vals = [v3_cc["E_worst"], v3_cc["J_core_spectral"], np.hypot(v3_cc["E_worst"], v3_cc["J_core_spectral"]),
               v3_cn["E_worst"], v3_cn["J_core_spectral"], np.hypot(v3_cn["E_worst"], v3_cn["J_core_spectral"])]
    v5_vals = [v5_cc["E_worst"], v5_cc["J_core_spectral"], v5_cc["combined_L"],
               v5_cn["E_worst"], v5_cn["J_core_spectral"], v5_cn["combined_L"]]
    v6_vals = [v6_cc["E_worst"], v6_cc["J_core_spectral"], v6_cc["combined_L"],
               v6_cn["E_worst"], v6_cn["J_core_spectral"], v6_cn["combined_L"]]

    x = np.arange(len(cats)); w = 0.25
    ax.bar(x - w, v3_vals, w, color="#999999", label="V3 MinDist (M20, 4.8µm)")
    ax.bar(x,     v5_vals, w, color="#ff7f0e", label="V5.5 4D MF-DCO (M20, h≥8µm)")
    ax.bar(x + w, v6_vals, w, color="#2ca02c", label="V6.4 10D MF-TuRBO (M25, h/g≥8µm)")
    for xi, vv in zip(x + w, v6_vals):
        ax.text(xi, vv + 0.002, f"{vv:.3f}", ha="center", va="bottom", fontsize=7.2, color="#1a6e1a", fontweight="bold")
    badge = (f"comp_cloak Dual Fix:\n"
             f"• g_min: 5.0 → {v6_cc['clearance']['min_clearance_um']:.1f} µm\n"
             f"• |rot|: {abs(v5_cc['polar_rot_deg']):.2f}° → {abs(v6_cc['polar_rot_deg']):.2f}°")
    ax.text(0.02, 0.97, badge, transform=ax.transAxes, ha="left", va="top", fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0f9f0", edgecolor="#2ca02c", lw=0.9))
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=7.7)
    ax.set_ylabel("Stokes EM Error Metric")
    ax.set_ylim(0, max(v3_vals) * 1.62)
    ax.set_title("(a) V6.4 Complex 10D MF-TuRBO: Error, Parasitic Rotation & g_min Fix")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.4, frameon=True)

    # --- Panel (b): Continuous 360-deg E_out(alpha) Polar Comparison ---
    axes[0, 1].remove()
    ax_pol = fig.add_subplot(2, 2, 2, projection="polar")
    def _close_loop(angs_d, vals):
        a = np.radians(angs_d); v = np.asarray(vals)
        return np.append(a, a[0]), np.append(v, v[0])
    a3, e3 = _close_loop(v3_cc["angles_deg"], v3_cc["E_out_curve"])
    a5, e5 = _close_loop(v5_cc["angles_deg"], v5_cc["E_out_curve"])
    a6, e6 = _close_loop(v6_cc["angles_deg"], v6_cc["E_out_curve"])
    m25_rot = v63["V6_MultiTopo_T123_h8_g8"]["final_em_m25"]
    ar, er = _close_loop(m25_rot["angles_deg"], m25_rot["E_out_curve"])
    ax_pol.plot(a3, e3, color="#999999", ls="--", lw=1.6,
                label=f"comp_cloak V3 (E_w={v3_cc['E_worst']:.3f})")
    ax_pol.plot(a5, e5, color="#ff7f0e", ls=":", lw=1.8,
                label=f"comp_cloak V5.5 (E_w={v5_cc['E_worst']:.3f}, g=5.0µm)")
    ax_pol.plot(a6, e6, color="#2ca02c", lw=2.2,
                label=f"comp_cloak V6.4 M25 (E_w={v6_cc['E_worst']:.3f}, g={v6_cc['clearance']['min_clearance_um']:.1f}µm)")
    ax_pol.plot(ar, er, color="#1f77b4", lw=1.8, alpha=0.85,
                label=f"circ_rot V6.3 M25 (E_w={m25_rot['E_worst']:.3f}, rot={m25_rot['polar_rot_deg']:.1f}°)")
    ax_pol.set_title("(b) Continuous 360° External Velocity Error $E_{\\mathrm{out}}(\\alpha)$", pad=12, fontsize=10.2)
    ax_pol.legend(loc="upper left", bbox_to_anchor=(1.04, 1.02), ncol=1, fontsize=7.4, frameon=True)

    # --- Panel (c): V6.5 Multi-Output MF-TuRBO vs V5.3 Scalar MF-DCO (M25 EM) ---
    ax = axes[1, 0]
    v53_clk = v5_res["v5_3_multifidelity_dco"]["circ_cloak"]["best_em_m25"]
    v53_cnc = v5_res["v5_3_multifidelity_dco"]["circ_conc"]["best_em_m25"]
    v65_clk = v65["circ_cloak"]["final_em_m25"]
    v65_cnc = v65["circ_conc"]["final_em_m25"]

    lbls = ["circ_cloak\nE_worst", "circ_cloak\nJ_core", "circ_cloak\nCombined L",
            "circ_conc\nE_worst", "circ_conc\nJ_core", "circ_conc\nCombined L"]
    val_v53 = [v53_clk["E_worst"], v53_clk["J_core_spectral"], v53_clk["combined_L"],
               v53_cnc["E_worst"], v53_cnc["J_core_spectral"], v53_cnc["combined_L"]]
    val_v65 = [v65_clk["E_worst"], v65_clk["J_core_spectral"], v65_clk["combined_L"],
               v65_cnc["E_worst"], v65_cnc["J_core_spectral"], v65_cnc["combined_L"]]
    x = np.arange(len(lbls)); w = 0.34
    b1 = ax.bar(x - w/2, val_v53, w, color="#1f77b4", alpha=0.85, label="V5.3 Scalar-Bias MF-DCO (M25, h≥8µm)")
    b2 = ax.bar(x + w/2, val_v65, w, color="#2ca02c", alpha=0.90, label="V6.5 Multi-Output MF-TuRBO (M25, h/g≥8µm)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + 0.0008, f"{h:.4f}", ha="center", va="bottom", fontsize=7.0, rotation=45)
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.8)
    ax.set_ylabel("1250×1250 (M25) Stokes EM Error")
    ax.set_ylim(0, max(max(val_v53), max(val_v65)) * 1.32)
    ax.set_title("(c) V6.5 Multi-Output Co-Kriging MF-TuRBO vs V5.3 MF-DCO (M25 EM)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    # --- Panel (d): End-to-End V3 -> V5 -> V6 Fabrication-Ready Scorecard ---
    ax = axes[1, 1]
    devs = ["circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc"]
    v3_L = [
        np.hypot(v3_res["v3_3_full_1000x1000_em"]["devices"][d]["V3_ext_mindist"]["E_worst"],
                 v3_res["v3_3_full_1000x1000_em"]["devices"][d]["V3_ext_mindist"]["J_core_spectral"])
        for d in devs
    ]
    v5_L = [
        v53_clk["combined_L"],
        v53_cnc["combined_L"],
        0.270,  # V4.2/V5 circ_rot h>=8um baseline
        v5_cc["combined_L"],
        v5_cn["combined_L"],
    ]
    best_rot_v6 = min(v63["V3_T1_h8_g8"]["final_em_m25"], v63["V6_MultiTopo_T123_h8_g8"]["final_em_m25"],
                      key=lambda r: r["combined_L"])
    v6_L = [v65_clk["combined_L"], v65_cnc["combined_L"], best_rot_v6["combined_L"],
            v6_cc["combined_L"], v6_cn["combined_L"]]

    x = np.arange(len(devs)); w = 0.25
    ax.bar(x - w, v3_L, w, color="#999999", label="V3 MinDist (h≥4.8µm)")
    ax.bar(x,     v5_L, w, color="#ff7f0e", label="V5 Best (h≥8µm)")
    bars_v6 = ax.bar(x + w, v6_L, w, color="#2ca02c", label="V6 MF-TuRBO M25 (h≥8µm & g≥8µm)")
    for b, lv in zip(bars_v6, v6_L):
        ax.text(b.get_x() + b.get_width()/2, lv + 0.005, f"{lv:.3f}", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#1a6e1a")
    ax.set_xticks(x); ax.set_xticklabels(devs, fontsize=8.5)
    ax.set_ylabel(r"Combined Stokes EM Error $L = \sqrt{E_{\mathrm{worst}}^2 + J_{\mathrm{core}}^2}$")
    ax.set_ylim(0, max(v3_L) * 1.18)
    ax.set_title("(d) End-to-End Fabrication-Ready Scorecard (All V6 Verified @ M25 EM)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    fig.suptitle("V6.4 & V6.5: 10D Complex-Shape Co-Design, Multi-Output MF-TuRBO & V1–V6 M25 EM Scorecard",
                 fontsize=12.5, fontweight="bold", y=0.985)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


def generate_all_v6_figures(v6_res, v5_res, v3_res, fig_dir):
    plot_figV19_multitopo_and_vae(v6_res, os.path.join(fig_dir, "figV19_v6_multitopo_and_vae.png"))
    plot_figV20_turbo_and_rotator(v6_res, os.path.join(fig_dir, "figV20_v6_turbo_ablation_and_rotator.png"))
    plot_figV21_complex_and_scorecard(v6_res, v5_res, v3_res, os.path.join(fig_dir, "figV21_v6_complex_10d_and_scorecard.png"))
