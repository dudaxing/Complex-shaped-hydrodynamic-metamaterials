"""Publication-grade figure generator for the Full Continuous 9D Gielis Active Discovery Study
(Matrix-Log SPD 5-Member Deep Ensemble + Closed-Loop Active Learning + Parallel CMA-ES + N=150 + M20 EM):
  - figV28_gielis9d_active_learning_and_surrogate.png
  - figV29_gielis9d_frontier_and_em.png
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch
from matplotlib.colors import TwoSlopeNorm

from .study_v6_tomas_micro import shape_local_polygon, XI_STAR_ROT60

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.4,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.6,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 7.4,
    "figure.dpi": 240,
    "savefig.dpi": 240,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})


# ==============================================================================
# Fig V28: Ensemble Calibration, Active Trajectory, 60-deg Line & Evolved Gallery
# ==============================================================================
def plot_figV28_active_learning_and_surrogate(res, out_path):
    act = res["active_discovery"]
    logs = act["round_logs"]
    n150 = res["n150_verification"]
    ref = res["reference_baselines"]

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 11.4))
    fig.subplots_adjust(hspace=0.34, wspace=0.26, left=0.062, right=0.972, top=0.925, bottom=0.07)
    fig.suptitle(
        "Full Continuous 9D Gielis Active Discovery: Matrix-Log SPD Ensemble, Active Loop & CMA-ES Champions",
        fontsize=12.8, fontweight="bold", y=0.972,
    )

    # --- (a) Matrix-Log SPD 5-Member Ensemble Accuracy & Uncertainty Calibration ---
    ax = axes[0, 0]
    al_logs = [lg for lg in logs if lg["surrogate"] is not None]
    final_sur = al_logs[-1]["surrogate"]
    sig = np.array(final_sur["cal_sample_sigma"], dtype=float)
    err = np.array(final_sur["cal_sample_err"], dtype=float)
    ax.scatter(sig, err, s=16, c="#7c3aed", alpha=0.45, edgecolor="none", label="Held-out 9D Gielis Val Samples")

    # Binned mean calibration trend
    qs = np.quantile(sig, np.linspace(0.0, 1.0, 9))
    bx, by = [], []
    for q0, q1 in zip(qs[:-1], qs[1:]):
        m = (sig >= q0) & (sig <= q1 + 1e-9)
        if np.sum(m) >= 5:
            bx.append(float(np.mean(sig[m])))
            by.append(float(np.mean(err[m])))
    ax.plot(bx, by, color="#dc2626", lw=2.3, marker="o", ms=5.0, label="Binned Mean Error Trend")
    lim = max(float(np.percentile(sig, 98)), float(np.percentile(err, 98)), 0.15) * 1.15
    ax.plot([0, lim], [0, lim], color="#475569", ls="--", lw=1.2, label="1:1 Reference")

    # Inset: Surrogate Val Error across AL Rounds 1..6 + Final
    ins = ax.inset_axes([0.52, 0.54, 0.45, 0.41])
    rds = list(range(1, len(al_logs) + 1))
    v_all = [lg["surrogate"]["val_mean_d_spd"] for lg in al_logs]
    v_cnt = [lg["surrogate"]["val_cont_mean_d_spd"] for lg in al_logs]
    ins.plot(rds, v_all, color="#1d4ed8", lw=1.8, marker="o", ms=3.5, label="All Val d_SPD")
    ins.plot(rds, v_cnt, color="#ea580c", lw=1.8, marker="s", ms=3.5, label="Cont-9D Val")
    ins.set_xticks(rds)
    ins.set_xticklabels([f"R{i}" if i < len(rds) else "Fin" for i in rds], fontsize=6.5)
    ins.tick_params(labelsize=6.5)
    ins.set_ylabel("Mean $d_{\\mathrm{SPD}}$", fontsize=6.8)
    ins.set_title("Ensemble Val Accuracy", fontsize=7.0, fontweight="bold", pad=2)
    ins.legend(loc="upper right", fontsize=6.0, framealpha=0.9)
    ins.grid(True, alpha=0.25)

    cal_txt = (
        f"5-Member CUDA ResMLP Ensemble (100% SPD):\n"
        f"• Held-out Val Mean d_SPD = {final_sur['val_mean_d_spd']:.4f} (median {final_sur['val_median_d_spd']:.4f})\n"
        f"• Continuous-9D Val Mean = {final_sur['val_cont_mean_d_spd']:.4f}\n"
        f"• Uncertainty-Error Corr r = {final_sur['uncertainty_error_corr']:.3f}"
    )
    ax.text(0.03, 0.97, cal_txt, transform=ax.transAxes, ha="left", va="top", fontsize=6.9,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#faf5ff", edgecolor="#7c3aed", alpha=0.93))

    ax.set_xlim(0, lim * 0.95)
    ax.set_ylim(0, lim)
    ax.set_xlabel(r"Ensemble Epistemic Uncertainty $\sigma_{\mathrm{SPD}}$")
    ax.set_ylabel(r"True Riemannian Prediction Error $d_{\mathrm{SPD}}(\hat{K}, K_{\mathrm{Stokes}})$")
    ax.set_title("(a) Matrix-Log SPD Deep Ensemble Accuracy & Uncertainty Calibration")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)

    # --- (b) Active Learning + CMA-ES Progression Trajectory ---
    ax = axes[0, 1]
    stage_lbls = ["9-Pre", "R0\nLHS"] + [f"AL\nR{i}" for i in range(1, len(logs) - 2)] + ["+CMA\nES"]
    xs = np.arange(len(logs))
    v_r1 = [lg["metrics"]["RegI"]["riemann_vol_3d"] for lg in logs]
    v_r3 = [lg["metrics"]["RegIII"]["riemann_vol_3d"] for lg in logs]
    d22_r3 = [lg["metrics"]["RegIII"]["rot60_max_d"] for lg in logs]
    d45_r3 = [lg["metrics"]["RegIII"]["rot60_d_45"] for lg in logs]

    ax2 = ax.twinx()
    ax2.grid(False)
    l1 = ax.plot(xs, v_r1, color="#7c3aed", lw=2.4, marker="D", ms=4.8, label="3D Riem. Vol V (Reg I)")
    l2 = ax.plot(xs, v_r3, color="#2563eb", lw=2.2, ls="--", marker="s", ms=4.5, label="3D Riem. Vol V (Strict 8µm Reg III)")
    l3 = ax2.plot(xs, d22_r3, color="#dc2626", lw=2.2, marker="o", ms=4.5, label="60° Hard-Zone max_D (Strict 8µm)")
    l4 = ax2.plot(xs, d45_r3, color="#ea580c", lw=2.0, ls="-.", marker="^", ms=4.5, label="60° 45°-Angle d_SPD (Strict 8µm)")

    ax.annotate(f"V={v_r1[-1]:.1f}\n(+{v_r1[-1]-v_r1[0]:.1f})", xy=(xs[-1], v_r1[-1]), xytext=(xs[-1]-1.5, v_r1[-1]+3.5),
                fontsize=7.0, fontweight="bold", color="#7c3aed", arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.0))
    ax2.annotate(f"d45={d45_r3[-1]:.3f}\n(from {d45_r3[0]:.3f})", xy=(xs[-1], d45_r3[-1]), xytext=(xs[-1]-2.4, d45_r3[-1]+0.09),
                 fontsize=7.0, fontweight="bold", color="#c2410c", arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.0))

    ax.set_xticks(xs); ax.set_xticklabels(stage_lbls, fontsize=7.6)
    ax.set_ylabel("3D SPD(2) Riemannian Volume $V$", color="#4c1d95")
    ax2.set_ylabel(r"60° Rotator Error $d_{\mathrm{SPD}}$ (Strict $h_{\mathrm{eff}}\geq 8\,\mu$m)", color="#b91c1c")
    ax.set_ylim(min(v_r3) * 0.85, max(v_r1) * 1.18)
    ax2.set_ylim(0.0, max(d22_r3) * 1.25)
    lns = l1 + l2 + l3 + l4
    ax.legend(lns, [l.get_label() for l in lns], loc="center left", frameon=True, framealpha=0.92, fontsize=6.8)
    ax.set_title("(b) Closed-Loop Active Learning + CMA-ES Frontier Progression")

    # --- (c) 60-deg Rotator Demand Line Before vs. After Active-9D + CMA-ES ---
    ax = axes[1, 0]
    psi_rot = np.linspace(0.0, 45.0, 37)
    m_pre = logs[0]["metrics"]
    m_fin = logs[-1]["metrics"]

    ax.plot(psi_rot, ref["rot60_V3Rect_RegI"], color="#1d4ed8", ls="--", lw=1.7,
            label=f"Ext V3 Rect RegI (max={max(ref['rot60_V3Rect_RegI']):.3f}, mean={np.mean(ref['rot60_V3Rect_RegI']):.3f})")
    ax.plot(psi_rot, ref["rot60_S1Ell_RegI"], color="#ea580c", ls=":", lw=1.7,
            label=f"S1 Ellipse RegI (max={max(ref['rot60_S1Ell_RegI']):.3f}, mean={np.mean(ref['rot60_S1Ell_RegI']):.3f})")
    ax.plot(psi_rot, m_pre["RegI"]["rot60_curve"], color="#a855f7", ls="--", lw=1.8,
            label=f"9-Preset Gielis RegI (max={m_pre['RegI']['rot60_max_d']:.3f}, mean={m_pre['RegI']['rot60_mean_d']:.3f})")
    ax.plot(psi_rot, m_fin["RegI"]["rot60_curve"], color="#6d28d9", ls="-", lw=2.5,
            label=f"Active-Gielis-9D RegI (max={m_fin['RegI']['rot60_max_d']:.3f}, mean={m_fin['RegI']['rot60_mean_d']:.3f})")
    ax.plot(psi_rot, m_pre["RegIII"]["rot60_curve"], color="#0d9488", ls="--", lw=1.7,
            label=f"9-Preset Gielis Strict 8µm (max={m_pre['RegIII']['rot60_max_d']:.3f}, mean={m_pre['RegIII']['rot60_mean_d']:.3f})")
    ax.plot(psi_rot, m_fin["RegIII"]["rot60_curve"], color="#0f766e", ls="-", lw=2.4,
            label=f"Active-Gielis-9D Strict 8µm (max={m_fin['RegIII']['rot60_max_d']:.3f}, mean={m_fin['RegIII']['rot60_mean_d']:.3f})")

    # Overlay N=150 PARDISO confirmed points
    n150_map = {r["label"]: r for r in n150}
    for lab, p_ang, col, mk in [
        ("active_rot22p5_RegIII", 22.5, "#0f766e", "D"),
        ("active_rot45_RegIII",   45.0, "#0f766e", "D"),
        ("active_rot17p5_RegIII", 17.5, "#0f766e", "D"),
        ("active_rot22p5_RegI",   22.5, "#6d28d9", "o"),
    ]:
        if lab in n150_map:
            ax.scatter([p_ang], [n150_map[lab]["by_N"]["N150"]["d_target"]], s=55, marker=mk,
                       facecolor="none", edgecolor=col, lw=1.9, zorder=8)
    ax.scatter([], [], s=45, marker="D", facecolor="none", edgecolor="#0f172a", lw=1.6, label="N=150 PARDISO confirmed")

    ax.axvspan(15.0, 30.0, color="#fef3c7", alpha=0.45, zorder=0)
    ax.set_xlim(0, 45.8)
    ax.set_ylim(0, 0.90)
    ax.set_xlabel(r"Target Principal Orientation $\psi$ (deg)")
    ax.set_ylabel(r"Min Riemannian Distance $d_{\mathrm{SPD}}(\psi)$")
    ax.set_title(r"(c) 60° Rotator Demand Line ($\xi^*=1.284$): 9-Preset vs. Active-Gielis-9D")
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.5)

    # --- (d) Gallery of 6 Distinct Evolved Continuous 9D Gielis Champions ---
    ax = axes[1, 1]
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([])

    # Build 6 visually & topologically distinct showcase shapes (4 N=150 verified + 2 distinct m=2/m=6 evolved from DB)
    n150_by_lbl = {r["label"]: r for r in n150}
    gallery_items = [
        ("22.5° m=4 Champ (8µm)", "#0f766e", n150_by_lbl["active_rot22p5_RegIII"]["params"],
         n150_by_lbl["active_rot22p5_RegIII"]["h_eff_strict_um"], n150_by_lbl["active_rot22p5_RegIII"]["g_per_um"],
         f"N150: d={n150_by_lbl['active_rot22p5_RegIII']['by_N']['N150']['d_target']:.3f}, ξ={n150_by_lbl['active_rot22p5_RegIII']['by_N']['N150']['xi']:.2f}"),
        ("45° m=4 Champ (8µm)",   "#2563eb", n150_by_lbl["active_rot45_RegIII"]["params"],
         n150_by_lbl["active_rot45_RegIII"]["h_eff_strict_um"], n150_by_lbl["active_rot45_RegIII"]["g_per_um"],
         f"N150: d={n150_by_lbl['active_rot45_RegIII']['by_N']['N150']['d_target']:.3f}, ξ={n150_by_lbl['active_rot45_RegIII']['by_N']['N150']['xi']:.2f}"),
        ("m=-1.0 Peanut (22.5°)", "#ea580c", n150_by_lbl["active_lowm_22p5_RegI"]["params"],
         n150_by_lbl["active_lowm_22p5_RegI"]["h_eff_strict_um"], n150_by_lbl["active_lowm_22p5_RegI"]["g_per_um"],
         f"N150: m={n150_by_lbl['active_lowm_22p5_RegI']['by_N']['N150']['m']:+.2f}, ξ={n150_by_lbl['active_lowm_22p5_RegI']['by_N']['N150']['xi']:.2f}"),
    ]

    # Pull 3 additional genuinely distinct unlocked 9D champions (m=2 @22.5°, m=6 @oblique, and AL-discovered low-m)
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    act_npz = os.path.join(root_dir, "verification", "data", "stokes_full_tensor_gielis_active9d_N40.npz")
    if os.path.exists(act_npz):
        from .study_ellipse_reachability import spd_coords_to_tensor, tensor_to_spd_coords
        from .study_microscale import spd_distance_2x2
        adb = np.load(act_npz)
        p_all = adb["params"]; src_all = adb["source_tag"]
        he_all = adb["h_eff_um"]; gp_all = adb["g_per_um"]; mb_all = adb["max_box"]
        kxx, kxy, kyy = adb["Kxx"], adb["Kxy"], adb["Kyy"]
        T22 = spd_coords_to_tensor(0.0, XI_STAR_ROT60, 22.5)
        d22_a = spd_distance_2x2(kxx, kxy, kyy, *T22)
        # 4) Best m=2 @22.5° (Strict 8 um)
        m2_sel = np.where((src_all >= 2) & (np.round(p_all[:, 5]) == 2) & (he_all >= 8.0) & (gp_all >= 8.0) & (mb_all <= 0.95) & (p_all[:, 2] >= 0.0))[0]
        if len(m2_sel) > 0:
            bi = int(m2_sel[np.argmin(d22_a[m2_sel])])
            _, _, mv, xiv, _ = tensor_to_spd_coords(kxx[bi], kxy[bi], kyy[bi])
            gallery_items.append(("22.5° m=2 Champ (8µm)", "#0d9488", p_all[bi].tolist(), float(he_all[bi]), float(gp_all[bi]),
                                  f"N40: d={d22_a[bi]:.3f}, ξ={float(xiv):.2f}"))
        # 5) Best m=6 unlocked (b/a != 1) @oblique (Strict 8 um)
        m6_sel = np.where((src_all >= 1) & (np.round(p_all[:, 5]) == 6) & (he_all >= 8.0) & (gp_all >= 8.0) & (mb_all <= 0.95) & (p_all[:, 2] >= 0.25) & (p_all[:, 2] <= 0.78))[0]
        if len(m6_sel) > 0:
            bi = int(m6_sel[np.argmin(d22_a[m6_sel])])
            _, _, mv, xiv, _ = tensor_to_spd_coords(kxx[bi], kxy[bi], kyy[bi])
            gallery_items.append(("22.5° m=6 Unlocked (8µm)", "#7c3aed", p_all[bi].tolist(), float(he_all[bi]), float(gp_all[bi]),
                                  f"N40: d={d22_a[bi]:.3f}, ξ={float(xiv):.2f}"))
        # 6) Best AL-proposed (src==2) high-anisotropy m=4 unlocked shape with b/a != 1 & n2 != n3
        al_sel = np.where((src_all == 2) & (he_all >= 8.0) & (gp_all >= 8.0) & (mb_all <= 0.95) & (p_all[:, 2] >= 0.30) & (p_all[:, 2] <= 0.78) & (np.abs(p_all[:, 4] - 1.0) > 0.15))[0]
        if len(al_sel) > 0:
            _, _, mv_s, xiv_s, _ = tensor_to_spd_coords(kxx[al_sel], kxy[al_sel], kyy[al_sel])
            bi = int(al_sel[np.argmax(xiv_s - 0.5 * np.abs(mv_s))])
            _, _, mv, xiv, _ = tensor_to_spd_coords(kxx[bi], kxy[bi], kyy[bi])
            gallery_items.append(("AL Frontier Unlocked (8µm)", "#c026d3", p_all[bi].tolist(), float(he_all[bi]), float(gp_all[bi]),
                                  f"N40: m={float(mv):+.2f}, ξ={float(xiv):.2f}"))

    for idx_r, (lbl_t, col_g, pv, he_v, gp_v, metric_s) in enumerate(gallery_items[:6]):
        row, col_i = idx_r // 3, idx_r % 3
        cx, cy = col_i * 1.68 + 0.84, (1 - row) * 1.62 + 0.80
        ax.plot([cx-0.5, cx+0.5, cx+0.5, cx-0.5, cx-0.5],
                [cy-0.5, cy-0.5, cy+0.5, cy+0.5, cy-0.5], color="#94a3b8", lw=0.85, ls=":")
        pl = shape_local_polygon(5, pv, n_pts=96)
        th = float(pv[2])
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        pw = pl @ R.T + np.array([cx, cy])[None, :]
        ax.add_patch(Polygon(pw, closed=True, facecolor=col_g, edgecolor="#0f172a", lw=0.8, alpha=0.84))
        ax.text(cx, cy + 0.54, lbl_t, ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=col_g)
        stat_s = (f"m={int(round(pv[5]))}, b/a={pv[4]:.2f}, n=({pv[6]:.1f},{pv[7]:.1f},{pv[8]:.1f})\n"
                  f"h_eff={he_v:.1f}, g={gp_v:.1f}µm | {metric_s}")
        ax.text(cx, cy - 0.54, stat_s, ha="center", va="top", fontsize=5.3, color="#1e293b")

    ax.set_xlim(0.0, 5.06)
    ax.set_ylim(-0.08, 3.24)
    ax.set_title("(d) Gallery of 6 Distinct Evolved 9D Gielis Champions Inside Fixed Unit Cell")

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# Fig V29: 3D Volume Expansion, 2D Active Gain Map, All-Angle Frontier & M20 EM
# ==============================================================================
def plot_figV29_frontier_and_em(res, out_path):
    act = res["active_discovery"]
    logs = act["round_logs"]
    ref = res["reference_baselines"]
    em_new = res["m20_em_verification"]
    em_ref = ref["m20_em_benchmarks"]

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 11.4))
    fig.subplots_adjust(hspace=0.34, wspace=0.25, left=0.062, right=0.972, top=0.925, bottom=0.07)
    fig.suptitle(
        "Active-Gielis-9D Reachable-Space Expansion: 3D Volume, 2D Gain Map, All-Angle Frontier & M20 EM",
        fontsize=12.8, fontweight="bold", y=0.972,
    )

    # --- (a) 3D (m, xi, psi) Volume Comparison Across Baselines + Active-Gielis-9D ---
    ax = axes[0, 0]
    m_pre = logs[0]["metrics"]
    m_fin = logs[-1]["metrics"]
    bars = [
        ("Paper V2\nRect",         ref["vol_3d"]["Paper_V2_Rect"]["frac"],  ref["vol_3d"]["Paper_V2_Rect"]["vol"],  "#60a5fa"),
        ("Ext V3\nRect (I)",       ref["vol_3d"]["Ext_V3_Rect"]["frac"],    ref["vol_3d"]["Ext_V3_Rect"]["vol"],    "#1d4ed8"),
        ("S1 Ell\n(Reg I)",        ref["vol_3d"]["S1_Ellipse"]["frac"],     ref["vol_3d"]["S1_Ellipse"]["vol"],     "#ea580c"),
        ("S4 Fish\n(Reg I)",       ref["vol_3d"]["S4_Fish"]["frac"],        ref["vol_3d"]["S4_Fish"]["vol"],        "#0d9488"),
        ("9-Preset\nGielis (I)",   m_pre["RegI"]["voxel_frac_3d"]*100,      m_pre["RegI"]["riemann_vol_3d"],        "#a855f7"),
        ("Active-9D\nGielis (I)",  m_fin["RegI"]["voxel_frac_3d"]*100,      m_fin["RegI"]["riemann_vol_3d"],        "#6d28d9"),
        ("Rect\n8µm (II)",         ref["vol_3d"]["Rect_RegII"]["frac"],     ref["vol_3d"]["Rect_RegII"]["vol"],     "#1e3a8a"),
        ("9-Preset\n8µm (III)",    m_pre["RegIII"]["voxel_frac_3d"]*100,    m_pre["RegIII"]["riemann_vol_3d"],      "#2dd4bf"),
        ("Active-9D\n8µm (III)",   m_fin["RegIII"]["voxel_frac_3d"]*100,    m_fin["RegIII"]["riemann_vol_3d"],      "#0f766e"),
    ]
    xp = np.arange(len(bars))
    vols = [b[2] for b in bars]
    cols = [b[3] for b in bars]
    ax.bar(xp, vols, 0.64, color=cols, alpha=0.90, edgecolor="#0f172a", lw=0.6)
    for i, (lbl, pct, rv, _) in enumerate(bars):
        ax.text(i, rv + 1.5, f"V={rv:.1f}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.axvline(5.5, color="#475569", ls=":", lw=1.1)
    ax.set_xticks(xp); ax.set_xticklabels([b[0] for b in bars], fontsize=7.4)
    ax.set_ylim(0, max(vols) * 1.24)
    ax.set_ylabel("3D SPD(2) Riemannian Volume $V$ (tol=0.12)")
    ax.set_title("(a) 3D Reachable Volume: Fixed Presets vs. Active-Gielis-9D")

    # --- (b) 2D (m=0, xi, psi) Active Gain Heatmap (Strict 8 um Reg III: 9-Preset minus Active-9D) ---
    ax = axes[0, 1]
    gm = act["gain_maps_m0"]
    xg2 = np.array(gm["xi_grid"], dtype=float)
    pg2 = np.array(gm["psi_grid"], dtype=float)
    dd3 = np.array(gm["RegIII"]["Delta_D_preset_minus_active"], dtype=float)
    dd1 = np.array(gm["RegI"]["Delta_D_preset_minus_active"], dtype=float)
    vmax = max(0.15, float(np.max(dd3)))
    im = ax.pcolormesh(pg2, xg2, dd3, cmap="YlGnBu", vmin=0.0, vmax=vmax, shading="auto")
    cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.95)
    cb.set_label(r"Active Gain $\Delta D = D_{\mathrm{9\text{-}preset}} - D_{\mathrm{Active\text{-}9D}}$ ($\geq 0$)", fontsize=8.3)
    ax.axhline(XI_STAR_ROT60, color="#dc2626", ls="--", lw=1.5, label=r"$\xi^*=1.284$ (60° Rotator)")

    g_txt = (
        f"Active-9D Net Error Reduction (m=0, ξ≥0.3):\n"
        f"• Strict 8 µm (Reg III): improved {gm['RegIII']['frac_improved_0p005']*100:.1f}% of plane,\n"
        f"  mean ΔD=+{gm['RegIII']['mean_gain_xi_ge_0p3']:.4f}, max ΔD=+{gm['RegIII']['max_gain']:.3f}\n"
        f"• Geometric (Reg I): improved {gm['RegI']['frac_improved_0p005']*100:.1f}% of plane,\n"
        f"  mean ΔD=+{gm['RegI']['mean_gain_xi_ge_0p3']:.4f}, max ΔD=+{gm['RegI']['max_gain']:.3f}"
    )
    ax.text(0.02, 0.03, g_txt, transform=ax.transAxes, ha="left", va="bottom", fontsize=6.9,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#0f766e", alpha=0.94))
    ax.set_xlim(0, 45); ax.set_ylim(0, 2.2)
    ax.set_xlabel(r"Target Principal Orientation $\psi$ (deg)")
    ax.set_ylabel(r"Target Log-Anisotropy $\xi = \frac{1}{2}\ln(\lambda_1/\lambda_2)$")
    ax.set_title(r"(b) 2D $(m=0)$ Active-Learning Gain Map (Strict $h_{\mathrm{eff}}\geq 8\,\mu$m)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.6)

    # --- (c) All-Angle Guaranteed (m, xi) Frontier Expansion ---
    ax = axes[1, 0]
    af = act["all_angle_frontiers"]
    mg = np.array(af["m_grid"], dtype=float)
    xg = np.array(af["xi_grid"], dtype=float)

    def frontier_curve(mat, tol=0.12):
        ok = np.array(mat, dtype=float) <= tol
        mv, xv = [], []
        for i in range(len(mg)):
            js = np.where(ok[i])[0]
            if len(js) > 0:
                mv.append(mg[i]); xv.append(xg[js[-1]])
        return np.array(mv), np.array(xv)

    for key, lbl, col, ls, lw in [
        ("preset_9_RegI",    "9-Preset Gielis (Reg I)",       "#a855f7", "--", 1.9),
        ("active_9d_RegI",   "Active-Gielis-9D (Reg I)",      "#6d28d9", "-",  2.5),
        ("preset_9_RegIII",  "9-Preset Gielis (Strict 8µm)",  "#2dd4bf", "--", 1.8),
        ("active_9d_RegIII", "Active-Gielis-9D (Strict 8µm)", "#0f766e", "-",  2.4),
    ]:
        mv, xv = frontier_curve(af[key], 0.12)
        ax.plot(mv, xv, color=col, ls=ls, lw=lw, marker="o", ms=3.2 if ls == "-" else 0, label=lbl)
        if key == "active_9d_RegI":
            ax.fill_between(mv, 0.0, xv, color=col, alpha=0.09)
    # Also overlay Ext V3 Rect frontier from reference
    mv_r, xv_r = frontier_curve(ref["all_angle_V3Rect"], 0.12)
    ax.plot(mv_r, xv_r, color="#1d4ed8", ls=":", lw=1.8, label="Ext V3 Rect (Reg I)")

    ax.axvline(0.0, color="#16a34a", ls=":", lw=1.1)
    ax.axhline(XI_STAR_ROT60, color="#dc2626", ls=":", lw=1.1, label=r"$\xi^*=1.284$")
    ax.set_xlim(-3.0, 2.0); ax.set_ylim(0.0, 1.45)
    ax.set_xlabel(r"Log-Scale $m = \frac{1}{2}\ln\det(K/K_0)$")
    ax.set_ylabel(r"All-Angle Guaranteed $\xi_{\max}(m)$ ($d_{\mathrm{SPD}}\leq 0.12$)")
    ax.set_title(r"(c) All-Angle Guaranteed $(m,\xi)$ Frontier Expansion ($\forall\psi\in[0^\circ,45^\circ]$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.2)

    # --- (d) Full Pore-Scale M20 Stokes EM Confirmation ---
    ax = axes[1, 1]
    groups = [
        ("Circ Cloak\n(Paper)", [
            (em_ref["circ_cloak_paper_V3Rect"],       "V3 Rect",        "#1d4ed8"),
            (em_ref["circ_cloak_paper_GielisRegI"],   "9-Pre Gielis",   "#a855f7"),
            (em_new["circ_cloak_paper_ActGielisI"],   "Active-9D (I)",  "#6d28d9"),
        ]),
        ("Circ Rot\n(Paper)", [
            (em_ref["circ_rot_paper_V3Rect"],         "V3 Rect",        "#1d4ed8"),
            (em_ref["circ_rot_paper_GielisRegI"],     "9-Pre Gielis",   "#a855f7"),
            (em_new["circ_rot_paper_ActGielisI"],     "Active-9D (I)",  "#6d28d9"),
        ]),
        ("Circ Rot\n(Log 8µm)", [
            (em_ref["circ_rot_log_RectRegII"],        "V3 Rect",        "#1d4ed8"),
            (em_ref["circ_rot_log_GielisRegII"],      "9-Pre Gielis",   "#a855f7"),
            (em_new["circ_rot_log_ActGielisIII"],     "Active-9D (III)","#0f766e"),
        ]),
        ("Comp Cloak\n(8µm)", [
            (em_ref["comp_cloak_paper_RectRegII"],    "V3 Rect",        "#1d4ed8"),
            (em_ref["comp_cloak_paper_GielisRegII"],  "9-Pre Gielis",   "#a855f7"),
            (em_new["comp_cloak_paper_ActGielisIII"], "Active-9D (III)","#0f766e"),
        ]),
    ]
    xtick_pos, xtick_lbl = [], []
    cur_x = 0.0; bw = 0.25; seen_l = set()
    max_L = 0.0
    for glbl, items in groups:
        g_xs = []
        for ev, slbl, col in items:
            E_v = ev["E_worst"]; L_v = ev["L_comb"]; max_L = max(max_L, L_v)
            leg = slbl if slbl not in seen_l else None
            seen_l.add(slbl)
            ax.bar(cur_x, L_v, bw, color=col, alpha=0.88, label=leg)
            ax.bar(cur_x, E_v, bw, color="none", edgecolor="#0f172a", hatch="///", lw=0.75)
            txt = f"{L_v:.3f} ({ev['polar_rot_deg']:.1f}°)" if "Rot" in glbl else f"{L_v:.3f} (g={ev['polar_iso_gain']:.2f})"
            ax.text(cur_x, L_v + 0.008, txt, ha="center", va="bottom", fontsize=5.8, fontweight="bold", rotation=90)
            g_xs.append(cur_x); cur_x += bw + 0.05
        xtick_pos.append(float(np.mean(g_xs))); xtick_lbl.append(glbl)
        cur_x += 0.34
    h_em, _ = ax.get_legend_handles_labels()
    h_em.append(Patch(facecolor="white", edgecolor="#0f172a", hatch="///", label="Hatched = E_worst"))
    ax.legend(handles=h_em, loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=6.9)
    ax.set_xticks(xtick_pos); ax.set_xticklabels(xtick_lbl, fontsize=8.0)
    ax.set_ylim(0, max_L * 1.44)
    ax.set_ylabel(r"Full M20 Stokes EM Loss $L=\sqrt{E^2+J^2}$ (Hatched: $E_{\mathrm{worst}}$)")
    ax.set_title("(d) End-to-End 1000x1000 (M20) Stokes EM Verification")

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_gielis9d_figures(res, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    p28 = os.path.join(fig_dir, "figV28_gielis9d_active_learning_and_surrogate.png")
    p29 = os.path.join(fig_dir, "figV29_gielis9d_frontier_and_em.png")
    plot_figV28_active_learning_and_surrogate(res, p28)
    plot_figV29_frontier_and_em(res, p29)
    print(f"  [Figures] Saved:\n    {p28}\n    {p29}", flush=True)
    return [p28, p29]
