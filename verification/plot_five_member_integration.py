"""Publication-Grade Visualization Suite for the 5-Member Microscale Study:
  - figV39_five_member_3d_reachable_space.png  (3D Vol, Envelopes, 60-deg Line, 5-Member Winner Map, 6x6 IoU, Synergy Curve)
  - figV40_five_member_all6_devices_em.png     (All-6-Devices M20 Controlled EM Ablation, 6-Dev Mean Ranking, 5-Member Share & Co-Design)
  - figV41_five_member_microstructure_showcase.png (2x6 Zoomed 800x800 um Shell Layouts: S1..S5 Alone vs. 5-Member Integrated)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon as MplPolygon, Rectangle, Patch
from matplotlib.collections import PatchCollection
from matplotlib.colors import ListedColormap

from reproduction.geometry import N_UNITS, UNIT_SIZE_MM, unit_centroids_mm
from reproduction.plotting import _plot_shape_curves
from .study_v6_tomas_micro import shape_local_polygon, SHAPE_NAMES
from .study_ellipse_reachability import ALL_SIX_DEVICES
from .study_five_member_integration import FIVE_MEMBER_KEYS, ALL_COMPARE_KEYS


COL = {
    "Paper_V2_Rect":   "#95A5A6",
    "S0_Rect":         "#5D6D7E",
    "S1_Ellipse":      "#0072B2",
    "S2_Capsule":      "#009E73",
    "S3_Superellipse": "#6C5CE7",
    "S4_Fish":         "#F0B429",
    "S5_Gielis9D":     "#C0392B",
    "Int_5Member":     "#111827",
    "Int_All6":        "#005F99",
}

SHORT = {
    "Paper_V2_Rect":   "Paper\nV2",
    "S0_Rect":         "S0\nRect",
    "S1_Ellipse":      "S1\nEllipse",
    "S2_Capsule":      "S2\nCapsule",
    "S3_Superellipse": "S3\nSuperell",
    "S4_Fish":         "S4\nFish",
    "S5_Gielis9D":     "S5\nGielis-9D",
    "Int_5Member":     "5-Member\nIntegrated",
    "Int_All6":        "All-6\nUnion",
}

INLINE = {
    "Paper_V2_Rect":   "Paper V2",
    "S0_Rect":         "S0 Rect",
    "S1_Ellipse":      "S1 Ellipse",
    "S2_Capsule":      "S2 Capsule",
    "S3_Superellipse": "S3 Superellipse",
    "S4_Fish":         "S4 Fish",
    "S5_Gielis9D":     "S5 Gielis-9D",
    "Int_5Member":     "5-Member Integrated",
    "Int_All6":        "All-6 Union",
}

SHAPE_ID_COL = {
    0: COL["S0_Rect"],
    1: COL["S1_Ellipse"],
    2: COL["S2_Capsule"],
    3: COL["S3_Superellipse"],
    4: COL["S4_Fish"],
    5: COL["S5_Gielis9D"],
}

DEV_SHORT = {
    "circ_cloak": "Circ\nCloak",
    "circ_conc":  "Circ\nConc",
    "circ_rot":   "Circ\n60° Rot",
    "comp_cloak": "Comp\nCloak",
    "comp_conc":  "Comp\nConc",
    "comp_rot":   "Comp\n22.5° Rot",
}


def _apply_pub_rc():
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
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


# ==============================================================================
# figV39: 5-Member Independent 3D Exploration -> Simultaneous Integration
# ==============================================================================
def plot_figV39_3d_reachable_space(data, out_path):
    _apply_pub_rc()
    fig = plt.figure(figsize=(17.6, 11.4), dpi=220)
    gs = GridSpec(2, 3, figure=fig, left=0.052, right=0.975, top=0.905, bottom=0.075,
                  wspace=0.27, hspace=0.36)
    fig.suptitle(
        "Microscale 5-Member Independent Exploration & Head-to-Head Comparison → 5-Member Simultaneous Integration\n"
        "S1 Ellipse, S2 Capsule, S3 Superellipse, S4 Fish, S5 Gielis-9D vs. S0 Rectangle Baseline (Full-Tensor Fixed-Lattice Stokes, N=40)",
        fontsize=12.2, fontweight="bold", y=0.968,
    )

    g1 = data["g1_3d_manifold_and_synergy"]["regimes"]
    g2 = data["g2_envelopes_and_winner"]

    # --- (a) 3D SPD(2) Riemannian Volume across Reg I, Reg II, Strict Reg III ---
    ax_a = fig.add_subplot(gs[0, 0])
    keys_a = ["Paper_V2_Rect", "S0_Rect"] + FIVE_MEMBER_KEYS + ["Int_5Member", "Int_All6"]
    x = np.arange(len(keys_a))
    w = 0.26
    v1 = [g1["RegI"]["per_db"][k]["riemann_vol"] for k in keys_a]
    v2 = [g1["RegII"]["per_db"][k]["riemann_vol"] for k in keys_a]
    v3 = [g1["RegIII"]["per_db"][k]["riemann_vol"] for k in keys_a]

    ax_a.bar(x - w, v1, w, color="#AED6F1", ec="#2E86C1", lw=0.6, label="Reg I (Geometric, box≤0.95)")
    ax_a.bar(x,     v2, w, color="#5DADE2", ec="#1B4F72", lw=0.6, label="Reg II ($h_{\\mathrm{nom}}≥8$, $g≥8$ μm)")
    b3 = ax_a.bar(x + w, v3, w, color=[COL[k] for k in keys_a], ec="#111111", lw=0.65,
                  label="Reg III (Strict $h_{\\mathrm{eff}}≥8$, $g≥8$ μm)")
    for i, val in enumerate(v3):
        ax_a.text(x[i] + w, val + 1.4, f"{val:.1f}", ha="center", va="bottom",
                  fontsize=6.4, fontweight="bold", color="#1C2833", rotation=90)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([SHORT[k] for k in keys_a], fontsize=6.7)
    ax_a.set_ylabel("3D SPD(2) Riemannian Volume $V$ ($\\mathrm{tol}=0.12$)")
    ax_a.set_ylim(0, max(v1) * 1.24)
    ax_a.grid(axis="y", ls=":", alpha=0.45)
    ax_a.legend(loc="upper left", fontsize=6.8, frameon=True)
    ax_a.set_title("(a) 3D Reachable Volume: Individual Members vs. 5-Member Integration", pad=7)

    # --- (b) Strict Reg III Directional Envelope xi_max(psi; m=0) ---
    ax_b = fig.add_subplot(gs[0, 1])
    psi = np.asarray(g2["envelopes_m0"]["psi_45"])
    env3 = g2["envelopes_m0"]["regimes"]["RegIII"]
    ax_b.plot(psi, env3["Paper_V2_Rect"], ":", color=COL["Paper_V2_Rect"], lw=1.4, label="Paper V2 Rect")
    ax_b.plot(psi, env3["S0_Rect"], "--s", ms=3.0, color=COL["S0_Rect"], lw=1.4, label="S0 Rect (≥8 μm)")
    styles = {"S1_Ellipse": "-o", "S2_Capsule": "-^", "S3_Superellipse": "-v", "S4_Fish": "-d", "S5_Gielis9D": "-p"}
    for k in FIVE_MEMBER_KEYS:
        ax_b.plot(psi, env3[k], styles[k], ms=3.2, color=COL[k], lw=1.55, alpha=0.92, label=INLINE[k])
    ax_b.plot(psi, env3["Int_5Member"], "-", color=COL["Int_5Member"], lw=2.5, zorder=10,
              label="5-Member Integrated (Outer Hull)")
    ax_b.set_xlabel("Principal-axis orientation $\\psi$ (°)")
    ax_b.set_ylabel("Max reachable anisotropy $\\xi_{\\max}(\\psi)$ at $m=0$")
    ax_b.set_xlim(0, 45); ax_b.set_ylim(0.25, 2.25)
    ax_b.grid(True, ls=":", alpha=0.45)
    ax_b.legend(loc="upper right", fontsize=6.5, ncol=2, frameon=True)
    ax_b.set_title("(b) Strict ≥8 μm Directional Envelope $\\xi_{\\max}(\\psi)$ ($m=0$)", pad=7)

    # --- (c) Strict Reg III 60-deg Rotator Demand Line ---
    ax_c = fig.add_subplot(gs[0, 2])
    r3 = g2["rotator_60_line"]["regimes"]["RegIII"]
    ax_c.plot(psi, r3["Paper_V2_Rect"]["d_spd"], ":", color=COL["Paper_V2_Rect"], lw=1.4,
              label=f"Paper V2 (max {r3['Paper_V2_Rect']['max_d']:.3f})")
    ax_c.plot(psi, r3["S0_Rect"]["d_spd"], "--s", ms=2.8, color=COL["S0_Rect"], lw=1.4,
              label=f"S0 Rect (max {r3['S0_Rect']['max_d']:.3f})")
    for k in FIVE_MEMBER_KEYS:
        ax_c.plot(psi, r3[k]["d_spd"], styles[k], ms=3.0, color=COL[k], lw=1.5,
                  label=f"{INLINE[k]} ({r3[k]['max_d']:.3f} / {r3[k]['mean_d']:.3f})")
    ax_c.plot(psi, r3["Int_5Member"]["d_spd"], "-", color=COL["Int_5Member"], lw=2.5, zorder=10,
              label=f"5-Member Int ({r3['Int_5Member']['max_d']:.3f} / {r3['Int_5Member']['mean_d']:.3f})")
    ax_c.axvspan(15, 30, color="#FDEBD0", alpha=0.35, zorder=0)
    ax_c.text(22.5, 1.11, "15°–30°\nhard zone", ha="center", va="top", fontsize=6.8, color="#935116")
    ax_c.set_xlabel("Orientation $\\psi$ (°)")
    ax_c.set_ylabel("Min SPD error $d_{\\mathrm{SPD}}(\\xi^*, \\psi)$")
    ax_c.set_xlim(0, 45); ax_c.set_ylim(0.0, 1.15)
    ax_c.grid(True, ls=":", alpha=0.45)
    ax_c.legend(loc="upper left", fontsize=5.9, frameon=True, title="Member (max / mean $d$)", title_fontsize=6.0)
    ax_c.set_title("(c) Strict ≥8 μm 60° Rotator Demand Line ($\\xi^*=\\ln 3.611$)", pad=7)

    # --- (d) Strict Reg III 5-Member 2D Winner-Territory Map ---
    ax_d = fig.add_subplot(gs[1, 0])
    wm = g2["winner_map_reg3"]
    W_arr = np.asarray(wm["winner_id"], dtype=int)
    cmap5 = ListedColormap([COL[k] for k in FIVE_MEMBER_KEYS] + ["#DCE1E6"])
    ax_d.imshow(W_arr, origin="lower", aspect="auto",
                extent=[wm["psi_grid"][0], wm["psi_grid"][-1], wm["xi_grid"][0], wm["xi_grid"][-1]],
                cmap=cmap5, vmin=-0.5, vmax=5.5, interpolation="nearest")
    ax_d.plot(psi, env3["Int_5Member"], color="white", lw=1.8, ls="--")
    ax_d.set_xlabel("Orientation $\\psi$ (°)")
    ax_d.set_ylabel("Anisotropy $\\xi$ ($m=0$)")
    sh = wm["shares"]
    leg_d = [Patch(fc=COL[k], ec="#1C2833", lw=0.4, label=f"{INLINE[k]} ({sh[k]*100:.1f}%)")
             for k in FIVE_MEMBER_KEYS] + [Patch(fc="#DCE1E6", ec="#7F8C8D", lw=0.4, label=f"Tie ({sh['tie']*100:.1f}%)")]
    ax_d.legend(handles=leg_d, loc="upper right", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.92)
    ax_d.set_title("(d) 5-Member Winner Territory ($m=0$, Strict ≥8 μm)", pad=7)

    # --- (e) 6x6 Pairwise 3D IoU Matrix (Strict Reg III) ---
    ax_e = fig.add_subplot(gs[1, 1])
    iou = np.asarray(g1["RegIII"]["iou_6x6"])
    f6 = g1["RegIII"]["fam6_order"]
    im = ax_e.imshow(iou, cmap="YlGnBu", vmin=0.45, vmax=1.0)
    for i in range(6):
        for j in range(6):
            txt_c = "white" if iou[i, j] > 0.78 else "#1C2833"
            ax_e.text(j, i, f"{iou[i, j]:.2f}", ha="center", va="center",
                      fontsize=7.6, fontweight=("bold" if i == j else "normal"), color=txt_c)
    ax_e.set_xticks(range(6)); ax_e.set_yticks(range(6))
    ax_e.set_xticklabels([SHORT[k] for k in f6], fontsize=7.0)
    ax_e.set_yticklabels([INLINE[k] for k in f6], fontsize=7.2)
    ax_e.spines["top"].set_visible(True); ax_e.spines["right"].set_visible(True)
    cb = fig.colorbar(im, ax=ax_e, fraction=0.046, pad=0.03)
    cb.set_label("3D Jaccard IoU (Strict ≥8 μm)", fontsize=7.4)
    ax_e.set_title("(e) 6×6 Pairwise 3D Manifold Similarity (Complementarity Audit)", pad=7)

    # --- (f) Cumulative 1->5 Integration Synergy Curve + Exclusive Voxels ---
    ax_f = fig.add_subplot(gs[1, 2])
    gc3 = g1["RegIII"]["greedy_synergy_curve"]
    pc3 = g1["RegIII"]["progressive_s1_to_s5_curve"]
    gc1 = g1["RegI"]["greedy_synergy_curve"]
    steps = np.arange(1, 6)

    ax_f.plot(steps, [p["riemann_vol"] for p in gc1], "--o", color="#5DADE2", lw=1.6, ms=5.0,
              label="Reg I Greedy Integration ($V$)")
    ax_f.plot(steps, [p["riemann_vol"] for p in gc3], "-s", color=COL["Int_5Member"], lw=2.2, ms=5.8,
              label="Reg III Strict ≥8 μm Greedy ($V$)")
    ax_f.plot(steps, [p["riemann_vol"] for p in pc3], "-.^", color=COL["S2_Capsule"], lw=1.7, ms=5.0,
              label="Reg III Progressive S1→S5 ($V$)")
    for s, p in zip(steps, gc3):
        ax_f.annotate(f"+{INLINE[p['added_member']].split()[0]}\n{p['riemann_vol']:.1f}",
                      xy=(s, p["riemann_vol"]), xytext=(0, 8), textcoords="offset points",
                      ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#111827")
    ax_f.axhline(g1["RegIII"]["per_db"]["S0_Rect"]["riemann_vol"], color=COL["S0_Rect"], ls=":", lw=1.4,
                 label=f"S0 Rect Baseline ({g1['RegIII']['per_db']['S0_Rect']['riemann_vol']:.1f})")
    ax_f.set_xticks(steps)
    ax_f.set_xticklabels(["1 Mem", "2 Mem", "3 Mem", "4 Mem", "All 5\nIntegrated"], fontsize=7.4)
    ax_f.set_ylabel("Cumulative 3D Riemannian Volume $V$")
    ax_f.set_ylim(28, 175)
    ax_f.grid(True, ls=":", alpha=0.45)
    ax_f.legend(loc="lower right", fontsize=6.2, frameon=True)

    # Compact inset in clean upper sky showing unique/exclusive 3D voxels per member (Reg III)
    ins = ax_f.inset_axes([0.50, 0.67, 0.46, 0.28])
    excl = g1["RegIII"]["exclusive_5member"]
    ex_v = [excl[k]["n_unique_voxels"] for k in FIVE_MEMBER_KEYS]
    ins.bar(range(5), ex_v, color=[COL[k] for k in FIVE_MEMBER_KEYS], ec="#1C2833", lw=0.45)
    for i, ev in enumerate(ex_v):
        ins.text(i, ev + 1.5, str(ev), ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    ins.set_xticks(range(5))
    ins.set_xticklabels(["S1", "S2", "S3", "S4", "S5"], fontsize=6.3)
    ins.set_ylabel("Unique vox", fontsize=6.2)
    ins.set_ylim(0, max(ex_v + [10]) * 1.35)
    ins.set_title("Reg III Exclusive Voxels", fontsize=6.5, fontweight="bold", pad=2)
    ins.set_facecolor("#F8F9FA")
    ax_f.set_title("(f) Cumulative Synergy (1→5 Members) & Exclusive Voxels", pad=7)

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


# ==============================================================================
# figV40: All-6-Devices M20 Pore-Scale Stokes EM Ablation & 5-Member Integration
# ==============================================================================
def plot_figV40_all6_devices_em(data, out_path):
    _apply_pub_rc()
    fig = plt.figure(figsize=(17.6, 11.8), dpi=220)
    gs = GridSpec(2, 2, figure=fig, left=0.055, right=0.975, top=0.902, bottom=0.105,
                  wspace=0.22, hspace=0.35)
    fig.suptitle(
        "All-6-Devices Controlled Pore-Scale M20 (1000×1000) 2-Basis Omnidirectional Stokes EM Verification\n"
        "Single-Member Designs (S0, S1–S5 Alone) vs. 5-Member Simultaneous Integration (Strict h_eff ≥ 8.0 μm, g_min ≥ 8.0 μm, 0 Overlaps)",
        fontsize=12.0, fontweight="bold", y=0.968,
    )

    g5 = data["g5_all6_m20_em"]
    pm = g5["pure_micro_all6"]
    sm = g5["pure_micro_6dev_summary"]
    cd = g5["codesign_5member_vs_all6"]

    # --- (a) All 6 Devices Pure-Micro Controlled Combined Loss L (7 Bars per Device) ---
    ax_a = fig.add_subplot(gs[0, 0])
    x6 = np.arange(6)
    n_libs = len(ALL_COMPARE_KEYS)
    bw = 0.115
    for idx, lib_k in enumerate(ALL_COMPARE_KEYS):
        offs = (idx - 0.5 * (n_libs - 1)) * bw
        vals = [pm[dk][lib_k]["L_comb"] for dk in ALL_SIX_DEVICES]
        ax_a.bar(x6 + offs, vals, bw, color=COL[lib_k],
                 ec=("#000000" if lib_k == "Int_5Member" else "#2C3E50"),
                 lw=(0.95 if lib_k == "Int_5Member" else 0.45),
                 label=INLINE[lib_k])
    for i, dk in enumerate(ALL_SIX_DEVICES):
        l_int = pm[dk]["Int_5Member"]["L_comb"]
        ax_a.text(x6[i] + 0.5 * (n_libs - 1) * bw, l_int + 0.005, f"{l_int:.3f}",
                  ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#111827", rotation=90)
    ax_a.set_xticks(x6)
    ax_a.set_xticklabels([DEV_SHORT[dk] for dk in ALL_SIX_DEVICES], fontsize=7.6)
    ax_a.set_ylabel("Combined Omnidirectional Loss $L = \\sqrt{E_{\\mathrm{worst}}^2 + J_{\\mathrm{core}}^2}$")
    ax_a.set_ylim(0, max(pm[dk][k]["L_comb"] for dk in ALL_SIX_DEVICES for k in ALL_COMPARE_KEYS) * 1.22)
    ax_a.grid(axis="y", ls=":", alpha=0.45)
    ax_a.legend(loc="upper right", ncol=2, fontsize=6.8, frameon=True)
    ax_a.set_title("(a) Controlled Pure-Microstructure M20 Loss $L$ (Identical Map, Strict ≥8 μm)", pad=7)

    # --- (b) 6-Device Mean Ranking: Unit d_SPD vs. M20 Combined Loss L & External E ---
    ax_b = fig.add_subplot(gs[0, 1])
    x7 = np.arange(len(ALL_COMPARE_KEYS))
    mL = [sm[k]["mean_L"] for k in ALL_COMPARE_KEYS]
    mE = [sm[k]["mean_E"] for k in ALL_COMPARE_KEYS]
    mD = [sm[k]["mean_avg_spd"] for k in ALL_COMPARE_KEYS]
    bw2 = 0.27
    ax_b.bar(x7 - bw2, mD, bw2, color="#D5D8DC", ec="#566573", lw=0.6, label="6-Dev Mean Unit $d_{\\mathrm{SPD}}$")
    ax_b.bar(x7,       mL, bw2, color=[COL[k] for k in ALL_COMPARE_KEYS], ec="#111111", lw=0.75,
             label="6-Dev Mean M20 Combined Loss $L$")
    ax_b.bar(x7 + bw2, mE, bw2, color="#85C1E9", ec="#1F618D", lw=0.6, label="6-Dev Mean M20 $E_{\\mathrm{worst}}$")
    for i, (lv, dv) in enumerate(zip(mL, mD)):
        ax_b.text(x7[i], lv + 0.004, f"{lv:.4f}", ha="center", va="bottom",
                  fontsize=6.8, fontweight="bold", color="#111827", rotation=90)
        ax_b.text(x7[i] - bw2, dv + 0.004, f"{dv:.3f}", ha="center", va="bottom",
                  fontsize=6.4, color="#566573", rotation=90)
    ax_b.set_xticks(x7)
    ax_b.set_xticklabels([SHORT[k] for k in ALL_COMPARE_KEYS], fontsize=7.4)
    ax_b.set_ylabel("6-Device Mean Error Metric")
    ax_b.set_ylim(0, max(mD + mL) * 1.28)
    ax_b.grid(axis="y", ls=":", alpha=0.45)
    ax_b.legend(loc="upper right", fontsize=7.0, frameon=True)
    ax_b.set_title("(b) 6-Device Mean Scorecard: Each Single Member vs. 5-Member Integration", pad=7)

    # --- (c) Organic 5-Member Adoption Share inside Int_5Member Across All 6 Devices ---
    ax_c = fig.add_subplot(gs[1, 0])
    y6 = np.arange(6)
    left = np.zeros(6)
    s_names = ["Ellipse", "Capsule", "Superellipse", "Fish", "Gielis"]
    s_keys  = FIVE_MEMBER_KEYS
    for sn, sk in zip(s_names, s_keys):
        fracs = []
        for dk in ALL_SIX_DEVICES:
            sc = pm[dk]["Int_5Member"]["shape_counts"]
            tot = max(sum(sc.values()), 1)
            fracs.append(sc.get(sn, 0) / tot * 100.0)
        fracs = np.asarray(fracs)
        ax_c.barh(y6, fracs, left=left, height=0.62, color=COL[sk], ec="white", lw=0.6, label=INLINE[sk])
        for yi, (lf, fv) in enumerate(zip(left, fracs)):
            if fv >= 7.5:
                txt_c = "#1C2833" if sk == "S4_Fish" else "white"
                ax_c.text(lf + 0.5 * fv, yi, f"{fv:.0f}%", ha="center", va="center",
                          fontsize=7.2, fontweight="bold", color=txt_c)
        left += fracs
    ax_c.set_yticks(y6)
    ax_c.set_yticklabels([DEV_SHORT[dk].replace("\n", " ") for dk in ALL_SIX_DEVICES], fontsize=7.8)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 100)
    ax_c.set_xlabel("Organic Shell Unit Share inside 5-Member Integrated Devices (%)")
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=5, fontsize=6.8, frameon=True)
    ax_c.set_title("(c) All 5 Super-Shape Members Are Simultaneously Recruited in Every Device", pad=7)

    # --- (d) End-to-End Full Co-Design System Check: Paper vs Pure 5-Member Int (0% Rect) vs All-6 ---
    ax_d = fig.add_subplot(gs[1, 1])
    lp = [cd[dk]["Paper_Original_L"] for dk in ALL_SIX_DEVICES]
    l_micro5 = [pm[dk]["Int_5Member"]["L_comb"] for dk in ALL_SIX_DEVICES]
    l_cd5 = [cd[dk]["Int_5Member_CoDesign"]["L_comb"] for dk in ALL_SIX_DEVICES]
    l_cd6 = [cd[dk]["Int_All6_DenseS2S3_CoDesign"]["L_comb"] for dk in ALL_SIX_DEVICES]
    bw3 = 0.20
    ax_d.bar(x6 - 1.5*bw3, lp,       bw3, color="#C0392B", label="Original Paper (Gen 0, Rect)")
    ax_d.bar(x6 - 0.5*bw3, l_micro5, bw3, color="#009E73", label="5-Member Int (Pure Micro, 0% Rect)")
    ax_d.bar(x6 + 0.5*bw3, l_cd5,    bw3, color="#111827", label="5-Member Int + Co-Design (0% Rect)")
    ax_d.bar(x6 + 1.5*bw3, l_cd6,    bw3, color="#005F99", label="All-6 Union (Dense S2+S3) + Co-Design")
    for i, dk in enumerate(ALL_SIX_DEVICES):
        red = cd[dk]["Int_5Member_L_reduction_vs_Paper_pct"]
        ax_d.text(x6[i], lp[i] + 0.012, f"-{red:.1f}%", ha="center", va="bottom",
                  fontsize=7.6, fontweight="bold", color="#111827")
        ax_d.text(x6[i] + 0.5*bw3, l_cd5[i] + 0.008, f"{l_cd5[i]:.3f}", ha="center", va="bottom",
                  fontsize=6.4, fontweight="bold", color="#111827", rotation=90)
    ax_d.set_xticks(x6)
    ax_d.set_xticklabels([DEV_SHORT[dk] for dk in ALL_SIX_DEVICES], fontsize=7.6)
    ax_d.set_ylabel("M20 Combined Omnidirectional Loss $L$")
    ax_d.set_ylim(0, max(lp) * 1.18)
    ax_d.grid(axis="y", ls=":", alpha=0.45)
    ax_d.legend(loc="upper right", fontsize=6.9, frameon=True)
    ax_d.set_title("(d) Full-System Co-Design: Pure 5-Member Integration (0% Rect) vs. Paper", pad=7)

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


# ==============================================================================
# figV41: Direct 2x6 Visual CAD Comparison (S1..S5 Alone vs. 5-Member Integrated)
# ==============================================================================
def _draw_zoom_patch(ax, dk, sid_arr, prm_arr, sh_arr, XC, YC, x_lim, y_lim):
    ax.set_facecolor("#EBF1F6")
    pitch = UNIT_SIZE_MM
    x0, x1 = x_lim; y0, y1 = y_lim; pad = 0.09
    bg_polys = []
    by_s = {k: [] for k in range(6)}
    for i in range(N_UNITS):
        cx = float(XC[i, 0])
        if cx < x0 - pad or cx > x1 + pad:
            continue
        for j in range(N_UNITS):
            cy = float(YC[i, j])
            if cy < y0 - pad or cy > y1 + pad:
                continue
            sid = int(sid_arr[i, j])
            pv = prm_arr[i, j]
            pl = shape_local_polygon(sid, pv, n_pts=(4 if sid == 0 else 56)) * pitch
            th = float(pv[2]); c, s = np.cos(th), np.sin(th)
            pts = np.column_stack([cx + pl[:, 0]*c - pl[:, 1]*s, cy + pl[:, 0]*s + pl[:, 1]*c])
            poly = MplPolygon(pts, closed=True)
            if sh_arr[i, j]:
                by_s[sid].append(poly)
            else:
                bg_polys.append(poly)
    if bg_polys:
        ax.add_collection(PatchCollection(bg_polys, facecolor="#C5D2DF", edgecolor="#8A9FB2", lw=0.25, zorder=2))
    for k in range(6):
        if by_s[k]:
            ax.add_collection(PatchCollection(by_s[k], facecolor=SHAPE_ID_COL[k], edgecolor="#1B2631", lw=0.45, zorder=3))
    _plot_shape_curves(ax, dk, color="#1B2631", lw=0.85, ls="--")
    # 200 um scale bar
    W = x1 - x0; H = y1 - y0
    bx, by = x1 - 0.04*W - 0.25, y0 + 0.04*H
    ax.add_patch(Rectangle((bx, by), 0.25, 0.095*H, fc="white", ec="#AAB7B8", lw=0.45, alpha=0.90, zorder=15))
    ax.plot([bx + 0.025, bx + 0.225], [by + 0.028*H, by + 0.028*H], color="#111111", lw=1.6, zorder=16)
    ax.text(bx + 0.125, by + 0.045*H, "200 μm", ha="center", va="bottom", fontsize=5.8, fontweight="bold", zorder=16)
    ax.set_xlim(x_lim); ax.set_ylim(y_lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)


def plot_figV41_microstructure_showcase(data, showcase_npz_path, out_path):
    _apply_pub_rc()
    npz = dict(np.load(showcase_npz_path))
    XC, YC = unit_centroids_mm(N_UNITS)
    pm = data["g5_all6_m20_em"]["pure_micro_all6"]

    fig = plt.figure(figsize=(18.0, 7.6), dpi=220)
    gs = GridSpec(2, 6, figure=fig, left=0.042, right=0.985, top=0.865, bottom=0.095,
                  wspace=0.09, hspace=0.22)
    fig.suptitle(
        "Direct Visual Microstructure Progression: Each Single Super-Shape Member (S1–S5) vs. 5-Member Simultaneous Integration\n"
        "5× Zoomed 800×800 μm Shell Layouts (Identical Min-Distortion Target, Strict h_eff ≥ 8.0 μm, g_min ≥ 8.0 μm, 0 Overlaps)",
        fontsize=11.6, fontweight="bold", y=0.962,
    )

    cols = FIVE_MEMBER_KEYS + ["Int_5Member"]
    rows = [
        ("circ_rot",   "Circular 60° Rotator", (0.32, 1.12), (0.32, 1.12)),
        ("comp_cloak", "Complex Cloak",        (0.32, 1.12), (0.16, 0.96)),
    ]

    for r, (dk, rname, xl, yl) in enumerate(rows):
        for c_i, lib_k in enumerate(cols):
            ax = fig.add_subplot(gs[r, c_i])
            _draw_zoom_patch(
                ax, dk,
                npz[f"{dk}_{lib_k}_sid"], npz[f"{dk}_{lib_k}_prm"], npz[f"{dk}_{lib_k}_sh"],
                XC, YC, xl, yl,
            )
            ev = pm[dk][lib_k]
            ec = "#111827" if lib_k == "Int_5Member" else COL[lib_k]
            lw = 1.6 if lib_k == "Int_5Member" else 0.95
            for spn in ax.spines.values():
                spn.set_edgecolor(ec); spn.set_linewidth(lw)

            if r == 0:
                ax.set_title(INLINE[lib_k], fontsize=8.8, fontweight="bold",
                             color=ec, pad=6)
            if c_i == 0:
                ax.set_ylabel(rname, fontsize=9.0, fontweight="bold", labelpad=6, color="#1C2833")

            if "rot" in dk:
                btxt = f"$L$={ev['L_comb']:.3f} | rot={ev['polar_rot_deg']:+.1f}°\n$d_{{\\mathrm{{SPD}}}}$={ev['avg_spd']:.3f}, $g$={ev['min_clearance_um']:.1f} μm"
            else:
                btxt = f"$L$={ev['L_comb']:.3f} | gain={ev['polar_iso_gain']:.3f}\n$d_{{\\mathrm{{SPD}}}}$={ev['avg_spd']:.3f}, $g$={ev['min_clearance_um']:.1f} μm"
            ax.text(0.50, -0.04, btxt, transform=ax.transAxes, ha="center", va="top",
                    fontsize=6.8, fontweight=("bold" if lib_k == "Int_5Member" else "normal"),
                    color=("#111827" if lib_k == "Int_5Member" else "#2C3E50"))

    handles = [Patch(fc="#C5D2DF", ec="#8A9FB2", lw=0.5, label="Background Square (44.8 μm)")] + [
        Patch(fc=COL[k], ec="#1B2631", lw=0.5, label=INLINE[k]) for k in FIVE_MEMBER_KEYS
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.51, 0.008),
               ncol=6, frameon=True, fontsize=7.6, edgecolor="#BDC3C7")

    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def generate_all_five_member_figures(data, showcase_npz_path, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    p39 = os.path.join(fig_dir, "figV39_five_member_3d_reachable_space.png")
    p40 = os.path.join(fig_dir, "figV40_five_member_all6_devices_em.png")
    p41 = os.path.join(fig_dir, "figV41_five_member_microstructure_showcase.png")
    plot_figV39_3d_reachable_space(data, p39)
    plot_figV40_all6_devices_em(data, p40)
    plot_figV41_microstructure_showcase(data, showcase_npz_path, p41)
    return p39, p40, p41
