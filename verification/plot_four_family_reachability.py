"""Publication-grade figure generator for the 4-Family Reachable-Space Comparison:
Original Paper Rectangle vs. S1 Ellipse vs. S4 Fish vs. S5 Gielis (figV25, figV26, figV27)."""

import os
import numpy as np
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch
from matplotlib.colors import ListedColormap

from .study_v6_tomas_micro import shape_local_polygon, shape_world_polygon, XI_STAR_ROT60
from .study_ellipse_reachability import (
    build_paper50_apparent_arrays,
    filter_unified_db,
    tensor_to_spd_coords,
)
from .study_four_family_reachability import GIELIS_ARCHETYPES, filter_gielis_non_superelliptic

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.4,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.6,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 7.6,
    "figure.dpi": 240,
    "savefig.dpi": 240,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})

FAM_COLORS = {
    "Paper50": "#94a3b8",
    "V2Rect":  "#60a5fa",
    "V3Rect":  "#1d4ed8",
    "Ellipse": "#ea580c",
    "Fish":    "#0d9488",
    "Gielis":  "#7c3aed",
    "NonSE":   "#c026d3",
}

DEV_LABELS = {
    "circ_cloak": "Circ\nCloak",
    "circ_conc":  "Circ\nConc",
    "circ_rot":   "Circ\nRot",
    "comp_cloak": "Comp\nCloak",
    "comp_conc":  "Comp\nConc",
    "comp_rot":   "Comp\nRot",
}


def _clean_xy(xs, ys):
    ax, ay = [], []
    for x, y in zip(xs, ys):
        if y is not None and np.isfinite(y):
            ax.append(float(x)); ay.append(float(y))
    return np.array(ax), np.array(ay)


# ==============================================================================
# Fig V25: 4-Family 0-deg Plane, All-Angle (m, xi), 3D Volumes & Multi-m Envelopes
# ==============================================================================
def plot_figV25_four_family_3d_space(res, out_path):
    f1 = res["f1_3d_space"]
    f2 = res["f2_directional"]

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 11.4))
    fig.subplots_adjust(hspace=0.33, wspace=0.25, left=0.062, right=0.972, top=0.925, bottom=0.07)
    fig.suptitle(
        "Four-Family Full 3D SPD(2) Reachable Space: Paper Rectangle vs. S1 Ellipse vs. S4 Fish vs. S5 Gielis",
        fontsize=12.8, fontweight="bold", y=0.972,
    )

    # --- (a) 0-deg Principal-Value Plane (Convex Hulls from cached DBs) ---
    ax = axes[0, 0]
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p50_path  = os.path.join(root_dir, "reproduction", "data", "stokes_database_50x50.npz")
    ell_path  = os.path.join(root_dir, "verification", "data", "stokes_full_tensor_ellipse_dense_N40.npz")
    fish_path = os.path.join(root_dir, "verification", "data", "stokes_full_tensor_s4_fish_dense_N40.npz")
    giel_path = os.path.join(root_dir, "verification", "data", "stokes_full_tensor_s5_gielis_dense_N40.npz")

    def plot_hull(l1, l2, col, lbl, alp, ls, lw, zo=2):
        x = np.log10(np.minimum(l1, l2))
        y = np.log10(np.maximum(l1, l2))
        pts = np.column_stack([x, y])
        hull = ConvexHull(pts)
        hv = np.append(hull.vertices, hull.vertices[0])
        if alp > 0:
            ax.fill(pts[hv, 0], pts[hv, 1], color=col, alpha=alp, zorder=zo)
        ax.plot(pts[hv, 0], pts[hv, 1], color=col, ls=ls, lw=lw, label=lbl, zorder=zo + 1)

    p50_f1, p50_f2 = build_paper50_apparent_arrays(p50_path, matched_range_only=False)
    p50_m1, p50_m2 = build_paper50_apparent_arrays(p50_path, matched_range_only=True)
    ell_d  = filter_unified_db(dict(np.load(ell_path)),  theta_zero_only=True, w_min=0.06, h_min=0.06, w_max=0.94, max_box_ceil=0.95)
    fish_d = filter_unified_db(dict(np.load(fish_path)), theta_zero_only=True, w_min=0.06, h_min=0.06, w_max=0.94, max_box_ceil=0.95)
    giel_raw = dict(np.load(giel_path))
    giel_d = filter_unified_db(giel_raw, theta_zero_only=True, w_min=0.06, h_min=0.06, w_max=0.94, max_box_ceil=0.95)
    gnse_d = filter_unified_db(filter_gielis_non_superelliptic(giel_raw), theta_zero_only=True, w_min=0.06, h_min=0.06, w_max=0.94, max_box_ceil=0.95)

    plot_hull(p50_f1, p50_f2, FAM_COLORS["Paper50"], "Paper 50x50 0° [0.02, 0.98]", 0.16, ":",  1.4, zo=1)
    plot_hull(p50_m1, p50_m2, FAM_COLORS["V3Rect"],  "Paper Rect 0° [0.06, 0.94]",  0.14, "-",  2.0, zo=2)
    plot_hull(*tensor_to_spd_coords(giel_d["Kxx"], giel_d["Kxy"], giel_d["Kyy"])[:2],
              FAM_COLORS["Gielis"],  "S5 Gielis 0° [0.06, 0.94]",   0.14, "-",  2.2, zo=3)
    plot_hull(*tensor_to_spd_coords(gnse_d["Kxx"], gnse_d["Kxy"], gnse_d["Kyy"])[:2],
              FAM_COLORS["NonSE"],   "S5 Non-SE Gielis 0°",         0.00, "-.", 1.5, zo=4)
    plot_hull(*tensor_to_spd_coords(ell_d["Kxx"], ell_d["Kxy"], ell_d["Kyy"])[:2],
              FAM_COLORS["Ellipse"], "S1 Ellipse 0° [0.06, 0.94]",  0.14, "--", 1.9, zo=5)
    plot_hull(*tensor_to_spd_coords(fish_d["Kxx"], fish_d["Kxy"], fish_d["Kyy"])[:2],
              FAM_COLORS["Fish"],    "S4 Fish 0° [0.06, 0.94]",     0.14, "-",  1.9, zo=6)

    xx = np.linspace(-2.8, 1.5, 100)
    ax.plot(xx, xx, color="#475569", lw=1.0, ls="-.", alpha=0.65, label=r"Isotropic ($\lambda_1=\lambda_2$)")
    ax.plot(xx, -xx, color="#16a34a", lw=1.4, ls="--", alpha=0.85, label=r"$\det(K/K_0)=1$ ($m=0$)")
    # Target clouds from prev_ell_json
    all_l1, all_l2 = res["target_cloud_summary"]["log10_l1"], res["target_cloud_summary"]["log10_l2"]
    ax.scatter(all_l2, all_l1, s=10, c="#0f172a", alpha=0.48, zorder=8, label="6 Paper Devices Target Cloud")

    ax.set_xlim(-2.75, 1.45)
    ax.set_ylim(-2.45, 1.55)
    ax.set_xlabel(r"$\log_{10}(\lambda_{\min}/K_0)$")
    ax.set_ylabel(r"$\log_{10}(\lambda_{\max}/K_0)$")
    ax.set_title("(a) 0° Principal-Value Reachable Plane Across All 4 Families")
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.0)

    # --- (b) All-Angle Guaranteed (m, xi) Boundary Envelopes (max_psi d_SPD <= 0.12) ---
    ax = axes[0, 1]
    mx = f1["mx_all_angle"]
    mg = np.array(mx["m_grid"], dtype=float)
    xg = np.array(mx["xi_grid"], dtype=float)
    tol = 0.12
    specs_b = [
        ("Paper_V2_Rect",   "Paper V2 Rect (w,h≤0.94)", FAM_COLORS["V2Rect"],  "--", 1.8),
        ("Ext_V3_Rect",     "Ext V3 Rect (Reg I)",      FAM_COLORS["V3Rect"],  "-",  2.1),
        ("S1_Ellipse",      "S1 Ellipse (Reg I)",       FAM_COLORS["Ellipse"], "-",  2.1),
        ("S4_Fish",         "S4 Fish (Reg I)",          FAM_COLORS["Fish"],    "-",  2.1),
        ("S5_Gielis",       "S5 Gielis Full (Reg I)",   FAM_COLORS["Gielis"],  "-",  2.5),
        ("S5_Gielis_NonSE", "S5 Non-SE Gielis (Reg I)", FAM_COLORS["NonSE"],   "-.", 1.6),
    ]
    # Plot crisp upper envelope xi_max_all_angle(m) for each family (cleanest, zero noisy contour clutter!)
    for k, lbl, col, ls, lw in specs_b:
        arr = np.array(mx[k], dtype=float)  # shape (n_m, n_xi)
        ok = arr <= tol
        m_v, x_v = [], []
        for i_m in range(len(mg)):
            js = np.where(ok[i_m])[0]
            if len(js) > 0:
                m_v.append(mg[i_m])
                x_v.append(xg[js[-1]])
        ax.plot(m_v, x_v, color=col, ls=ls, lw=lw, marker="o", ms=3.0 if lw >= 2.0 else 0, label=lbl)
        if k == "S5_Gielis":
            ax.fill_between(m_v, 0.0, x_v, color=col, alpha=0.10)

    ax.axvline(0.0, color="#16a34a", ls=":", lw=1.2)
    ax.axhline(XI_STAR_ROT60, color="#dc2626", ls=":", lw=1.2, label=r"$\xi^*=1.284$ (60° Rotator)")

    # Mini gallery inset of S4 Fish & key S5 Gielis archetypes in upper-left empty area!
    inset = ax.inset_axes([0.03, 0.56, 0.44, 0.40])
    inset.set_facecolor("#ffffff")
    inset.patch.set_alpha(0.94)
    gallery = [
        ("Rect",     0, [0.85, 0.36, 0, 0,0,0,0,0,0], FAM_COLORS["V3Rect"]),
        ("Ell",      1, [0.85, 0.36, 0, 0,0,0,0,0,0], FAM_COLORS["Ellipse"]),
        ("Fish",     4, [0.85, 0.36, 0, 0.45,0,0,0,0,0], FAM_COLORS["Fish"]),
        ("G:Dia",    5, [0.85, 0.36, 0, *GIELIS_ARCHETYPES[0][3]], FAM_COLORS["NonSE"]),
        ("G:Sqrc",   5, [0.85, 0.36, 0, *GIELIS_ARCHETYPES[3][3]], FAM_COLORS["Gielis"]),
        ("G:Dogb",   5, [0.85, 0.38, 0, *GIELIS_ARCHETYPES[6][3]], FAM_COLORS["NonSE"]),
        ("G:m2Ov",   5, [0.85, 0.36, 0, *GIELIS_ARCHETYPES[7][3]], FAM_COLORS["NonSE"]),
        ("G:n=8",    5, [0.85, 0.36, 0, *GIELIS_ARCHETYPES[4][3]], FAM_COLORS["Gielis"]),
    ]
    for gi, (gn, gsid, gpv, gcol) in enumerate(gallery):
        row, col_g = gi // 4, gi % 4
        cx_g, cy_g = col_g * 1.15 + 0.55, (1 - row) * 1.05 + 0.50
        pl = shape_local_polygon(gsid, gpv, n_pts=64)
        inset.add_patch(Polygon(pl + np.array([cx_g, cy_g])[None, :], closed=True,
                                facecolor=gcol, edgecolor="#0f172a", lw=0.6, alpha=0.85))
        inset.text(cx_g, cy_g - 0.36, gn, ha="center", va="top", fontsize=6.0, fontweight="bold")
    inset.set_xlim(0.0, 4.65); inset.set_ylim(-0.05, 2.0)
    inset.set_xticks([]); inset.set_yticks([]); inset.grid(False)
    inset.set_title("Microstructure Morphospace", fontsize=7.2, fontweight="bold", pad=2)

    ax.set_xlim(-3.0, 2.0)
    ax.set_ylim(0.0, 1.55)
    ax.set_xlabel(r"Log-Scale $m = \frac{1}{2}\ln\det(K/K_0)$")
    ax.set_ylabel(r"All-Angle Guaranteed $\xi_{\max}(m)$ ($d_{\mathrm{SPD}}\leq 0.12$)")
    ax.set_title(r"(b) All-Angle Guaranteed $(m, \xi)$ Reachability Frontier ($\forall\psi\in[0^\circ,45^\circ]$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.0)

    # --- (c) Full 3D (m, xi, psi) Coverage & Riemannian Volume Across Reg I / II / III ---
    ax = axes[1, 0]
    v3d = f1["volume_3d_tol012"]["per_db"]
    u4  = f1["volume_3d_tol012"]["unique_4way"]
    n_tot = f1["volume_3d_tol012"]["n_grid_total"]

    bars_order = [
        ("Paper_V2_Rect",   "V2 Rect\n(Paper)"),
        ("Ext_V3_Rect",     "V3 Rect\n(Reg I)"),
        ("S1_Ellipse",      "S1 Ell\n(Reg I)"),
        ("S4_Fish",         "S4 Fish\n(Reg I)"),
        ("S5_Gielis",       "S5 Gielis\n(Reg I)"),
        ("S5_Gielis_NonSE", "S5 NonSE\n(Reg I)"),
        ("Rect_RegII",      "Rect\n8µm II"),
        ("Ell_RegII",       "Ell\n8µm II"),
        ("Fish_RegII",      "Fish\n8µm II"),
        ("Gielis_RegII",    "Gielis\n8µm II"),
        ("Ell_RegIII",      "Ell\n8µm III"),
        ("Fish_RegIII",     "Fish\n8µm III"),
        ("Gielis_RegIII",   "Gielis\n8µm III"),
    ]
    xp = np.arange(len(bars_order))
    p_ax = np.array([v3d[k]["psi_ax"] for k, _ in bars_order]) / n_tot * 100.0
    p_ob = np.array([v3d[k]["psi_ob"] for k, _ in bars_order]) / n_tot * 100.0
    p_dg = np.array([v3d[k]["psi_dg"] for k, _ in bars_order]) / n_tot * 100.0
    tot  = p_ax + p_ob + p_dg

    wb = 0.68
    ax.bar(xp, p_ax, wb, color="#3b82f6", alpha=0.88, label="Axial (0°–15°)")
    ax.bar(xp, p_ob, wb, bottom=p_ax, color="#f59e0b", alpha=0.90, label="Oblique (15°–30°)")
    ax.bar(xp, p_dg, wb, bottom=p_ax + p_ob, color="#10b981", alpha=0.88, label="Diagonal (30°–45°)")
    for xi_p, tp, (k, _) in zip(xp, tot, bars_order):
        rv = v3d[k]["riemann_vol"]
        ax.text(xi_p, tp + 0.55, f"{tp:.1f}%\n({rv:.0f})", ha="center", va="bottom", fontsize=6.1, fontweight="bold")

    # Group dividers
    ax.axvline(5.5, color="#475569", ls=":", lw=1.0)
    ax.axvline(9.5, color="#475569", ls=":", lw=1.0)

    u_box = (
        f"4-Family Union (Reg I, tol=0.12): {u4['union_4fam_frac']*100:.1f}% (V={u4['union_4fam_riem_vol']:.1f})\n"
        f"• Unique-only voxels: Rect={u4['only_Rect']}, Ell={u4['only_Ellipse']}, Fish={u4['only_Fish']}, Gielis={u4['only_Gielis']}\n"
        f"• Gielis beyond (Rect∪Ell): +{u4['gielis_beyond_rect_union_ell']} vox (Non-SE: +{u4['gielis_nonse_beyond_rect_union_ell']}) | Fish beyond: +{u4['fish_beyond_rect_union_ell']}"
    )
    ax.text(0.985, 0.97, u_box, transform=ax.transAxes, ha="right", va="top", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#faf5ff", edgecolor="#7c3aed", alpha=0.94))

    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in bars_order], fontsize=6.8)
    ax.set_ylim(0, max(tot) * 1.46)
    ax.set_ylabel("3D $(m,\\xi,\\psi)$ Grid Coverage (%) & Riem. Vol. (V)")
    ax.set_title("(c) Full 3D SPD(2) Coverage Across Reg I / Reg II (h≥8 µm) / Reg III (h_eff≥8 µm)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8, ncol=1)

    # --- (d) Multi-Scale Directional Envelopes xi_max(psi; m0) for m0 in {-1.0, 0.0, +1.0} ---
    ax = axes[1, 1]
    psi = np.array(f2["env_m0"]["psi_deg"], dtype=float)
    mm = f2["multi_m"]
    fam_styles = [
        ("Ext_V3_Rect", "V3 Rect",   FAM_COLORS["V3Rect"],  "--", 1.5),
        ("S1_Ellipse",  "S1 Ell",    FAM_COLORS["Ellipse"], "-.", 1.7),
        ("S4_Fish",     "S4 Fish",   FAM_COLORS["Fish"],    ":",  1.9),
        ("S5_Gielis",   "S5 Gielis", FAM_COLORS["Gielis"],  "-",  2.3),
    ]
    # Plot m=-1.0 (bottom), m=0.0 (mid/high), m=+1.0 (flat) with markers differentiating m0!
    m_specs = [("m_-1.0", "m=-1.0", "v"), ("m_+0.0", "m=0.0", "o"), ("m_+1.0", "m=+1.0", "s")]
    for fk, flbl, fcol, fls, flw in fam_styles:
        for mk, mlbl, mmk in m_specs:
            x, y = _clean_xy(psi, mm[mk][fk])
            lbl = f"{flbl} ({mlbl})" if mk == "m_+0.0" else None
            ax.plot(x, y, color=fcol, ls=fls, lw=flw, marker=mmk, ms=3.2, markevery=2,
                    alpha=0.92 if mk == "m_+0.0" else 0.72, label=lbl)
    # Add marker legend entries for m0
    for _, mlbl, mmk in m_specs:
        ax.plot([], [], color="#334155", ls="none", marker=mmk, ms=4.5, label=f"Scale {mlbl}")

    ax.set_xlim(0, 45)
    ax.set_ylim(0.0, 2.20)
    ax.set_xlabel(r"Principal-Axis Orientation $\psi$ (deg)")
    ax.set_ylabel(r"Max Realizable Log-Anisotropy $\xi_{\max}(\psi; m_0)$")
    ax.set_title("(d) Multi-Scale Directional Envelopes (4 Families at $m_0=-1, 0, +1$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 0.985), ncol=2, frameon=True, framealpha=0.93, fontsize=7.0)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# Fig V26: m=0 Envelopes, 4-Family Winner Map, 60-deg Line & N=64 Coupling
# ==============================================================================
def plot_figV26_envelopes_and_coupling(res, out_path):
    f2 = res["f2_directional"]
    f3 = res["f3_rotation_coupling"]
    f5 = res["f5_mesh_convergence"]

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 11.4))
    fig.subplots_adjust(hspace=0.33, wspace=0.25, left=0.062, right=0.972, top=0.925, bottom=0.07)
    fig.suptitle(
        "Four-Family Directional Reachability, Territory Winner Map, 60° Rotator Line & Rotation Coupling",
        fontsize=12.8, fontweight="bold", y=0.972,
    )

    # --- (a) Complete m=0 Directional Envelopes + N=150 confirmed markers ---
    ax = axes[0, 0]
    env0 = f2["env_m0"]
    psi = np.array(env0["psi_deg"], dtype=float)
    ax.axhline(env0["Paper50_M94_Apparent_const"], color="#64748b", ls=":", lw=1.4,
               label=f"Paper 50x50 Apparent ({env0['Paper50_M94_Apparent_const']:.2f})")
    specs_a = [
        ("Paper_V2_Rect",   "Paper V2 Rect (w,h≤0.94)", FAM_COLORS["V2Rect"],  "--", 1.6, None),
        ("Ext_V3_Rect",     "Ext V3 Rect (Reg I)",      FAM_COLORS["V3Rect"],  "-",  2.0, "s"),
        ("S1_Ellipse",      "S1 Ellipse (Reg I)",       FAM_COLORS["Ellipse"], "-",  2.0, "o"),
        ("S4_Fish",         "S4 Fish (Reg I)",          FAM_COLORS["Fish"],    "-",  2.0, "^"),
        ("S5_Gielis",       "S5 Gielis Full (Reg I)",   FAM_COLORS["Gielis"],  "-",  2.4, "D"),
        ("S5_Gielis_NonSE", "S5 Non-SE Gielis (Reg I)", FAM_COLORS["NonSE"],   "-.", 1.5, None),
        ("Gielis_RegII",    "S5 Gielis 8 µm (Reg II)",  "#4c1d95",             "--", 1.7, None),
        ("Fish_RegIII",     "S4 Fish 8 µm (Reg III)",   "#115e59",             ":",  1.7, None),
    ]
    for k, lbl, col, ls, lw, mk in specs_a:
        x, y = _clean_xy(psi, env0[k])
        ax.plot(x, y, color=col, ls=ls, lw=lw, marker=mk, ms=3.2 if mk else 0, markevery=2, label=lbl)
    ax.axhline(XI_STAR_ROT60, color="#dc2626", ls="--", lw=1.3, label=r"60° Rotator $\xi^*=1.284$")

    # Overlay N=150 confirmed 45-deg champions
    n150_fg = {r["label"]: r for r in f5["fish_and_gielis_records"]}
    for lab, mk, col in [("maxxi_45deg_S4_Fish", "^", FAM_COLORS["Fish"]),
                         ("maxxi_45deg_S5_Gielis", "D", FAM_COLORS["Gielis"])]:
        if lab in n150_fg:
            r150 = n150_fg[lab]["by_N"]["N150"]
            ap = min(abs(r150["psi_deg"]), 90.0 - abs(r150["psi_deg"]))
            ax.scatter([ap], [r150["xi"]], s=55, marker=mk, facecolor="none", edgecolor=col, lw=1.8, zorder=8)
    ax.scatter([], [], s=48, marker="D", facecolor="none", edgecolor="#0f172a", lw=1.5, label="N=150 PARDISO confirmed")

    ax.set_xlim(-0.8, 45.8)
    ax.set_ylim(0.0, 2.38)
    ax.set_xlabel(r"Principal-Axis Orientation $\psi$ (deg)")
    ax.set_ylabel(r"Max Realizable $\xi_{\max}(\psi)$ at $|m|\leq 0.15$")
    ax.set_title(r"(a) Volume-Preserving ($m=0$) Directional Reachability Envelopes")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 0.988), frameon=True, framealpha=0.93, fontsize=6.7, ncol=1)

    # --- (b) 4-Family 2D (xi, psi) Territory Winner Map (Reg I) ---
    ax = axes[0, 1]
    wm = f2["winner_maps"]
    xg2 = np.array(wm["xi_grid"], dtype=float)
    pg2 = np.array(wm["psi_grid"], dtype=float)
    w_r1 = wm["RegI"]
    w_r2 = wm["RegII"]
    w_r3 = wm["RegIII"]
    Wcode = np.array(w_r1["winner_code"], dtype=int)  # 0=Tie, 1=Rect, 2=Ell, 3=Fish, 4=Gielis

    cmap_w = ListedColormap(["#e2e8f0", FAM_COLORS["V3Rect"], FAM_COLORS["Ellipse"], FAM_COLORS["Fish"], FAM_COLORS["Gielis"]])
    ax.pcolormesh(pg2, xg2, Wcode, cmap=cmap_w, vmin=-0.5, vmax=4.5, shading="nearest", alpha=0.88)
    ax.axhline(XI_STAR_ROT60, color="#ffffff", ls="--", lw=1.8)
    ax.axhline(XI_STAR_ROT60, color="#dc2626", ls=":", lw=1.6, label=r"$\xi^*=1.284$ (60° Rotator)")

    s1 = w_r1["win_shares_xi_ge_0p3"]
    s2 = w_r2["win_shares_xi_ge_0p3"]
    s3 = w_r3["win_shares_xi_ge_0p3"]
    w_txt = (
        f"Unique Winner Share (m=0, ξ≥0.3, margin>0.005):\n"
        f"• Reg I  (box≤0.95): Gielis {s1['S5_Gielis']*100:.1f}% | Ell {s1['S1_Ellipse']*100:.1f}% | Rect {s1['Ext_V3_Rect']*100:.1f}% | Fish {s1['S4_Fish']*100:.1f}% | Tie {s1['Tie']*100:.1f}%\n"
        f"• Reg II (8µm nom) : Gielis {s2['Gielis_RegII']*100:.1f}% | Ell {s2['Ell_RegII']*100:.1f}% | Rect {s2['Rect_RegII']*100:.1f}% | Fish {s2['Fish_RegII']*100:.1f}% | Tie {s2['Tie']*100:.1f}%\n"
        f"• Reg III(8µm eff) : Gielis {s3['Gielis_RegIII']*100:.1f}% | Ell {s3['Ell_RegIII']*100:.1f}% | Rect {s3['Rect_RegII']*100:.1f}% | Fish {s3['Fish_RegIII']*100:.1f}% | Tie {s3['Tie']*100:.1f}%"
    )
    ax.text(0.02, 0.025, w_txt, transform=ax.transAxes, ha="left", va="bottom", fontsize=6.4,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#334155", alpha=0.94))

    leg_w = [
        Patch(facecolor="#e2e8f0", edgecolor="#64748b", label="Tie (Δd ≤ 0.005)"),
        Patch(facecolor=FAM_COLORS["V3Rect"],  label="Ext V3 Rect wins"),
        Patch(facecolor=FAM_COLORS["Ellipse"], label="S1 Ellipse wins"),
        Patch(facecolor=FAM_COLORS["Fish"],    label="S4 Fish wins"),
        Patch(facecolor=FAM_COLORS["Gielis"],  label="S5 Gielis wins"),
    ]
    ax.legend(handles=leg_w, loc="upper right", frameon=True, framealpha=0.93, fontsize=7.0, ncol=2)
    ax.set_xlim(0, 45)
    ax.set_ylim(0, 2.2)
    ax.set_xlabel(r"Target Principal Orientation $\psi$ (deg)")
    ax.set_ylabel(r"Target Log-Anisotropy $\xi = \frac{1}{2}\ln(\lambda_1/\lambda_2)$")
    ax.set_title(r"(b) 4-Family Territory Winner Map on $m=0$ $(\xi,\psi)$ Plane (Reg I)")

    # --- (c) Exact 60-deg Rotator Demand Line Error D(psi) Across Reg I / II / III ---
    ax = axes[1, 0]
    rl = f2["rotator_60_line"]
    pr = np.array(rl["psi_deg"], dtype=float)
    rc = rl["curves"]
    line_c = [
        ("Paper_V2_Rect",   "Paper V2 Rect",        FAM_COLORS["V2Rect"],  "--", 1.5),
        ("Ext_V3_Rect",     "Ext V3 Rect (Reg I)",  FAM_COLORS["V3Rect"],  "-",  1.9),
        ("S1_Ellipse",      "S1 Ellipse (Reg I)",   FAM_COLORS["Ellipse"], "-",  1.9),
        ("S4_Fish",         "S4 Fish (Reg I)",      FAM_COLORS["Fish"],    "-",  1.9),
        ("S5_Gielis",       "S5 Gielis (Reg I)",    FAM_COLORS["Gielis"],  "-",  2.4),
        ("S5_Gielis_NonSE", "S5 Non-SE (Reg I)",    FAM_COLORS["NonSE"],   "-.", 1.5),
        ("Fish_RegIII",     "S4 Fish 8µm (Reg III)","#115e59",             ":",  1.9),
        ("Gielis_RegIII",   "S5 Gielis 8µm (Reg III)","#4c1d95",           "--", 1.8),
    ]
    for k, lbl, col, ls, lw in line_c:
        c = rc[k]
        ax.plot(pr, c["d_spd"], color=col, ls=ls, lw=lw,
                label=f"{lbl} (max={c['max_d']:.3f}, mean={c['mean_d']:.3f})")
    ax.axvspan(15.0, 30.0, color="#fef3c7", alpha=0.45, zorder=0)
    ax.set_xlim(0, 45)
    ax.set_ylim(0, max(rc["Paper_V2_Rect"]["max_d"], rc["Fish_RegIII"]["max_d"]) * 1.12)
    ax.set_xlabel(r"Target Orientation $\psi$ (deg)")
    ax.set_ylabel(r"Min Riemannian Distance $d_{\mathrm{SPD}}(\psi)$")
    ax.set_title(r"(c) 60° Rotator Demand Line ($\xi^*=1.284$): 4 Families & Tip-Thickness Regimes")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.7)

    # --- (d) N=64 Fixed-Lattice Rotation Coupling Audit (0-deg Tensor-Matched Quartets) ---
    ax = axes[1, 1]
    angs = np.array(f3["angles_deg"], dtype=float)
    cs = f3["cases"]
    c_specs = [
        ("cloak_k1_Rect",       "k1 Rect",        FAM_COLORS["V3Rect"],  "--", 1.7, "s"),
        ("cloak_k1_S1_Ellipse", "k1 S1 Ellipse",  FAM_COLORS["Ellipse"], "--", 1.7, "o"),
        ("cloak_k1_S4_Fish",    "k1 S4 Fish",     FAM_COLORS["Fish"],    "--", 1.7, "^"),
        ("cloak_k1_S5_Gielis",  "k1 S5 Gielis",   FAM_COLORS["Gielis"],  "--", 1.9, "D"),
        ("rot_bar_Rect",        "Rot Rect",       FAM_COLORS["V3Rect"],  "-",  1.9, "s"),
        ("rot_bar_S1_Ellipse",  "Rot S1 Ellipse", FAM_COLORS["Ellipse"], "-",  1.9, "o"),
        ("rot_bar_S4_Fish",     "Rot S4 Fish",    FAM_COLORS["Fish"],    "-",  1.9, "^"),
        ("rot_bar_S5_Gielis",   "Rot S5 Gielis",  FAM_COLORS["Gielis"],  "-",  2.1, "D"),
        ("rot_bar_S5_NonSE",    "Rot S5 Non-SE",  FAM_COLORS["NonSE"],   "-.", 1.6, "v"),
    ]
    for ck, lbl, col, ls, lw, mk in c_specs:
        ds = [r["d_spd_coupling"] for r in cs[ck]["sweep"]]
        ax.plot(angs, ds, color=col, ls=ls, lw=lw, marker=mk, ms=3.3, label=lbl)

    c_txt = (
        f"Max Principal-Axis Locking Bias |Δψ| & 45° Retention (N=64):\n"
        f"• k1  : Rect {cs['cloak_k1_Rect']['max_abs_angle_bias_deg']:.1f}° | Ell {cs['cloak_k1_S1_Ellipse']['max_abs_angle_bias_deg']:.1f}° | "
        f"Fish {cs['cloak_k1_S4_Fish']['max_abs_angle_bias_deg']:.1f}° | Gielis {cs['cloak_k1_S5_Gielis']['max_abs_angle_bias_deg']:.1f}°\n"
        f"• Rot : Rect {cs['rot_bar_Rect']['max_abs_angle_bias_deg']:.1f}° ({cs['rot_bar_Rect']['aniso_retention_45deg']*100:.0f}%) | "
        f"Ell {cs['rot_bar_S1_Ellipse']['max_abs_angle_bias_deg']:.1f}° ({cs['rot_bar_S1_Ellipse']['aniso_retention_45deg']*100:.0f}%) | "
        f"Fish {cs['rot_bar_S4_Fish']['max_abs_angle_bias_deg']:.1f}° ({cs['rot_bar_S4_Fish']['aniso_retention_45deg']*100:.0f}%) | "
        f"Gielis {cs['rot_bar_S5_Gielis']['max_abs_angle_bias_deg']:.1f}° ({cs['rot_bar_S5_Gielis']['aniso_retention_45deg']*100:.0f}%)"
    )
    ax.text(0.02, 0.97, c_txt, transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#f8fafc", edgecolor="#64748b", alpha=0.94))

    ax.set_xlim(0, 45.5)
    ax.set_ylim(-0.04, max(cs[k]["d_spd_at_45deg"] for k in cs) * 1.28)
    ax.set_xlabel(r"Pillar Rotation Angle $\theta$ Inside Fixed Square Lattice (deg)")
    ax.set_ylabel(r"Lattice-Coupling Deviation $d_{\mathrm{SPD}}(K_{\mathrm{true}}, R K_0 R^T)$")
    ax.set_title("(d) Fixed-Lattice Rotation Coupling Audit (N=64, 0°-Matched Quartets)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.8, ncol=2)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# Fig V27: All 6 Paper Devices Audit, Clearances, M20 Stokes EM & S4/S5 Shell Zoom
# ==============================================================================
def plot_figV27_devices_and_em(res, out_path):
    f4 = res["f4_six_devices"]
    f6 = res["f6_pore_scale_em"]
    devs = ("circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot")

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 11.4))
    fig.subplots_adjust(hspace=0.34, wspace=0.25, left=0.062, right=0.972, top=0.925, bottom=0.07)
    fig.suptitle(
        "Four-Family Performance on All 6 Original-Paper Devices: Unit Error, Clearance & M20 Stokes EM",
        fontsize=12.8, fontweight="bold", y=0.972,
    )

    # --- (a) Unit-cell mean d_SPD across all 6 original-paper devices ---
    ax = axes[0, 0]
    pf = f4["paper_fields"]
    series_a = [
        ("Paper50_TrueLattice", "Paper 50x50 True Lat.", "#ef4444"),
        ("Paper_V2_Rect",       "Paper V2 Rect",         FAM_COLORS["V2Rect"]),
        ("Ext_V3_Rect_RegI",    "Ext V3 Rect (Reg I)",   FAM_COLORS["V3Rect"]),
        ("Ext_Ell_RegI",        "S1 Ellipse (Reg I)",    FAM_COLORS["Ellipse"]),
        ("S4_Fish_RegI",        "S4 Fish (Reg I)",       FAM_COLORS["Fish"]),
        ("S5_Gielis_RegI",      "S5 Gielis (Reg I)",     FAM_COLORS["Gielis"]),
    ]
    x = np.arange(len(devs))
    w = 0.13
    for ki, (sk, sl, col) in enumerate(series_a):
        vals = [pf[dk][sk]["mean_d_spd"] for dk in devs]
        offs = (ki - (len(series_a) - 1) / 2.0) * w
        ax.bar(x + offs, vals, w, color=col, alpha=0.92, label=sl)
        if sk in ("Ext_V3_Rect_RegI", "S4_Fish_RegI", "S5_Gielis_RegI"):
            for xp_i, bv in zip(x + offs, vals):
                ax.text(xp_i, bv + 0.012, f"{bv:.2f}", ha="center", va="bottom", fontsize=5.9, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([DEV_LABELS[d] for d in devs], fontsize=8.3)
    ax.set_ylim(0, max(pf[dk]["Paper50_TrueLattice"]["mean_d_spd"] for dk in devs) * 1.24)
    ax.set_ylabel(r"Shell-Mean Tensor Error $\overline{d}_{\mathrm{SPD}}$")
    ax.set_title("(a) 6 Original-Paper Devices: Shell-Mean Fixed-Lattice Matching Error")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.0)

    # --- (b) Assembled 50x50 Minimum Clearance g_min (um) across all 6 devices ---
    ax = axes[0, 1]
    series_b = [
        ("Ext_V3_Rect_RegI",    "V3 Rect (Reg I)",  FAM_COLORS["V3Rect"]),
        ("Ext_Ell_RegI",        "S1 Ell (Reg I)",   FAM_COLORS["Ellipse"]),
        ("S4_Fish_RegI",        "S4 Fish (Reg I)",  FAM_COLORS["Fish"]),
        ("S5_Gielis_RegI",      "S5 Gielis (Reg I)",FAM_COLORS["Gielis"]),
        ("S4_Fish_RegII_8um",   "S4 Fish 8µm II",   "#115e59"),
        ("S5_Gielis_RegII_8um", "S5 Gielis 8µm II", "#4c1d95"),
    ]
    for ki, (sk, sl, col) in enumerate(series_b):
        vals = [pf[dk][sk]["min_clearance_um"] for dk in devs]
        offs = (ki - (len(series_b) - 1) / 2.0) * w
        ax.bar(x + offs, vals, w, color=col, alpha=0.92, label=sl)
        if sk in ("S4_Fish_RegI", "S5_Gielis_RegI"):
            for xp_i, bv in zip(x + offs, vals):
                ax.text(xp_i, bv + 0.30, f"{bv:.1f}", ha="center", va="bottom", fontsize=5.9,
                        fontweight="bold", rotation=90)
    ax.axhline(8.0, color="#16a34a", ls="--", lw=1.5, label="8.0 µm Manufacturability Floor")
    ax.set_xticks(x)
    ax.set_xticklabels([DEV_LABELS[d] for d in devs], fontsize=8.3)
    ax.set_ylim(0, max(21.5, max(pf[dk]["Ext_Ell_RegI"]["min_clearance_um"] for dk in devs) * 1.25))
    ax.set_ylabel(r"Exact Assembled Minimum Clearance $g_{\min}$ (µm)")
    ax.set_title("(b) Exact 50x50 Polygon-to-Polygon Minimum Fluid Clearance")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=6.9)

    # --- (c) Full 1000x1000 (M20) 2-Basis Omnidirectional Stokes EM Benchmark ---
    ax = axes[1, 0]
    bm = f6["benchmarks"]
    groups = [
        ("Circ Cloak\n(Paper)", [
            ("circ_cloak_paper_V2Rect",     "V2 Rect",   FAM_COLORS["V2Rect"]),
            ("circ_cloak_paper_V3Rect",     "V3 Rect",   FAM_COLORS["V3Rect"]),
            ("circ_cloak_paper_EllRegI",    "S1 Ell",    FAM_COLORS["Ellipse"]),
            ("circ_cloak_paper_FishRegI",   "S4 Fish",   FAM_COLORS["Fish"]),
            ("circ_cloak_paper_GielisRegI", "S5 Gielis", FAM_COLORS["Gielis"]),
        ]),
        ("Circ Conc\n(Paper)", [
            ("circ_conc_paper_V2Rect",     "V2 Rect",   FAM_COLORS["V2Rect"]),
            ("circ_conc_paper_V3Rect",     "V3 Rect",   FAM_COLORS["V3Rect"]),
            ("circ_conc_paper_EllRegI",    "S1 Ell",    FAM_COLORS["Ellipse"]),
            ("circ_conc_paper_FishRegI",   "S4 Fish",   FAM_COLORS["Fish"]),
            ("circ_conc_paper_GielisRegI", "S5 Gielis", FAM_COLORS["Gielis"]),
        ]),
        ("Circ Rot\n(Paper)", [
            ("circ_rot_paper_V2Rect",     "V2 Rect",   FAM_COLORS["V2Rect"]),
            ("circ_rot_paper_V3Rect",     "V3 Rect",   FAM_COLORS["V3Rect"]),
            ("circ_rot_paper_EllRegI",    "S1 Ell",    FAM_COLORS["Ellipse"]),
            ("circ_rot_paper_FishRegI",   "S4 Fish",   FAM_COLORS["Fish"]),
            ("circ_rot_paper_GielisRegI", "S5 Gielis", FAM_COLORS["Gielis"]),
        ]),
        ("Circ Rot\n(Log 8µm)", [
            ("circ_rot_log_RectRegII",   "V3 Rect",   FAM_COLORS["V3Rect"]),
            ("circ_rot_log_EllRegII",    "S1 Ell",    FAM_COLORS["Ellipse"]),
            ("circ_rot_log_FishRegII",   "S4 Fish",   FAM_COLORS["Fish"]),
            ("circ_rot_log_GielisRegII", "S5 Gielis", FAM_COLORS["Gielis"]),
        ]),
        ("Comp Cloak\n(8µm)", [
            ("comp_cloak_paper_RectRegII",   "V3 Rect",   FAM_COLORS["V3Rect"]),
            ("comp_cloak_paper_EllRegII",    "S1 Ell",    FAM_COLORS["Ellipse"]),
            ("comp_cloak_paper_FishRegII",   "S4 Fish",   FAM_COLORS["Fish"]),
            ("comp_cloak_paper_GielisRegII", "S5 Gielis", FAM_COLORS["Gielis"]),
        ]),
    ]
    xtick_pos, xtick_lbl = [], []
    cur_x = 0.0
    bw = 0.22
    seen_leg = set()
    for glbl, items in groups:
        g_xs = []
        for bid, slbl, col in items:
            ev = bm[bid]
            E_v = ev["E_worst"]; L_v = ev["L_comb"]
            leg_lbl = slbl if slbl not in seen_leg else None
            seen_leg.add(slbl)
            ax.bar(cur_x, L_v, bw, color=col, alpha=0.88, label=leg_lbl)
            ax.bar(cur_x, E_v, bw, color="none", edgecolor="#0f172a", hatch="///", lw=0.75)
            lbl_top = f"{L_v:.3f} ({ev['polar_rot_deg']:.1f}°)" if "rot" in bid else f"{L_v:.3f} (g={ev['polar_iso_gain']:.2f})"
            ax.text(cur_x, L_v + 0.008, lbl_top, ha="center", va="bottom", fontsize=5.3,
                    fontweight="bold", rotation=90)
            g_xs.append(cur_x)
            cur_x += bw + 0.035
        xtick_pos.append(float(np.mean(g_xs)))
        xtick_lbl.append(glbl)
        cur_x += 0.30

    h_em, l_em = ax.get_legend_handles_labels()
    h_em.append(Patch(facecolor="white", edgecolor="#0f172a", hatch="///", label="Hatched = E_worst"))
    ax.legend(handles=h_em, loc="upper left", ncol=3, frameon=True, framealpha=0.92, fontsize=6.7)
    ax.set_xticks(xtick_pos)
    ax.set_xticklabels(xtick_lbl, fontsize=7.8)
    ax.set_ylim(0, max(bm[k]["L_comb"] for k in bm) * 1.44)
    ax.set_ylabel(r"Full M20 Stokes EM Loss $L=\sqrt{E^2+J^2}$ (Hatched: $E_{\mathrm{worst}}$)")
    ax.set_title("(c) Full 1000x1000 (M20) 2-Basis Omnidirectional Stokes EM Benchmark")

    # --- (d) Zoomed 12x12 Shell Microstructure Patch (circ_rot: S4 Fish vs S5 Gielis) ---
    ax = axes[1, 1]
    pg = f6["patch_geoms"]
    ax.set_aspect("equal")
    gap_x = 13.4
    for pkey, x_off, col_sh, title_s in [
        ("circ_rot_paper_FishRegI",   0.0,   FAM_COLORS["Fish"],   "S4 Fish (Reg I)"),
        ("circ_rot_paper_GielisRegI", gap_x, FAM_COLORS["Gielis"], "S5 Gielis (Reg I)"),
    ]:
        p = pg[pkey]
        sids = p["shape_id"]; prms = p["params"]; shs = p["shell"]
        nx_p, ny_p = len(sids), len(sids[0])
        for ii in range(nx_p):
            for jj in range(ny_p):
                poly = shape_world_polygon(int(sids[ii][jj]), prms[ii][jj], x_off + ii + 0.5, jj + 0.5, n_pts=40)
                fc = col_sh if shs[ii][jj] else "#cbd5e1"
                ec = "#0f172a" if shs[ii][jj] else "#64748b"
                ax.add_patch(Polygon(poly, closed=True, facecolor=fc, edgecolor=ec, lw=0.45, alpha=0.90))
        ax.plot([x_off, x_off + nx_p, x_off + nx_p, x_off, x_off],
                [0, 0, ny_p, ny_p, 0], color="#334155", lw=1.0)
        ev_p = bm[pkey]
        ax.text(
            x_off + 0.5 * nx_p, ny_p + 0.45,
            f"{title_s}\nrot={ev_p['polar_rot_deg']:+.1f}°, E={ev_p['E_worst']:.3f}, g_min={ev_p['min_clearance_um']:.1f} µm",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col_sh,
        )
    ax.set_xlim(-0.5, gap_x + 12.5)
    ax.set_ylim(-0.6, 14.3)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title("(d) Zoomed 12x12 Shell Microstructure Patch (circ_rot Quadrant, 0.96x0.96 mm)")

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_four_family_figures(res, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    p25 = os.path.join(fig_dir, "figV25_four_family_3d_space.png")
    p26 = os.path.join(fig_dir, "figV26_four_family_envelopes_and_coupling.png")
    p27 = os.path.join(fig_dir, "figV27_four_family_devices_and_em.png")
    plot_figV25_four_family_3d_space(res, p25)
    plot_figV26_envelopes_and_coupling(res, p26)
    plot_figV27_devices_and_em(res, p27)
    print(f"  [Figures] Saved:\n    {p25}\n    {p26}\n    {p27}", flush=True)
    return [p25, p26, p27]
