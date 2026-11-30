"""Publication-grade figure generator for the Comprehensive Ellipse-Only vs.
Original Paper Reachable-Space Study (figV22, figV23, figV24)."""

import os
import numpy as np
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch
from matplotlib.colors import ListedColormap, TwoSlopeNorm

from .study_v6_tomas_micro import shape_world_polygon, XI_STAR_ROT60
from .study_ellipse_reachability import (
    build_paper50_apparent_arrays,
    convert_rect_db_to_unified,
    filter_unified_db,
    tensor_to_spd_coords,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.0,
    "figure.dpi": 240,
    "savefig.dpi": 240,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})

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
# Fig V22: Full 3D SPD Reachable Space, Principal Map, Exclusive Zones & Multi-m
# ==============================================================================
def plot_figV22_3d_space(res, out_path):
    e1 = res["e1_3d_space"]
    e2 = res["e2_directional"]
    e4 = res["e4_six_devices"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.4))
    fig.subplots_adjust(hspace=0.33, wspace=0.25, left=0.065, right=0.97, top=0.925, bottom=0.07)
    fig.suptitle(
        "Ellipse-Only vs. Original Paper (Zhu et al.): Full 3D SPD(2) Permeability Reachable Space",
        fontsize=13.0, fontweight="bold", y=0.972,
    )

    # --- (a) Principal-value map (log10 lam2/K0, log10 lam1/K0) (Paper Fig. 3b style) ---
    ax = axes[0, 0]
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p50_path = os.path.join(root_dir, "reproduction", "data", "stokes_database_50x50.npz")
    v2_path  = os.path.join(root_dir, "verification", "data", "stokes_full_tensor_3d_N40.npz")
    ell_path = os.path.join(root_dir, "verification", "data", "stokes_full_tensor_ellipse_dense_N40.npz")

    def plot_hull_and_cloud(l1, l2, col, lbl, alp_fill, ls, lw, zorder=2):
        x = np.log10(np.minimum(l1, l2))
        y = np.log10(np.maximum(l1, l2))
        pts = np.column_stack([x, y])
        hull = ConvexHull(pts)
        hv = np.append(hull.vertices, hull.vertices[0])
        if alp_fill > 0:
            ax.fill(pts[hv, 0], pts[hv, 1], color=col, alpha=alp_fill, zorder=zorder)
        ax.plot(pts[hv, 0], pts[hv, 1], color=col, ls=ls, lw=lw, label=lbl, zorder=zorder + 1)

    p50_l1, p50_l2 = build_paper50_apparent_arrays(p50_path, matched_range_only=False)
    p50_m1, p50_m2 = build_paper50_apparent_arrays(p50_path, matched_range_only=True)
    ell_raw = dict(np.load(ell_path))
    ell0_m94 = filter_unified_db(ell_raw, theta_zero_only=True, w_min=0.06, h_min=0.06, w_max=0.94, max_box_ceil=0.95)
    ell0_f96 = filter_unified_db(ell_raw, theta_zero_only=True, max_box_ceil=0.961)
    el_m1, el_m2 = tensor_to_spd_coords(ell0_m94["Kxx"], ell0_m94["Kxy"], ell0_m94["Kyy"])[:2]
    el_f1, el_f2 = tensor_to_spd_coords(ell0_f96["Kxx"], ell0_f96["Kxy"], ell0_f96["Kyy"])[:2]

    plot_hull_and_cloud(p50_l1, p50_l2, "#94a3b8", "Paper 50x50 0° Rect [0.02, 0.98]", 0.22, ":",  1.5, zorder=1)
    plot_hull_and_cloud(p50_m1, p50_m2, "#1d4ed8", "Paper 0° Rect [0.06, 0.94]",       0.20, "-",  1.9, zorder=2)
    plot_hull_and_cloud(el_m1,  el_m2,  "#ea580c", "Ellipse 0° [0.06, 0.94] (N=40)",   0.26, "-",  2.1, zorder=3)
    plot_hull_and_cloud(el_f1,  el_f2,  "#9a3412", "Ellipse 0° [0.04, 0.96] (N=40)",   0.00, "--", 1.3, zorder=4)

    # det(K/K0) = 1 line and isotropic line
    xx = np.linspace(-2.8, 1.5, 100)
    ax.plot(xx, xx, color="#475569", lw=1.0, ls="-.", alpha=0.7, label=r"Isotropic ($\lambda_1=\lambda_2$)")
    ax.plot(xx, -xx, color="#16a34a", lw=1.4, ls="--", alpha=0.85, label=r"$\det(K/K_0)=1$ ($m=0$)")

    # Overlay 6 paper devices target clouds (all lie on det=1!)
    all_l1, all_l2 = [], []
    for dk in e4["target_clouds"]:
        all_l1.extend(e4["target_clouds"][dk]["log10_l1"])
        all_l2.extend(e4["target_clouds"][dk]["log10_l2"])
    ax.scatter(all_l2, all_l1, s=11, c="#0f172a", alpha=0.50, zorder=6, label="6 Paper Devices Target Cloud")

    ax.annotate("Flat-wall Rect\nlow-K exclusive\ncorner", xy=(-2.15, -0.8), xytext=(-2.55, 0.25),
                fontsize=7.3, fontweight="bold", color="#1e3a8a",
                arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.1),
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#eff6ff", edgecolor="#93c5fd", alpha=0.92))

    ax.set_xlim(-2.75, 1.45)
    ax.set_ylim(-2.45, 1.55)
    ax.set_xlabel(r"$\log_{10}(\lambda_{\min} / K_0)$")
    ax.set_ylabel(r"$\log_{10}(\lambda_{\max} / K_0)$")
    ax.set_title("(a) 0° Principal-Value Reachable Plane vs. Paper Fig. 3(b)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.3)

    # --- (b) 2D (m, xi) All-Angle Exclusive-Zone Map (Ext Ellipse vs Ext V3 Rect, Reg I) ---
    ax = axes[0, 1]
    mm = e1["mx_maps"]
    mg = np.array(mm["m_grid"], dtype=float)
    xg = np.array(mm["xi_grid"], dtype=float)
    # Use 45-deg slice (where L2 vs L1 difference peaks) AND overlay all-angle boundary!
    d_ell_all  = np.array(mm["all_angle_maxd_Ext_Ell_RegI"], dtype=float)
    d_rect_all = np.array(mm["all_angle_maxd_Ext_V3_Rect"], dtype=float)
    d_v2_all   = np.array(mm["all_angle_maxd_Paper_V2_Rect"], dtype=float)
    tol = 0.12
    # Category grid (n_xi, n_m) for pcolormesh: 0=neither, 1=Overlap, 2=Rect-only, 3=Ellipse-only
    re_ok = (d_rect_all <= tol).T
    el_ok = (d_ell_all <= tol).T
    cat = np.zeros_like(re_ok, dtype=int)
    cat[re_ok & el_ok] = 1
    cat[re_ok & (~el_ok)] = 2
    cat[(~re_ok) & el_ok] = 3
    cmap_cat = ListedColormap(["#f8fafc", "#99f6e4", "#2563eb", "#f97316"])
    ax.pcolormesh(mg, xg, cat, cmap=cmap_cat, vmin=-0.5, vmax=3.5, shading="nearest", alpha=0.88)

    # Overlay 0-deg envelopes & Paper V2 all-angle contour
    env = e1["mx_envelopes"]
    mb = env["m_bins"]
    x1, y1 = _clean_xy(mb, env["Rect0_M94_N40"])
    x2, y2 = _clean_xy(mb, env["Ell0_M94_N40"])
    ax.plot(x1, y1, color="#1e3a8a", lw=1.6, ls="--", label="Rect 0° [0.06, 0.94] ceiling")
    ax.plot(x2, y2, color="#9a3412", lw=1.6, ls="-.", label="Ellipse 0° [0.06, 0.94] ceiling")
    # Paper V2 all-angle boundary contour
    ax.contour(mg, xg, d_v2_all.T, levels=[tol], colors=["#0f172a"], linewidths=[1.7], linestyles=["-"])
    ax.plot([], [], color="#0f172a", lw=1.7, label="Paper V2 Rect all-angle boundary")
    ax.axvline(0.0, color="#16a34a", lw=1.1, ls=":", alpha=0.8)
    ax.axhline(XI_STAR_ROT60, color="#dc2626", lw=1.1, ls=":", alpha=0.8)

    # Legend patches for categories
    from matplotlib.patches import Patch
    h_leg, l_leg = ax.get_legend_handles_labels()
    h_leg = [
        Patch(facecolor="#99f6e4", edgecolor="#0f766e", label="Overlap (all-angle)"),
        Patch(facecolor="#f97316", edgecolor="#9a3412", label="Ellipse-only (all-angle)"),
        Patch(facecolor="#2563eb", edgecolor="#1e3a8a", label="Rect-only (all-angle)"),
    ] + h_leg
    ax.legend(handles=h_leg, loc="upper right", frameon=True, framealpha=0.92, fontsize=7.4)
    ax.set_xlim(-3.0, 2.0)
    ax.set_ylim(0.0, 2.35)
    ax.set_xlabel(r"Log-Scale $m = \frac{1}{2}\ln\det(K/K_0)$")
    ax.set_ylabel(r"Log-Anisotropy $\xi = \frac{1}{2}\ln(\lambda_1/\lambda_2)$")
    ax.set_title(r"(b) All-Angle Guaranteed $(m,\xi)$ Exclusive Zones ($d_{\mathrm{SPD}}\leq 0.12$)")

    # --- (c) Full 3D (m, xi, psi) Riemannian Volume & Sector Coverage ---
    ax = axes[1, 0]
    v3d = e1["volume_3d_tol012"]["per_db"]
    pw = e1["volume_3d_tol012"]["pairwise"]
    db_order = [
        ("Paper50_M94_Apparent", "Paper 50x50\nApparent*",   "#94a3b8"),
        ("Ell0_M94_Apparent",    "Ellipse 0°\nApparent*",    "#fdba74"),
        ("Paper_V2_Rect",        "Paper V2\nRect (True)",    "#60a5fa"),
        ("Ell_PaperRange",       "Ellipse\nPaperRange",      "#fb923c"),
        ("Ext_V3_Rect_RegI",     "Ext V3\nRect (Reg I)",     "#1d4ed8"),
        ("Ext_Ell_RegI",         "Ext Ellipse\n(Reg I)",     "#ea580c"),
        ("Rect_RegII_b95",       "Rect 8 µm\n(Reg II)",      "#1e40af"),
        ("Ell_RegII_b95",        "Ell 8 µm\n(Reg II)",       "#c2410c"),
        ("Ell_RegIII_b95",       "Ell 8 µm\n(Reg III)",      "#7c2d12"),
    ]
    x_pos = np.arange(len(db_order))
    vox_ax = [v3d[k]["voxels_psi_axial"]   for k, _, _ in db_order]
    vox_ob = [v3d[k]["voxels_psi_oblique"] for k, _, _ in db_order]
    vox_dg = [v3d[k]["voxels_psi_diag"]    for k, _, _ in db_order]
    n_tot  = e1["volume_3d_tol012"]["n_grid_total"]

    w_b = 0.62
    p1 = np.array(vox_ax) / n_tot * 100.0
    p2 = np.array(vox_ob) / n_tot * 100.0
    p3 = np.array(vox_dg) / n_tot * 100.0
    ax.bar(x_pos, p1, w_b, color="#3b82f6", alpha=0.88, label="Axial (0°–15°)")
    ax.bar(x_pos, p2, w_b, bottom=p1, color="#f59e0b", alpha=0.90, label="Oblique (15°–30°)")
    ax.bar(x_pos, p3, w_b, bottom=p1 + p2, color="#10b981", alpha=0.88, label="Diagonal (30°–45°)")

    tot_pct = p1 + p2 + p3
    for xi_p, tp, (k, _, _) in zip(x_pos, tot_pct, db_order):
        rv = v3d[k]["riemann_vol"]
        ax.text(xi_p, tp + 0.8, f"{tp:.1f}%\n(V={rv:.1f})", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    # Compact pairwise + matched-density control summary box
    p_regI = pw["ExtEll_vs_ExtV3Rect_RegI"]
    p_v2   = pw["ExtEll_vs_PaperV2_True"]
    p_reg2 = pw["Ell_vs_Rect_RegII_8um"]
    mdc    = e1.get("matched_density_control", {})
    mv3    = mdc.get("Ell_MatchedV3Grid_fullH", None)
    mv3_line = (f"\n• Matched-V3-grid control: {mv3['voxel_frac']*100:.1f}% (V={mv3['riemann_vol']:.1f}, "
                f"+{(mv3['vol_ratio_ell_over_ref']-1)*100:.1f}% intrinsic L2 gain)") if mv3 else ""
    info = (
        f"3D Pairwise Overlap (tol=0.12):\n"
        f"• ExtEll vs V2 Rect: IoU={p_v2['jaccard_iou']:.2f}, Ell-only={p_v2['n_ell_only']}, Rect-only={p_v2['n_ref_only']}\n"
        f"• ExtEll vs V3 Rect (Reg I): IoU={p_regI['jaccard_iou']:.2f}, Ell-only={p_regI['n_ell_only']}, Rect-only={p_regI['n_ref_only']}\n"
        f"• Ell vs Rect (8 µm Reg II): IoU={p_reg2['jaccard_iou']:.2f}, Ell-only={p_reg2['n_ell_only']}, Rect-only={p_reg2['n_ref_only']}"
        + mv3_line
    )
    ax.text(0.985, 0.97, info, transform=ax.transAxes, ha="right", va="top", fontsize=6.9,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffbeb", edgecolor="#d97706", alpha=0.94))

    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl, _ in db_order], fontsize=7.5)
    ax.set_ylim(0, max(tot_pct) * 1.32)
    ax.set_ylabel("3D $(m,\\xi,\\psi)$ Grid Coverage (%) & Riem. Vol. V")
    ax.set_title("(c) Full 3D SPD(2) Coverage by Orientation Sector (*Assumes Ideal Rotation)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)

    # --- (d) Multi-Scale Directional Envelopes xi_max(psi; m0) ---
    ax = axes[1, 1]
    psi = np.array(e2["env_m0"]["psi_deg"], dtype=float)
    mm_env = e2["multi_m"]
    m_specs = [
        ("m_-1.0", -1.0, "#7c3aed"),
        ("m_-0.5", -0.5, "#2563eb"),
        ("m_+0.0",  0.0, "#16a34a"),
        ("m_+0.5",  0.5, "#ea580c"),
        ("m_+1.0",  1.0, "#dc2626"),
    ]
    for mkey, mv, col in m_specs:
        xe, ye = _clean_xy(psi, mm_env[mkey]["Ext_Ell_RegI"])
        xr, yr = _clean_xy(psi, mm_env[mkey]["Ext_V3_Rect_RegI"])
        ax.plot(xe, ye, color=col, lw=2.1, ls="-",  marker="o", ms=3.2, label=f"Ellipse m={mv:+.1f}")
        ax.plot(xr, yr, color=col, lw=1.4, ls="--", alpha=0.78, label=f"Rect m={mv:+.1f}")

    ax.set_xlim(0, 45)
    ax.set_ylim(0, 2.05)
    ax.set_xlabel(r"Principal-Axis Orientation $\psi$ (deg, $D_4$-folded)")
    ax.set_ylabel(r"Max Realizable Log-Anisotropy $\xi_{\max}(\psi; m_0)$")
    ax.set_title("(d) Multi-Scale Directional Envelopes (Solid: Ext Ellipse, Dashed: Ext V3 Rect)")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.3)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# Fig V23: m=0 Directional Envelopes, 2D Delta_D Map, 60-deg Line & Coupling Physics
# ==============================================================================
def plot_figV23_directional_and_coupling(res, out_path):
    e2 = res["e2_directional"]
    e3 = res["e3_rotation_coupling"]
    e5 = res["e5_mesh_convergence"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.4))
    fig.subplots_adjust(hspace=0.33, wspace=0.25, left=0.065, right=0.97, top=0.925, bottom=0.07)
    fig.suptitle(
        "Ellipse-Only vs. Original Paper: Directional Envelopes, 2D Gain/Loss Map & Lattice-Rotation Coupling",
        fontsize=13.0, fontweight="bold", y=0.972,
    )

    # --- (a) Complete m=0 directional envelopes across all baselines + N=150 markers ---
    ax = axes[0, 0]
    env0 = e2["env_m0"]
    psi = np.array(env0["psi_deg"], dtype=float)
    ax.axhline(env0["Paper50_M94_Apparent_const"], color="#64748b", ls=":", lw=1.5,
               label=f"Paper 50x50 [0.06,0.94] Apparent ({env0['Paper50_M94_Apparent_const']:.2f})")
    ax.axhline(env0["Ell0_M94_Apparent_const"], color="#fb923c", ls=":", lw=1.5,
               label=f"Ellipse 0° [0.06,0.94] Apparent ({env0['Ell0_M94_Apparent_const']:.2f})")

    curves_a = [
        ("Paper_V2_Rect",    "Paper V2 Rect (w,h≤0.94)",      "#60a5fa", "--", 1.7, None),
        ("Ext_V3_Rect_RegI", "Ext V3 Rect (Reg I, box≤0.95)", "#1d4ed8", "-",  2.2, "s"),
        ("Ext_Ell_RegI",     "Ext Ellipse (Reg I, box≤0.95)", "#ea580c", "-",  2.4, "o"),
        ("Rect_RegII_b95",   "Rect 8 µm (Reg II)",            "#1e3a8a", "-.", 1.6, None),
        ("Ell_RegII_b95",    "Ellipse 8 µm (Reg II, h≥8 µm)", "#c2410c", "--", 1.9, "^"),
        ("Ell_RegIII_b95",   "Ellipse 8 µm (Reg III, h_eff≥8)", "#7c2d12", ":", 1.8, None),
    ]
    for k, lbl, col, ls, lw, mk in curves_a:
        x, y = _clean_xy(psi, env0[k])
        ax.plot(x, y, color=col, ls=ls, lw=lw, marker=mk, ms=3.5 if mk else 0, label=lbl)

    ax.axhline(XI_STAR_ROT60, color="#dc2626", ls="--", lw=1.3, alpha=0.85,
               label=r"60° Rotator Demand $\xi^*=\ln(3.611)=1.284$")

    # Overlay N=150 confirmed champion points
    n150_map = {r["label"]: r for r in e5["records"]}
    for lab, mk, col in [
        ("maxxi_0deg_RectI",  "s", "#1e3a8a"),
        ("maxxi_0deg_EllI",   "o", "#9a3412"),
        ("maxxi_45deg_RectI", "s", "#1e3a8a"),
        ("maxxi_45deg_EllI",  "o", "#9a3412"),
    ]:
        if lab in n150_map:
            r150 = n150_map[lab]["by_N"]["N150"]
            ap = min(abs(r150["psi_deg"]), 90.0 - abs(r150["psi_deg"]))
            ax.scatter([ap], [r150["xi"]], s=55, marker=mk, facecolor="none", edgecolor=col, lw=1.8, zorder=7)
    ax.scatter([], [], s=50, marker="o", facecolor="none", edgecolor="#0f172a", lw=1.6, label="N=150 PARDISO confirmed")

    ax.set_xlim(-0.8, 45.8)
    ax.set_ylim(0.0, 2.30)
    ax.set_xlabel(r"Principal-Axis Orientation $\psi$ (deg)")
    ax.set_ylabel(r"Max Realizable $\xi_{\max}(\psi)$ at $|m|\leq 0.15$")
    ax.set_title(r"(a) Volume-Preserving ($m=0$) Directional Reachability Envelopes")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 0.985), frameon=True, framealpha=0.93, fontsize=6.9, ncol=1)

    # --- (b) 2D (xi, psi) Gain/Loss Heatmap Delta_D = D_rect - D_ell (Regime I) ---
    ax = axes[0, 1]
    m2d = e2["maps_2d_m0"]
    xg2 = np.array(m2d["xi_grid"], dtype=float)
    pg2 = np.array(m2d["psi_grid"], dtype=float)
    p_regI = m2d["ExtEll_vs_ExtV3Rect_RegI"]
    p_regII = m2d["Ell_vs_Rect_RegII_8um"]
    p_v2 = m2d["ExtEll_vs_PaperV2Rect"]
    DD = np.array(p_regI["Delta_D_rect_minus_ell"], dtype=float)  # shape (n_xi, n_psi)
    vmax = max(0.18, float(np.max(np.abs(DD))))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = ax.pcolormesh(pg2, xg2, DD, cmap="RdBu", norm=norm, shading="auto")
    cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.95)
    cb.set_label(r"$\Delta D = D_{\mathrm{rect}} - D_{\mathrm{ell}}$  (>0 Blue: Ellipse Better)", fontsize=8.4)
    ax.contour(pg2, xg2, DD, levels=[0.0], colors=["#0f172a"], linewidths=[1.3], linestyles=["--"])
    ax.axhline(XI_STAR_ROT60, color="#16a34a", ls=":", lw=1.6, label=r"$\xi^*=1.284$ (60° Rotator)")

    box_txt = (
        f"Reg I (box≤0.95, ξ≥0.3): Ell better {p_regI['frac_ell_better_0p005']*100:.1f}% | "
        f"Rect better {p_regI['frac_rect_better_0p005']*100:.1f}%\n"
        f"  max Ell gain = +{p_regI['max_ell_gain']:.3f} @ (ξ={p_regI['max_ell_gain_loc']['xi']:.1f}, {p_regI['max_ell_gain_loc']['psi_deg']:.0f}°)\n"
        f"  max Rect gain = +{p_regI['max_rect_gain']:.3f} @ (ξ={p_regI['max_rect_gain_loc']['xi']:.1f}, {p_regI['max_rect_gain_loc']['psi_deg']:.0f}°)\n"
        f"Reg II (8 µm, ξ≥0.3): Ell better {p_regII['frac_ell_better_0p005']*100:.1f}% | "
        f"vs Paper V2: Ell better {p_v2['frac_ell_better_0p005']*100:.1f}%"
    )
    ax.text(0.02, 0.03, box_txt, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#475569", alpha=0.93))

    ax.set_xlim(0, 45)
    ax.set_ylim(0, 2.2)
    ax.set_xlabel(r"Target Principal Orientation $\psi$ (deg)")
    ax.set_ylabel(r"Target Log-Anisotropy $\xi = \frac{1}{2}\ln(\lambda_1/\lambda_2)$")
    ax.set_title(r"(b) 2D $(m=0)$ Reachability Gain/Loss Map: Ext Ellipse vs. Ext V3 Rect")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.8)

    # --- (c) Exact 60-deg Rotator Demand Line Error D(psi) ---
    ax = axes[1, 0]
    rl = e2["rotator_60_line"]
    pr = np.array(rl["psi_deg"], dtype=float)
    rc = rl["curves"]
    line_specs = [
        ("Paper_V2_Rect",    "Paper V2 Rect",            "#60a5fa", "--", 1.8),
        ("Ell_PaperRange",   "Ellipse PaperRange",       "#fdba74", "--", 1.7),
        ("Ext_V3_Rect_RegI", "Ext V3 Rect (Reg I)",      "#1d4ed8", "-",  2.2),
        ("Ext_Ell_RegI",     "Ext Ellipse (Reg I)",      "#ea580c", "-",  2.4),
        ("Rect_RegII_b95",   "Rect 8 µm (Reg II)",       "#1e3a8a", "-.", 1.7),
        ("Ell_RegII_b95",    "Ellipse 8 µm (Reg II)",    "#c2410c", "-.", 2.0),
        ("Ell_RegIII_b95",   "Ellipse 8 µm (Reg III*)",  "#7c2d12", ":",  2.0),
    ]
    for k, lbl, col, ls, lw in line_specs:
        c = rc[k]
        ax.plot(pr, c["d_spd"], color=col, ls=ls, lw=lw,
                label=f"{lbl} (max={c['max_d']:.3f}, mean={c['mean_d']:.3f})")
    ax.axvspan(15.0, 30.0, color="#fef3c7", alpha=0.45, zorder=0, label="15°–30° Hard Zone")
    ax.set_xlim(0, 45)
    ax.set_ylim(0, max(rc["Paper_V2_Rect"]["max_d"], rc["Ell_RegIII_b95"]["max_d"]) * 1.12)
    ax.set_xlabel(r"Target Orientation $\psi$ (deg)")
    ax.set_ylabel(r"Min Riemannian Distance $d_{\mathrm{SPD}}(\psi)$")
    ax.set_title(r"(c) 60° Rotator Demand Line ($\xi^*=1.284$): Geometry vs. Tip-Thickness Regime")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)

    # --- (d) Fixed-Lattice Rotation Coupling Physics (N=64) ---
    ax = axes[1, 1]
    angs = np.array(e3["angles_deg"], dtype=float)
    cs = e3["cases"]
    c_specs = [
        ("bg_square_056",      "Bg Square 0.56 (C4 var!)",  "#94a3b8", "--", 1.6, "s"),
        ("bg_circle_matched",  "Bg Circle (SO(2) exact 0)", "#0f766e", "-",  2.0, "o"),
        ("cloak_k1_rect",      "Cloak k1 Rect (0.70,0.40)", "#3b82f6", "--", 1.7, "s"),
        ("cloak_k1_ell_match", "Cloak k1 Matched Ellipse",  "#f97316", "-",  2.0, "o"),
        ("mod_bar_rect",       "Mod Bar Rect (0.82,0.24)",  "#1d4ed8", "--", 1.8, "^"),
        ("mod_bar_ell_match",  "Mod Bar Matched Ellipse",   "#dc2626", "-",  2.0, "^"),
        ("rot_bar_rect",       "Rot Bar Rect (0.84,0.16)",  "#1e3a8a", "--", 2.0, "d"),
        ("rot_bar_ell_match",  "Rot Bar Matched Ellipse",   "#7c2d12", "-",  2.2, "d"),
    ]
    for ck, lbl, col, ls, lw, mk in c_specs:
        ds = [r["d_spd_coupling"] for r in cs[ck]["sweep"]]
        ax.plot(angs, ds, color=col, ls=ls, lw=lw, marker=mk, ms=3.5, label=lbl)

    # Callout comparing max angle locking bias & 45-deg anisotropy retention
    c_txt = (
        f"At θ=45° (0°-tensor-matched pairs, N=64):\n"
        f"• Bg Iso: Circle d=0.000 vs Square d={cs['bg_square_056']['d_spd_at_45deg']:.4f}\n"
        f"• Cloak k1: Ell d={cs['cloak_k1_ell_match']['d_spd_at_45deg']:.2f} (|Δψ|≤{cs['cloak_k1_ell_match']['max_abs_angle_bias_deg']:.1f}°) "
        f"vs Rect d={cs['cloak_k1_rect']['d_spd_at_45deg']:.2f} (|Δψ|≤{cs['cloak_k1_rect']['max_abs_angle_bias_deg']:.1f}°)\n"
        f"• Rot Bar: Ell d={cs['rot_bar_ell_match']['d_spd_at_45deg']:.2f} (ret={cs['rot_bar_ell_match']['aniso_retention_45deg']*100:.0f}%) "
        f"vs Rect d={cs['rot_bar_rect']['d_spd_at_45deg']:.2f} (ret={cs['rot_bar_rect']['aniso_retention_45deg']*100:.0f}%)"
    )
    ax.text(0.02, 0.97, c_txt, transform=ax.transAxes, ha="left", va="top", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.33", facecolor="#f8fafc", edgecolor="#64748b", alpha=0.94))

    ax.set_xlim(0, 45.5)
    ax.set_ylim(-0.04, max(cs["rot_bar_rect"]["max_d_spd_coupling"], cs["rot_bar_ell_match"]["max_d_spd_coupling"]) * 1.28)
    ax.set_xlabel(r"Pillar Rotation Angle $\theta$ Inside Fixed Square Lattice (deg)")
    ax.set_ylabel(r"Lattice-Coupling Deviation $d_{\mathrm{SPD}}(K_{\mathrm{true}}, R K_0 R^T)$")
    ax.set_title("(d) Fixed-Lattice Rotation Coupling Audit (N=64, 0°-Tensor-Matched Pairs)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.0, ncol=2)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# Fig V24: All 6 Paper Devices Audit, Clearances, M20 Stokes EM & Shell Zoom
# ==============================================================================
def plot_figV24_devices_and_em(res, out_path):
    e4 = res["e4_six_devices"]
    e6 = res["e6_pore_scale_em"]
    devs = ("circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot")

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.4))
    fig.subplots_adjust(hspace=0.34, wspace=0.25, left=0.065, right=0.97, top=0.925, bottom=0.07)
    fig.suptitle(
        "Ellipse-Only vs. Original Paper Across All 6 Devices: Unit Realizability, Clearance & M20 Stokes EM",
        fontsize=13.0, fontweight="bold", y=0.972,
    )

    # --- (a) Unit-cell mean d_SPD across all 6 original-paper devices ---
    ax = axes[0, 0]
    pf = e4["paper_fields"]
    series_a = [
        ("Paper50_Apparent",    "Paper 50x50 Apparent*", "#94a3b8"),
        ("Paper50_TrueLattice", "Paper 50x50 True Lat.", "#ef4444"),
        ("Paper_V2_Rect",       "Paper V2 Rect",         "#60a5fa"),
        ("Ext_V3_Rect_RegI",    "Ext V3 Rect (Reg I)",   "#1d4ed8"),
        ("Ext_Ell_RegI",        "Ext Ellipse (Reg I)",   "#ea580c"),
        ("Ell_RegII_8um",       "Ellipse 8 µm (Reg II)", "#9a3412"),
    ]
    x = np.arange(len(devs))
    w = 0.13
    for k_i, (skey, slbl, col) in enumerate(series_a):
        vals = [pf[dk][skey]["mean_d_spd"] for dk in devs]
        offs = (k_i - (len(series_a) - 1) / 2.0) * w
        bars = ax.bar(x + offs, vals, w, color=col, alpha=0.92, label=slbl)
        if skey in ("Paper50_TrueLattice", "Ext_V3_Rect_RegI", "Ext_Ell_RegI"):
            for bx_p, bv in zip(x + offs, vals):
                ax.text(bx_p, bv + 0.012, f"{bv:.2f}", ha="center", va="bottom", fontsize=6.2, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([DEV_LABELS[d] for d in devs], fontsize=8.3)
    ymax_a = max(pf[dk]["Paper50_TrueLattice"]["mean_d_spd"] for dk in devs)
    ax.set_ylim(0, ymax_a * 1.25)
    ax.set_ylabel(r"Shell-Mean Tensor Error $\overline{d}_{\mathrm{SPD}}$")
    ax.set_title("(a) 6 Original-Paper Devices: Apparent vs. True Fixed-Lattice Matching Error")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.2)

    # --- (b) Assembled 50x50 Minimum Fluid Clearance g_min (um) across all 6 devices ---
    ax = axes[0, 1]
    series_b = [
        ("Paper50_TrueLattice", "Paper 50x50 Assembled", "#ef4444"),
        ("Paper_V2_Rect",       "Paper V2 Rect",         "#60a5fa"),
        ("Ext_V3_Rect_RegI",    "Ext V3 Rect (Reg I)",   "#1d4ed8"),
        ("Ext_Ell_RegI",        "Ext Ellipse (Reg I)",   "#ea580c"),
        ("Rect_RegII_8um",      "Rect 8 µm (Reg II)",    "#1e3a8a"),
        ("Ell_RegII_8um",       "Ellipse 8 µm (Reg II)", "#9a3412"),
    ]
    for k_i, (skey, slbl, col) in enumerate(series_b):
        vals = [pf[dk][skey]["min_clearance_um"] for dk in devs]
        offs = (k_i - (len(series_b) - 1) / 2.0) * w
        ax.bar(x + offs, vals, w, color=col, alpha=0.92, label=slbl)
        for bx_p, bv in zip(x + offs, vals):
            if skey == "Ext_V3_Rect_RegI":
                ax.text(bx_p - 0.03, bv + 0.30, f"{bv:.1f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#1e3a8a")
            elif skey == "Ext_Ell_RegI":
                ax.text(bx_p + 0.04, bv + 0.45, f"{bv:.1f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#9a3412")
            elif skey == "Paper50_TrueLattice" and bv <= 0.05:
                ax.text(bx_p, 0.4, "0!", ha="center", va="bottom", fontsize=6.5, color="#b91c1c", fontweight="bold")

    ax.axhline(8.0, color="#16a34a", ls="--", lw=1.5, label="8.0 µm Manufacturability Floor")
    ax.set_xticks(x)
    ax.set_xticklabels([DEV_LABELS[d] for d in devs], fontsize=8.3)
    ax.set_ylim(0, max(16.0, max(pf[dk]["Ext_Ell_RegI"]["min_clearance_um"] for dk in devs) * 1.25))
    ax.set_ylabel(r"Exact Assembled Minimum Clearance $g_{\min}$ (µm)")
    ax.set_title("(b) Exact 50x50 Polygon-to-Polygon Minimum Fluid Channel Clearance")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.1)

    # --- (c) Full Pore-Scale 1000x1000 (M20) Stokes EM Performance Comparison ---
    ax = axes[1, 0]
    bm = e6["benchmarks"]
    groups = [
        ("Circ Cloak\n(Paper)", [
            ("circ_cloak_paper_V2Rect",  "V2 Rect",  "#60a5fa"),
            ("circ_cloak_paper_V3Rect",  "V3 Rect",  "#1d4ed8"),
            ("circ_cloak_paper_EllRegI", "Ell RegI", "#ea580c"),
            ("circ_cloak_paper_AllEll",  "All-Ell*", "#10b981"),
        ]),
        ("Circ Conc\n(Paper)", [
            ("circ_conc_paper_V2Rect",  "V2 Rect",  "#60a5fa"),
            ("circ_conc_paper_V3Rect",  "V3 Rect",  "#1d4ed8"),
            ("circ_conc_paper_EllRegI", "Ell RegI", "#ea580c"),
        ]),
        ("Circ Rot\n(Paper)", [
            ("circ_rot_paper_V2Rect",  "V2 Rect",  "#60a5fa"),
            ("circ_rot_paper_V3Rect",  "V3 Rect",  "#1d4ed8"),
            ("circ_rot_paper_EllRegI", "Ell RegI", "#ea580c"),
        ]),
        ("Circ Rot\n(Log 8µm)", [
            ("circ_rot_log_RectRegII", "Rect 8µm", "#1e3a8a"),
            ("circ_rot_log_EllRegII",  "Ell 8µm",  "#9a3412"),
        ]),
        ("Comp Cloak\n(Paper)", [
            ("comp_cloak_paper_V2Rect",   "V2 Rect",  "#60a5fa"),
            ("comp_cloak_paper_V3Rect",   "V3 Rect",  "#1d4ed8"),
            ("comp_cloak_paper_EllRegI",  "Ell RegI", "#ea580c"),
            ("comp_cloak_paper_EllRegII", "Ell 8µm",  "#9a3412"),
        ]),
    ]

    # Plot grouped bars of Combined Loss L (solid) + External Scattering E (hatched overlay)
    xtick_pos, xtick_lbl = [], []
    cur_x = 0.0
    bw = 0.25
    seen_leg = set()
    for glbl, items in groups:
        g_xs = []
        for idx_it, (bid, slbl, col) in enumerate(items):
            ev = bm[bid]
            E_v = ev["E_worst"]; L_v = ev["L_comb"]
            leg_lbl = slbl if slbl not in seen_leg else None
            seen_leg.add(slbl)
            ax.bar(cur_x, L_v, bw, color=col, alpha=0.88, label=leg_lbl)
            ax.bar(cur_x, E_v, bw, color="none", edgecolor="#0f172a", hatch="///", lw=0.8)
            # Clean non-overlapping vertical label directly above bar
            if "rot" in bid:
                lbl_top = f"{L_v:.3f}\n({ev['polar_rot_deg']:.1f}°)"
            else:
                lbl_top = f"{L_v:.3f}\n(g={ev['polar_iso_gain']:.2f})"
            ax.text(cur_x, L_v + 0.008, lbl_top, ha="center", va="bottom", fontsize=5.6,
                    fontweight="bold", rotation=90)
            g_xs.append(cur_x)
            cur_x += bw + 0.05
        xtick_pos.append(float(np.mean(g_xs)))
        xtick_lbl.append(glbl)
        cur_x += 0.34

    h_em, l_em = ax.get_legend_handles_labels()
    h_em.append(Patch(facecolor="white", edgecolor="#0f172a", hatch="///", label="Hatched = E_worst"))
    ax.legend(handles=h_em, loc="upper left", ncol=3, frameon=True, framealpha=0.92, fontsize=6.9)
    ax.set_xticks(xtick_pos)
    ax.set_xticklabels(xtick_lbl, fontsize=7.9)
    ax.set_ylim(0, max(bm[k]["L_comb"] for k in bm) * 1.40)
    ax.set_ylabel(r"Full M20 Stokes EM Loss $L = \sqrt{E^2 + J^2}$ (Hatched: $E_{\mathrm{worst}}$)")
    ax.set_title("(c) Full 1000x1000 (M20) 2-Basis Omnidirectional Stokes EM Verification")

    # --- (d) Zoomed 12x12 Shell Patch Geometry Comparison (circ_rot: V3 Rect vs Ext Ellipse) ---
    ax = axes[1, 1]
    pg = e6["patch_geoms"]
    ax.set_aspect("equal")
    # Split panel horizontally: left = V3 Rect patch (12x12), right = Ext Ellipse patch (12x12) with gap=1.2
    gap_x = 13.4
    for panel_idx, (pkey, x_off, col_sh, col_bg, title_s) in enumerate([
        ("circ_rot_paper_V3Rect",  0.0,   "#1d4ed8", "#cbd5e1", "Ext V3 Rect (Reg I)"),
        ("circ_rot_paper_EllRegI", gap_x, "#ea580c", "#cbd5e1", "Ext Ellipse (Reg I)"),
    ]):
        p = pg[pkey]
        sids = p["shape_id"]; ws = p["w"]; hs = p["h"]; ths = p["theta"]; shs = p["shell"]
        nx_p, ny_p = len(sids), len(sids[0])
        for ii in range(nx_p):
            for jj in range(ny_p):
                pv = [ws[ii][jj], hs[ii][jj], ths[ii][jj], 0, 0, 0, 0, 0, 0]
                poly = shape_world_polygon(int(sids[ii][jj]), pv, x_off + ii + 0.5, jj + 0.5, n_pts=36)
                fc = col_sh if shs[ii][jj] else col_bg
                ec = "#0f172a" if shs[ii][jj] else "#64748b"
                ax.add_patch(Polygon(poly, closed=True, facecolor=fc, edgecolor=ec, lw=0.45, alpha=0.90))
        # Subtle cell grid frame
        ax.plot([x_off, x_off + nx_p, x_off + nx_p, x_off, x_off],
                [0, 0, ny_p, ny_p, 0], color="#334155", lw=1.0)
        ev_p = bm[pkey]
        ax.text(
            x_off + 0.5 * nx_p, ny_p + 0.45,
            f"{title_s}\nrot={ev_p['polar_rot_deg']:+.1f}°, E={ev_p['E_worst']:.3f}, g_min={ev_p['min_clearance_um']:.1f} µm",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col_sh,
        )

    ax.set_xlim(-0.5, gap_x + 12.5)
    ax.set_ylim(-0.6, 14.3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title("(d) Zoomed 12x12 Shell Microstructure Patch (circ_rot Quadrant, 0.96x0.96 mm)")

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_ellipse_figures(res, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    p22 = os.path.join(fig_dir, "figV22_ellipse_vs_paper_3d_space.png")
    p23 = os.path.join(fig_dir, "figV23_ellipse_directional_and_coupling.png")
    p24 = os.path.join(fig_dir, "figV24_ellipse_devices_and_em.png")
    plot_figV22_3d_space(res, p22)
    plot_figV23_directional_and_coupling(res, p23)
    plot_figV24_devices_and_em(res, p24)
    print(f"  [Figures] Saved:\n    {p22}\n    {p23}\n    {p24}", flush=True)
    return [p22, p23, p24]
