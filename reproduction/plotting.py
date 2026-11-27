"""Publication-quality figure generation reproducing ALL figures in Xinyu Zhu et al. (2026):
  - Fig. 1(g): Assembled hydrodynamic cloak schematic (purple background + yellow shell pillars)
  - Fig. 2(a-i): Continuum Darcy simulations (9 cases: 3 circular LR, 3 complex LR, 3 complex TB)
  - Fig. 3(b-d): Microstructure permeability space coverage & 6-device permeability error maps
  - Fig. 4(a-l): Validation of 3 functional units (kappa_1, kappa_2, kappa_3) — Continuum vs EM
  - Fig. 5(a-o): Circular cloak, concentrator, and rotator (tensors, structures, EM fields, profiles)
  - Fig. 6(a-f): Complex-shaped cloak, concentrator, and rotator (tensors and assembled structures)
  - Fig. 7(a-l): Omnidirectional EM validation of complex-shaped devices (L->R and T->B flows)
"""

import os
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch
from matplotlib.collections import PatchCollection
from matplotlib.gridspec import GridSpec

from .geometry import (
    DOMAIN_SIZE_MM, N_UNITS, BG_PILLAR_N,
    get_device_boundaries, device_region_masks,
)
from .transforms import permeability_tensor_field, FIG4_TARGET_TENSORS
from .continuum_solver import extract_observation_line
from .em_solver import extract_em_observation_line, extract_diagonal_profile


# COMSOL WaveLight-inspired colormap matching Figs. 2, 4, 5, 6, 7 of the paper
WAVELIGHT_CMAP = LinearSegmentedColormap.from_list(
    "wavelight_comsol",
    [
        (0.00, "#050766"),
        (0.18, "#0037d6"),
        (0.36, "#1499ff"),
        (0.47, "#64e8ff"),
        (0.54, "#e6c8f5"),
        (0.68, "#f04da6"),
        (0.84, "#e0102c"),
        (1.00, "#7a0000"),
    ],
)

# MATLAB parula-style colormap matching Fig. 3(c-d)
PARULA_CMAP = LinearSegmentedColormap.from_list(
    "parula_like",
    [
        (0.00, "#352a87"),
        (0.25, "#0f5cdd"),
        (0.50, "#06a0cc"),
        (0.75, "#9ec448"),
        (1.00, "#f9fb0e"),
    ],
)


def _smooth_inpaint(field, fluid_mask, sigma=10.0):
    """Smoothly bridge NaN solid regions for crisp macroscopic isobar contours."""
    f = fluid_mask.astype(float)
    val = np.where(fluid_mask, field, 0.0)
    num = gaussian_filter(val, sigma=sigma, mode="nearest")
    den = gaussian_filter(f, sigma=sigma, mode="nearest")
    return num / np.maximum(den, 1e-12)


def _compute_streamfunction(ux, uy, dx, direction="LR"):
    """Compute exact 2D streamfunction psi (dpsi/dy = ux, dpsi/dx = -uy) on a grid
    indexed as (ix, iy). Constant-psi contours are exact mass-conserving streamlines.
    """
    if direction == "LR":
        # Integrate ux upward from bottom wall y = -2 (psi = 0 at j = 0)
        psi = np.cumsum(ux, axis=1) * dx
        psi -= psi[:, :1]
    else:
        # Integrate -uy rightward from left wall x = -2 (psi = 0 at i = 0)
        psi = np.cumsum(-uy, axis=0) * dx
        psi -= psi[:1, :]
    return psi


def _plot_shape_curves(ax, device_key, color="k", lw=0.9, ls="-"):
    """Overlay the inner R1(theta) and outer R2(theta) polar boundaries."""
    r1_fn, r2_fn, _, _ = get_device_boundaries(device_key)
    th = np.linspace(0.0, 2.0 * np.pi, 400)
    r1 = r1_fn(th)
    r2 = r2_fn(th)
    ax.plot(r1 * np.cos(th), r1 * np.sin(th), color=color, lw=lw, ls=ls)
    ax.plot(r2 * np.cos(th), r2 * np.sin(th), color=color, lw=lw, ls=ls)


def _add_flow_arrow(ax, direction="LR"):
    """Add compact white 'Fluid' inflow arrow matching Figs. 2 and 7."""
    if direction == "LR":
        ax.annotate(
            "Fluid", xy=(-0.85, -1.55), xytext=(-1.92, -1.55),
            color="#333333", fontsize=7.5, fontweight="bold", va="center", ha="left",
            bbox=dict(boxstyle="rarrow,pad=0.22", fc="white", ec="#333333", lw=0.6, alpha=0.92),
        )
    else:
        ax.annotate(
            "Fluid", xy=(-1.55, 0.85), xytext=(-1.55, 1.88),
            color="#333333", fontsize=7.5, fontweight="bold", va="top", ha="center", rotation=270,
            bbox=dict(boxstyle="rarrow,pad=0.22", fc="white", ec="#333333", lw=0.6, alpha=0.92),
        )


def _draw_rotated_pillars(ax, design, x_lim=(-2.0, 2.0), y_lim=(-2.0, 2.0),
                          bg_color="white", shell_color="white", fluid_color="#7c96c2",
                          show_curves=True):
    """Render exact vector polygons of the rotated rectangular micropillars."""
    ax.set_facecolor(fluid_color)
    X, Y = design["X"], design["Y"]
    W = design["unit_w"] * (DOMAIN_SIZE_MM / N_UNITS)
    H = design["unit_h"] * (DOMAIN_SIZE_MM / N_UNITS)
    TH = design["unit_th"]
    shell = design["shell_mask"]

    bg_polys = []
    sh_polys = []
    x0, x1 = x_lim
    y0, y1 = y_lim
    pad = 0.12

    for i in range(N_UNITS):
        for j in range(N_UNITS):
            cx, cy = X[i, j], Y[i, j]
            if not (x0 - pad <= cx <= x1 + pad and y0 - pad <= cy <= y1 + pad):
                continue
            hw, hh = 0.5 * W[i, j], 0.5 * H[i, j]
            c, s = np.cos(TH[i, j]), np.sin(TH[i, j])
            corners = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
            rot = np.column_stack([
                cx + corners[:, 0] * c - corners[:, 1] * s,
                cy + corners[:, 0] * s + corners[:, 1] * c,
            ])
            if shell[i, j]:
                sh_polys.append(Polygon(rot, closed=True))
            else:
                bg_polys.append(Polygon(rot, closed=True))

    if bg_polys:
        ax.add_collection(PatchCollection(bg_polys, facecolor=bg_color, edgecolor="none", lw=0))
    if sh_polys:
        ax.add_collection(PatchCollection(sh_polys, facecolor=shell_color, edgecolor="none", lw=0))
    if show_curves:
        _plot_shape_curves(ax, design["device_key"], color="#2b3d59", lw=0.65)
    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_visible(False)


# ==============================================================================
# FIG. 1(g): Assembled hydrodynamic cloak schematic
# ==============================================================================
def plot_fig1g(design_cloak, out_path):
    """Reproduce Fig. 1(g): purple background/target micropillars + yellow cloak micropillars."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 5.0), gridspec_kw={"width_ratios": [1.0, 1.0]})
    _draw_rotated_pillars(
        ax1, design_cloak, x_lim=(-2.0, 2.0), y_lim=(-2.0, 2.0),
        bg_color="#5c1378", shell_color="#f5e614", fluid_color="#f4f4f8", show_curves=False,
    )
    # Red zoom box in Q1
    zx0, zx1, zy0, zy1 = 0.40, 1.28, 0.08, 0.96
    ax1.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec="red", lw=1.6, ls="--"))
    ax1.set_title("(g) Assembled Hydrodynamic Cloak (50 x 50 Functional Units)", fontsize=11, fontweight="bold")

    _draw_rotated_pillars(
        ax2, design_cloak, x_lim=(zx0, zx1), y_lim=(zy0, zy1),
        bg_color="#5c1378", shell_color="#f5e614", fluid_color="#f4f4f8", show_curves=False,
    )
    # Dimension annotations (80 um pitch, 44.8 um side length) on a background square pillar
    ax2.annotate("", xy=(1.08, 0.88), xytext=(1.16, 0.88),
                 arrowprops=dict(arrowstyle="<->", color="black", lw=1.2))
    ax2.text(1.12, 0.90, "80 $\\mu$m", ha="center", va="bottom", fontsize=9, fontweight="bold",
             bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
    ax2.annotate("", xy=(1.098, 0.72), xytext=(1.142, 0.72),
                 arrowprops=dict(arrowstyle="<->", color="black", lw=1.2))
    ax2.text(1.12, 0.74, "44.8 $\\mu$m", ha="center", va="bottom", fontsize=9, fontweight="bold",
             bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
    ax2.set_title("Enlarged View (Pitch 80 $\\mu$m, Background Pillar 44.8 $\\mu$m)", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# FIG. 2: Continuum simulations for all 9 cases (3 circular LR, 3 complex LR, 3 complex TB)
# ==============================================================================
def plot_fig2(cont_results, out_path):
    """Reproduce Fig. 2(a-i): Pressure fields (isobars) and Velocity fields v/v_b (streamlines)."""
    cases = [
        ("a", "circ_cloak", "LR", (0.35, 1.90)),
        ("b", "circ_conc",  "LR", (0.55, 1.50)),
        ("c", "circ_rot",   "LR", (0.50, 2.45)),
        ("d", "comp_cloak", "LR", (0.35, 2.10)),
        ("e", "comp_conc",  "LR", (0.35, 1.90)),
        ("f", "comp_rot",   "LR", (0.45, 2.65)),
        ("g", "comp_cloak", "TB", (0.35, 2.55)),
        ("h", "comp_conc",  "TB", (0.35, 1.90)),
        ("i", "comp_rot",   "TB", (0.55, 2.15)),
    ]

    fig = plt.figure(figsize=(12.2, 17.6))
    outer = GridSpec(3, 3, figure=fig, wspace=0.28, hspace=0.16)
    col_titles = ["Cloak", "Concentrator", "Rotator"]

    for idx, (lbl, dev, direction, vlim) in enumerate(cases):
        row, col = divmod(idx, 3)
        inner = outer[row, col].subgridspec(2, 1, hspace=0.15)
        ax_p = fig.add_subplot(inner[0, 0])
        ax_v = fig.add_subplot(inner[1, 0])
        res = cont_results[(dev, direction)]

        xs, ys = res["xs"], res["ys"]
        xc, yc = res["xc"], res["yc"]
        ext = [-2.0, 2.0, -2.0, 2.0]

        # Pressure field
        im_p = ax_p.imshow(res["P"].T, origin="lower", extent=ext, cmap=WAVELIGHT_CMAP, vmin=0.0, vmax=1.0)
        XP, YP = np.meshgrid(xs, ys, indexing="ij")
        ax_p.contour(XP, YP, res["P"], levels=np.linspace(0.05, 0.95, 10), colors="white", linewidths=0.75)
        _plot_shape_curves(ax_p, dev, color="black", lw=0.85)
        _add_flow_arrow(ax_p, direction)
        ax_p.set_xticks([]); ax_p.set_yticks([])
        ax_p.text(-0.18, 0.96, f"({lbl})", transform=ax_p.transAxes, fontsize=11, fontweight="bold", va="top")
        if col == 0:
            ax_p.set_ylabel("Pressure field", fontsize=9.5, fontweight="bold")
        if row == 0:
            ax_p.set_title(col_titles[col], fontsize=12, fontweight="bold", pad=8)
        cb_p = plt.colorbar(im_p, ax=ax_p, fraction=0.046, pad=0.03)
        cb_p.set_ticks([0.0, 1.0]); cb_p.set_ticklabels(["0", "1 Pa"]); cb_p.ax.tick_params(labelsize=7.5)

        # Velocity field v / v_b + streamlines via exact streamfunction
        im_v = ax_v.imshow(res["vmag_n"].T, origin="lower", extent=ext, cmap=WAVELIGHT_CMAP,
                           vmin=vlim[0], vmax=vlim[1])
        dx = xc[1] - xc[0]
        psi = _compute_streamfunction(res["ux_n"], res["uy_n"], dx, direction=direction)
        XC, YC = np.meshgrid(xc, yc, indexing="ij")
        pmin, pmax = np.min(psi), np.max(psi)
        levels = np.linspace(pmin + 0.04 * (pmax - pmin), pmax - 0.04 * (pmax - pmin), 17)
        ax_v.contour(XC, YC, psi, levels=levels, colors="white", linewidths=0.75)
        _plot_shape_curves(ax_v, dev, color="black", lw=0.85)
        ax_v.set_xticks([]); ax_v.set_yticks([])
        if col == 0:
            ax_v.set_ylabel("Flow field", fontsize=9.5, fontweight="bold")
        cb_v = plt.colorbar(im_v, ax=ax_v, fraction=0.046, pad=0.03)
        cb_v.ax.set_title("$v/v_b$", fontsize=8.5, fontweight="bold", pad=3)
        cb_v.ax.tick_params(labelsize=7.5)

    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# FIG. 3: Permeability space coverage (b) and 6-device permeability error maps (c-d)
# ==============================================================================
def plot_fig3(db, designs, out_path):
    """Reproduce Fig. 3(b-d): Permeability database coverage and 6 error maps."""
    fig = plt.figure(figsize=(12.5, 11.5))
    gs = GridSpec(3, 6, figure=fig, height_ratios=[1.25, 1.0, 1.0], wspace=0.45, hspace=0.28)

    kx = db["kx_phys"].ravel() * 1e6  # in 10^-6 m^2
    ky = db["ky_phys"].ravel() * 1e6

    # (b) Left: Full permeability space
    ax_b1 = fig.add_subplot(gs[0, 0:3])
    kmax = max(kx.max(), ky.max())
    ax_b1.add_patch(Rectangle((0, 0), kmax, kmax, fc="#e6f2ff", ec="#2b55ff", lw=1.2, zorder=1))
    ax_b1.scatter(kx, ky, s=4.0, c="#ff7a00", edgecolors="none", zorder=2)
    ax_b1.add_patch(Rectangle((0, 0), 0.055, 0.055, fc="none", ec="#7a1fa2", lw=1.5, ls="--", zorder=3))
    ax_b1.set_xlim(-0.01, 0.30); ax_b1.set_ylim(-0.01, 0.30)
    ax_b1.set_xlabel("$\\kappa_x$ ($\\times 10^{-6}$ m$^2$)", fontsize=10, fontweight="bold")
    ax_b1.set_ylabel("$\\kappa_y$ ($\\times 10^{-6}$ m$^2$)", fontsize=10, fontweight="bold")
    ax_b1.set_title("(b) Permeability space (2500 basic microstructures)", fontsize=11, fontweight="bold")
    ax_b1.grid(True, ls=":", alpha=0.5)
    ax_b1.set_aspect("equal")

    # (b) Right: Magnified main existence region [0, 0.055] x 10^-6 m^2
    ax_b2 = fig.add_subplot(gs[0, 3:6])
    ax_b2.set_facecolor("#eef6ff")
    m_zoom = (kx <= 0.056) & (ky <= 0.056)
    ax_b2.scatter(kx[m_zoom], ky[m_zoom], s=7.0, c="#ff7a00", edgecolors="none", zorder=2)
    ax_b2.set_xlim(-0.001, 0.055); ax_b2.set_ylim(-0.001, 0.055)
    ax_b2.set_xlabel("$\\kappa_x$ ($\\times 10^{-6}$ m$^2$)", fontsize=10, fontweight="bold")
    ax_b2.set_ylabel("$\\kappa_y$ ($\\times 10^{-6}$ m$^2$)", fontsize=10, fontweight="bold")
    ax_b2.set_title("Main existence region of target permeability", fontsize=11, fontweight="bold")
    ax_b2.grid(True, ls=":", alpha=0.5)
    ax_b2.set_aspect("equal")
    for sp_ in ax_b2.spines.values():
        sp_.set_edgecolor("#7a1fa2"); sp_.set_linewidth(1.6); sp_.set_linestyle("--")

    # (c) Circular & (d) Complex-shaped permeability error maps
    specs = [
        (1, 0, "circ_cloak", "Cloak", 0.09, "(c)"),
        (1, 2, "circ_conc",  "Concentrator", 0.09, ""),
        (1, 4, "circ_rot",   "Rotator", 0.18, ""),
        (2, 0, "comp_cloak", "Complex Cloak", 0.09, "(d)"),
        (2, 2, "comp_conc",  "Complex Concentrator", 0.09, ""),
        (2, 4, "comp_rot",   "Complex Rotator", 0.09, ""),
    ]
    for r, c, key, title, vmax, tag in specs:
        ax = fig.add_subplot(gs[r, c:c + 2])
        des = designs[key]
        im = ax.imshow(des["sigma_map"].T, origin="lower", cmap=PARULA_CMAP, vmin=0.0, vmax=vmax)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{title} (avg $\\sigma$ = {100*des['avg_sigma']:.2f}%)", fontsize=10, fontweight="bold")
        if tag:
            ax.set_ylabel(f"{tag}  Permeability error $\\sigma$", fontsize=10, fontweight="bold")
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_ticks(np.linspace(0.0, vmax, 4))
        cb.ax.tick_params(labelsize=8)

    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# FIG. 4: Numerical validation of 3 functional units (kappa_1, kappa_2, kappa_3)
# ==============================================================================
def plot_fig4(fig4_data, out_path):
    """Reproduce Fig. 4(a-l): Continuum pressure, 50x50 rotated lattice, EM pressure, and line comparison."""
    fig, axes = plt.subplots(3, 4, figsize=(15.5, 10.5), gridspec_kw={"width_ratios": [1.05, 1.0, 1.05, 1.35]})
    keys = ["k1", "k2", "k3"]
    labels = [("a", "d", "g", "j"), ("b", "e", "h", "k"), ("c", "f", "i", "l")]
    line_colors = ["#f4b183", "#d69ee8", "#9dc3e6"]
    dot_colors = ["#843c0c", "#5b1a7a", "#1f4e79"]
    tex_mats = [
        "$\\kappa_1 / \\kappa_0 =$\n[  0.6525  -0.5697 ]\n[ -0.5697   2.0298 ]",
        "$\\kappa_2 / \\kappa_0 =$\n[  1.1219   0.7418 ]\n[  0.7418   1.3819 ]",
        "$\\kappa_3 / \\kappa_0 =$\n[  1.9499   0.2190 ]\n[  0.2190   0.5375 ]",
    ]

    for row, key in enumerate(keys):
        d = fig4_data[key]
        c_res, e_res, m = d["cont"], d["em"], d["match"]
        la, ld, lg, lj = labels[row]
        ext = [-2.0, 2.0, -2.0, 2.0]

        # Col 1 (a-c): Continuum simulation
        ax = axes[row, 0]
        im = ax.imshow(c_res["P"].T, origin="lower", extent=ext, cmap=WAVELIGHT_CMAP, vmin=0.0, vmax=1.0)
        XP, YP = np.meshgrid(c_res["xs"], c_res["ys"], indexing="ij")
        ax.contour(XP, YP, c_res["P"], levels=np.linspace(0.1, 0.9, 9), colors="white", linewidths=0.9)
        ax.plot([-2.0, 2.0], [-2.0, 2.0], color="red", lw=1.6)
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(-0.18, 0.98, f"({la})", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
        if row == 0:
            ax.set_title("Continuum simulation", fontsize=11, fontweight="bold", pad=8)
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_ticks([0.0, 1.0]); cb.set_ticklabels(["0", "1 Pa"]); cb.ax.tick_params(labelsize=8)

        # Col 2 (d-f): 50x50 periodic microstructure + single unit inset
        ax = axes[row, 1]
        # Display solid as white and fluid as slate-blue (#7c96c2)
        rgb = np.empty((*e_res["solid"].shape, 3), dtype=float)
        rgb[e_res["solid"]] = [1.0, 1.0, 1.0]
        rgb[~e_res["solid"]] = [0.486, 0.588, 0.761]
        ax.imshow(np.transpose(rgb, (1, 0, 2)), origin="lower", extent=ext)
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(-0.16, 0.98, f"({ld})", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
        if row == 0:
            ax.set_title("Periodic microstructures", fontsize=11, fontweight="bold", pad=8)
        # Lower-right inset showing single rotated functional unit
        ins = ax.inset_axes([0.62, 0.02, 0.36, 0.36])
        ins.set_facecolor("#7c96c2")
        hw, hh = 0.5 * m["w"], 0.5 * m["h"]
        c, s = np.cos(m["theta"]), np.sin(m["theta"])
        pts = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
        rot = np.column_stack([pts[:, 0] * c - pts[:, 1] * s, pts[:, 0] * s + pts[:, 1] * c])
        ins.add_patch(Polygon(rot, closed=True, facecolor="white", edgecolor="none"))
        ins.set_xlim(-0.5, 0.5); ins.set_ylim(-0.5, 0.5); ins.set_aspect("equal")
        ins.set_xticks([]); ins.set_yticks([])
        for sp_ in ins.spines.values():
            sp_.set_edgecolor("white"); sp_.set_linewidth(0.8)
        ax.text(0.80, 0.40, "50×50", transform=ax.transAxes, color="red", fontsize=9, fontweight="bold", ha="center")

        # Col 3 (g-i): EM simulation pressure field + black isobars + red diagonal
        ax = axes[row, 2]
        P_disp = np.ma.masked_where(e_res["solid"], e_res["P"])
        cmap_em = WAVELIGHT_CMAP.copy()
        cmap_em.set_bad("#1a1a2e")
        im_e = ax.imshow(P_disp.T, origin="lower", extent=ext, cmap=cmap_em, vmin=0.0, vmax=1.0)
        P_sm = _smooth_inpaint(e_res["P"], e_res["fluid"], sigma=0.65 * (e_res["N"] / N_UNITS))
        XE, YE = np.meshgrid(e_res["xc"], e_res["yc"], indexing="ij")
        ax.contour(XE, YE, P_sm, levels=np.linspace(0.1, 0.9, 9), colors="black", linewidths=0.85)
        ax.plot([-2.0, 2.0], [-2.0, 2.0], color="red", lw=1.6)
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(-0.18, 0.98, f"({lg})", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
        if row == 0:
            ax.set_title("EM simulation", fontsize=11, fontweight="bold", pad=8)
        cb_e = plt.colorbar(im_e, ax=ax, fraction=0.046, pad=0.03)
        cb_e.set_ticks([0.0, 1.0]); cb_e.set_ticklabels(["0", "1 Pa"]); cb_e.ax.tick_params(labelsize=8)

        # Col 4 (j-l): Diagonal pressure profile comparison
        ax = axes[row, 3]
        Lc, Pc = extract_diagonal_profile(c_res["xs"], c_res["ys"], c_res["P"], n_samples=120)
        Le, Pe = extract_diagonal_profile(e_res["xc"], e_res["yc"], e_res["P"], n_samples=26)
        ax.plot(Lc, Pc, color=line_colors[row], lw=4.5, label="Continuum simulation", zorder=1)
        ax.scatter(Le, Pe, s=26, color=dot_colors[row], edgecolors="white", lw=0.4, label="EM simulation", zorder=2)
        ax.set_xlim(-0.1, 6.0); ax.set_ylim(-0.05, 1.10)
        ax.set_xlabel("L (mm)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Pressure (Pa)", fontsize=9.5, fontweight="bold")
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        ax.text(0.05, 0.06, tex_mats[row], transform=ax.transAxes, fontsize=7.6,
                family="monospace", va="bottom",
                bbox=dict(fc="white", ec="#cccccc", lw=0.6, alpha=0.90, pad=2.5))
        ax.text(-0.16, 0.98, f"({lj})", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
        ax.grid(True, ls=":", alpha=0.35)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# Helper: Shell permeability tensor row (used in Figs. 5a-c and 6a-c)
# ==============================================================================
def _plot_tensor_trio(axes_row, device_key, row_label, row_name, show_col_titles=False):
    """Plot (kxx/k0, kxy/k0, kyy/k0) inside the metamaterial shell R1 < r < R2."""
    N = 320
    g = np.linspace(-1.65, 1.65, N)
    X, Y = np.meshgrid(g, g, indexing="ij")
    _, shell, _ = device_region_masks(X, Y, device_key)
    Kxx, Kxy, Kyy = permeability_tensor_field(X, Y, device_key, mode="paper")

    titles = [r"$\kappa_{xx}/\kappa_0$", r"$\kappa_{xy}/\kappa_0$", r"$\kappa_{yy}/\kappa_0$"]
    ext = [-1.65, 1.65, -1.65, 1.65]
    cmap_w = WAVELIGHT_CMAP.copy()
    cmap_w.set_bad("white")

    for k, (arr, t) in enumerate(zip([Kxx, Kxy, Kyy], titles)):
        ax = axes_row[k]
        vals = arr[shell]
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        masked = np.ma.masked_where(~shell, arr)
        im = ax.imshow(masked.T, origin="lower", extent=ext, cmap=cmap_w, vmin=vmin, vmax=vmax)
        _plot_shape_curves(ax, device_key, color="black", lw=0.85)
        ax.set_xticks([]); ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        if show_col_titles:
            ax.set_title(t, fontsize=11.5, fontweight="bold", pad=6)
        if k == 0:
            ax.text(-0.14, 0.96, f"({row_label})", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")
            ax.set_ylabel(row_name, fontsize=10.5, fontweight="bold")
        cb = plt.colorbar(im, ax=ax, orientation="horizontal", fraction=0.055, pad=0.03)
        cb.ax.tick_params(labelsize=7.5)


def _plot_em_row(axes_row, device_key, direction, cont_res, em_res,
                 lbl_p, lbl_v, lbl_c, row_name, show_headers=False):
    """Plot one row of EM validation: Pressure | Flow (quadrant) | Streamlines (quadrant) | Line profile."""
    ext = [-2.0, 2.0, -2.0, 2.0]
    ax_p, ax_v, ax_s, ax_c = axes_row

    # 1. EM Pressure field + black isobars
    P_disp = np.ma.masked_where(em_res["solid"], em_res["P"])
    cmap_em = WAVELIGHT_CMAP.copy()
    cmap_em.set_bad("#141428")
    im_p = ax_p.imshow(P_disp.T, origin="lower", extent=ext, cmap=cmap_em, vmin=0.0, vmax=1.0)
    P_sm = _smooth_inpaint(em_res["P"], em_res["fluid"], sigma=0.65 * (em_res["N"] / N_UNITS))
    XE, YE = np.meshgrid(em_res["xc"], em_res["yc"], indexing="ij")
    ax_p.contour(XE, YE, P_sm, levels=np.linspace(0.1, 0.9, 9), colors="black", linewidths=0.85)
    _plot_shape_curves(ax_p, device_key, color="#222222", lw=0.65)
    _add_flow_arrow(ax_p, direction)
    ax_p.set_xticks([]); ax_p.set_yticks([])
    ax_p.text(-0.22, 0.98, f"({lbl_p})", transform=ax_p.transAxes, fontsize=11, fontweight="bold", va="top")
    ax_p.set_ylabel(row_name, fontsize=10, fontweight="bold")
    if show_headers:
        ax_p.set_title("Pressure field\nEM simulation", fontsize=10.5, fontweight="bold", pad=6)
    cb_p = plt.colorbar(im_p, ax=ax_p, fraction=0.046, pad=0.03)
    cb_p.set_ticks([0.0, 1.0]); cb_p.set_ticklabels(["0", "1 Pa"]); cb_p.ax.tick_params(labelsize=7.5)

    # 2. EM Velocity field zoomed to bottom-left quadrant [-2, 0] x [-2, 0] (matching Figs. 5j-l & 7a-c, g-i)
    N = em_res["N"]
    Nh = N // 2
    q_sl = (slice(0, Nh), slice(0, Nh))
    q_ext = [-2.0, 0.0, -2.0, 0.0]

    V_q = np.ma.masked_where(em_res["solid"][q_sl], em_res["vmag_n"][q_sl])
    cmap_v = WAVELIGHT_CMAP.copy()
    cmap_v.set_bad("white")
    vmax_q = 2.0
    im_v = ax_v.imshow(V_q.T, origin="lower", extent=q_ext, cmap=cmap_v, vmin=0.0, vmax=vmax_q)
    _plot_shape_curves(ax_v, device_key, color="black", lw=0.8)
    ax_v.set_xlim(q_ext[0], q_ext[1]); ax_v.set_ylim(q_ext[2], q_ext[3])
    ax_v.set_xticks([]); ax_v.set_yticks([])
    if lbl_v:
        ax_v.text(-0.18, 0.98, f"({lbl_v})", transform=ax_v.transAxes, fontsize=11, fontweight="bold", va="top")
    if show_headers:
        ax_v.set_title("Flow field\nEM simulation", fontsize=10.5, fontweight="bold", pad=6)
    cb_v = plt.colorbar(im_v, ax=ax_v, fraction=0.046, pad=0.03)
    cb_v.ax.set_title("$v/v_b$", fontsize=8.5, fontweight="bold", pad=3)
    cb_v.ax.tick_params(labelsize=7.5)

    # 3. Simulated EM streamlines via exact 2D streamfunction on the same quadrant!
    psi_full = _compute_streamfunction(em_res["uc"], em_res["vc"], em_res["dx"], direction=direction)
    psi_q = psi_full[q_sl]
    Xq, Yq = np.meshgrid(em_res["xc"][q_sl[0]], em_res["yc"][q_sl[1]], indexing="ij")
    pmin, pmax = float(np.min(psi_q)), float(np.max(psi_q))
    levels = np.linspace(pmin + 0.03 * (pmax - pmin), pmax - 0.03 * (pmax - pmin), 24)
    ax_s.contour(Xq, Yq, psi_q, levels=levels, colors="#4169e1", linewidths=0.75)
    _plot_shape_curves(ax_s, device_key, color="black", lw=0.8)
    ax_s.set_xlim(q_ext[0], q_ext[1]); ax_s.set_ylim(q_ext[2], q_ext[3])
    ax_s.set_aspect("equal")
    ax_s.set_xticks([]); ax_s.set_yticks([])
    if show_headers:
        ax_s.set_title("Simulated streamlines", fontsize=10.5, fontweight="bold", pad=6)

    # 4. Observation line pressure comparison (Background vs Continuum vs EM)
    Lc, Pc, Pbg = extract_observation_line(cont_res, device_key)
    _, _, Le, Pe = extract_em_observation_line(em_res, device_key, n_samples=25)

    # Shaded regions: background, shell, target core along the observation line
    r1_fn, r2_fn, _, _ = get_device_boundaries(device_key)
    is_rot = "rot" in device_key
    horiz = (direction == "LR" and not is_rot) or (direction == "TB" and is_rot)
    if horiz:
        # Line goes from (-2, 0) [theta=pi] to (+2, 0) [theta=0]
        l_sh1, l_c1 = 2.0 - float(r2_fn(np.pi)), 2.0 - float(r1_fn(np.pi))
        l_c2, l_sh2 = 2.0 + float(r1_fn(0.0)),   2.0 + float(r2_fn(0.0))
    elif direction == "LR" and is_rot:
        # Line goes bottom-to-top from (0, -2) [theta=-pi/2] to (0, +2) [theta=+pi/2] (Figs. 5o & 7f)
        l_sh1, l_c1 = 2.0 - float(r2_fn(-0.5 * np.pi)), 2.0 - float(r1_fn(-0.5 * np.pi))
        l_c2, l_sh2 = 2.0 + float(r1_fn(0.5 * np.pi)),  2.0 + float(r2_fn(0.5 * np.pi))
    else:
        # Line goes top-to-bottom from (0, +2) [theta=+pi/2] to (0, -2) [theta=-pi/2] (Figs. 7j-k)
        l_sh1, l_c1 = 2.0 - float(r2_fn(0.5 * np.pi)),  2.0 - float(r1_fn(0.5 * np.pi))
        l_c2, l_sh2 = 2.0 + float(r1_fn(-0.5 * np.pi)), 2.0 + float(r2_fn(-0.5 * np.pi))

    ax_c.axvspan(0.0, l_sh1, color="#e9fcff", zorder=0)
    ax_c.axvspan(l_sh1, l_c1, color="#c2f4fc", zorder=0)
    ax_c.axvspan(l_c1, l_c2, color="#8deaf9", zorder=0)
    ax_c.axvspan(l_c2, l_sh2, color="#c2f4fc", zorder=0)
    ax_c.axvspan(l_sh2, 4.0, color="#e9fcff", zorder=0)

    ax_c.plot(Lc, Pbg, "k--", lw=1.2, label="Background", zorder=2)
    ax_c.plot(Lc, Pc, color="#ff8c00", lw=2.0, label="Continuum Simulation", zorder=3)
    ax_c.scatter(Le, Pe, s=24, color="#1f64e6", edgecolors="#0b2c6b", lw=0.5, label="EM Simulation", zorder=4)
    ax_c.set_xlim(0.0, 4.0)
    if is_rot:
        if "circ" in device_key:
            ax_c.set_ylim(0.30, 0.80)
        else:
            ax_c.set_ylim(0.40, 0.60)
            ax_c.set_yticks([0.40, 0.45, 0.50, 0.55, 0.60])
    else:
        ax_c.set_ylim(-0.05, 1.05)
    ax_c.set_xlabel("L (mm)", fontsize=9, fontweight="bold")
    ax_c.set_ylabel("Pressure (Pa)", fontsize=9, fontweight="bold")
    if is_rot:
        leg_loc = "upper right"
        ins_rect = [0.05, 0.06, 0.25, 0.31]
    else:
        leg_loc = "upper right"
        ins_rect = [0.11, 0.12, 0.28, 0.34]
    ax_c.legend(frameon=False, fontsize=7.5, loc=leg_loc)
    ax_c.text(-0.22, 0.98, f"({lbl_c})", transform=ax_c.transAxes, fontsize=11, fontweight="bold", va="top")
    ax_c.tick_params(labelsize=8)

    # Small schematic inset showing red observation line
    ins = ax_c.inset_axes(ins_rect)
    ins.set_facecolor("#a8c2e6")
    _plot_shape_curves(ins, device_key, color="#1d2f4a", lw=0.8)
    if horiz:
        ins.plot([-2.0, 2.0], [0.0, 0.0], color="red", lw=1.3)
    else:
        ins.plot([0.0, 0.0], [-2.0, 2.0], color="red", lw=1.3)
    ins.set_xlim(-2.0, 2.0); ins.set_ylim(-2.0, 2.0); ins.set_aspect("equal")
    ins.set_xticks([]); ins.set_yticks([])
    for sp_ in ins.spines.values():
        sp_.set_visible(False)


# ==============================================================================
# FIG. 5: Circular cloak, concentrator, and rotator (full composite)
# ==============================================================================
def plot_fig5(designs, cont_results, em_results, out_path):
    """Reproduce Fig. 5(a-o): Circular devices — tensors, assembled structures, EM fields, profiles."""
    fig = plt.figure(figsize=(15.5, 18.0))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[0.95, 1.05], hspace=0.14)

    # Top half: (a-f) 3 rows x 5 columns
    top = outer[0].subgridspec(3, 5, wspace=0.18, hspace=0.22)
    top_specs = [
        ("circ_cloak", "a", "d", "cloak"),
        ("circ_conc",  "b", "e", "concentrator"),
        ("circ_rot",   "c", "f", "rotator"),
    ]
    for r, (key, lt, ls, name) in enumerate(top_specs):
        axes_t = [fig.add_subplot(top[r, c]) for c in range(3)]
        _plot_tensor_trio(axes_t, key, lt, name, show_col_titles=(r == 0))

        ax_o = fig.add_subplot(top[r, 3])
        _draw_rotated_pillars(ax_o, designs[key], x_lim=(-2.0, 2.0), y_lim=(-2.0, 2.0), show_curves=True)
        zx0, zx1, zy0, zy1 = 0.24, 1.04, 0.24, 1.04
        ax_o.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec="red", lw=1.3, ls="--"))
        ax_o.text(-0.18, 0.98, f"({ls})", transform=ax_o.transAxes, fontsize=11, fontweight="bold", va="top")
        if r == 0:
            ax_o.set_title("Overall structure", fontsize=11, fontweight="bold", pad=6)

        ax_z = fig.add_subplot(top[r, 4])
        _draw_rotated_pillars(ax_z, designs[key], x_lim=(zx0, zx1), y_lim=(zy0, zy1), show_curves=False)
        if r == 0:
            ax_z.set_title("Enlarged view", fontsize=11, fontweight="bold", pad=6)

    # Bottom half: (g-o) 3 rows x 4 columns
    bot = outer[1].subgridspec(3, 4, width_ratios=[1.05, 1.05, 0.95, 1.30], wspace=0.32, hspace=0.28)
    bot_specs = [
        ("circ_cloak", "g", "j", "m", "cloak"),
        ("circ_conc",  "h", "k", "n", "concentrator"),
        ("circ_rot",   "i", "l", "o", "rotator"),
    ]
    for r, (key, lp, lv, lc, name) in enumerate(bot_specs):
        axes_b = [fig.add_subplot(bot[r, c]) for c in range(4)]
        _plot_em_row(
            axes_b, key, "LR", cont_results[(key, "LR")], em_results[(key, "LR")],
            lp, lv, lc, name, show_headers=(r == 0),
        )

    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# FIG. 6: Complex-shaped cloak, concentrator, and rotator (tensors + structures)
# ==============================================================================
def plot_fig6(designs, out_path):
    """Reproduce Fig. 6(a-f): Complex-shaped devices — permeability tensors & assembled structures."""
    fig = plt.figure(figsize=(15.5, 9.2))
    gs = GridSpec(3, 5, figure=fig, wspace=0.18, hspace=0.22)
    specs = [
        ("comp_cloak", "a", "d", "cloak"),
        ("comp_conc",  "b", "e", "concentrator"),
        ("comp_rot",   "c", "f", "rotator"),
    ]
    for r, (key, lt, ls, name) in enumerate(specs):
        axes_t = [fig.add_subplot(gs[r, c]) for c in range(3)]
        _plot_tensor_trio(axes_t, key, lt, name, show_col_titles=(r == 0))

        ax_o = fig.add_subplot(gs[r, 3])
        _draw_rotated_pillars(ax_o, designs[key], x_lim=(-2.0, 2.0), y_lim=(-2.0, 2.0), show_curves=True)
        zx0, zx1, zy0, zy1 = 0.24, 1.12, 0.08, 0.96
        ax_o.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec="red", lw=1.3, ls="--"))
        ax_o.text(-0.18, 0.98, f"({ls})", transform=ax_o.transAxes, fontsize=11, fontweight="bold", va="top")
        if r == 0:
            ax_o.set_title("Overall structure", fontsize=11, fontweight="bold", pad=6)

        ax_z = fig.add_subplot(gs[r, 4])
        _draw_rotated_pillars(ax_z, designs[key], x_lim=(zx0, zx1), y_lim=(zy0, zy1), show_curves=False)
        if r == 0:
            ax_z.set_title("Enlarged view", fontsize=11, fontweight="bold", pad=6)

    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# FIG. 7: Omnidirectional EM validation for complex-shaped devices (L->R and T->B)
# ==============================================================================
def plot_fig7(cont_results, em_results, out_path):
    """Reproduce Fig. 7(a-l): Complex-shaped devices under left-to-right and top-to-bottom inflows."""
    fig = plt.figure(figsize=(15.5, 20.0))
    gs = GridSpec(6, 4, figure=fig, width_ratios=[1.05, 1.05, 0.95, 1.30], wspace=0.32, hspace=0.28)
    specs = [
        ("comp_cloak", "LR", "a", "", "d", "cloak (L→R)"),
        ("comp_conc",  "LR", "b", "", "e", "concentrator (L→R)"),
        ("comp_rot",   "LR", "c", "", "f", "rotator (L→R)"),
        ("comp_cloak", "TB", "g", "", "j", "cloak (T→B)"),
        ("comp_conc",  "TB", "h", "", "k", "concentrator (T→B)"),
        ("comp_rot",   "TB", "i", "", "l", "rotator (T→B)"),
    ]
    for r, (key, direction, lp, lv, lc, name) in enumerate(specs):
        axes_r = [fig.add_subplot(gs[r, c]) for c in range(4)]
        _plot_em_row(
            axes_r, key, direction, cont_results[(key, direction)], em_results[(key, direction)],
            lp, lv, lc, name, show_headers=(r == 0),
        )

    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
