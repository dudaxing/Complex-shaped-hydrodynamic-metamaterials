"""High-Resolution Geometry & Pore-Scale Flow Showcase for Track B2:
  1) figV45a_square_d4_2louver_showcase.png  — Square D4 Staggered 2-Louver Split-Vane Micropillars
  2) figV45b_hexagonal_d6_lattice_showcase.png — Equal-Area Hexagonal D6 Fixed Lattice

Generates unit-cell anatomy, exact cut-cell periodic Stokes flow comparisons (speed + streamlines),
4-orientation database galleries, and full-device / 5x zoomed shell blueprints.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Polygon as MplPolygon, Rectangle, Circle, FancyArrowPatch, RegularPolygon
from matplotlib.collections import PatchCollection

from reproduction.geometry import DOMAIN_SIZE_MM, N_UNITS, CIRC_R1, CIRC_R2
from reproduction.plotting import _plot_shape_curves
from .study_theory import minimum_distortion_tensor_field
from .study_microscale import spd_distance_2x2
from .study_v2 import _cutcell_alpha
from .study_v4 import K0_DB_REF_N40_DIMLESS
from .study_v6_tomas_micro import (
    PITCH_UM, BG_PILLAR_W, shape_world_polygon, shape_local_polygon,
    eval_shape_sdf_world, capsule_sdf_world,
)
from .study_v6_tomas_macro import _spd_log_embed_3d
from .study_layer3_and_lattice_breakthrough import (
    HEX_PITCH_RATIO, HEX_PITCH_UM, _two_louver_centers, _two_louver_sdf_periodic,
)


# ------------------------------------------------------------------------------
# Exact Periodic Cut-Cell Stokes Flow Field Solvers (Returning Velocity Grids)
# ------------------------------------------------------------------------------
def solve_square_periodic_flow_field(sdf_fn, N=64, drive_angle_deg=22.5, alpha_min=0.05):
    """Solve exact N x N periodic cut-cell Stokes driven by a unit body force at drive_angle_deg.
    Returns cell-centered (XC, YC, U_c, V_c, solid, Kxx, Kxy, Kyy)."""
    dx = 1.0 / N
    xc = (np.arange(N) + 0.5) * dx
    xf = np.arange(N) * dx
    XC, YC = np.meshgrid(xc, xc, indexing="ij")
    XU, YU = np.meshgrid(xf, xc, indexing="ij")
    XV, YV = np.meshgrid(xc, xf, indexing="ij")

    sp_ = sdf_fn(XC, YC)
    su_ = sdf_fn(XU, YU)
    sv_ = sdf_fn(XV, YV)
    solid = sp_ <= 0.0
    p_act = ~solid
    u_act = (~solid) & (~np.roll(solid, 1, axis=0)) & (su_ > 0.0)
    v_act = (~solid) & (~np.roll(solid, 1, axis=1)) & (sv_ > 0.0)
    ui, uj = np.where(u_act); vi, vj = np.where(v_act)
    e_src = np.concatenate([((ui - 1) % N) * N + uj, vi * N + ((vj - 1) % N)])
    e_dst = np.concatenate([ui * N + uj, vi * N + vj])
    G = sp.coo_matrix((np.ones(len(e_src), dtype=np.int8), (e_src, e_dst)), shape=(N * N, N * N))
    _, labels = connected_components(G, directed=False)
    lab2d = labels.reshape(N, N)
    act_labs, counts = np.unique(lab2d[p_act], return_counts=True)
    keep_labs = act_labs[counts >= 4]
    p_act = p_act & np.isin(lab2d, keep_labs)
    u_act = u_act & p_act & np.roll(p_act, 1, axis=0)
    v_act = v_act & p_act & np.roll(p_act, 1, axis=1)
    p_free = p_act.copy()
    for lb in keep_labs:
        pic, pjc = np.where(p_act & (lab2d == lb))
        if len(pic) > 0:
            p_free[pic[0], pjc[0]] = False

    nu, nv, npf = int(u_act.sum()), int(v_act.sum()), int(p_free.sum())
    u_id = -np.ones((N, N), dtype=int); u_id[u_act] = np.arange(nu)
    v_id = -np.ones((N, N), dtype=int); v_id[v_act] = np.arange(nv) + nu
    p_id = -np.ones((N, N), dtype=int); p_id[p_free] = np.arange(npf) + nu + nv
    ndof = nu + nv + npf

    rows, cols, vals = [], [], []
    def add(r, c, v): rows.append(r); cols.append(c); vals.append(v)

    ui, uj = np.where(u_act); r_u = u_id[ui, uj]; diag_u = np.full(nu, 4.0)
    for di in (-1, 1):
        ni = (ui + di) % N; c = u_id[ni, uj]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(su_[ui[~m], uj[~m]], su_[ni[~m], uj[~m]], alpha_min); diag_u[~m] += (1.0 / a - 1.0)
    for dj in (-1, 1):
        nj = (uj + dj) % N; c = u_id[ui, nj]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(su_[ui[~m], uj[~m]], su_[ui[~m], nj[~m]], alpha_min); diag_u[~m] += (1.0 / a - 1.0)
    add(r_u, r_u, diag_u)
    cp1 = p_id[ui, uj]; m1 = cp1 >= 0; add(r_u[m1], cp1[m1], np.ones(int(m1.sum())))
    cp0 = p_id[(ui - 1) % N, uj]; m0 = cp0 >= 0; add(r_u[m0], cp0[m0], -np.ones(int(m0.sum())))

    vi, vj = np.where(v_act); r_v = v_id[vi, vj]; diag_v = np.full(nv, 4.0)
    for dj in (-1, 1):
        nj = (vj + dj) % N; c = v_id[vi, nj]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(sv_[vi[~m], vj[~m]], sv_[vi[~m], nj[~m]], alpha_min); diag_v[~m] += (1.0 / a - 1.0)
    for di in (-1, 1):
        ni = (vi + di) % N; c = v_id[ni, vj]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(sv_[vi[~m], vj[~m]], sv_[ni[~m], vj[~m]], alpha_min); diag_v[~m] += (1.0 / a - 1.0)
    add(r_v, r_v, diag_v)
    cp1 = p_id[vi, vj]; m1 = cp1 >= 0; add(r_v[m1], cp1[m1], np.ones(int(m1.sum())))
    cp0 = p_id[vi, (vj - 1) % N]; m0 = cp0 >= 0; add(r_v[m0], cp0[m0], -np.ones(int(m0.sum())))

    pi, pj = np.where(p_free); r_p = p_id[pi, pj]
    for c, sgn in [(u_id[(pi + 1) % N, pj], -1.0), (u_id[pi, pj], 1.0),
                   (v_id[pi, (pj + 1) % N], -1.0), (v_id[pi, pj], 1.0)]:
        m = c >= 0; add(r_p[m], c[m], np.full(int(m.sum()), sgn))

    A_csc = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof)).tocsc()
    lu = spla.splu(A_csc)
    rhs_x = np.zeros(ndof); rhs_x[:nu] = dx * dx
    rhs_y = np.zeros(ndof); rhs_y[nu:nu + nv] = dx * dx
    sx = lu.solve(rhs_x); sy = lu.solve(rhs_y)

    kxx = float(np.sum(sx[:nu])) / (N * N) / K0_DB_REF_N40_DIMLESS
    kyy = float(np.sum(sy[nu:nu + nv])) / (N * N) / K0_DB_REF_N40_DIMLESS
    kxy = 0.5 * (float(np.sum(sy[:nu])) + float(np.sum(sx[nu:nu + nv]))) / (N * N) / K0_DB_REF_N40_DIMLESS

    # Linear combination for unit body force at drive_angle_deg
    cd, sd = np.cos(np.radians(drive_angle_deg)), np.sin(np.radians(drive_angle_deg))
    sol = cd * sx + sd * sy
    u_face = np.zeros((N, N), dtype=float); u_face[u_act] = sol[:nu]
    v_face = np.zeros((N, N), dtype=float); v_face[v_act] = sol[nu:nu + nv]
    U_c = 0.5 * (u_face + np.roll(u_face, -1, axis=0)) / K0_DB_REF_N40_DIMLESS
    V_c = 0.5 * (v_face + np.roll(v_face, -1, axis=1)) / K0_DB_REF_N40_DIMLESS
    U_c[solid] = 0.0; V_c[solid] = 0.0
    return {"xc": xc, "U": U_c, "V": V_c, "solid": solid, "Kxx": kxx, "Kxy": kxy, "Kyy": kyy}


def solve_hex_periodic_flow_field(shape_id, pv, Nx=52, drive_angle_deg=60.0, alpha_min=0.05):
    """Solve exact 1:sqrt(3) centered-rectangular periodic cut-cell Stokes flow for Hexagonal D6."""
    Lx = HEX_PITCH_RATIO
    Ly = np.sqrt(3.0) * HEX_PITCH_RATIO
    Ny = int(round(Nx * np.sqrt(3.0)))
    dx = Lx / Nx; dy = Ly / Ny
    xc = (np.arange(Nx) + 0.5) * dx; xf = np.arange(Nx) * dx
    yc = (np.arange(Ny) + 0.5) * dy; yf = np.arange(Ny) * dy
    XC, YC = np.meshgrid(xc, yc, indexing="ij")
    XU, YU = np.meshgrid(xf, yc, indexing="ij")
    XV, YV = np.meshgrid(xc, yf, indexing="ij")

    pv = np.asarray(pv, dtype=float)
    pl = shape_local_polygon(shape_id, pv, n_pts=88) if shape_id in (4, 5) else None
    base_sites = [(0.5 * Lx, 0.25 * Ly), (0.0, 0.75 * Ly)]

    def eval_hex_per(X, Y):
        d = np.full_like(X, 1e9, dtype=float)
        for bx, by in base_sites:
            for ox in (-1.0, 0.0, 1.0):
                for oy in (-1.0, 0.0, 1.0):
                    cx, cy = bx + ox * Lx, by + oy * Ly
                    if cx < -1.3 or cx > Lx + 1.3 or cy < -1.3 or cy > Ly + 1.3:
                        continue
                    d = np.minimum(d, eval_shape_sdf_world(X, Y, cx, cy, shape_id, pv, pl))
        return d

    sp_ = eval_hex_per(XC, YC); su_ = eval_hex_per(XU, YU); sv_ = eval_hex_per(XV, YV)
    solid = sp_ <= 0.0
    p_act = ~solid
    u_act = (~solid) & (~np.roll(solid, 1, axis=0)) & (su_ > 0.0)
    v_act = (~solid) & (~np.roll(solid, 1, axis=1)) & (sv_ > 0.0)
    ui, uj = np.where(u_act); vi, vj = np.where(v_act)
    e_src = np.concatenate([((ui - 1) % Nx) * Ny + uj, vi * Ny + ((vj - 1) % Ny)])
    e_dst = np.concatenate([ui * Ny + uj, vi * Ny + vj])
    G = sp.coo_matrix((np.ones(len(e_src), dtype=np.int8), (e_src, e_dst)), shape=(Nx * Ny, Nx * Ny))
    _, labels = connected_components(G, directed=False)
    lab2d = labels.reshape(Nx, Ny)
    act_labs, counts = np.unique(lab2d[p_act], return_counts=True)
    keep_labs = act_labs[counts >= 4]
    p_act = p_act & np.isin(lab2d, keep_labs)
    u_act = u_act & p_act & np.roll(p_act, 1, axis=0)
    v_act = v_act & p_act & np.roll(p_act, 1, axis=1)
    p_free = p_act.copy()
    for lb in keep_labs:
        pic, pjc = np.where(p_act & (lab2d == lb))
        if len(pic) > 0:
            p_free[pic[0], pjc[0]] = False

    nu, nv, npf = int(u_act.sum()), int(v_act.sum()), int(p_free.sum())
    u_id = -np.ones((Nx, Ny), dtype=int); u_id[u_act] = np.arange(nu)
    v_id = -np.ones((Nx, Ny), dtype=int); v_id[v_act] = np.arange(nv) + nu
    p_id = -np.ones((Nx, Ny), dtype=int); p_id[p_free] = np.arange(npf) + nu + nv
    ndof = nu + nv + npf

    cx_m = dy / dx; cy_m = dx / dy
    rows, cols, vals = [], [], []
    def add(r, c, v): rows.append(r); cols.append(c); vals.append(v)

    ui, uj = np.where(u_act); r_u = u_id[ui, uj]; diag_u = np.full(nu, 2.0 * (cx_m + cy_m))
    for di in (-1, 1):
        ni = (ui + di) % Nx; c = u_id[ni, uj]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -cx_m))
        if (~m).any():
            a = _cutcell_alpha(su_[ui[~m], uj[~m]], su_[ni[~m], uj[~m]], alpha_min); diag_u[~m] += cx_m * (1.0 / a - 1.0)
    for dj in (-1, 1):
        nj = (uj + dj) % Ny; c = u_id[ui, nj]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -cy_m))
        if (~m).any():
            a = _cutcell_alpha(su_[ui[~m], uj[~m]], su_[ui[~m], nj[~m]], alpha_min); diag_u[~m] += cy_m * (1.0 / a - 1.0)
    add(r_u, r_u, diag_u)
    cp1 = p_id[ui, uj]; m1 = cp1 >= 0; add(r_u[m1], cp1[m1], np.full(int(m1.sum()), dy))
    cp0 = p_id[(ui - 1) % Nx, uj]; m0 = cp0 >= 0; add(r_u[m0], cp0[m0], np.full(int(m0.sum()), -dy))

    vi, vj = np.where(v_act); r_v = v_id[vi, vj]; diag_v = np.full(nv, 2.0 * (cx_m + cy_m))
    for dj in (-1, 1):
        nj = (vj + dj) % Ny; c = v_id[vi, nj]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -cy_m))
        if (~m).any():
            a = _cutcell_alpha(sv_[vi[~m], vj[~m]], sv_[vi[~m], nj[~m]], alpha_min); diag_v[~m] += cy_m * (1.0 / a - 1.0)
    for di in (-1, 1):
        ni = (vi + di) % Nx; c = v_id[ni, vj]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -cx_m))
        if (~m).any():
            a = _cutcell_alpha(sv_[vi[~m], vj[~m]], sv_[ni[~m], vj[~m]], alpha_min); diag_v[~m] += cx_m * (1.0 / a - 1.0)
    add(r_v, r_v, diag_v)
    cp1 = p_id[vi, vj]; m1 = cp1 >= 0; add(r_v[m1], cp1[m1], np.full(int(m1.sum()), dx))
    cp0 = p_id[vi, (vj - 1) % Ny]; m0 = cp0 >= 0; add(r_v[m0], cp0[m0], np.full(int(m0.sum()), -dx))

    pi, pj = np.where(p_free); r_p = p_id[pi, pj]
    for c, cf in [(u_id[(pi + 1) % Nx, pj], -dy), (u_id[pi, pj], dy),
                  (v_id[pi, (pj + 1) % Ny], -dx), (v_id[pi, pj], dx)]:
        m = c >= 0; add(r_p[m], c[m], np.full(int(m.sum()), cf))

    A_csc = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof)).tocsc()
    lu = spla.splu(A_csc)
    rhs_x = np.zeros(ndof); rhs_x[:nu] = dx * dy
    rhs_y = np.zeros(ndof); rhs_y[nu:nu + nv] = dx * dy
    sx = lu.solve(rhs_x); sy = lu.solve(rhs_y)

    kxx = float(np.sum(sx[:nu])) / (Nx * Ny) / K0_DB_REF_N40_DIMLESS
    kyy = float(np.sum(sy[nu:nu + nv])) / (Nx * Ny) / K0_DB_REF_N40_DIMLESS
    kxy = 0.5 * (float(np.sum(sy[:nu])) + float(np.sum(sx[nu:nu + nv]))) / (Nx * Ny) / K0_DB_REF_N40_DIMLESS

    cd, sd = np.cos(np.radians(drive_angle_deg)), np.sin(np.radians(drive_angle_deg))
    sol = cd * sx + sd * sy
    u_face = np.zeros((Nx, Ny), dtype=float); u_face[u_act] = sol[:nu]
    v_face = np.zeros((Nx, Ny), dtype=float); v_face[v_act] = sol[nu:nu + nv]
    U_c = 0.5 * (u_face + np.roll(u_face, -1, axis=0)) / K0_DB_REF_N40_DIMLESS
    V_c = 0.5 * (v_face + np.roll(v_face, -1, axis=1)) / K0_DB_REF_N40_DIMLESS
    U_c[solid] = 0.0; V_c[solid] = 0.0
    return {"xc": xc, "yc": yc, "Lx": Lx, "Ly": Ly, "U": U_c, "V": V_c, "solid": solid,
            "Kxx": kxx, "Kxy": kxy, "Kyy": kyy}


def _tensor_xi_psi(kxx, kxy, kyy):
    tr = kxx + kyy; det = kxx * kyy - kxy * kxy
    l1 = 0.5 * (tr + np.sqrt(max(tr * tr - 4.0 * det, 0.0)))
    l2 = max(det / max(l1, 1e-12), 1e-12)
    xi = 0.5 * np.log(l1 / l2)
    psi = float((0.5 * np.degrees(np.arctan2(2.0 * kxy, kxx - kyy)) + 1e-6) % 180.0)
    if psi > 179.95:
        psi = 0.0
    return float(xi), psi, float(l1), float(l2)


def _draw_two_louver_polygons(ax, cx, cy, w, h, th, sep, stag, scale=1.0,
                              fc="#D98200", ec="#1B2631", lw=0.7, zorder=4):
    """Draw the two parallel staggered capsule vanes centered around (cx, cy) scaled by `scale`."""
    c, s = np.cos(th), np.sin(th)
    dx = (stag * c - sep * s) * scale
    dy = (stag * s + sep * c) * scale
    pv = np.array([w * scale, h * scale, th, 0, 0, 0, 0, 0, 0], dtype=float)
    polys = []
    for sgn in (-1.0, 1.0):
        pts = shape_world_polygon(2, pv, cx + sgn * dx, cy + sgn * dy, n_pts=44)
        p = MplPolygon(pts, closed=True, fc=fc, ec=ec, lw=lw, zorder=zorder)
        ax.add_patch(p)
        polys.append(pts)
    return polys


def _hex_ws_vertices(cx, cy, a_hex):
    """Return the 6 vertices of the hexagonal Wigner-Seitz cell around (cx, cy) for flat-row spacing a_hex.
    Nearest neighbors lie at angles 0, 60, 120, 180, 240, 300 deg -> Wigner-Seitz corners at 30, 90, 150, ... deg!"""
    R_ws = a_hex / np.sqrt(3.0)
    angs = np.radians(np.arange(6) * 60.0 + 30.0)
    return np.column_stack([cx + R_ws * np.cos(angs), cy + R_ws * np.sin(angs)])


# ------------------------------------------------------------------------------
# FIGURE 1: Square D4 Staggered 2-Louver Split-Vane Showcase
# ------------------------------------------------------------------------------
def build_figV45a_2louver_showcase(out_path):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.6,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    lv = np.load("verification/data/stokes_full_tensor_two_louver_N40.npz")
    fig = plt.figure(figsize=(18.2, 12.6), dpi=230)
    gs = GridSpec(2, 2, figure=fig, left=0.045, right=0.930, top=0.865, bottom=0.050,
                  wspace=0.20, hspace=0.30)
    fig.suptitle(
        "Square $D_4$ Staggered 2-Louver (Split-Vane) Micropillar — Unit-Cell Anatomy, Pore-Scale Flow & Full-Shell Assembly\n"
        "Strict Dual Manufacturability ($h_{\\mathrm{vane}} \\geq 8.0\\,\\mu\\mathrm{m}$, $g_{\\mathrm{intra}}, g_{\\mathrm{per}} \\geq 8.0\\,\\mu\\mathrm{m}$; $a_{\\mathrm{sq}} = 80\\,\\mu\\mathrm{m}$, 22,224 Stokes DB Entries)",
        fontsize=11.6, fontweight="bold", y=0.968,
    )

    # ==========================================================================
    # (a) Annotated Unit-Cell Anatomy (80 x 80 um) + Transverse Wall Budget
    # ==========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor("#F2F6FA")
    # Use the actual 22.5-deg champion: w=0.60, h=0.12, th=45 deg, sep=0.24, stag=-0.08
    w_c, h_c, th_c, sep_c, stag_c = 0.60, 0.12, np.radians(45.0), 0.24, -0.08
    # Draw faint periodic neighbor ghost cells around [0, 80]^2 so inter-cell gap is visible!
    for ox in (-80.0, 0.0, 80.0):
        for oy in (-80.0, 0.0, 80.0):
            if ox == 0.0 and oy == 0.0:
                continue
            _draw_two_louver_polygons(ax_a, 40.0 + ox, 40.0 + oy, w_c, h_c, th_c, sep_c, stag_c,
                                      scale=PITCH_UM, fc="#DCE4EC", ec="#95A5A6", lw=0.6, zorder=2)
    # Central square unit cell box
    ax_a.add_patch(Rectangle((0, 0), 80, 80, fill=False, ec="#1B2631", ls="--", lw=1.4, zorder=3))
    # Central 2-louver pair
    _draw_two_louver_polygons(ax_a, 40.0, 40.0, w_c, h_c, th_c, sep_c, stag_c,
                              scale=PITCH_UM, fc="#E69F00", ec="#1B2631", lw=1.2, zorder=5)
    # Mark centers and local axes
    c_t, s_t = np.cos(th_c), np.sin(th_c)
    dx_um = (stag_c * c_t - sep_c * s_t) * PITCH_UM
    dy_um = (stag_c * s_t + sep_c * c_t) * PITCH_UM
    c1 = np.array([40.0 - dx_um, 40.0 - dy_um])
    c2 = np.array([40.0 + dx_um, 40.0 + dy_um])
    ax_a.plot([c1[0], c2[0]], [c1[1], c2[1]], color="#7F8C8D", ls=":", lw=1.0, zorder=6)
    ax_a.scatter([40.0, c1[0], c2[0]], [40.0, c1[1], c2[1]], s=[26, 20, 20],
                 c=["#1B2631", "#C0392B", "#C0392B"], zorder=7)

    # Dimension arrows:
    # 1) Pitch a_sq = 80 um cleanly at TOP (y = 87 um, zero collision with callout!)
    ax_a.annotate("", xy=(80, 86.5), xytext=(0, 86.5),
                  arrowprops=dict(arrowstyle="<->", color="#1B2631", lw=1.15))
    ax_a.text(40, 89.0, "$a_{\\mathrm{sq}} = 80.0\\,\\mu\\mathrm{m}$", ha="center", va="bottom",
              fontsize=8.0, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), zorder=9)
    # 2) Vane length w along vane 1 with clean white pill
    p_u1 = c1 - 0.5 * w_c * PITCH_UM * np.array([c_t, s_t]) + np.array([6.8 * s_t, -6.8 * c_t])
    p_u2 = c1 + 0.5 * w_c * PITCH_UM * np.array([c_t, s_t]) + np.array([6.8 * s_t, -6.8 * c_t])
    ax_a.annotate("", xy=p_u2, xytext=p_u1, arrowprops=dict(arrowstyle="<->", color="#005F99", lw=1.15))
    mid_w = 0.5 * (p_u1 + p_u2) + np.array([10.5, -10.5])
    ax_a.text(mid_w[0], mid_w[1], f"$w = {w_c*80:.1f}\\,\\mu\\mathrm{{m}}$", color="#005F99",
              fontsize=7.6, fontweight="bold", ha="center", va="center", rotation=45,
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#005F99", lw=0.5, alpha=0.92), zorder=9)
    # 3) Inter-vane channel g_intra between the two parallel vanes
    n_vec = np.array([-s_t, c_t])
    mid_c = np.array([40.0, 40.0])
    g_p1 = mid_c - (sep_c - 0.5 * h_c) * PITCH_UM * n_vec
    g_p2 = mid_c + (sep_c - 0.5 * h_c) * PITCH_UM * n_vec
    ax_a.annotate("", xy=g_p2, xytext=g_p1, arrowprops=dict(arrowstyle="<->", color="#C0392B", lw=1.25))
    ax_a.text(39.0, 43.0, f"$g_{{\\mathrm{{intra}}}} = {(2*sep_c - h_c)*80:.1f}\\,\\mu\\mathrm{{m}}$",
              color="#C0392B", fontsize=7.5, fontweight="bold", ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#C0392B", lw=0.6, alpha=0.92), zorder=9)
    # 4) Vane width h annotation on vane 2
    v2_out = c2 + 0.5 * h_c * PITCH_UM * n_vec + 12.0 * np.array([c_t, s_t])
    ax_a.annotate(f"$h = {h_c*80:.1f}\\,\\mu\\mathrm{{m}} \\geq 8\\,\\mu\\mathrm{{m}}$",
                  xy=v2_out, xytext=(3.0, 74.5), fontsize=7.5, fontweight="bold", color="#1B2631",
                  arrowprops=dict(arrowstyle="->", color="#1B2631", lw=0.9),
                  bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#7F8C8D", lw=0.6, alpha=0.94), zorder=9)
    # 5) Stagger + tilt + budget callout box cleanly at bottom-left
    budget_txt = (
        "22.5° Champion Parameters:\n"
        f"• $w = 0.60a$ ({w_c*80:.0f} μm), $h = 0.12a$ ({h_c*80:.1f} μm)\n"
        f"• $\\theta = 45.0°$, $s_\\perp = 0.24a$, $s_\\parallel = -0.08a$\n"
        "• Periodic gap $g_{\\mathrm{per}} = 9.4\\,\\mu\\mathrm{m}$\n"
        "Why wall drag rises at $a=80\\,\\mu\\mathrm{m}$:\n"
        "  $2h + g_{\\mathrm{intra}} + g_{\\mathrm{per}} \\geq 32\\,\\mu\\mathrm{m}$ (40% width!)"
    )
    ax_a.text(-21.5, -24.0, budget_txt, fontsize=6.9, color="#1C2833", ha="left", va="bottom",
              bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#AAB7B8", lw=0.8, alpha=0.95), zorder=10)

    ax_a.set_xlim(-25, 105); ax_a.set_ylim(-27, 103); ax_a.set_aspect("equal")
    ax_a.set_xlabel("$x$ (μm)"); ax_a.set_ylabel("$y$ (μm)")
    ax_a.set_title("(a) Annotated Square $D_4$ 2-Louver Unit Cell & Transverse Wall Budget", pad=8)

    # ==========================================================================
    # (b) Side-by-Side Exact N=64 Stokes Flow: Single Gielis-9D vs 2-Louver (22.5°)
    # ==========================================================================
    sub_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.08)
    # Single-pillar 22.5-deg all-time champion: w=1.082, h=0.141, th=30.22 deg, m=4, b/a=0.760, n=(4.19,2.60,7.67)
    pv_g9 = np.array([1.082, 0.141, np.radians(30.22), 1.0, 0.760, 4.0, 4.19, 2.60, 7.67], dtype=float)
    pl_g9 = shape_local_polygon(5, pv_g9, n_pts=96)
    def sdf_g9_per(X, Y):
        d = np.full_like(X, 1e9, dtype=float)
        for ox in (-1.0, 0.0, 1.0):
            for oy in (-1.0, 0.0, 1.0):
                d = np.minimum(d, eval_shape_sdf_world(X, Y, 0.5 + ox, 0.5 + oy, 5, pv_g9, pl_g9))
        return d

    def sdf_2lv_per(X, Y):
        return _two_louver_sdf_periodic(X, Y, w_c, h_c, th_c, sep_c, stag_c)

    f_g9 = solve_square_periodic_flow_field(sdf_g9_per, N=60, drive_angle_deg=22.5)
    f_lv = solve_square_periodic_flow_field(sdf_2lv_per, N=60, drive_angle_deg=22.5)
    sp_max = max(float(np.hypot(f_g9["U"], f_g9["V"]).max()),
                 float(np.hypot(f_lv["U"], f_lv["V"]).max()))

    ax_b_list = []
    for idx_f, (fl, ttl, is_lv) in enumerate([
        (f_g9, "Single Gielis-9D (22.5°)\n$d_{\\mathrm{SPD}}=0.698$, $\\xi=0.83$", False),
        (f_lv, "Staggered 2-Louver (22.5°)\n$d_{\\mathrm{SPD}}=0.835$, $\\xi=0.73$", True),
    ]):
        ax = fig.add_subplot(sub_b[0, idx_f])
        ax_b_list.append(ax)
        # Tile 2x2 periodic cells -> [0, 160] x [0, 160] um
        U2 = np.tile(fl["U"], (2, 2))
        V2 = np.tile(fl["V"], (2, 2))
        spd2 = np.hypot(U2, V2)
        xc2 = np.concatenate([fl["xc"], fl["xc"] + 1.0]) * PITCH_UM
        im = ax.pcolormesh(xc2, xc2, spd2.T, cmap="YlGnBu", vmin=0.0, vmax=sp_max * 0.92,
                           shading="auto", rasterized=True, zorder=1)
        ax.streamplot(xc2, xc2, U2.T, V2.T, color="#1C2833", density=1.15, linewidth=0.72,
                      arrowsize=0.68, zorder=2)
        # Overlay exact periodic cell gridlines
        for g_pos in (80.0,):
            ax.axvline(g_pos, color="white", ls="--", lw=0.8, alpha=0.8, zorder=3)
            ax.axhline(g_pos, color="white", ls="--", lw=0.8, alpha=0.8, zorder=3)
        # Overlay razor-sharp solid polygons over 3x3 centers to clip cleanly at edges
        for ic in (-1, 0, 1, 2):
            for jc in (-1, 0, 1, 2):
                cx_u, cy_u = (ic + 0.5) * PITCH_UM, (jc + 0.5) * PITCH_UM
                if is_lv:
                    _draw_two_louver_polygons(ax, cx_u, cy_u, w_c, h_c, th_c, sep_c, stag_c,
                                              scale=PITCH_UM, fc="#E69F00", ec="#111111", lw=0.75, zorder=5)
                else:
                    pv_u = pv_g9.copy(); pv_u[0] *= PITCH_UM; pv_u[1] *= PITCH_UM
                    pts = shape_world_polygon(5, pv_u, cx_u, cy_u, n_pts=72)
                    ax.add_patch(MplPolygon(pts, closed=True, fc="#0072B2", ec="#111111", lw=0.75, zorder=5))
        # Drive arrow
        ax.annotate("", xy=(38, 22), xytext=(12, 11),
                    arrowprops=dict(arrowstyle="-|>", color="#C0392B", lw=1.6), zorder=8)
        ax.text(10, 6, "$\\mathbf{f}_{22.5°}$", color="#C0392B", fontsize=7.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=8)
        ax.set_xlim(0, 160); ax.set_ylim(0, 160); ax.set_aspect("equal")
        ax.set_xticks([0, 80, 160]); ax.set_yticks([0, 80, 160] if idx_f == 0 else [])
        ax.set_xlabel("$x$ (μm)")
        if idx_f == 0:
            ax.set_ylabel("$y$ (μm)")
        ax.set_title(ttl, fontsize=8.6, pad=5)
    # Shared colorbar cleanly inside right margin + section title aligned with (a)!
    fig.canvas.draw()
    pb0 = ax_b_list[0].get_position(); pb1 = ax_b_list[1].get_position()
    cax_b = fig.add_axes([pb1.x1 + 0.010, pb1.y0, 0.011, pb1.height])
    cb_b = fig.colorbar(im, cax=cax_b)
    cb_b.set_label("$|\\mathbf{u}| / K_0$", fontsize=8.0, labelpad=4)
    cb_b.ax.tick_params(labelsize=7.0)
    pa_top = ax_a.get_position().y1
    fig.text(0.5 * (pb0.x0 + pb1.x1), pa_top + 0.012,
             "(b) Exact Cut-Cell Stokes Flow ($N=60$, Same Body Force): Single Pillar vs. 2-Louver Viscous Drag",
             ha="center", va="bottom", fontsize=9.6, fontweight="bold")

    # ==========================================================================
    # (c) 4-Case Real Database Gallery (2x2 periodic tilings)
    # ==========================================================================
    sub_c = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[1, 0], wspace=0.18, hspace=0.34)
    # Pick 4 representative strict >=8 um 2-louver cells from the real DB:
    # 1) Pure 0-deg horizontal parallel vanes (max xi at th=0)
    m_th0 = np.abs(lv["params"][:, 2]) < 1e-4
    tr_l = lv["Kxx"] + lv["Kyy"]; det_l = lv["Kxx"] * lv["Kyy"] - lv["Kxy"] ** 2
    l1_l = 0.5 * (tr_l + np.sqrt(np.maximum(tr_l * tr_l - 4 * det_l, 0)))
    l2_l = np.maximum(det_l / np.maximum(l1_l, 1e-12), 1e-12)
    xi_l = 0.5 * np.log(l1_l / l2_l)
    idx_0 = np.where(m_th0)[0][int(np.argmax(xi_l[m_th0]))]
    gallery_items = [
        (int(idx_0), "0° Parallel Twin-Vane"),
        (12140, "22.5° Aligned ($s_\\parallel=0$)"),
        (21898, "22.5° Staggered Champion"),
        (21868, "45° Diagonal Twin-Vane"),
    ]
    for g_k, (db_i, label_g) in enumerate(gallery_items):
        ax = fig.add_subplot(sub_c[g_k // 2, g_k % 2])
        ax.set_facecolor("#F2F6FA")
        p = lv["params"][db_i]
        xi_v, psi_v, _, _ = _tensor_xi_psi(lv["Kxx"][db_i], lv["Kxy"][db_i], lv["Kyy"][db_i])
        g_v = float(lv["g_per_um"][db_i])
        for ic in (-1, 0, 1, 2):
            for jc in (-1, 0, 1, 2):
                _draw_two_louver_polygons(ax, (ic + 0.5) * PITCH_UM, (jc + 0.5) * PITCH_UM,
                                          p[0], p[1], p[2], p[3], p[4],
                                          scale=PITCH_UM, fc="#E69F00", ec="#1B2631", lw=0.65, zorder=4)
        ax.axvline(80.0, color="#7F8C8D", ls="--", lw=0.7, zorder=2)
        ax.axhline(80.0, color="#7F8C8D", ls="--", lw=0.7, zorder=2)
        ax.set_xlim(0, 160); ax.set_ylim(0, 160); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp_k in ("top", "right", "bottom", "left"):
            ax.spines[sp_k].set_visible(True); ax.spines[sp_k].set_color("#5D6D7E")
        ax.set_title(
            f"{label_g}\n$\\theta={np.degrees(p[2]):.1f}°$, $s_\\parallel={p[4]:+.2f}a$ | $\\xi={xi_v:.2f}$, $\\psi={psi_v:.1f}°$, $g={g_v:.1f}\\,\\mu\\mathrm{{m}}$",
            fontsize=7.0, pad=3,
        )
    pos_c = gs[1, 0].get_position(fig)
    fig.text(0.5 * (pos_c.x0 + pos_c.x1), pos_c.y1 + 0.032,
             "(c) Square $D_4$ 2-Louver Database Gallery (2×2 Periodic Tiles, Strict $\\geq 8.0\\,\\mu\\mathrm{m}$)",
             ha="center", va="bottom", fontsize=9.6, fontweight="bold")

    # ==========================================================================
    # (d) Full-Shell Pure 2-Louver Circular 60° Rotator Quadrant + 5x Zoom Inset
    # ==========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor("#EBF1F6")
    pitch_mm = DOMAIN_SIZE_MM / N_UNITS
    half = 0.5 * DOMAIN_SIZE_MM
    xs = -half + (np.arange(N_UNITS) + 0.5) * pitch_mm
    Xc, Yc = np.meshgrid(xs, xs, indexing="ij")
    Rc = np.hypot(Xc, Yc)
    sh_mask = (Rc >= CIRC_R1) & (Rc <= CIRC_R2)
    Kxx_t, Kxy_t, Kyy_t = minimum_distortion_tensor_field(Xc[sh_mask], Yc[sh_mask], "circ_rot")

    # Match strictly to safe box<=0.90 subset of 2-Louver DB so ZERO neighbor overlaps occur in pure 2-louver assembly!
    safe_lv = np.where((lv["g_per_um"] >= 8.0) & (lv["max_box"] <= 0.90))[0]
    tree_lv = cKDTree(_spd_log_embed_3d(lv["Kxx"][safe_lv], lv["Kxy"][safe_lv], lv["Kyy"][safe_lv]))
    _, cand = tree_lv.query(_spd_log_embed_3d(Kxx_t, Kxy_t, Kyy_t), k=64)
    D_lv = spd_distance_2x2(lv["Kxx"][safe_lv[cand]], lv["Kxy"][safe_lv[cand]], lv["Kyy"][safe_lv[cand]],
                            Kxx_t[:, None], Kxy_t[:, None], Kyy_t[:, None])
    pick_lv = safe_lv[cand[np.arange(len(Kxx_t)), np.argmin(D_lv, axis=1)]]
    avg_d_lv = float(np.mean(np.min(D_lv, axis=1)))

    si_arr, sj_arr = np.where(sh_mask)
    cell_to_pick = {(int(si_arr[k]), int(sj_arr[k])): int(pick_lv[k]) for k in range(len(si_arr))}

    # Plot upper-right quadrant [0.0, 1.75] x [0.0, 1.75] mm
    x0, x1, y0, y1 = -0.02, 1.75, -0.02, 1.75
    bg_patches, sh_patches = [], []
    for i in range(N_UNITS):
        cx = xs[i]
        if cx < x0 - 0.08 or cx > x1 + 0.08:
            continue
        for j in range(N_UNITS):
            cy = xs[j]
            if cy < y0 - 0.08 or cy > y1 + 0.08:
                continue
            if (i, j) in cell_to_pick:
                p = lv["params"][cell_to_pick[(i, j)]]
                c_a, s_a = np.cos(p[2]), np.sin(p[2])
                ddx = (p[4] * c_a - p[3] * s_a) * pitch_mm
                ddy = (p[4] * s_a + p[3] * c_a) * pitch_mm
                pv_m = np.array([p[0] * pitch_mm, p[1] * pitch_mm, p[2], 0, 0, 0, 0, 0, 0], dtype=float)
                for sgn in (-1.0, 1.0):
                    sh_patches.append(MplPolygon(shape_world_polygon(2, pv_m, cx + sgn * ddx, cy + sgn * ddy, n_pts=28), closed=True))
            else:
                w_bg = BG_PILLAR_W * pitch_mm
                bg_patches.append(Rectangle((cx - 0.5 * w_bg, cy - 0.5 * w_bg), w_bg, w_bg))

    ax_d.add_collection(PatchCollection(bg_patches, fc="#C5D2DF", ec="#7F8C8D", lw=0.35, zorder=2))
    ax_d.add_collection(PatchCollection(sh_patches, fc="#E69F00", ec="#1B2631", lw=0.38, zorder=3))
    _plot_shape_curves(ax_d, "circ_rot", color="#1B2631", lw=1.0, ls="--")

    # Zoom box on inner-shell oblique zone [0.56, 0.96] x [0.32, 0.72] mm
    zx0, zx1, zy0, zy1 = 0.56, 0.96, 0.32, 0.72
    ax_d.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec="#C0392B", lw=1.4, zorder=8))
    # Crisp 4.5x zoom inset in upper-right corner (outside shell R2=1.4 mm!)
    ax_ins = ax_d.inset_axes([0.55, 0.54, 0.43, 0.43])
    ax_ins.set_facecolor("#EBF1F6")
    # Draw square lattice lines in inset
    for g_mm in np.arange(-2.0, 2.01, pitch_mm):
        if zx0 <= g_mm <= zx1:
            ax_ins.axvline(g_mm, color="#BDC3C7", ls=":", lw=0.55, zorder=1)
        if zy0 <= g_mm <= zy1:
            ax_ins.axhline(g_mm, color="#BDC3C7", ls=":", lw=0.55, zorder=1)
    ax_ins.add_collection(PatchCollection(bg_patches, fc="#C5D2DF", ec="#7F8C8D", lw=0.6, zorder=2))
    ax_ins.add_collection(PatchCollection(sh_patches, fc="#E69F00", ec="#1B2631", lw=0.75, zorder=3))
    _plot_shape_curves(ax_ins, "circ_rot", color="#1B2631", lw=1.1, ls="--")
    ax_ins.set_xlim(zx0, zx1); ax_ins.set_ylim(zy0, zy1); ax_ins.set_aspect("equal")
    ax_ins.set_xticks([]); ax_ins.set_yticks([])
    for sp_k in ("top", "right", "bottom", "left"):
        ax_ins.spines[sp_k].set_visible(True); ax_ins.spines[sp_k].set_color("#C0392B"); ax_ins.spines[sp_k].set_linewidth(1.3)
    ax_ins.text(0.5, 0.96, "5× Shell Zoom ($400\\times 400\\,\\mu\\mathrm{m}$)", transform=ax_ins.transAxes,
                ha="center", va="top", fontsize=6.7, fontweight="bold", color="#C0392B",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#C0392B", lw=0.7, alpha=0.95), zorder=12)
    ax_d.annotate("", xy=(0.95, 0.93), xytext=(zx1, zy1),
                  arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.1, ls="--"), zorder=9)

    # Scale bar 500 um
    ax_d.add_patch(Rectangle((1.14, 0.04), 0.56, 0.14, fc="white", ec="#AAB7B8", lw=0.5, alpha=0.92, zorder=10))
    ax_d.plot([1.17, 1.67], [0.085, 0.085], color="#111111", lw=1.8, zorder=11)
    ax_d.text(1.42, 0.105, "500 μm", ha="center", va="bottom", fontsize=6.8, fontweight="bold", zorder=11)

    ax_d.set_xlim(x0, x1); ax_d.set_ylim(y0, y1); ax_d.set_aspect("equal")
    ax_d.set_xticks([]); ax_d.set_yticks([])
    for sp_k in ("top", "right", "bottom", "left"):
        ax_d.spines[sp_k].set_visible(True)
    ax_d.set_title(
        f"(d) Pure 2-Louver Circular 60° Rotator Quadrant + 5× Zoom (mean $d_{{\\mathrm{{SPD}}}}={avg_d_lv:.2f}$; Hybrid adoption $<1\\%$)",
        pad=7,
    )

    fig.savefig(out_path, dpi=230)
    plt.close(fig)
    return out_path


# ------------------------------------------------------------------------------
# FIGURE 2: Equal-Area Hexagonal D6 Fixed Lattice Showcase
# ------------------------------------------------------------------------------
def build_figV45b_hex_d6_showcase(out_path):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.6,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    hx = np.load("verification/data/stokes_full_tensor_hex_d6_N36.npz")
    hl = np.load("verification/data/track_b_hex_rotator_layout.npz")
    a_hex = float(hx["hex_pitch_um"])          # 85.97 um
    d_bg_um = float(hx["d_bg_hex"]) * PITCH_UM # 50.86 um
    Lx_um = a_hex
    Ly_um = np.sqrt(3.0) * a_hex

    fig = plt.figure(figsize=(18.2, 12.6), dpi=230)
    gs = GridSpec(2, 2, figure=fig, left=0.045, right=0.930, top=0.865, bottom=0.050,
                  wspace=0.20, hspace=0.30)
    fig.suptitle(
        "Equal-Area Hexagonal $D_6$ Fixed Lattice — Bravais Geometry, $60^\\circ$ Corridor Flow Physics & Full $60^\\circ$ Rotator Blueprint\n"
        f"$a_{{\\mathrm{{hex}}}} = \\sqrt{{2/\\sqrt{{3}}}}\\,a_{{\\mathrm{{sq}}}} = {a_hex:.2f}\\,\\mu\\mathrm{{m}}$ ($A_{{\\mathrm{{cell}}}}=6400\\,\\mu\\mathrm{{m}}^2$), "
        f"$K_0$-Matched Circular BG $d_{{\\mathrm{{bg}}}} = {d_bg_um:.2f}\\,\\mu\\mathrm{{m}}$ (15,573 Strict $\\geq 8.0\\,\\mu\\mathrm{{m}}$ Entries)",
        fontsize=11.6, fontweight="bold", y=0.968,
    )

    # ==========================================================================
    # (a) Equal-Area Wigner-Seitz Comparison + Exact 1:sqrt(3) Supercell Anatomy
    # ==========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor("#F2F6FA")

    # Draw surrounding hexagonal Bravais lattice sites & dashed Wigner-Seitz cells
    dy_row = 0.5 * np.sqrt(3.0) * a_hex
    hex_sites = []
    for jr in range(-2, 3):
        cy = jr * dy_row
        xoff = 0.5 * a_hex if (jr % 2 != 0) else 0.0
        for ic in range(-2, 3):
            cx = ic * a_hex + xoff
            hex_sites.append((cx, cy))
            ws = _hex_ws_vertices(cx, cy, a_hex)
            is_center = (abs(cx) < 1e-6 and abs(cy) < 1e-6)
            ax_a.add_patch(MplPolygon(
                ws, closed=True,
                fc="#D5F5E3" if is_center else "none",
                ec="#009E73" if is_center else "#95A5A6",
                ls="-" if is_center else ":", lw=1.8 if is_center else 0.75,
                alpha=0.55 if is_center else 0.85, zorder=2,
            ))
            # Circular K0-matched background pillar on every site
            ax_a.add_patch(Circle((cx, cy), 0.5 * d_bg_um,
                                  fc="#009E73" if is_center else "#C5D2DF",
                                  ec="#1B2631" if is_center else "#7F8C8D",
                                  lw=1.1 if is_center else 0.65, alpha=0.85 if is_center else 0.72, zorder=4))

    # Overlay equal-area Square D4 Wigner-Seitz cell (80 x 80 um) centered at (0, 0) for direct area parity!
    ax_a.add_patch(Rectangle((-40.0, -40.0), 80.0, 80.0, fill=False, ec="#C0392B", ls="--", lw=1.6, zorder=6))
    # Overlay exact 1:sqrt(3) centered-rectangular periodic Stokes supercell [0, Lx] x [0, Ly] shifted to (-0.5*Lx, -0.25*Ly)
    sc_x0, sc_y0 = -0.5 * Lx_um, -0.25 * Ly_um
    ax_a.add_patch(Rectangle((sc_x0, sc_y0), Lx_um, Ly_um, fill=False, ec="#005F99", ls="-.", lw=1.7, zorder=7))
    ax_a.text(0.0, sc_y0 + Ly_um + 4.5,
              f"$1:\\sqrt{{3}}$ Periodic Supercell ({Lx_um:.1f} × {Ly_um:.1f} μm, 2 sites)",
              ha="center", va="bottom", fontsize=6.9, color="#005F99", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#005F99", lw=0.6, alpha=0.94), zorder=10)

    # Draw 3 primitive 60-deg corridor arrows (0°, 60°, 120°) from center
    for ang_d, col_a, lbl_a in [(0, "#1B2631", "0°"), (60, "#009E73", "60°"), (120, "#009E73", "120°")]:
        ar = np.radians(ang_d)
        ax_a.annotate("", xy=(a_hex * np.cos(ar), a_hex * np.sin(ar)), xytext=(0, 0),
                      arrowprops=dict(arrowstyle="-|>", color=col_a, lw=1.35), zorder=8)
        ax_a.text(0.58 * a_hex * np.cos(ar) + 4.5, 0.58 * a_hex * np.sin(ar) + 4.0,
                  f"$a_{{\\mathrm{{hex}}}}$ ({lbl_a})", fontsize=7.0, fontweight="bold", color=col_a,
                  bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82), zorder=9)

    # Legend / callout box at bottom-left
    info_hx = (
        "Equal-Area Parity:\n"
        "• Red dashed: Sq $D_4$ ($80.0^2 = 6400\\,\\mu\\mathrm{m}^2$)\n"
        f"• Green hex: Hex $D_6$ ($a_{{\\mathrm{{hex}}}} = {a_hex:.2f}\\,\\mu\\mathrm{{m}}$, $6400\\,\\mu\\mathrm{{m}}^2$)\n"
        f"• Circular BG $d_{{\\mathrm{{bg}}}} = {d_bg_um:.2f}\\,\\mu\\mathrm{{m}}$ ($SO(2)$ isotropic)\n"
        "• 6 open corridors every $60^\\circ$ ($0^\\circ, 60^\\circ, 120^\\circ$)"
    )
    ax_a.text(-118.0, -108.0, info_hx, fontsize=6.8, color="#1C2833", ha="left", va="bottom",
              bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#AAB7B8", lw=0.8, alpha=0.95), zorder=10)

    ax_a.set_xlim(-124, 124); ax_a.set_ylim(-114, 134); ax_a.set_aspect("equal")
    ax_a.set_xlabel("$x$ (μm)"); ax_a.set_ylabel("$y$ (μm)")
    ax_a.set_title("(a) Equal-Area Hexagonal $D_6$ Geometry & Exact $1:\\sqrt{3}$ Periodic Supercell", pad=7)

    # ==========================================================================
    # (b) Side-by-Side Exact Nx=52 Hex-D6 Stokes Flow: 60° Corridor Peak vs 30° Trough
    # ==========================================================================
    sub_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.08)
    # 60° Corridor Peak: Capsule w=0.94, h=0.10, th=60 deg (exact 60 deg corridor!)
    # 30° Trough Champion: Capsule w=1.36, h=0.10, th=30 deg (exact 30 deg trough!)
    pv_60 = np.array([0.94, 0.10, np.radians(60.0), 0, 0, 0, 0, 0, 0], dtype=float)
    pv_30 = np.array([1.36, 0.10, np.radians(30.0), 0, 0, 0, 0, 0, 0], dtype=float)
    fl_60 = solve_hex_periodic_flow_field(2, pv_60, Nx=52, drive_angle_deg=60.0)
    fl_30 = solve_hex_periodic_flow_field(2, pv_30, Nx=52, drive_angle_deg=30.0)
    xi60, psi60, _, _ = _tensor_xi_psi(fl_60["Kxx"], fl_60["Kxy"], fl_60["Kyy"])
    xi30, psi30, _, _ = _tensor_xi_psi(fl_30["Kxx"], fl_30["Kxy"], fl_30["Kyy"])
    sp_hx_max = max(float(np.hypot(fl_60["U"], fl_60["V"]).max()),
                    float(np.hypot(fl_30["U"], fl_30["V"]).max()))

    ax_bh_list = []
    for idx_h, (fl, pv_h, ang_d, ttl) in enumerate([
        (fl_60, pv_60, 60.0, f"60° Open-Corridor Peak\n$\\xi = {xi60:.2f}$ ($R={np.exp(2*xi60):.1f}\\times$), $w={pv_60[0]*80:.0f}\\,\\mu\\mathrm{{m}}$"),
        (fl_30, pv_30, 30.0, f"30° Baffled Trough\n$\\xi = {xi30:.2f}$ ($R={np.exp(2*xi30):.1f}\\times$), $w={pv_30[0]*80:.0f}\\,\\mu\\mathrm{{m}}$"),
    ]):
        ax = fig.add_subplot(sub_b[0, idx_h])
        ax_bh_list.append(ax)
        # Tile 3x2 supercells to cover a clean square [0, 200] x [0, 200] um window!
        U_t = np.tile(fl["U"], (3, 2))
        V_t = np.tile(fl["V"], (3, 2))
        spd_t = np.hypot(U_t, V_t)
        xc_t = np.concatenate([fl["xc"], fl["xc"] + fl["Lx"], fl["xc"] + 2.0 * fl["Lx"]]) * PITCH_UM
        yc_t = np.concatenate([fl["yc"], fl["yc"] + fl["Ly"]]) * PITCH_UM

        im_h = ax.pcolormesh(xc_t, yc_t, spd_t.T, cmap="YlGnBu", vmin=0.0, vmax=sp_hx_max * 0.90,
                             shading="auto", rasterized=True, zorder=1)
        ax.streamplot(xc_t, yc_t, U_t.T, V_t.T, color="#1C2833", density=1.25, linewidth=0.72,
                      arrowsize=0.68, zorder=2)

        # Overlay hexagonal Wigner-Seitz cell grid & solid capsules
        base_s = [(0.5 * Lx_um, 0.25 * Ly_um), (0.0, 0.75 * Ly_um)]
        pv_um = pv_h.copy(); pv_um[0] *= PITCH_UM; pv_um[1] *= PITCH_UM
        for ox in range(-1, 4):
            for oy in range(-1, 3):
                for bx, by in base_s:
                    cx_u, cy_u = bx + ox * Lx_um, by + oy * Ly_um
                    if -60 <= cx_u <= 260 and -60 <= cy_u <= 260:
                        ax.add_patch(MplPolygon(_hex_ws_vertices(cx_u, cy_u, a_hex), closed=True,
                                                fill=False, ec="white", ls=":", lw=0.7, alpha=0.85, zorder=3))
                        pts = shape_world_polygon(2, pv_um, cx_u, cy_u, n_pts=48)
                        ax.add_patch(MplPolygon(pts, closed=True, fc="#009E73", ec="#111111", lw=0.75, zorder=5))
        # Drive arrow
        dr = np.radians(ang_d)
        ax.annotate("", xy=(18 + 30 * np.cos(dr), 16 + 30 * np.sin(dr)), xytext=(18, 16),
                    arrowprops=dict(arrowstyle="-|>", color="#C0392B", lw=1.7), zorder=8)
        ax.text(10, 8, f"$\\mathbf{{f}}_{{{int(ang_d)}°}}$", color="#C0392B", fontsize=7.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=8)

        ax.set_xlim(0, 200); ax.set_ylim(0, 200); ax.set_aspect("equal")
        ax.set_xticks([0, 100, 200]); ax.set_yticks([0, 100, 200] if idx_h == 0 else [])
        ax.set_xlabel("$x$ (μm)")
        if idx_h == 0:
            ax.set_ylabel("$y$ (μm)")
        ax.set_title(ttl, fontsize=8.6, pad=5)

    fig.canvas.draw()
    pb0 = ax_bh_list[0].get_position(); pb1 = ax_bh_list[1].get_position()
    cax_h = fig.add_axes([pb1.x1 + 0.010, pb1.y0, 0.011, pb1.height])
    cb_h = fig.colorbar(im_h, cax=cax_h)
    cb_h.set_label("$|\\mathbf{u}| / K_0$", fontsize=8.0, labelpad=4)
    cb_h.ax.tick_params(labelsize=7.0)
    pa_top = ax_a.get_position().y1
    fig.text(0.5 * (pb0.x0 + pb1.x1), pa_top + 0.012,
             "(b) Exact Hexagonal $D_6$ Stokes Flow ($N_x=52$): Unobstructed $60^\\circ$ Corridor vs. Baffled $30^\\circ$ Trough",
             ha="center", va="bottom", fontsize=9.6, fontweight="bold")

    # ==========================================================================
    # (c) 4-Orientation Real Hex-D6 Database Gallery (0°, 15°, 30°, 60°)
    # ==========================================================================
    sub_c = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[1, 0], wspace=0.18, hspace=0.34)
    # Exact 60° Rotator target champions at 0°, 15°, 30°, 60° from stokes_full_tensor_hex_d6_N36.npz!
    gal_hx = [
        (3138,  "0° Peak ($d_{\\mathrm{SPD}}=0.158$)"),
        (11034, "15° Oblique ($d_{N80}=0.518$)"),
        (15405, "30° Trough ($d_{N80}=0.720$)"),
        (3139,  "60° Exact Twin ($d_{\\mathrm{SPD}}=0.158$)"),
    ]
    for g_k, (db_i, lbl_g) in enumerate(gal_hx):
        ax = fig.add_subplot(sub_c[g_k // 2, g_k % 2])
        ax.set_facecolor("#F2F6FA")
        p = hx["params"][db_i]; sid = int(hx["shape_id"][db_i]); g_um = float(hx["g_per_um"][db_i])
        xi_v, psi_v, _, _ = _tensor_xi_psi(hx["Kxx"][db_i], hx["Kxy"][db_i], hx["Kyy"][db_i])
        pv_u = p.copy(); pv_u[0] *= PITCH_UM; pv_u[1] *= PITCH_UM
        for jr in range(-2, 3):
            cy = jr * dy_row
            xoff = 0.5 * a_hex if (jr % 2 != 0) else 0.0
            for ic in range(-2, 3):
                cx = ic * a_hex + xoff
                if -120 <= cx <= 120 and -120 <= cy <= 120:
                    ax.add_patch(MplPolygon(_hex_ws_vertices(cx, cy, a_hex), closed=True,
                                            fill=False, ec="#95A5A6", ls=":", lw=0.65, zorder=2))
                    pts = shape_world_polygon(sid, pv_u, cx, cy, n_pts=40)
                    ax.add_patch(MplPolygon(pts, closed=True, fc="#009E73", ec="#1B2631", lw=0.65, zorder=4))
        ax.set_xlim(-105, 105); ax.set_ylim(-105, 105); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp_k in ("top", "right", "bottom", "left"):
            ax.spines[sp_k].set_visible(True); ax.spines[sp_k].set_color("#5D6D7E")
        ax.set_title(
            f"{lbl_g}\n$w={p[0]*80:.0f}$, $h={p[1]*80:.0f}\\,\\mu\\mathrm{{m}}$, $\\theta={np.degrees(p[2]):.1f}°$ | $\\xi={xi_v:.2f}$, $g={g_um:.1f}\\,\\mu\\mathrm{{m}}$",
            fontsize=6.9, pad=3,
        )
    pos_c = gs[1, 0].get_position(fig)
    fig.text(0.5 * (pos_c.x0 + pos_c.x1), pos_c.y1 + 0.032,
             "(c) Hexagonal $D_6$ Rotator Champions Across $[0^\\circ, 60^\\circ]$ (Exact $60^\\circ$ Crystallographic Periodicity)",
             ha="center", va="bottom", fontsize=9.6, fontweight="bold")

    # ==========================================================================
    # (d) Complete 4x4 mm Equal-Area Hexagonal D6 60° Rotator + 5x Shell Zoom
    # ==========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor("#EBF1F6")
    sites = hl["sites"]; s_sid = hl["site_sid"]; s_prm = hl["site_prm"]
    sh_set = set(int(k) for k in hl["sh_idx"])
    pitch_sq = DOMAIN_SIZE_MM / N_UNITS

    bg_p, sh_p = [], []
    for k in range(len(sites)):
        cx, cy = float(sites[k, 0]), float(sites[k, 1])
        pv = s_prm[k].copy(); pv[0] *= pitch_sq; pv[1] *= pitch_sq
        poly = MplPolygon(shape_world_polygon(int(s_sid[k]), pv, cx, cy, n_pts=32), closed=True)
        if k in sh_set:
            sh_p.append(poly)
        else:
            bg_p.append(poly)

    ax_d.add_collection(PatchCollection(bg_p, fc="#C5D2DF", ec="#7F8C8D", lw=0.22, zorder=2))
    ax_d.add_collection(PatchCollection(sh_p, fc="#009E73", ec="#1B2631", lw=0.28, zorder=3))
    _plot_shape_curves(ax_d, "circ_rot", color="#1B2631", lw=0.95, ls="--")

    # Highlight 5x zoom window spanning inner/outer shell interface [0.55, 1.15] x [0.30, 0.90] mm
    zx0, zx1, zy0, zy1 = 0.55, 1.15, 0.30, 0.90
    ax_d.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec="#C0392B", lw=1.35, zorder=8))

    # Place razor-sharp 5x zoom inset in bottom-left corner (clear of the zoom box!)
    ax_ins = ax_d.inset_axes([0.025, 0.025, 0.44, 0.44])
    ax_ins.set_facecolor("#EBF1F6")
    # Draw Wigner-Seitz hex outlines inside zoom window
    a_hex_mm = a_hex * 1e-3
    for k in range(len(sites)):
        cx, cy = float(sites[k, 0]), float(sites[k, 1])
        if zx0 - 0.12 <= cx <= zx1 + 0.12 and zy0 - 0.12 <= cy <= zy1 + 0.12:
            ax_ins.add_patch(MplPolygon(_hex_ws_vertices(cx, cy, a_hex_mm), closed=True,
                                        fill=False, ec="#BDC3C7", ls=":", lw=0.55, zorder=1))
    ax_ins.add_collection(PatchCollection(bg_p, fc="#C5D2DF", ec="#7F8C8D", lw=0.55, zorder=2))
    ax_ins.add_collection(PatchCollection(sh_p, fc="#009E73", ec="#1B2631", lw=0.72, zorder=3))
    _plot_shape_curves(ax_ins, "circ_rot", color="#1B2631", lw=1.05, ls="--")
    ax_ins.set_xlim(zx0, zx1); ax_ins.set_ylim(zy0, zy1); ax_ins.set_aspect("equal")
    ax_ins.set_xticks([]); ax_ins.set_yticks([])
    for sp_k in ("top", "right", "bottom", "left"):
        ax_ins.spines[sp_k].set_visible(True); ax_ins.spines[sp_k].set_color("#C0392B"); ax_ins.spines[sp_k].set_linewidth(1.3)
    ax_ins.text(0.5, 0.96, "5× Hex Shell Zoom ($600\\times 600\\,\\mu\\mathrm{m}$)", transform=ax_ins.transAxes,
                ha="center", va="top", fontsize=6.7, fontweight="bold", color="#C0392B",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#C0392B", lw=0.7, alpha=0.95), zorder=12)
    ax_d.annotate("", xy=(-0.14, -0.14), xytext=(zx0, zy0),
                  arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.15, ls="--"), zorder=9)

    # 1.0 mm scale bar in bottom-right
    ax_d.add_patch(Rectangle((0.86, -1.90), 1.06, 0.25, fc="white", ec="#AAB7B8", lw=0.5, alpha=0.92, zorder=10))
    ax_d.plot([0.90, 1.90], [-1.82, -1.82], color="#111111", lw=1.9, zorder=11)
    ax_d.text(1.40, -1.78, "1.0 mm", ha="center", va="bottom", fontsize=6.9, fontweight="bold", zorder=11)

    ax_d.set_xlim(-2.0, 2.0); ax_d.set_ylim(-2.0, 2.0); ax_d.set_aspect("equal")
    ax_d.set_xticks([]); ax_d.set_yticks([])
    for sp_k in ("top", "right", "bottom", "left"):
        ax_d.spines[sp_k].set_visible(True)
    ax_d.set_title(
        "(d) Full $4\\times 4\\,\\mathrm{mm}$ Hex-$D_6$ 60° Rotator (2,613 Sites, 870 Shell; Pure Log $+47.48°$ / Helical $+54.04°$, $0$ ovlp)",
        pad=7,
    )

    fig.savefig(out_path, dpi=230)
    plt.close(fig)
    return out_path


def main():
    t0 = time.time()
    out_a = os.path.join("verification", "figures", "figV45a_square_d4_2louver_showcase.png")
    out_b = os.path.join("verification", "figures", "figV45b_hexagonal_d6_lattice_showcase.png")
    build_figV45a_2louver_showcase(out_a)
    print(f"Generated {out_a} ({time.time() - t0:.1f}s)", flush=True)
    t1 = time.time()
    build_figV45b_hex_d6_showcase(out_b)
    print(f"Generated {out_b} ({time.time() - t1:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
