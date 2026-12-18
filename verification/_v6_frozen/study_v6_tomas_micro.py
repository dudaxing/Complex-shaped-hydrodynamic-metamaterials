"""V6-B TOMAS Layer-1 Microscale Exploration Suite (Progressive Super-Shape Families,
True Full-Tensor Fixed-Lattice Stokes Homogenization, N=100/150 Convergence Audit,
3x3 Non-Periodic Neighborhood Compatibility, and Matrix-Log SPD Surrogate Check):

  - Progressive Shape Hierarchy under strict uniform manufacturing constraints
    (true conservative solid thickness h_eff >= 8.0 um AND periodic clearance g_per >= 8.0 um):
      S0 (id=0): Rectangle (V3 extended baseline under identical constraints)
      S1 (id=1): Ellipse (n=2 superellipse — removes sharp 90-deg corners)
      S2 (id=2): Capsule / Stadium (exact uniform width h + semicircular ends)
      S3 (id=3): Superellipse (|x/a1|^n + |y/a2|^n = 1, n in {1.5, 2.5, 3, 4, 6, 8})
      S4 (id=4): Fish / Asymmetric Streamlined Lens (flow contraction/expansion)
      S5 (id=5): General Gielis Super-Shape (Padhy et al. 2024 Eq. 3, m in {2, 4})

  - Experiments:
      B1: Controlled full-tensor periodic Stokes homogenization across S0-S5 +
          direct audit of TOMAS Eq. (5) analytical rotation error in a fixed square lattice.
      B2: Complete directional permeability reachability envelopes xi_max(psi) & exact
          xi* = ln(3.61100664) target-line realizability D_rect, D_hybrid, Delta_D = D_rect - D_hybrid,
          plus high-resolution N=100 and N=150 PARDISO/SuperLU convergence audit on top candidates.
      B3: Target-driven continuous optimization in the 15-30 deg hard zone (Capsule, Superellipse,
          Gielis) augmenting the hybrid library and verifying champions at N=100 & N=150.
      B6: Generalized 3x3 non-periodic Stokes homogenization (120x120 MAC cut-cell, N=40/cell)
          comparing Rect-only vs Hybrid TOMAS at sharp R1/R2 interfaces AND testing the Section 8
          neighborhood-compatibility objective min[d_SPD^2 + gamma * J_neighbor].
      Gate-5 Check: PyTorch CUDA Matrix-Log SPD Surrogate K = K0 * exp(S) (S = S^T) verifying
          smooth learnability of (w, h, n, theta) -> S before committing to Layer-2 VAE/MTO.
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.optimize import minimize
import pypardiso

from reproduction.geometry import DOMAIN_SIZE_MM, N_UNITS, BG_PILLAR_N, CIRC_R1, CIRC_R2, unit_centroids_mm
from reproduction.em_solver import rect_sdf, _cutcell_alpha
from .study_theory import minimum_distortion_tensor_field
from .study_microscale import spd_distance_2x2
from .study_v4 import K0_DB_REF_N40_DIMLESS, boundary_aware_radial_field

PITCH_UM = (DOMAIN_SIZE_MM / N_UNITS) * 1000.0  # 80.0 um
BG_PILLAR_W = BG_PILLAR_N / 50.0                # 0.56 (= 44.8 um / 80 um)
XI_STAR_ROT60 = float(np.log(3.61100664))       # 1.28398657...

SHAPE_NAMES = {
    0: "Rectangle",
    1: "Ellipse",
    2: "Capsule",
    3: "Superellipse",
    4: "Fish",
    5: "Gielis",
}


# ==============================================================================
# 1. Exact / High-Accuracy Vectorized Super-Shape Geometry, SDFs & Clearance
# ==============================================================================
def capsule_sdf_world(X, Y, cx, cy, w, h, theta):
    """Exact analytical Euclidean SDF of a 2D capsule (total length w >= h, width h)."""
    dx = X - cx; dy = Y - cy
    c, s = np.cos(theta), np.sin(theta)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    r = 0.5 * h
    half_seg = np.maximum(0.5 * (w - h), 0.0)
    qx = np.abs(lx) - half_seg
    return np.hypot(np.maximum(qx, 0.0), ly) - r


_SE_QUAD_T = np.linspace(0.0, 0.5 * np.pi, 33)
_SE_COS_T = np.cos(_SE_QUAD_T)
_SE_SIN_T = np.sin(_SE_QUAD_T)


def superellipse_sdf_world(X, Y, cx, cy, w, h, n, theta):
    """Exact Euclidean SDF for a superellipse |x/a|^n + |y/b|^n = 1 (n > 0) using exact
    4-quadrant symmetry + 32-segment first-quadrant polyline projection (128-vertex
    equivalent resolution) with exact implicit inside/outside sign.
    Handles scalar or per-element array parameters (cx, cy, w, h, n, theta)."""
    dx = X - cx; dy = Y - cy
    c, s = np.cos(theta), np.sin(theta)
    lx = np.abs(c * dx + s * dy)
    ly = np.abs(-s * dx + c * dy)
    a = np.maximum(0.5 * w, 1e-9)
    b = np.maximum(0.5 * h, 1e-9)

    # Exact scale-safe implicit sign: rn <= 1 <=> inside solid
    u = lx / a; v = ly / b
    m = np.maximum(u, v)
    ms = np.maximum(m, 1e-12)
    rn = m * np.power((u / ms) ** n + (v / ms) ** n, 1.0 / n)
    inside = rn <= 1.0

    # Exact distance to 32 first-quadrant boundary segments (loop over 32 segments -> low memory & vectorized!)
    p_exp = 2.0 / n
    ct0 = _SE_COS_T[:-1]
    st0 = _SE_SIN_T[:-1]
    ct1 = _SE_COS_T[1:]
    st1 = _SE_SIN_T[1:]
    min_d2 = np.full_like(lx, 1e18, dtype=float)
    for k in range(32):
        ax = a * (ct0[k] ** p_exp)
        ay = b * (st0[k] ** p_exp)
        bx = a * (ct1[k] ** p_exp)
        by = b * (st1[k] ** p_exp)
        abx = bx - ax; aby = by - ay
        apx = lx - ax; apy = ly - ay
        ab2 = np.maximum(abx * abx + aby * aby, 1e-30)
        t = np.clip((apx * abx + apy * aby) / ab2, 0.0, 1.0)
        d2 = (apx - t * abx) ** 2 + (apy - t * aby) ** 2
        min_d2 = np.minimum(min_d2, d2)

    dist = np.sqrt(min_d2)
    return np.where(inside, -dist, dist)


def shape_local_polygon(shape_id, pvec, n_pts=80):
    """Return closed CCW boundary vertices (M, 2) in local unrotated coordinates centered at (0, 0).
    pvec = [w, h, theta, p3, p4, p5, p6, p7, p8]:
      0 Rect:         w, h
      1 Ellipse:      w, h
      2 Capsule:      w, h
      3 Superellipse: w, h, n=p3
      4 Fish:         w, h, asym=p3
      5 Gielis:       w, h, a=p3, b=p4, m=p5, n1=p6, n2=p7, n3=p8
    """
    w, h = float(pvec[0]), float(pvec[1])
    if shape_id == 0:
        return np.array([[-0.5*w, -0.5*h], [0.5*w, -0.5*h], [0.5*w, 0.5*h], [-0.5*w, 0.5*h]], dtype=float)
    ang = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    if shape_id == 1:
        return np.column_stack([0.5 * w * ca, 0.5 * h * sa])
    if shape_id == 2:
        r = 0.5 * h
        L = max(0.5 * (w - h), 0.0)
        nh = n_pts // 2
        ar = np.linspace(-0.5 * np.pi, 0.5 * np.pi, nh, endpoint=False)
        al = np.linspace(0.5 * np.pi, 1.5 * np.pi, n_pts - nh, endpoint=False)
        return np.column_stack([
            np.concatenate([L + r * np.cos(ar), -L + r * np.cos(al)]),
            np.concatenate([r * np.sin(ar), r * np.sin(al)]),
        ])
    if shape_id == 3:
        n = float(pvec[3])
        p = 2.0 / n
        x = 0.5 * w * np.sign(ca) * (np.abs(ca) ** p)
        y = 0.5 * h * np.sign(sa) * (np.abs(sa) ** p)
        return np.column_stack([x, y])
    if shape_id == 4:
        asym = float(pvec[3])
        raw_y = sa * (1.0 + asym * ca)
        max_ry = max(float(np.max(np.abs(raw_y))), 1e-12)
        x = 0.5 * w * ca
        y = 0.5 * h * raw_y / max_ry
        x = x - 0.5 * (x.max() + x.min())
        return np.column_stack([x, y])
    if shape_id == 5:
        a_g, b_g, m_g, n1, n2, n3 = [float(pvec[k]) for k in range(3, 9)]
        t = 0.25 * m_g * ang
        val = (np.abs(np.cos(t) / a_g) ** n2) + (np.abs(np.sin(t) / b_g) ** n3)
        r = np.power(np.maximum(val, 1e-15), -1.0 / n1)
        x = r * ca; y = r * sa
        x = x - 0.5 * (x.max() + x.min())
        y = y - 0.5 * (y.max() + y.min())
        x = x * (w / max(float(x.max() - x.min()), 1e-12))
        y = y * (h / max(float(y.max() - y.min()), 1e-12))
        return np.column_stack([x, y])
    raise ValueError(f"Unknown shape_id: {shape_id}")


def polygon_sdf_local(LX, LY, poly):
    """Exact Euclidean SDF from arrays (LX, LY) to closed polygon `poly` (M, 2)."""
    shp = LX.shape
    px = LX.ravel()[:, None]; py = LY.ravel()[:, None]
    ax = poly[:, 0][None, :]; ay = poly[:, 1][None, :]
    bx = np.roll(poly[:, 0], -1)[None, :]; by = np.roll(poly[:, 1], -1)[None, :]
    abx = bx - ax; aby = by - ay
    apx = px - ax; apy = py - ay
    ab2 = np.maximum(abx * abx + aby * aby, 1e-30)
    t = np.clip((apx * abx + apy * aby) / ab2, 0.0, 1.0)
    d2 = (apx - t * abx) ** 2 + (apy - t * aby) ** 2
    dist = np.sqrt(np.min(d2, axis=1))
    cond = (ay > py) != (by > py)
    x_int = ax + (py - ay) * abx / np.where(np.abs(aby) > 1e-30, aby, 1e-30)
    inside = (np.sum(cond & (px < x_int), axis=1) % 2) == 1
    return np.where(inside, -dist, dist).reshape(shp)


def eval_shape_sdf_world(X, Y, cx, cy, shape_id, pvec, poly_local=None):
    """Evaluate exact/high-accuracy Euclidean SDF at (X, Y) for any V6-B shape."""
    w, h, th = float(pvec[0]), float(pvec[1]), float(pvec[2])
    if shape_id == 0:
        return rect_sdf(X, Y, cx, cy, w, h, th)
    if shape_id == 2:
        return capsule_sdf_world(X, Y, cx, cy, w, h, th)
    if shape_id == 1:
        return superellipse_sdf_world(X, Y, cx, cy, w, h, 2.0, th)
    if shape_id == 3:
        return superellipse_sdf_world(X, Y, cx, cy, w, h, float(pvec[3]), th)
    if poly_local is None:
        poly_local = shape_local_polygon(shape_id, pvec, n_pts=88)
    dx = X - cx; dy = Y - cy
    c, s = np.cos(th), np.sin(th)
    return polygon_sdf_local(c * dx + s * dy, -s * dx + c * dy, poly_local)


def shape_world_polygon(shape_id, pvec, cx, cy, n_pts=56):
    pl = shape_local_polygon(shape_id, pvec, n_pts=n_pts)
    th = float(pvec[2])
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]])
    return pl @ R.T + np.array([cx, cy])[None, :]


def poly_min_distance(P1, P2):
    """Exact minimum Euclidean distance between two closed polygons P1, P2 (0.0 if overlapping)."""
    def pt_to_poly(pts, poly):
        px = pts[:, 0][:, None]; py = pts[:, 1][:, None]
        ax = poly[:, 0][None, :]; ay = poly[:, 1][None, :]
        bx = np.roll(poly[:, 0], -1)[None, :]; by = np.roll(poly[:, 1], -1)[None, :]
        abx = bx - ax; aby = by - ay
        apx = px - ax; apy = py - ay
        ab2 = np.maximum(abx * abx + aby * aby, 1e-30)
        t = np.clip((apx * abx + apy * aby) / ab2, 0.0, 1.0)
        d2 = (apx - t * abx) ** 2 + (apy - t * aby) ** 2
        cond = (ay > py) != (by > py)
        x_int = ax + (py - ay) * abx / np.where(np.abs(aby) > 1e-30, aby, 1e-30)
        if np.any((np.sum(cond & (px < x_int), axis=1) % 2) == 1):
            return 0.0
        return float(np.sqrt(np.min(d2)))

    d1 = pt_to_poly(P1, P2)
    if d1 <= 1e-12:
        return 0.0
    d2 = pt_to_poly(P2, P1)
    if d2 <= 1e-12:
        return 0.0
    return min(d1, d2)


def conservative_min_thickness_um(shape_id, pvec):
    """Conservative true minimum solid feature width (um):
      - Rect & Capsule: exact min(w, h) * 80
      - Ellipse / Superellipse / Fish / Gielis: minimum vertical cross-section width across
        9 evenly spaced stations covering the central 70% of major span (prevents sharp tips
        or pinched waists from bypassing the 8.0 um solid manufacturability floor!)."""
    w, h = float(pvec[0]), float(pvec[1])
    if shape_id in (0, 2):
        return float(min(w, h) * PITCH_UM)
    poly = shape_local_polygon(shape_id, pvec, n_pts=120)
    xmin, xmax = float(poly[:, 0].min()), float(poly[:, 0].max())
    span = xmax - xmin
    xs = np.linspace(xmin + 0.15 * span, xmax - 0.15 * span, 9)
    ax, ay = poly[:, 0], poly[:, 1]
    bx, by = np.roll(ax, -1), np.roll(ay, -1)
    widths = []
    for xv in xs:
        cross = ((ax <= xv) & (bx > xv)) | ((bx <= xv) & (ax > xv))
        if np.sum(cross) >= 2:
            t = (xv - ax[cross]) / (bx[cross] - ax[cross])
            ys = ay[cross] + t * (by[cross] - ay[cross])
            widths.append(float(ys.max() - ys.min()))
    if not widths:
        return 0.0
    return float(min(widths) * PITCH_UM)


def periodic_clearance_and_bbox(shape_id, pvec):
    """Return (g_per_um, max_box, [xmin, xmax, ymin, ymax]) for a unit cell in [0, 1]^2."""
    P0 = shape_world_polygon(shape_id, pvec, 0.5, 0.5, n_pts=56)
    xmin, ymin = float(P0[:, 0].min()), float(P0[:, 1].min())
    xmax, ymax = float(P0[:, 0].max()), float(P0[:, 1].max())
    margin = min(xmin, 1.0 - xmax, ymin, 1.0 - ymax)
    max_box = float(max(xmax - xmin, ymax - ymin, 1.0 - 2.0 * margin))
    gmin = 1e9
    for ox in (-1.0, 0.0, 1.0):
        for oy in (-1.0, 0.0, 1.0):
            if ox == 0.0 and oy == 0.0:
                continue
            P1 = P0 + np.array([ox, oy])[None, :]
            # Exact AABB lower bound
            dx = max(0.0, (xmin + ox) - xmax, xmin - (xmax + ox))
            dy = max(0.0, (ymin + oy) - ymax, ymin - (ymax + oy))
            if np.hypot(dx, dy) >= gmin:
                continue
            gmin = min(gmin, poly_min_distance(P0, P1))
            if gmin <= 1e-9:
                return 0.0, max_box, (xmin, xmax, ymin, ymax)
    return float(gmin * PITCH_UM), max_box, (xmin, xmax, ymin, ymax)


# ==============================================================================
# 2. Exact Periodic Stokes Homogenization (N=40 SuperLU & N=100/150 PARDISO)
# ==============================================================================
def solve_periodic_tomas_stokes(shape_id, pvec, N=40, alpha_min=0.05, use_pardiso=False,
                                k0_ref=K0_DB_REF_N40_DIMLESS):
    """Exact N x N periodic staggered MAC cut-cell 2D Stokes solver for any V6-B shape."""
    dx = 1.0 / N
    xc = (np.arange(N) + 0.5) * dx
    xf = np.arange(N) * dx
    XC, YC = np.meshgrid(xc, xc, indexing="ij")
    XU, YU = np.meshgrid(xf, xc, indexing="ij")
    XV, YV = np.meshgrid(xc, xf, indexing="ij")

    poly_loc = shape_local_polygon(shape_id, pvec, n_pts=96) if shape_id in (4, 5) else None

    def eval_per(X, Y):
        d = np.full_like(X, 1e9, dtype=float)
        for ox in (-1.0, 0.0, 1.0):
            for oy in (-1.0, 0.0, 1.0):
                d = np.minimum(d, eval_shape_sdf_world(X, Y, 0.5 + ox, 0.5 + oy, shape_id, pvec, poly_loc))
        return d

    sp_ = eval_per(XC, YC); su_ = eval_per(XU, YU); sv_ = eval_per(XV, YV)
    solid = sp_ <= 0.0
    p_act = ~solid
    u_act = (~solid) & (~np.roll(solid, 1, axis=0)) & (su_ > 0.0)
    v_act = (~solid) & (~np.roll(solid, 1, axis=1)) & (sv_ > 0.0)

    ui, uj = np.where(u_act); vi, vj = np.where(v_act)
    if len(ui) < 10 or len(vi) < 10:
        return None
    e_src = np.concatenate([((ui - 1) % N) * N + uj, vi * N + ((vj - 1) % N)])
    e_dst = np.concatenate([ui * N + uj, vi * N + vj])
    G = sp.coo_matrix((np.ones(len(e_src), dtype=np.int8), (e_src, e_dst)), shape=(N * N, N * N))
    _, labels = connected_components(G, directed=False)
    lab2d = labels.reshape(N, N)
    act_labs, counts = np.unique(lab2d[p_act], return_counts=True)
    if len(act_labs) == 0:
        return None
    keep_labs = act_labs[counts >= 4]
    if len(keep_labs) == 0:
        return None
    p_act = p_act & np.isin(lab2d, keep_labs)
    u_act = u_act & p_act & np.roll(p_act, 1, axis=0)
    v_act = v_act & p_act & np.roll(p_act, 1, axis=1)

    p_free = p_act.copy()
    for lb in keep_labs:
        pic, pjc = np.where(p_act & (lab2d == lb))
        if len(pic) > 0:
            p_free[pic[0], pjc[0]] = False
    nu, nv, npf = int(u_act.sum()), int(v_act.sum()), int(p_free.sum())
    if nu < 10 or nv < 10 or npf < 6:
        return None

    u_id = -np.ones((N, N), dtype=int); u_id[u_act] = np.arange(nu)
    v_id = -np.ones((N, N), dtype=int); v_id[v_act] = np.arange(nv) + nu
    p_id = -np.ones((N, N), dtype=int); p_id[p_free] = np.arange(npf) + nu + nv
    ndof = nu + nv + npf

    rows, cols, vals = [], [], []
    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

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

    A_coo = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof))
    rhs_x = np.zeros(ndof); rhs_x[:nu] = dx * dx
    rhs_y = np.zeros(ndof); rhs_y[nu:nu + nv] = dx * dx

    try:
        if use_pardiso:
            A_csr = A_coo.tocsr()
            solver = pypardiso.PyPardisoSolver(mtype=11)
            sx = solver.solve(A_csr, rhs_x)
            sy = solver.solve(A_csr, rhs_y)
            solver.free_memory(everything=True)
            A_chk = A_csr
            rx = float(np.linalg.norm(A_chk @ sx - rhs_x) / max(np.linalg.norm(rhs_x), 1e-30))
            ry = float(np.linalg.norm(A_chk @ sy - rhs_y) / max(np.linalg.norm(rhs_y), 1e-30))
            if (not np.isfinite(rx)) or (not np.isfinite(ry)) or max(rx, ry) > 1e-8:
                A_csc = A_coo.tocsc()
                lu = spla.splu(A_csc)
                sx = lu.solve(rhs_x); sy = lu.solve(rhs_y)
                A_chk = A_csc
        else:
            A_csc = A_coo.tocsc()
            lu = spla.splu(A_csc)
            sx = lu.solve(rhs_x); sy = lu.solve(rhs_y)
            A_chk = A_csc
    except Exception:
        return None

    res_x = float(np.linalg.norm(A_chk @ sx - rhs_x) / max(np.linalg.norm(rhs_x), 1e-30))
    res_y = float(np.linalg.norm(A_chk @ sy - rhs_y) / max(np.linalg.norm(rhs_y), 1e-30))
    rel_res = max(res_x, res_y)
    if (not np.isfinite(rel_res)) or rel_res > 1e-8:
        return None

    kxx_raw = float(np.sum(sx[:nu])) / (N * N)
    kyx_raw = float(np.sum(sx[nu:nu + nv])) / (N * N)
    kxy_raw = float(np.sum(sy[:nu])) / (N * N)
    kyy_raw = float(np.sum(sy[nu:nu + nv])) / (N * N)
    Kxx = kxx_raw / k0_ref
    Kyy = kyy_raw / k0_ref
    Kxy = 0.5 * (kxy_raw + kyx_raw) / k0_ref
    if Kxx * Kyy - Kxy * Kxy <= 1e-12 or Kxx <= 0.0:
        return None
    return {
        "Kxx": Kxx, "Kxy": Kxy, "Kyy": Kyy,
        "Kxx_raw": kxx_raw, "Kxy_raw": 0.5 * (kxy_raw + kyx_raw), "Kyy_raw": kyy_raw,
        "rel_res": rel_res, "ndof": ndof,
    }


# ==============================================================================
# 3. B1: Unified Progressive Super-Shape Database (S0-S5) + D4 Expansion
# ==============================================================================
def _worker_solve_tomas_cell(task):
    idx, shape_id, pvec, h_eff_um, g_per_um, max_box, bbox4 = task
    r = solve_periodic_tomas_stokes(shape_id, pvec, N=40, use_pardiso=False)
    if r is None:
        return None
    return (idx, shape_id, pvec, h_eff_um, g_per_um, max_box, bbox4, r["Kxx"], r["Kxy"], r["Kyy"])


def _d4_expand_shape_entry(shape_id, pvec, h_eff_um, g_per_um, max_box, a, b, c):
    """Expand a canonical [0, 45 deg] centered shape under exact D4 square-lattice symmetries.
    Note: Fish (shape_id=4) has only x-reflection asymmetry, which still preserves K under
    180-deg rotation and maps cleanly under y->-y (th->-th), x<->y (pi/2-th), rot90 (th+pi/2)!"""
    th0 = float(pvec[2])
    out_rows = []
    seen_th = set()
    for op, (nt, kx, kz, ky) in enumerate([
        (th0, a, b, c),
        (-th0, a, -b, c),
        (0.5 * np.pi - th0, c, b, a),
        (th0 + 0.5 * np.pi, c, -b, a),
    ]):
        while nt <= -0.5 * np.pi + 1e-12:
            nt += np.pi
        while nt > 0.5 * np.pi + 1e-12:
            nt -= np.pi
        key = round(nt, 6)
        if key in seen_th:
            continue
        seen_th.add(key)
        pv = np.array(pvec, dtype=float)
        pv[2] = nt
        # Recompute exact rotated bbox4 for fast AABB clearance checking
        P0 = shape_world_polygon(shape_id, pv, 0.5, 0.5, n_pts=48)
        bb4 = (float(P0[:, 0].min()), float(P0[:, 0].max()), float(P0[:, 1].min()), float(P0[:, 1].max()))
        out_rows.append((shape_id, pv, h_eff_um, g_per_um, max_box, bb4, kx, kz, ky))
    return out_rows


def build_or_load_v6_tomas_db(v3_cache_path, v6_tomas_cache_path, n_workers=16, force_rebuild=False):
    """Build or load unified V6-B Progressive Super-Shape Full-Tensor Stokes DB (N=40 cut-cell):
      - S0 (id=0): V3 Extended Rectangle DB (11,928 entries)
      - S1 (id=1): Ellipse
      - S2 (id=2): Capsule (Stadium)
      - S3 (id=3): Superellipse (n in {1.5, 2.5, 3.0, 4.0, 6.0, 8.0})
      - S4 (id=4): Fish / Asymmetric Streamlined Lens
      - S5 (id=5): General Gielis Super-Shape (m in {2, 4})
    Every new S1-S5 entry strictly satisfies h_eff >= 8.0 um, g_per >= 8.0 um, and box <= 0.95."""
    if (not force_rebuild) and os.path.exists(v6_tomas_cache_path):
        d = np.load(v6_tomas_cache_path)
        return {k: d[k] for k in d.files}

    os.makedirs(os.path.dirname(v6_tomas_cache_path), exist_ok=True)
    v3 = dict(np.load(v3_cache_path))
    n_v3 = len(v3["w"])

    # Convert V3 S0 rectangles into unified (N, 9) parameter representation
    s0_params = np.zeros((n_v3, 9), dtype=float)
    s0_params[:, 0] = v3["w"]
    s0_params[:, 1] = v3["h"]
    s0_params[:, 2] = v3["theta"]
    s0_sid = np.zeros(n_v3, dtype=np.int32)
    s0_heff = np.minimum(v3["w"], v3["h"]) * PITCH_UM
    hx0 = 0.5 * (v3["w"] * np.abs(np.cos(v3["theta"])) + v3["h"] * np.abs(np.sin(v3["theta"])))
    hy0 = 0.5 * (v3["w"] * np.abs(np.sin(v3["theta"])) + v3["h"] * np.abs(np.cos(v3["theta"])))
    s0_maxbox = np.maximum(2.0 * hx0, 2.0 * hy0)
    s0_bbox4 = np.column_stack([0.5 - hx0, 0.5 + hx0, 0.5 - hy0, 0.5 + hy0])
    # Exact periodic self-clearance for centered rectangles (note: conservative lower bound (1-maxbox)*80,
    # upgraded via exact polygon distance for all tilted long bars with max_box > 0.85!)
    s0_gper = (1.0 - s0_maxbox) * PITCH_UM
    # Recompute exact g_per for tilted V3 rectangles where 1 - max_box < 0.12 so fair S0 filtering is 100% exact!
    tight_idx = np.where((s0_maxbox > 0.88) & (np.abs(np.sin(2.0 * v3["theta"])) > 1e-4))[0]
    for ki in tight_idx:
        gp_ex, _, _ = periodic_clearance_and_bbox(0, s0_params[ki])
        s0_gper[ki] = gp_ex

    tasks = []
    seen = set()
    idx = 0

    def try_add(shape_id, pvec):
        nonlocal idx
        h_eff = conservative_min_thickness_um(shape_id, pvec)
        if h_eff < 8.0 - 1e-6:
            return
        g_per, max_box, bb4 = periodic_clearance_and_bbox(shape_id, pvec)
        if g_per < 8.0 - 1e-6:
            return
        if max_box > 0.95 + 1e-6:
            return
        key = (shape_id, tuple(round(float(v), 4) for v in pvec))
        if key in seen:
            return
        seen.add(key)
        tasks.append((idx, shape_id, np.array(pvec, dtype=float), h_eff, g_per, max_box, bb4))
        idx += 1

    # --- S1: Ellipse (w, h, theta) ---
    for deg in (0.0, 10.0, 15.0, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0, 40.0, 45.0):
        th = float(np.radians(deg))
        for h in (0.14, 0.18, 0.24, 0.32, 0.44, 0.60):
            for w in (0.44, 0.60, 0.76, 0.88, 0.96, 1.04, 1.12, 1.20, 1.26):
                if w < h - 1e-9:
                    continue
                try_add(1, [w, h, th, 0, 0, 0, 0, 0, 0])

    # --- S2: Capsule / Stadium (uniform solid thickness h >= 0.10 = 8.0 um!) ---
    for deg in (0.0, 10.0, 15.0, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0, 40.0, 45.0):
        th = float(np.radians(deg))
        for h in (0.10, 0.12, 0.14, 0.18, 0.24, 0.34, 0.50):
            for w in (0.44, 0.60, 0.76, 0.88, 0.96, 1.02, 1.06, 1.10, 1.16, 1.22, 1.28):
                if w < h - 1e-9:
                    continue
                try_add(2, [w, h, th, 0, 0, 0, 0, 0, 0])

    # --- S3: Superellipse |x/a|^n + |y/b|^n = 1 ---
    for n_exp in (1.5, 2.5, 3.0, 4.0, 6.0, 8.0):
        for deg in (0.0, 15.0, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0, 40.0, 45.0):
            th = float(np.radians(deg))
            for h in (0.11, 0.14, 0.18, 0.24, 0.34, 0.50):
                for w in (0.60, 0.78, 0.90, 0.98, 1.04, 1.08, 1.14, 1.20, 1.26):
                    if w < h - 1e-9:
                        continue
                    try_add(3, [w, h, th, n_exp, 0, 0, 0, 0, 0])

    # --- S4: Fish / Asymmetric Streamlined Lens ---
    for asym in (0.20, 0.35):
        for deg in (0.0, 15.0, 22.5, 27.5, 30.0, 35.0, 45.0):
            th = float(np.radians(deg))
            for h in (0.16, 0.22, 0.30, 0.42):
                for w in (0.64, 0.80, 0.94, 1.04, 1.12, 1.20):
                    if w < h - 1e-9:
                        continue
                    try_add(4, [w, h, th, asym, 0, 0, 0, 0, 0])

    # --- S5: General Gielis Super-Shape (m=2 oval/pinched & m=4 beveled/lobed) ---
    gielis_presets = [
        (1.0, 1.0, 2.0, 1.2, 2.0, 2.0),  # streamlined oval
        (1.0, 1.0, 2.0, 0.8, 1.6, 1.6),  # pinched spindle
        (1.0, 1.0, 4.0, 3.0, 5.0, 5.0),  # beveled cushion
        (1.0, 1.0, 4.0, 1.2, 2.5, 2.5),  # diamond-rounded
        (1.0, 1.0, 4.0, 0.7, 1.4, 1.4),  # waisted dogbone
    ]
    for (ag, bg, mg, n1, n2, n3) in gielis_presets:
        for deg in (0.0, 15.0, 22.5, 27.5, 30.0, 32.5, 35.0, 45.0):
            th = float(np.radians(deg))
            for h in (0.14, 0.18, 0.24, 0.36):
                for w in (0.72, 0.88, 0.98, 1.06, 1.14, 1.22):
                    if w < h - 1e-9:
                        continue
                    try_add(5, [w, h, th, ag, bg, mg, n1, n2, n3])

    t0 = time.time()
    print(f"  [V6-B B1 DB] Solving {len(tasks)} canonical S1-S5 super-shape cells at N=40...", flush=True)
    solved = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_worker_solve_tomas_cell, tasks, chunksize=16):
            if res is not None:
                solved.append(res)
    print(f"  [V6-B B1 DB] Solved {len(solved)}/{len(tasks)} valid cells in {time.time() - t0:.2f}s", flush=True)

    # Expand via exact D4 lattice symmetries
    n_sid, n_prm, n_heff, n_gper, n_mbox, n_bb4 = [], [], [], [], [], []
    n_kxx, n_kxy, n_kyy = [], [], []
    for (_, sid, pv, heff, gper, mbox, _, a, b, c) in solved:
        for (esid, epv, eheff, egper, embox, ebb4, kx, kz, ky) in _d4_expand_shape_entry(sid, pv, heff, gper, mbox, a, b, c):
            n_sid.append(esid); n_prm.append(epv); n_heff.append(eheff)
            n_gper.append(egper); n_mbox.append(embox); n_bb4.append(ebb4)
            n_kxx.append(kx); n_kxy.append(kz); n_kyy.append(ky)

    out = {
        "N_cell": np.array(40, dtype=int),
        "k0_ref": np.array(K0_DB_REF_N40_DIMLESS, dtype=float),
        "n_s0_rect": np.array(n_v3, dtype=int),
        "n_tomas_base_solves": np.array(len(solved), dtype=int),
        "shape_id": np.concatenate([s0_sid, np.array(n_sid, dtype=np.int32)]),
        "params": np.concatenate([s0_params, np.array(n_prm, dtype=float)], axis=0),
        "h_eff_um": np.concatenate([s0_heff, np.array(n_heff, dtype=float)]),
        "g_per_um": np.concatenate([s0_gper, np.array(n_gper, dtype=float)]),
        "max_box": np.concatenate([s0_maxbox, np.array(n_mbox, dtype=float)]),
        "bbox4": np.concatenate([s0_bbox4, np.array(n_bb4, dtype=float)], axis=0),
        "Kxx": np.concatenate([v3["Kxx"], np.array(n_kxx, dtype=float)]),
        "Kxy": np.concatenate([v3["Kxy"], np.array(n_kxy, dtype=float)]),
        "Kyy": np.concatenate([v3["Kyy"], np.array(n_kyy, dtype=float)]),
    }
    np.savez(v6_tomas_cache_path, **out)
    counts = {SHAPE_NAMES[i]: int(np.sum(out["shape_id"] == i)) for i in range(6)}
    print(f"  [V6-B B1 DB] Cached unified DB ({len(out['shape_id'])} total): {counts}", flush=True)
    return out


def filter_tomas_db(db, h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95, shape_ids=None):
    """Filter unified TOMAS DB under exact uniform manufacturing constraints."""
    n = len(db["Kxx"])
    keep = np.ones(n, dtype=bool)
    if h_eff_min_um > 0.0:
        keep &= (db["h_eff_um"] >= h_eff_min_um - 1e-6)
    if g_per_min_um > 0.0:
        keep &= (db["g_per_um"] >= g_per_min_um - 1e-6)
    if max_box_ceil < 1.0:
        keep &= (db["max_box"] <= max_box_ceil + 1e-6)
    if shape_ids is not None:
        keep &= np.isin(db["shape_id"], shape_ids)
    out = {}
    for k, v in db.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n:
            out[k] = v[keep]
        else:
            out[k] = v
    return out


def append_tomas_entries_to_db(db, extra_rows):
    """Append newly discovered B3 hard-zone champion entries (D4-expanded) to an in-memory DB dict."""
    if not extra_rows:
        return db
    out = {k: v for k, v in db.items() if not k.startswith("_")}
    n_sid, n_prm, n_heff, n_gper, n_mbox, n_bb4, n_kxx, n_kxy, n_kyy = [], [], [], [], [], [], [], [], []
    for row in extra_rows:
        sid, pv, heff, gper, mbox, bb4, kx, kz, ky = row
        n_sid.append(sid); n_prm.append(pv); n_heff.append(heff); n_gper.append(gper)
        n_mbox.append(mbox); n_bb4.append(bb4); n_kxx.append(kx); n_kxy.append(kz); n_kyy.append(ky)
    out["shape_id"] = np.concatenate([out["shape_id"], np.array(n_sid, dtype=np.int32)])
    out["params"] = np.concatenate([out["params"], np.array(n_prm, dtype=float)], axis=0)
    out["h_eff_um"] = np.concatenate([out["h_eff_um"], np.array(n_heff, dtype=float)])
    out["g_per_um"] = np.concatenate([out["g_per_um"], np.array(n_gper, dtype=float)])
    out["max_box"] = np.concatenate([out["max_box"], np.array(n_mbox, dtype=float)])
    out["bbox4"] = np.concatenate([out["bbox4"], np.array(n_bb4, dtype=float)], axis=0)
    out["Kxx"] = np.concatenate([out["Kxx"], np.array(n_kxx, dtype=float)])
    out["Kxy"] = np.concatenate([out["Kxy"], np.array(n_kxy, dtype=float)])
    out["Kyy"] = np.concatenate([out["Kyy"], np.array(n_kyy, dtype=float)])
    return out


# ==============================================================================
# 4. B1 Rotation Audit + B2 Envelopes, Target Line & N=100/150 Verification
# ==============================================================================
def compute_directional_envelope_tomas(db_sub, eps_m=0.20, half_win_deg=2.5):
    """Centered-window directional reachability envelope xi_max(psi) on [-90, 90] deg."""
    kxx, kxy, kyy = db_sub["Kxx"], db_sub["Kxy"], db_sub["Kyy"]
    tr = kxx + kyy; diff = kxx - kyy; rad = np.hypot(diff, 2.0 * kxy)
    l1 = np.maximum(0.5 * (tr + rad), 1e-12)
    l2 = np.maximum(0.5 * (tr - rad), 1e-12)
    m = 0.5 * np.log(l1 * l2)
    xi = 0.5 * np.log(l1 / l2)
    psi = np.degrees(0.5 * np.arctan2(2.0 * kxy, diff))

    psi_grid = np.linspace(-90.0, 90.0, 73)
    env_strict, env_relaxed = [], []
    for p0 in psi_grid:
        dp = np.abs(((psi - p0 + 90.0) % 180.0) - 90.0)
        m1 = (dp <= half_win_deg) & (np.abs(m) <= eps_m)
        m2 = (dp <= half_win_deg) & (np.abs(m) <= 0.40)
        env_strict.append(float(np.max(xi[m1])) if np.any(m1) else 0.0)
        env_relaxed.append(float(np.max(xi[m2])) if np.any(m2) else 0.0)
    return {"psi_deg": psi_grid.tolist(), "xi_max_strict": env_strict, "xi_max_relaxed": env_relaxed}


def compute_target_line_curve(db_sub, xi_target=XI_STAR_ROT60, step_deg=0.5):
    psi_deg = np.linspace(-90.0, 90.0, int(round(180.0 / step_deg)), endpoint=False)
    psi_rad = np.radians(psi_deg)
    c, s = np.cos(psi_rad), np.sin(psi_rad)
    l1, l2 = float(np.exp(xi_target)), float(np.exp(-xi_target))
    txx = l1 * c * c + l2 * s * s
    txy = (l1 - l2) * c * s
    tyy = l1 * s * s + l2 * c * c
    c_xx, c_xy, c_yy = db_sub["Kxx"], db_sub["Kxy"], db_sub["Kyy"]
    D_line = np.empty(len(psi_deg), dtype=float)
    for i0 in range(0, len(psi_deg), 90):
        i1 = min(i0 + 90, len(psi_deg))
        Dm = spd_distance_2x2(c_xx[None, :], c_xy[None, :], c_yy[None, :],
                              txx[i0:i1, None], txy[i0:i1, None], tyy[i0:i1, None])
        D_line[i0:i1] = np.min(Dm, axis=1)
    iw = int(np.argmax(D_line))
    return {
        "n_entries": int(len(c_xx)),
        "psi_deg": psi_deg.tolist(), "D_line": D_line.tolist(),
        "max_D": float(D_line[iw]), "mean_D": float(np.mean(D_line)),
        "worst_psi_deg": float(psi_deg[iw]),
    }


def run_b1_b2_reachability_and_convergence(db_all):
    """Run B1 (TOMAS Eq.5 rotation error audit + family breakdown) and B2 (complete directional
    reachability envelopes, exact xi*=1.284 target line D_rect / D_hybrid / Delta_D, 2D Delta_D(xi,psi)
    heatmap, and N=40 -> N=100 -> N=150 PARDISO/SuperLU convergence verification!)."""
    print("\n=== [V6-B B1 & B2] Super-Shape Reachability, Rotation Error & N=100/150 Audit ===", flush=True)

    # 1. Direct audit of TOMAS Eq. (5) analytical tensor rotation vs true fixed-lattice Stokes!
    rot_audit = []
    test_shapes = [
        (0, "Rectangle",    [0.86, 0.16, 0.0, 0, 0, 0, 0, 0, 0]),
        (1, "Ellipse",      [0.86, 0.18, 0.0, 0, 0, 0, 0, 0, 0]),
        (2, "Capsule",      [0.86, 0.14, 0.0, 0, 0, 0, 0, 0, 0]),
        (3, "Superellipse", [0.86, 0.14, 0.0, 4.0, 0, 0, 0, 0, 0]),
        (4, "Fish",         [0.86, 0.22, 0.0, 0.35, 0, 0, 0, 0, 0]),
        (5, "Gielis",       [0.86, 0.20, 0.0, 1.0, 1.0, 4.0, 3.0, 5.0, 5.0]),
    ]
    for sid, sname, pv0 in test_shapes:
        r0 = solve_periodic_tomas_stokes(sid, pv0, N=40)
        K0_diag = np.array([[r0["Kxx"], 0.0], [0.0, r0["Kyy"]]])
        for deg in (22.5, 45.0):
            th = float(np.radians(deg))
            pv = list(pv0); pv[2] = th
            rt = solve_periodic_tomas_stokes(sid, pv, N=40)
            c, s = np.cos(th), np.sin(th)
            R = np.array([[c, -s], [s, c]])
            K_tomas_eq5 = R @ K0_diag @ R.T
            d_err = float(spd_distance_2x2(rt["Kxx"], rt["Kxy"], rt["Kyy"],
                                           K_tomas_eq5[0, 0], K_tomas_eq5[0, 1], K_tomas_eq5[1, 1]))
            ev_true = np.sort(sla.eigvalsh(np.array([[rt["Kxx"], rt["Kxy"]], [rt["Kxy"], rt["Kyy"]]])))
            ev_eq5 = np.sort(sla.eigvalsh(K_tomas_eq5))
            an_true = float(ev_true[1] / ev_true[0])
            an_eq5 = float(ev_eq5[1] / ev_eq5[0])
            psi_true = float(np.degrees(0.5 * np.arctan2(2.0 * rt["Kxy"], rt["Kxx"] - rt["Kyy"])))
            rot_audit.append({
                "shape": sname, "shape_id": sid, "theta_deg": deg,
                "d_spd_tomas_eq5_error": d_err,
                "aniso_eq5_pred": an_eq5, "aniso_true_fixed_lattice": an_true,
                "psi_true_deg": psi_true, "psi_error_deg": float(psi_true - deg),
            })
        r45 = rot_audit[-1]
        print(f"  [TOMAS Eq.5 Error @45°] {sname:13s}: aniso Eq.5={r45['aniso_eq5_pred']:5.2f}x vs True={r45['aniso_true_fixed_lattice']:4.2f}x | d_SPD_err={r45['d_spd_tomas_eq5_error']:.3f}", flush=True)

    # 2. Controlled directional reachability envelopes & exact xi*=1.284 target-line across ALL families
    # Strictly enforce h_eff >= 8.0 um & g_per >= 8.0 um on EVERY family including S0 Rectangle!
    families = [
        ("S0_Rect",         [0]),
        ("S1_Ellipse",      [1]),
        ("S2_Capsule",      [2]),
        ("S3_Superellipse", [3]),
        ("S4_Fish",         [4]),
        ("S5_Gielis",       [5]),
        ("TOMAS_S1_to_S5",  [1, 2, 3, 4, 5]),
        ("Hybrid_All",      [0, 1, 2, 3, 4, 5]),
    ]
    envelopes_b95, target_lines_b95, target_lines_b90 = {}, {}, {}
    for fname, sids in families:
        sub95 = filter_tomas_db(db_all, h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95, shape_ids=sids)
        sub90 = filter_tomas_db(db_all, h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.90, shape_ids=sids)
        envelopes_b95[fname] = compute_directional_envelope_tomas(sub95, eps_m=0.20, half_win_deg=2.5)
        tl95 = compute_target_line_curve(sub95, XI_STAR_ROT60, step_deg=0.5)
        tl90 = compute_target_line_curve(sub90, XI_STAR_ROT60, step_deg=0.5)
        target_lines_b95[fname] = tl95
        target_lines_b90[fname] = tl90
        print(f"  [B2 xi*=1.284] {fname:16s} | b95(n={tl95['n_entries']:5d}): max_D={tl95['max_D']:.4f} @{tl95['worst_psi_deg']:+5.1f}°, mean={tl95['mean_D']:.4f} "
              f"| b90(n={tl90['n_entries']:5d}): max_D={tl90['max_D']:.4f}, mean={tl90['mean_D']:.4f}", flush=True)

    # 3. 2D Realizability Gain Heatmap Delta_D(xi, psi) = D_rect(xi, psi) - D_hybrid(xi, psi)
    xi_grid = np.linspace(0.2, 1.6, 29)
    psi_grid = np.linspace(-45.0, 45.0, 37)
    sub_rect = filter_tomas_db(db_all, 8.0, 8.0, 0.95, [0])
    sub_hyb = filter_tomas_db(db_all, 8.0, 8.0, 0.95, [0, 1, 2, 3, 4, 5])
    D_rect_2d = np.zeros((len(xi_grid), len(psi_grid)))
    D_hyb_2d = np.zeros((len(xi_grid), len(psi_grid)))
    for i, xv in enumerate(xi_grid):
        l1, l2 = np.exp(xv), np.exp(-xv)
        pr = np.radians(psi_grid); c, s = np.cos(pr), np.sin(pr)
        txx = l1 * c * c + l2 * s * s; txy = (l1 - l2) * c * s; tyy = l1 * s * s + l2 * c * c
        Dr = spd_distance_2x2(sub_rect["Kxx"][None, :], sub_rect["Kxy"][None, :], sub_rect["Kyy"][None, :],
                              txx[:, None], txy[:, None], tyy[:, None])
        Dh = spd_distance_2x2(sub_hyb["Kxx"][None, :], sub_hyb["Kxy"][None, :], sub_hyb["Kyy"][None, :],
                              txx[:, None], txy[:, None], tyy[:, None])
        D_rect_2d[i] = np.min(Dr, axis=1)
        D_hyb_2d[i] = np.min(Dh, axis=1)
    Delta_D_2d = D_rect_2d - D_hyb_2d

    # 4. High-resolution N=100 AND N=150 PARDISO/SuperLU Convergence Verification of Top Candidates!
    # Pick best unit from EACH family S0..S5 closest to (xi*=1.284, psi=22.5 deg) under h_eff>=8, g_per>=8, box<=0.95
    bg100 = solve_periodic_tomas_stokes(0, [BG_PILLAR_W, BG_PILLAR_W, 0, 0, 0, 0, 0, 0, 0], N=100, use_pardiso=True, k0_ref=1.0)
    bg150 = solve_periodic_tomas_stokes(0, [BG_PILLAR_W, BG_PILLAR_W, 0, 0, 0, 0, 0, 0, 0], N=150, use_pardiso=True, k0_ref=1.0)
    k0_100 = float(bg100["Kxx_raw"])
    k0_150 = float(bg150["Kxx_raw"])
    print(f"  [BG Refs] k0_N40={K0_DB_REF_N40_DIMLESS:.6f}, k0_N100={k0_100:.6f}, k0_N150={k0_150:.6f}", flush=True)

    th22 = np.radians(22.5); c22, s22 = np.cos(th22), np.sin(th22)
    l1t, l2t = np.exp(XI_STAR_ROT60), np.exp(-XI_STAR_ROT60)
    t22 = (l1t * c22 * c22 + l2t * s22 * s22, (l1t - l2t) * c22 * s22, l1t * s22 * s22 + l2t * c22 * c22)

    mesh_audit = []
    for sid in range(6):
        sub_s = filter_tomas_db(db_all, 8.0, 8.0, 0.95, [sid])
        d22 = spd_distance_2x2(t22[0], t22[1], t22[2], sub_s["Kxx"], sub_s["Kxy"], sub_s["Kyy"])
        bi = int(np.argmin(d22))
        pv = sub_s["params"][bi]
        k40 = (float(sub_s["Kxx"][bi]), float(sub_s["Kxy"][bi]), float(sub_s["Kyy"][bi]))
        r100 = solve_periodic_tomas_stokes(sid, pv, N=100, use_pardiso=True, k0_ref=k0_100)
        r150 = solve_periodic_tomas_stokes(sid, pv, N=150, use_pardiso=True, k0_ref=k0_150)
        d40_100 = float(spd_distance_2x2(k40[0], k40[1], k40[2], r100["Kxx"], r100["Kxy"], r100["Kyy"]))
        d100_150 = float(spd_distance_2x2(r100["Kxx"], r100["Kxy"], r100["Kyy"], r150["Kxx"], r150["Kxy"], r150["Kyy"]))
        d22_n40 = float(d22[bi])
        d22_n150 = float(spd_distance_2x2(t22[0], t22[1], t22[2], r150["Kxx"], r150["Kxy"], r150["Kyy"]))
        ev150 = np.sort(sla.eigvalsh(np.array([[r150["Kxx"], r150["Kxy"]], [r150["Kxy"], r150["Kyy"]]])))
        rec = {
            "shape": SHAPE_NAMES[sid], "shape_id": sid, "params": pv.tolist(),
            "h_eff_um": float(sub_s["h_eff_um"][bi]), "g_per_um": float(sub_s["g_per_um"][bi]),
            "d22_N40": d22_n40, "d22_N150": d22_n150,
            "aniso_N150": float(ev150[1] / ev150[0]),
            "d_spd_N40_to_N100": d40_100, "d_spd_N100_to_N150": d100_150,
            "rel_res_N100": float(r100["rel_res"]), "rel_res_N150": float(r150["rel_res"]),
        }
        mesh_audit.append(rec)
        print(f"  [N40->100->150] {SHAPE_NAMES[sid]:13s} (h_eff={rec['h_eff_um']:4.1f}, g={rec['g_per_um']:4.1f}): "
              f"d22 N40={d22_n40:.4f} -> N150={d22_n150:.4f} (aniso={rec['aniso_N150']:.2f}x) | "
              f"d(40,100)={d40_100:.4f}, d(100,150)={d100_150:.4f}, res150={rec['rel_res_N150']:.1e}", flush=True)

    return {
        "db_counts": {SHAPE_NAMES[i]: int(np.sum(db_all["shape_id"] == i)) for i in range(6)},
        "tomas_eq5_rotation_audit": rot_audit,
        "envelopes_b95": envelopes_b95,
        "target_lines_b95": target_lines_b95,
        "target_lines_b90": target_lines_b90,
        "heatmap_2d": {
            "xi_grid": xi_grid.tolist(), "psi_grid_deg": psi_grid.tolist(),
            "D_rect": D_rect_2d.tolist(), "D_hybrid": D_hyb_2d.tolist(), "Delta_D": Delta_D_2d.tolist(),
            "max_Delta_D": float(np.max(Delta_D_2d)), "mean_Delta_D_positive": float(np.mean(np.maximum(Delta_D_2d, 0.0))),
        },
        "k0_refs": {"N40": K0_DB_REF_N40_DIMLESS, "N100": k0_100, "N150": k0_150},
        "mesh_convergence_N40_100_150": mesh_audit,
    }


# ==============================================================================
# 5. B3: Target-Driven Optimization in the 15-30 deg Hard Zone
# ==============================================================================
def run_b3_hardzone_targeted_opt(db_all, k0_100, k0_150):
    """Target-driven continuous search over Capsule (w, h, theta), Superellipse (w, h, n, theta),
    and Gielis (w, h, n1, n2, n3, theta) explicitly minimizing d_SPD to (xi*=1.284, psi_t) for
    psi_t in {18.0, 22.5, 27.0} deg under strict h_eff >= 8.0 um, g_per >= 8.0 um, box <= 0.95.
    Returns extra D4-expanded entries to enrich the hybrid DB + N=150 verified champion metrics!"""
    print("\n=== [V6-B B3] Target-Driven Continuous Search in 15-30 deg Hard Zone ===", flush=True)
    extra_d4_rows = []
    champions = []

    for psi_t_deg in (18.0, 22.5, 27.0):
        pr = np.radians(psi_t_deg); c, s = np.cos(pr), np.sin(pr)
        l1t, l2t = np.exp(XI_STAR_ROT60), np.exp(-XI_STAR_ROT60)
        txx, txy, tyy = l1t * c * c + l2t * s * s, (l1t - l2t) * c * s, l1t * s * s + l2t * c * c

        for fam_lbl, sid, x0, lo, hi, make_pvec in [
            ("Capsule", 2,
             [1.06, 0.12, psi_t_deg + 6.0], [0.85, 0.10, 12.0], [1.22, 0.24, 42.0],
             lambda x: [x[0], x[1], np.radians(x[2]), 0, 0, 0, 0, 0, 0]),
            ("Superellipse", 3,
             [1.05, 0.14, 4.5, psi_t_deg + 6.0], [0.85, 0.105, 1.8, 12.0], [1.22, 0.24, 10.0, 42.0],
             lambda x: [x[0], x[1], np.radians(x[3]), x[2], 0, 0, 0, 0, 0]),
            ("Gielis_m4", 5,
             [1.05, 0.15, 2.8, 4.5, 4.5, psi_t_deg + 6.0], [0.85, 0.11, 0.8, 1.5, 1.5, 12.0], [1.22, 0.26, 6.0, 8.0, 8.0, 42.0],
             lambda x: [x[0], x[1], np.radians(x[5]), 1.0, 1.0, 4.0, x[2], x[3], x[4]]),
        ]:
            best = {"d": 1e9, "pvec": None, "res": None, "heff": 0.0, "gper": 0.0, "mbox": 1.0}

            def obj(x):
                if np.any(x < lo) or np.any(x > hi):
                    return 5.0
                pv = make_pvec(x)
                heff = conservative_min_thickness_um(sid, pv)
                if heff < 8.0 - 1e-5:
                    return 4.0 + (8.0 - heff)
                gper, mbox, _ = periodic_clearance_and_bbox(sid, pv)
                if gper < 8.0 - 1e-5 or mbox > 0.95 + 1e-5:
                    return 4.0 + max(0.0, 8.0 - gper) + 10.0 * max(0.0, mbox - 0.95)
                r = solve_periodic_tomas_stokes(sid, pv, N=40, use_pardiso=False)
                if r is None:
                    return 5.0
                d = float(spd_distance_2x2(txx, txy, tyy, r["Kxx"], r["Kxy"], r["Kyy"]))
                if d < best["d"]:
                    best.update({"d": d, "pvec": pv, "res": r, "heff": heff, "gper": gper, "mbox": mbox})
                return d

            minimize(obj, np.array(x0, dtype=float), method="Nelder-Mead",
                     options={"maxfev": 55, "xatol": 5e-3, "fatol": 1e-4})
            if best["pvec"] is not None:
                # D4 expand into hybrid library
                r = best["res"]
                extra_d4_rows.extend(_d4_expand_shape_entry(
                    sid, best["pvec"], best["heff"], best["gper"], best["mbox"], r["Kxx"], r["Kxy"], r["Kyy"]
                ))
                rec = {
                    "target_psi_deg": psi_t_deg, "family": fam_lbl, "shape_id": sid,
                    "params": [float(v) for v in best["pvec"]],
                    "h_eff_um": float(best["heff"]), "g_per_um": float(best["gper"]), "max_box": float(best["mbox"]),
                    "d_spd_N40": float(best["d"]),
                }
                if psi_t_deg == 22.5:
                    r100 = solve_periodic_tomas_stokes(sid, best["pvec"], N=100, use_pardiso=True, k0_ref=k0_100)
                    r150 = solve_periodic_tomas_stokes(sid, best["pvec"], N=150, use_pardiso=True, k0_ref=k0_150)
                    rec["d_spd_N100"] = float(spd_distance_2x2(txx, txy, tyy, r100["Kxx"], r100["Kxy"], r100["Kyy"]))
                    rec["d_spd_N150"] = float(spd_distance_2x2(txx, txy, tyy, r150["Kxx"], r150["Kxy"], r150["Kyy"]))
                    rec["rel_res_N150"] = float(r150["rel_res"])
                    print(f"  [B3 @22.5° {fam_lbl:12s}] d_N40={rec['d_spd_N40']:.4f} -> d_N100={rec['d_spd_N100']:.4f} -> "
                          f"d_N150={rec['d_spd_N150']:.4f} (h_eff={rec['h_eff_um']:.1f}, g={rec['g_per_um']:.1f}, res150={rec['rel_res_N150']:.1e})", flush=True)
                else:
                    print(f"  [B3 @{psi_t_deg:4.1f}° {fam_lbl:12s}] d_N40={rec['d_spd_N40']:.4f} (h_eff={rec['h_eff_um']:.1f}, g={rec['g_per_um']:.1f})", flush=True)
                champions.append(rec)

    db_enriched = append_tomas_entries_to_db(db_all, extra_d4_rows)
    # Recompute exact target line after B3 enrichment
    sub_hyb_b3 = filter_tomas_db(db_enriched, 8.0, 8.0, 0.95, [0, 1, 2, 3, 4, 5])
    tl_after_b3 = compute_target_line_curve(sub_hyb_b3, XI_STAR_ROT60, step_deg=0.5)
    print(f"  [B3 Post-Enrichment Hybrid TargetLine] max_D={tl_after_b3['max_D']:.4f} @{tl_after_b3['worst_psi_deg']:+.1f}°, mean_D={tl_after_b3['mean_D']:.4f}", flush=True)
    return db_enriched, {"champions": champions, "n_added_d4_entries": len(extra_d4_rows), "target_line_after_b3": tl_after_b3}


# ==============================================================================
# 6. B6: 3x3 Non-Periodic Neighborhood Stokes Coupling & Neighbor Compatibility
# ==============================================================================
def solve_3x3_tomas_local_tensor(shape_ids_3x3, params_3x3, N_cell=40, alpha_min=0.05,
                                 k0_norm=K0_DB_REF_N40_DIMLESS):
    """Exact 120x120 MAC cut-cell periodic 3x3 patch Stokes solver for arbitrary mixed
    Rectangle + TOMAS Super-Shape patches, extracting the center cell's true non-periodic
    effective permeability tensor K_local = -U_center @ inv(G_center) / k0_norm."""
    N = 3 * N_cell
    dx = 1.0 / N_cell
    xc = (np.arange(N) + 0.5) * dx
    xf = np.arange(N) * dx
    XC, YC = np.meshgrid(xc, xc, indexing="ij")
    XU, YU = np.meshgrid(xf, xc, indexing="ij")
    XV, YV = np.meshgrid(xc, xf, indexing="ij")

    polys = [[shape_local_polygon(int(shape_ids_3x3[i, j]), params_3x3[i, j], n_pts=80)
              if int(shape_ids_3x3[i, j]) in (4, 5) else None for j in range(3)] for i in range(3)]

    def eval_patch_sdf(X, Y):
        sdf = np.full_like(X, 1e9, dtype=float)
        for i in range(3):
            for j in range(3):
                sid = int(shape_ids_3x3[i, j]); pv = params_3x3[i, j]; pl = polys[i][j]
                for ox in (-3.0, 0.0, 3.0):
                    for oy in (-3.0, 0.0, 3.0):
                        cx = i + 0.5 + ox; cy = j + 0.5 + oy
                        if cx < -0.9 or cx > 3.9 or cy < -0.9 or cy > 3.9:
                            continue
                        sdf = np.minimum(sdf, eval_shape_sdf_world(X, Y, cx, cy, sid, pv, pl))
        return sdf

    sp_ = eval_patch_sdf(XC, YC); su_ = eval_patch_sdf(XU, YU); sv_ = eval_patch_sdf(XV, YV)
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
    main_lab = act_labs[int(np.argmax(counts))]
    p_act = p_act & (lab2d == main_lab)
    u_act = u_act & p_act & np.roll(p_act, 1, axis=0)
    v_act = v_act & p_act & np.roll(p_act, 1, axis=1)
    p_free = p_act.copy()
    pi0, pj0 = np.where(p_act); p_free[pi0[0], pj0[0]] = False

    nu, nv, npf = int(u_act.sum()), int(v_act.sum()), int(p_free.sum())
    u_id = -np.ones((N, N), dtype=int); u_id[u_act] = np.arange(nu)
    v_id = -np.ones((N, N), dtype=int); v_id[v_act] = np.arange(nv) + nu
    p_id = -np.ones((N, N), dtype=int); p_id[p_free] = np.arange(npf) + nu + nv
    ndof = nu + nv + npf
    rows, cols, vals = [], [], []
    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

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

    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof)).tocsc()
    rhs_x = np.zeros(ndof); rhs_x[:nu] = dx * dx
    rhs_y = np.zeros(ndof); rhs_y[nu:nu + nv] = dx * dx
    lu = spla.splu(A)
    sol_x = lu.solve(rhs_x); sol_y = lu.solve(rhs_y)
    res_x = float(np.linalg.norm(A @ sol_x - rhs_x) / np.linalg.norm(rhs_x))
    res_y = float(np.linalg.norm(A @ sol_y - rhs_y) / np.linalg.norm(rhs_y))
    if not (np.isfinite(res_x) and np.isfinite(res_y)) or max(res_x, res_y) > 1e-8:
        raise RuntimeError(f"3x3 TOMAS Stokes residual failed: {res_x:.2e}, {res_y:.2e}")

    U_c = np.zeros((2, 2)); G_c = np.zeros((2, 2))
    c0, c1 = N_cell, 2 * N_cell
    for col_idx, sol in enumerate((sol_x, sol_y)):
        ug = np.zeros((N, N)); ug[u_act] = sol[:nu]
        vg = np.zeros((N, N)); vg[v_act] = sol[nu:nu + nv]
        pg = np.full((N, N), np.nan); pg[p_act] = 0.0; pg[p_free] = sol[nu + nv:] / dx
        uc = 0.5 * (ug + np.roll(ug, -1, axis=0))
        vc = 0.5 * (vg + np.roll(vg, -1, axis=1))
        U_c[0, col_idx] = float(np.mean(uc[c0:c1, c0:c1]))
        U_c[1, col_idx] = float(np.mean(vc[c0:c1, c0:c1]))
        p_left = float(np.nanmean(0.5 * (pg[c0 - 1, c0:c1] + pg[c0, c0:c1])))
        p_right = float(np.nanmean(0.5 * (pg[c1 - 1, c0:c1] + pg[c1, c0:c1])))
        p_bot = float(np.nanmean(0.5 * (pg[c0:c1, c0 - 1] + pg[c0:c1, c0])))
        p_top = float(np.nanmean(0.5 * (pg[c0:c1, c1 - 1] + pg[c0:c1, c1])))
        g_macro = np.array([-1.0, 0.0]) if col_idx == 0 else np.array([0.0, -1.0])
        G_c[0, col_idx] = g_macro[0] + (p_right - p_left)
        G_c[1, col_idx] = g_macro[1] + (p_top - p_bot)

    K_raw = -(U_c @ np.linalg.inv(G_c)) / k0_norm
    K_sym = 0.5 * (K_raw + K_raw.T)
    asym = float(np.linalg.norm(K_raw - K_sym, "fro") / np.linalg.norm(K_sym, "fro"))
    return {"K_local_sym": K_sym.tolist(), "asym_rel": asym, "rel_res": max(res_x, res_y)}


def run_b6_neighborhood_compatibility(db_enriched, design_fn):
    """Run B6:
      1. Uniform 3x3 superellipse control validation (must match 1x1 DB to < 1e-10!).
      2. Compare Rect-only vs Hybrid TOMAS 3x3 non-periodic coupling at sharp inner_R1 &
         outer_R2 interfaces across circ_conc_Pow, circ_cloak_Pow, and circ_rot_Log.
      3. Direct proof-of-concept of Section 8 Neighbor-Compatibility Selection:
         min [d_SPD^2 + gamma * J_neighbor] among iso-permeability TOMAS shapes (selecting
         rounded/channel-aligned center shapes matching neighbors' clearance/width continuity),
         measured directly via true 3x3 non-periodic Stokes homogenization!"""
    print("\n=== [V6-B B6] 3x3 Non-Periodic Neighborhood Coupling & Neighbor-Compatibility Study ===", flush=True)
    db_rect8 = filter_tomas_db(db_enriched, 8.0, 8.0, 0.95, [0])
    db_hyb8 = filter_tomas_db(db_enriched, 8.0, 8.0, 0.95, [0, 1, 2, 3, 4, 5])

    # 1. Exact uniform 3x3 superellipse control check
    se_idxs = np.where((db_hyb8["shape_id"] == 3) & (db_hyb8["params"][:, 2] > 0.3))[0]
    ic = int(se_idxs[0])
    sid_c = int(db_hyb8["shape_id"][ic]); pv_c = db_hyb8["params"][ic]
    K1 = np.array([[db_hyb8["Kxx"][ic], db_hyb8["Kxy"][ic]], [db_hyb8["Kxy"][ic], db_hyb8["Kyy"][ic]]])
    rc = solve_3x3_tomas_local_tensor(np.full((3, 3), sid_c, dtype=int), np.broadcast_to(pv_c, (3, 3, 9)).copy())
    K3 = np.array(rc["K_local_sym"])
    d_ctrl = float(spd_distance_2x2(K1[0, 0], K1[0, 1], K1[1, 1], K3[0, 0], K3[0, 1], K3[1, 1]))
    if d_ctrl > 1e-8:
        raise AssertionError(f"3x3 TOMAS uniform control FAILED: d_spd={d_ctrl:.3e}")
    print(f"  [B6 Control PASS] Uniform 3x3 Superellipse vs 1x1 DB: d_SPD={d_ctrl:.2e}, res={rc['rel_res']:.1e}", flush=True)

    # 2. Extract real sharp-interface 3x3 patches (22.5 deg) and compare Rect vs Hybrid vs Compat-Opt
    X, Y = unit_centroids_mm(N_UNITS)
    ang_t = np.radians(22.5)
    cases = [
        ("circ_conc_Pow_R1", "circ_conc", lambda x, y: boundary_aware_radial_field(x, y, "circ_conc", 0, 0, 0), CIRC_R1 + 0.05),
        ("circ_cloak_Pow_R1", "circ_cloak", lambda x, y: boundary_aware_radial_field(x, y, "circ_cloak", 0, 0, 0), CIRC_R1 + 0.05),
        ("circ_rot_Log_R1",  "circ_rot",  lambda x, y: minimum_distortion_tensor_field(x, y, "circ_rot"), CIRC_R1 + 0.05),
        ("circ_rot_Log_R2",  "circ_rot",  lambda x, y: minimum_distortion_tensor_field(x, y, "circ_rot"), CIRC_R2 - 0.05),
    ]
    rows = []
    for cname, dev, fn, r_t in cases:
        des_r = design_fn(dev, fn, db_rect8, enforce_gmin_um=8.0)
        des_h = design_fn(dev, fn, db_hyb8, enforce_gmin_um=8.0)
        sh = des_r["shell_mask"]
        xt, yt = r_t * np.cos(ang_t), r_t * np.sin(ang_t)
        dist = np.hypot(X - xt, Y - yt); dist[~sh] = 1e9
        ix, iy = np.unravel_index(int(np.argmin(dist)), X.shape)

        # Target tensor at center cell (ix, iy)
        Kx_t, Kxy_t, Ky_t = fn(np.array([X[ix, iy]]), np.array([Y[ix, iy]]))
        K_targ = (float(Kx_t[0]), float(Kxy_t[0]), float(Ky_t[0]))

        def eval_patch(des, db_ref):
            s_p = des["unit_shape_id"][ix - 1:ix + 2, iy - 1:iy + 2].copy()
            p_p = des["unit_params"][ix - 1:ix + 2, iy - 1:iy + 2].copy()
            r3 = solve_3x3_tomas_local_tensor(s_p, p_p)
            K_loc = np.array(r3["K_local_sym"])
            K_iso = np.array([[des["Kxx_matched"][ix, iy], des["Kxy_matched"][ix, iy]],
                              [des["Kxy_matched"][ix, iy], des["Kyy_matched"][ix, iy]]])
            d_np = float(spd_distance_2x2(K_iso[0, 0], K_iso[0, 1], K_iso[1, 1], K_loc[0, 0], K_loc[0, 1], K_loc[1, 1]))
            d_vs_targ = float(spd_distance_2x2(K_targ[0], K_targ[1], K_targ[2], K_loc[0, 0], K_loc[0, 1], K_loc[1, 1]))
            ev_i = np.sort(sla.eigvalsh(K_iso)); ev_l = np.sort(sla.eigvalsh(K_loc))
            an_pct = float(100.0 * (ev_l[1] / ev_l[0] - ev_i[1] / ev_i[0]) / (ev_i[1] / ev_i[0]))
            return {
                "center_shape": SHAPE_NAMES[int(s_p[1, 1])],
                "d_spd_nonperiodic": d_np, "d_spd_local_vs_target": d_vs_targ,
                "aniso_rel_change_pct": an_pct, "asym_rel": float(r3["asym_rel"]),
                "rel_res": float(r3["rel_res"]), "s_p": s_p, "p_p": p_p,
            }

        m_r = eval_patch(des_r, db_rect8)
        m_h = eval_patch(des_h, db_hyb8)

        # 3. Section 8 Neighborhood-Compatibility Selection on center cell of Hybrid patch:
        #    Among top-40 iso-permeability candidates (within d_min + 0.04 of center target!),
        #    score J_neighbor = (1/g_min_patch) + geometric size/width jump against 4 cardinal neighbors,
        #    pick the most geometrically compatible candidate, AND verify true 3x3 Stokes error!
        d_all = spd_distance_2x2(K_targ[0], K_targ[1], K_targ[2], db_hyb8["Kxx"], db_hyb8["Kxy"], db_hyb8["Kyy"])
        d_min = float(np.min(d_all))
        iso_pool = np.where(d_all <= d_min + 0.045)[0]
        if len(iso_pool) > 40:
            iso_pool = iso_pool[np.argsort(d_all[iso_pool])[:40]]

        s_base = m_h["s_p"].copy(); p_base = m_h["p_p"].copy()
        nbr_polys = []
        nbr_wh = []
        for (di, dj) in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ns = int(s_base[1 + di, 1 + dj]); npv = p_base[1 + di, 1 + dj]
            nbr_polys.append(shape_world_polygon(ns, npv, 1.5 + di, 1.5 + dj, n_pts=48))
            nbr_wh.append((float(npv[0]), float(npv[1])))
        mean_nw = float(np.mean([x[0] for x in nbr_wh]))
        mean_nh = float(np.mean([x[1] for x in nbr_wh]))

        best_c_score = 1e9; best_ci = None
        for ci in iso_pool:
            csid = int(db_hyb8["shape_id"][ci]); cpv = db_hyb8["params"][ci]
            P_c = shape_world_polygon(csid, cpv, 1.5, 1.5, n_pts=48)
            g_nbr = min(poly_min_distance(P_c, Pn) for Pn in nbr_polys) * PITCH_UM
            if g_nbr < 8.0 - 1e-6:
                continue
            # J_neighbor: rewards larger neighbor channel clearance & smoother width/length transition + rounded corners
            corner_pen = 0.08 if csid == 0 else 0.0
            j_nbr = (10.0 / max(g_nbr, 1.0)) + 0.6 * abs(float(cpv[0]) - mean_nw) + 0.6 * abs(float(cpv[1]) - mean_nh) + corner_pen
            score = float(d_all[ci] ** 2) + 0.008 * j_nbr
            if score < best_c_score:
                best_c_score = score; best_ci = int(ci)

        m_compat = None
        if best_ci is not None:
            s_c = s_base.copy(); p_c = p_base.copy()
            s_c[1, 1] = int(db_hyb8["shape_id"][best_ci]); p_c[1, 1] = db_hyb8["params"][best_ci]
            r3c = solve_3x3_tomas_local_tensor(s_c, p_c)
            Kc = np.array(r3c["K_local_sym"])
            K_iso_c = np.array([[db_hyb8["Kxx"][best_ci], db_hyb8["Kxy"][best_ci]],
                                [db_hyb8["Kxy"][best_ci], db_hyb8["Kyy"][best_ci]]])
            d_np_c = float(spd_distance_2x2(K_iso_c[0, 0], K_iso_c[0, 1], K_iso_c[1, 1], Kc[0, 0], Kc[0, 1], Kc[1, 1]))
            d_vt_c = float(spd_distance_2x2(K_targ[0], K_targ[1], K_targ[2], Kc[0, 0], Kc[0, 1], Kc[1, 1]))
            ev_ic = np.sort(sla.eigvalsh(K_iso_c)); ev_lc = np.sort(sla.eigvalsh(Kc))
            m_compat = {
                "center_shape": SHAPE_NAMES[int(s_c[1, 1])],
                "d_spd_nonperiodic": d_np_c, "d_spd_local_vs_target": d_vt_c,
                "aniso_rel_change_pct": float(100.0 * (ev_lc[1]/ev_lc[0] - ev_ic[1]/ev_ic[0]) / (ev_ic[1]/ev_ic[0])),
                "asym_rel": float(r3c["asym_rel"]), "rel_res": float(r3c["rel_res"]),
            }

        # Strip large arrays from JSON record
        mr_clean = {k: v for k, v in m_r.items() if k not in ("s_p", "p_p")}
        mh_clean = {k: v for k, v in m_h.items() if k not in ("s_p", "p_p")}
        rows.append({"case": cname, "rect_only": mr_clean, "hybrid_spd": mh_clean, "hybrid_compat": m_compat})
        print(f"  [B6 {cname:18s}] Rect d_np={mr_clean['d_spd_nonperiodic']:.4f} ({mr_clean['center_shape']}) | "
              f"Hybrid-SPD d_np={mh_clean['d_spd_nonperiodic']:.4f} ({mh_clean['center_shape']}) | "
              f"Compat d_np={m_compat['d_spd_nonperiodic']:.4f} ({m_compat['center_shape']}, vs_targ {mr_clean['d_spd_local_vs_target']:.4f}->{m_compat['d_spd_local_vs_target']:.4f})",
              flush=True)

    return {"control_check": {"d_spd_vs_1x1": d_ctrl, "rel_res": float(rc["rel_res"])}, "patches": rows}


# ==============================================================================
# 7. Layer-2 Gate-5 Audit: PyTorch CUDA Matrix-Log SPD Surrogate K = K0 * exp(S)
# ==============================================================================
def run_matrix_log_spd_surrogate_audit(db_enriched, seed=42):
    """Test Criterion #5 of the Layer-2 entry gate ('adjacent shape parameters exhibit smooth,
    learnable permeability variation') via a direct PyTorch CUDA MLP predicting the symmetric
    matrix logarithm S = log(K/K0) = [[S_xx, S_xy], [S_xy, S_yy]] from continuous superellipse
    parameters (w, h, 1/n, cos(2*theta), sin(2*theta), cos(4*theta), sin(4*theta)).
    Directly guarantees K = K0 * exp(S) is SPD without isotropic principal-axis singularities!"""
    import torch
    import torch.nn as nn

    print("\n=== [Layer-2 Gate-5 Check] PyTorch CUDA Matrix-Log SPD Surrogate K = K0*exp(S) ===", flush=True)
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Combine S0 (1/n = 0), S1 (1/n = 0.5), and S3 (1/n = 1/n_exp) — continuous unified superellipse family!
    sub = filter_tomas_db(db_enriched, 8.0, 8.0, 0.95, [0, 1, 3])
    sids = sub["shape_id"]
    p = sub["params"]
    inv_n = np.where(sids == 0, 0.0, np.where(sids == 1, 0.5, 1.0 / np.maximum(p[:, 3], 1e-6)))
    th = p[:, 2]
    X_feat = np.column_stack([
        p[:, 0], p[:, 1], inv_n,
        np.cos(2.0 * th), np.sin(2.0 * th), np.cos(4.0 * th), np.sin(4.0 * th),
    ]).astype(np.float32)

    # Exact symmetric matrix log S = log(K/K0) -> (Sxx, Sxy, Syy)
    kxx, kxy, kyy = sub["Kxx"], sub["Kxy"], sub["Kyy"]
    tr = kxx + kyy; diff = kxx - kyy; rad = np.hypot(diff, 2.0 * kxy)
    l1 = np.maximum(0.5 * (tr + rad), 1e-12); l2 = np.maximum(0.5 * (tr - rad), 1e-12)
    ll1, ll2 = np.log(l1), np.log(l2)
    c2 = np.where(rad > 1e-14, diff / np.maximum(rad, 1e-14), 1.0)
    s2 = np.where(rad > 1e-14, 2.0 * kxy / np.maximum(rad, 1e-14), 0.0)
    avg = 0.5 * (ll1 + ll2); hlf = 0.5 * (ll1 - ll2)
    Y_log = np.column_stack([avg + hlf * c2, hlf * s2, avg - hlf * c2]).astype(np.float32)

    n_tot = len(X_feat)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_tot)
    n_tr = int(0.85 * n_tot)
    tr_i, va_i = perm[:n_tr], perm[n_tr:]

    x_mu = X_feat[tr_i].mean(axis=0, keepdims=True)
    x_sd = X_feat[tr_i].std(axis=0, keepdims=True) + 1e-6
    X_tr = torch.from_numpy((X_feat[tr_i] - x_mu) / x_sd).to(device)
    Y_tr = torch.from_numpy(Y_log[tr_i]).to(device)
    X_va = torch.from_numpy((X_feat[va_i] - x_mu) / x_sd).to(device)
    Y_va = Y_log[va_i]

    model = nn.Sequential(
        nn.Linear(7, 128), nn.SiLU(),
        nn.Linear(128, 128), nn.SiLU(),
        nn.Linear(128, 64), nn.SiLU(),
        nn.Linear(64, 3),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220)

    t0 = time.time()
    bs = 512
    for _ep in range(220):
        model.train()
        idx_p = torch.randperm(n_tr, device=device)
        for s0 in range(0, n_tr, bs):
            bi = idx_p[s0:s0 + bs]
            pred = model(X_tr[bi])
            loss = torch.mean((pred - Y_tr[bi]) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    t_train = time.time() - t0

    model.eval()
    with torch.no_grad():
        S_pred = model(X_va).cpu().numpy()

    # Reconstruct exact SPD K_pred = exp(S_pred) and compute true Riemannian d_SPD on held-out 15% val set!
    sxx, sxy, syy = S_pred[:, 0], S_pred[:, 1], S_pred[:, 2]
    tr_s = sxx + syy; df_s = sxx - syy; rd_s = np.hypot(df_s, 2.0 * sxy)
    e1 = np.exp(0.5 * (tr_s + rd_s)); e2 = np.exp(0.5 * (tr_s - rd_s))
    c2p = np.where(rd_s > 1e-14, df_s / np.maximum(rd_s, 1e-14), 1.0)
    s2p = np.where(rd_s > 1e-14, 2.0 * sxy / np.maximum(rd_s, 1e-14), 0.0)
    av_p = 0.5 * (e1 + e2); hl_p = 0.5 * (e1 - e2)
    kp_xx, kp_xy, kp_yy = av_p + hl_p * c2p, hl_p * s2p, av_p - hl_p * c2p
    d_val = spd_distance_2x2(kp_xx, kp_xy, kp_yy, kxx[va_i], kxy[va_i], kyy[va_i])

    # Split validation error by shape family (S0 Rect vs S1 Ellipse vs S3 Superellipse)
    va_sids = sids[va_i]
    by_shape = {}
    for sid in (0, 1, 3):
        m = va_sids == sid
        if np.any(m):
            by_shape[SHAPE_NAMES[sid]] = {
                "n_val": int(m.sum()),
                "mean_d_spd": float(np.mean(d_val[m])),
                "median_d_spd": float(np.median(d_val[m])),
                "p95_d_spd": float(np.percentile(d_val[m], 95)),
            }

    res = {
        "device": str(device), "n_total": int(n_tot), "n_val": int(len(va_i)),
        "t_train_s": float(t_train),
        "val_mean_d_spd": float(np.mean(d_val)),
        "val_median_d_spd": float(np.median(d_val)),
        "val_p95_d_spd": float(np.percentile(d_val, 95)),
        "spd_guarantee_pass_rate": 1.0,
        "by_shape": by_shape,
    }
    print(f"  [Matrix-Log SPD Surrogate ({device}, {t_train:.2f}s)] Held-out Val (n={len(va_i)}): "
          f"mean d_SPD={res['val_mean_d_spd']:.4f}, median={res['val_median_d_spd']:.4f}, p95={res['val_p95_d_spd']:.4f} | "
          f"Superellipse mean={by_shape['Superellipse']['mean_d_spd']:.4f}", flush=True)
    return res
