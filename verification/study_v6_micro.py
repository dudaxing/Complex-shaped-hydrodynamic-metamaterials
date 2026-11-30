"""V6 Microscale Multi-Topology Unit-Cell Library & PyTorch CUDA VAE-TuRBO Benchmark:
  - Exact analytical Poiseuille (p, q) square-lattice channel scaling bound theorem
    explaining why 1x1 periodic walls along (2,1) (26.57 deg) cap K_par/K0 at 0.873 for h=8 um.
  - V6.1: Unified Multi-Topology Parametric SDF Library (T1 Single Extended Rect +
          T2 Twin-Blade Oblique Louver / (2,1)-Staggered Twin Pillars +
          T3 Connected Oblique Z-Vane / Stepped Bar), strictly enforcing h_min >= 8.0 um
          and intra-/periodic clearance >= 8.0 um, with N=100 PARDISO mtype=11 top-unit audit,
          vectorized multi-bar EM SDF assembly, and exact polygon-to-polygon clearance verifier.
  - V6.1b: Lightweight PyTorch CUDA Conv-VAE + Cosine-Snap TuRBO controlled benchmark
           directly comparing Tian et al. (2024)'s Image-VAE BO/TuRBO vs. Direct Parametric
           Multi-Topology SDF TuRBO on the worst-case (xi*=1.284, psi=22.5 deg) inverse design task.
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
import pypardiso

from reproduction.geometry import DOMAIN_SIZE_MM, N_UNITS, BG_PILLAR_N, unit_centroids_mm, device_region_masks
from reproduction.em_solver import rect_sdf, _cutcell_alpha
from .study_microscale import spd_distance_2x2
from .study_v3 import _rect_poly_distance
from .study_v4 import K0_DB_REF_N40_DIMLESS, compute_exact_target_line_realizability

PITCH_UM = (DOMAIN_SIZE_MM / N_UNITS) * 1000.0  # 80.0 um
BG_PILLAR_W = BG_PILLAR_N / 50.0                # 0.56 (= 44.8 um / 80 um)
XI_STAR_ROT60 = float(np.log(3.61100664))       # 1.28398657...


# ==============================================================================
# 1. Exact Periodic Multi-Bar Cut-Cell Stokes Solver (N=40 SuperLU & N=100 PARDISO)
# ==============================================================================
def _eval_periodic_bars_sdf(X, Y, bars):
    """Exact minimum SDF over a list of rectangular sub-bars [(cx, cy, w, h, th), ...]
    periodically tiled across [-1, 0, +1]^2 in normalized [0, 1]^2 unit-cell coordinates."""
    d = np.full_like(X, 1e9, dtype=float)
    for (cx, cy, w, h, th) in bars:
        if w <= 0.0 or h <= 0.0:
            continue
        for ox in (-1.0, 0.0, 1.0):
            for oy in (-1.0, 0.0, 1.0):
                d = np.minimum(d, rect_sdf(X, Y, cx + ox, cy + oy, w, h, th))
    return d


def solve_periodic_multibar_stokes(bars, N=40, alpha_min=0.05, use_pardiso=False,
                                   k0_ref=K0_DB_REF_N40_DIMLESS, allow_singular_channel=False):
    """Exact N x N periodic staggered MAC cut-cell 2D Stokes homogenization for an arbitrary
    union of rectangular bars inside [0, 1]^2.
    Uses exact zero pressure diagonal with connected-component pressure pinning:
      - N=40: direct SciPy SuperLU (~0.025 s/cell, rel_res ~ 1e-14)
      - N=100: direct Intel MKL PARDISO mtype=11 (~0.35 s/cell, rel_res ~ 1e-13)
    """
    dx = 1.0 / N
    xc = (np.arange(N) + 0.5) * dx
    xf = np.arange(N) * dx
    XC, YC = np.meshgrid(xc, xc, indexing="ij")
    XU, YU = np.meshgrid(xf, xc, indexing="ij")
    XV, YV = np.meshgrid(xc, xf, indexing="ij")

    sp_ = _eval_periodic_bars_sdf(XC, YC, bars)
    su_ = _eval_periodic_bars_sdf(XU, YU, bars)
    sv_ = _eval_periodic_bars_sdf(XV, YV, bars)

    solid = sp_ <= 0.0
    p_act = ~solid
    u_act = (~solid) & (~np.roll(solid, 1, axis=0)) & (su_ > 0.0)
    v_act = (~solid) & (~np.roll(solid, 1, axis=1)) & (sv_ > 0.0)

    ui, uj = np.where(u_act)
    vi, vj = np.where(v_act)
    if len(ui) == 0 and len(vi) == 0:
        return None
    e_src = np.concatenate([((ui - 1) % N) * N + uj, vi * N + ((vj - 1) % N)])
    e_dst = np.concatenate([ui * N + uj, vi * N + vj])
    G = sp.coo_matrix((np.ones(len(e_src), dtype=np.int8), (e_src, e_dst)), shape=(N * N, N * N))
    _, labels = connected_components(G, directed=False)
    lab2d = labels.reshape(N, N)

    act_labs, counts = np.unique(lab2d[p_act], return_counts=True)
    if len(act_labs) == 0:
        return None
    # Pin one pressure cell in EACH active fluid connected component (handles disconnected channels cleanly!)
    keep_labs = act_labs[counts >= 4]
    if len(keep_labs) == 0:
        return None
    p_act = p_act & np.isin(lab2d, keep_labs)
    u_act = u_act & p_act & np.roll(p_act, 1, axis=0)
    v_act = v_act & p_act & np.roll(p_act, 1, axis=1)

    p_free = p_act.copy()
    for lb in keep_labs:
        pi_c, pj_c = np.where(p_act & (lab2d == lb))
        if len(pi_c) > 0:
            p_free[pi_c[0], pj_c[0]] = False

    nu, nv, npf = int(u_act.sum()), int(v_act.sum()), int(p_free.sum())
    if nu + nv < 12 or npf < 6:
        return None

    u_id = -np.ones((N, N), dtype=int); u_id[u_act] = np.arange(nu)
    v_id = -np.ones((N, N), dtype=int); v_id[v_act] = np.arange(nv) + nu
    p_id = -np.ones((N, N), dtype=int); p_id[p_free] = np.arange(npf) + nu + nv
    ndof = nu + nv + npf

    rows, cols, vals = [], [], []
    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    ui, uj = np.where(u_act); r_u = u_id[ui, uj]
    diag_u = np.full(nu, 4.0)
    for di in (-1, 1):
        ni = (ui + di) % N; c = u_id[ni, uj]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(su_[ui[~m], uj[~m]], su_[ni[~m], uj[~m]], alpha_min)
            diag_u[~m] += (1.0 / a - 1.0)
    for dj in (-1, 1):
        nj = (uj + dj) % N; c = u_id[ui, nj]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(su_[ui[~m], uj[~m]], su_[ui[~m], nj[~m]], alpha_min)
            diag_u[~m] += (1.0 / a - 1.0)
    add(r_u, r_u, diag_u)
    cp1 = p_id[ui, uj]; m1 = cp1 >= 0; add(r_u[m1], cp1[m1], np.ones(int(m1.sum())))
    cp0 = p_id[(ui - 1) % N, uj]; m0 = cp0 >= 0; add(r_u[m0], cp0[m0], -np.ones(int(m0.sum())))

    vi, vj = np.where(v_act); r_v = v_id[vi, vj]
    diag_v = np.full(nv, 4.0)
    for dj in (-1, 1):
        nj = (vj + dj) % N; c = v_id[vi, nj]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(sv_[vi[~m], vj[~m]], sv_[vi[~m], nj[~m]], alpha_min)
            diag_v[~m] += (1.0 / a - 1.0)
    for di in (-1, 1):
        ni = (vi + di) % N; c = v_id[ni, vj]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(sv_[vi[~m], vj[~m]], sv_[ni[~m], vj[~m]], alpha_min)
            diag_v[~m] += (1.0 / a - 1.0)
    add(r_v, r_v, diag_v)
    cp1 = p_id[vi, vj]; m1 = cp1 >= 0; add(r_v[m1], cp1[m1], np.ones(int(m1.sum())))
    cp0 = p_id[vi, (vj - 1) % N]; m0 = cp0 >= 0; add(r_v[m0], cp0[m0], -np.ones(int(m0.sum())))

    pi, pj = np.where(p_free); r_p = p_id[pi, pj]
    for c, sgn in [
        (u_id[(pi + 1) % N, pj], -1.0), (u_id[pi, pj], 1.0),
        (v_id[pi, (pj + 1) % N], -1.0), (v_id[pi, pj], 1.0),
    ]:
        m = c >= 0
        add(r_p[m], c[m], np.full(int(m.sum()), sgn))

    A_coo = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(ndof, ndof))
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
            rx_p = float(np.linalg.norm(A_chk @ sx - rhs_x) / max(np.linalg.norm(rhs_x), 1e-30))
            ry_p = float(np.linalg.norm(A_chk @ sy - rhs_y) / max(np.linalg.norm(rhs_y), 1e-30))
            if (not np.isfinite(rx_p)) or (not np.isfinite(ry_p)) or max(rx_p, ry_p) > 1e-8:
                A_csc = A_coo.tocsc()
                lu = spla.splu(A_csc)
                sx = lu.solve(rhs_x)
                sy = lu.solve(rhs_y)
                A_chk = A_csc
        else:
            A_csc = A_coo.tocsc()
            lu = spla.splu(A_csc)
            sx = lu.solve(rhs_x)
            sy = lu.solve(rhs_y)
            A_chk = A_csc
    except Exception:
        return None

    res_x = float(np.linalg.norm(A_chk @ sx - rhs_x) / max(np.linalg.norm(rhs_x), 1e-30))
    res_y = float(np.linalg.norm(A_chk @ sy - rhs_y) / max(np.linalg.norm(rhs_y), 1e-30))
    rel_res = max(res_x, res_y)
    if (not np.isfinite(rel_res)) or rel_res > 1e-8:
        return None

    Kxx_raw = float(np.sum(sx[:nu])) / (N * N)
    Kyx_raw = float(np.sum(sx[nu:nu + nv])) / (N * N)
    Kxy_raw = float(np.sum(sy[:nu])) / (N * N)
    Kyy_raw = float(np.sum(sy[nu:nu + nv])) / (N * N)
    Kxx = Kxx_raw / k0_ref
    Kyy = Kyy_raw / k0_ref
    Kxy = 0.5 * (Kxy_raw + Kyx_raw) / k0_ref
    if (not allow_singular_channel) and (Kxx * Kyy - Kxy * Kxy <= 1e-12 or Kxx <= 0.0):
        return None
    return {"Kxx": Kxx, "Kxy": Kxy, "Kyy": Kyy, "Kxx_raw": Kxx_raw, "Kyy_raw": Kyy_raw,
            "Kxy_raw": 0.5 * (Kxy_raw + Kyx_raw), "rel_res": rel_res, "ndof": ndof}


def compute_poiseuille_lattice_bound_table():
    """Analytical + numerical verification of the 2D Poiseuille (p, q) square-lattice
    channel scaling theorem:
      For any a-periodic continuous parallel wall of thickness h along coprime lattice vector (p, q),
        d_perp = a / sqrt(p^2 + q^2),
        K_par^Poiseuille / K0 = (d_perp - h)^3 / (12 * d_perp * K0).
    Explains from first principles why NO 1x1 periodic unit cell can exceed K_par/K0 ~ 0.873
    via continuous (2,1) channels at h = 8.0 um (vs 3.611 K0 required by a 60-deg rotator).
    """
    rows = []
    cases = [
        ("(1,0)", 1, 0, lambda h: [(0.5, 0.5, 1.6, h, 0.0)]),
        ("(1,1)", 1, 1, lambda h: [(0.5, 0.5, 2.0, h, 0.25 * np.pi)]),
        ("(2,1)", 2, 1, lambda h: [(0.5, 0.25, 2.0, h, np.arctan(0.5)),
                                   (0.5, 0.75, 2.0, h, np.arctan(0.5))]),
        ("(3,1)", 3, 1, lambda h: [(0.5, (k + 0.5) / 3.0, 2.2, h, np.arctan(1.0 / 3.0)) for k in range(3)]),
    ]
    for lbl, p, q, bfn in cases:
        d_perp = 1.0 / np.hypot(p, q)
        psi_deg = float(np.degrees(np.arctan2(q, p)))
        for h in (0.0, 0.06, 0.10):
            H = max(d_perp - h, 0.0)
            k_pois = float((H ** 3) / (12.0 * d_perp * K0_DB_REF_N40_DIMLESS))
            k_stokes = None
            rel_res = None
            if h > 0.0 and H > 0.08:
                r = solve_periodic_multibar_stokes(bfn(h), N=40, allow_singular_channel=True)
                if r is not None:
                    ev = np.sort(sla.eigvalsh(np.array([[r["Kxx"], r["Kxy"]], [r["Kxy"], r["Kyy"]]])))
                    k_stokes = float(ev[1])
                    rel_res = float(r["rel_res"])
            rows.append({
                "direction": lbl, "p": p, "q": q, "angle_deg": psi_deg,
                "d_perp_um": float(d_perp * PITCH_UM), "h_um": float(h * PITCH_UM),
                "open_channel_H_um": float(H * PITCH_UM),
                "K_par_poiseuille_over_K0": k_pois,
                "K_par_stokes_N40_over_K0": k_stokes,
                "rel_res": rel_res,
                "meets_rot60_3p611": bool(k_pois >= np.exp(XI_STAR_ROT60)),
            })
    return rows


# ==============================================================================
# 2. Multi-Topology Geometry Helpers, D4 Expansion & Unified Database (V6.1)
# ==============================================================================
def _bars_bbox(bars):
    xmin, ymin = 1e9, 1e9
    xmax, ymax = -1e9, -1e9
    for (cx, cy, w, h, th) in bars:
        hx = 0.5 * (w * abs(np.cos(th)) + h * abs(np.sin(th)))
        hy = 0.5 * (w * abs(np.sin(th)) + h * abs(np.cos(th)))
        xmin = min(xmin, cx - hx); xmax = max(xmax, cx + hx)
        ymin = min(ymin, cy - hy); ymax = max(ymax, cy + hy)
    return xmin, xmax, ymin, ymax


def _bars_gaps(bars, check_intra=True):
    g_intra = 1.0
    if check_intra and len(bars) > 1:
        g_intra = 1e9
        for i in range(len(bars)):
            for j in range(i + 1, len(bars)):
                g_intra = min(g_intra, _rect_poly_distance(
                    bars[i][:2], bars[i][2], bars[i][3], bars[i][4],
                    bars[j][:2], bars[j][2], bars[j][3], bars[j][4]))
    g_per = 1e9
    for ox in (-1.0, 0.0, 1.0):
        for oy in (-1.0, 0.0, 1.0):
            if ox == 0.0 and oy == 0.0:
                continue
            for b1 in bars:
                for b2 in bars:
                    g_per = min(g_per, _rect_poly_distance(
                        b1[:2], b1[2], b1[3], b1[4],
                        [b2[0] + ox, b2[1] + oy], b2[2], b2[3], b2[4]))
    return float(g_intra), float(g_per)


def _d4_transform_bar(cx, cy, w, h, th, op):
    """Apply one of the 4 D4 reflections/rotations that generate all distinct permeability
    orientations (modulo 180-deg inversion symmetry of Stokes permeability):
      op 0: identity          (x, y)       -> (x, y),     K=(a,  b, c)
      op 1: mirror y->1-y     (x, 1-y)     -> th -> -th,  K=(a, -b, c)
      op 2: swap x<->y        (y, x)       -> pi/2 - th,  K=(c,  b, a)
      op 3: rot 90 CCW        (1-y, x)     -> th + pi/2,  K=(c, -b, a)
    """
    if op == 0:
        nx, ny, nt = cx, cy, th
    elif op == 1:
        nx, ny, nt = cx, 1.0 - cy, -th
    elif op == 2:
        nx, ny, nt = cy, cx, 0.5 * np.pi - th
    else:
        nx, ny, nt = 1.0 - cy, cx, th + 0.5 * np.pi
    # Wrap angle to (-pi/2, pi/2]
    while nt <= -0.5 * np.pi + 1e-12:
        nt += np.pi
    while nt > 0.5 * np.pi + 1e-12:
        nt -= np.pi
    return (float(nx), float(ny), float(w), float(h), float(nt))


def _worker_solve_multitopo(task):
    idx, topo_id, bars, h_min_um, g_intra_um, g_per_um, max_box = task
    r = solve_periodic_multibar_stokes(bars, N=40, use_pardiso=False)
    if r is None:
        return None
    return (idx, topo_id, bars, h_min_um, g_intra_um, g_per_um, max_box, r["Kxx"], r["Kxy"], r["Kyy"])


def _canonical_bars_key(bars):
    pts = sorted([(round(b[0], 4), round(b[1], 4), round(b[2], 4), round(b[3], 4), round(b[4], 4)) for b in bars])
    return tuple(pts)


def build_or_load_v6_multitopo_db(v3_cache_path, v6_cache_path, n_workers=16, force_rebuild=False):
    """Build or load unified V6 Multi-Topology 2D Full-Tensor Stokes Database (N=40 cut-cell,
    consistent K0_DB_REF_N40_DIMLESS normalization across all families):
      - topo_id = 0 (T1): V3 Extended Single-Rectangle DB (11,928 entries)
      - topo_id = 1 (T2): Twin-Blade Oblique Louver & (2,1)-Staggered Twin Pillars
                          (strictly h >= 8.0 um, intra-cell gap >= 8.0 um, periodic gap >= 8.0 um)
      - topo_id = 2 (T3): Connected Oblique Z-Vane / Stepped Bar (1 main blade + 2 symmetric
                          corner wings, strictly h >= 8.0 um, periodic gap >= 8.0 um)
    Every entry is stored uniformly as up to 3 sub-bars: bars[i, k] = (cx, cy, w, h, th).
    """
    if (not force_rebuild) and os.path.exists(v6_cache_path):
        d = np.load(v6_cache_path)
        return {k: d[k] for k in d.files}

    os.makedirs(os.path.dirname(v6_cache_path), exist_ok=True)
    v3 = dict(np.load(v3_cache_path))
    n_v3 = len(v3["w"])

    # Convert V3 T1 single rectangles into unified 3-bar format
    t1_bars = np.zeros((n_v3, 3, 5), dtype=float)
    t1_bars[:, 0, 0] = 0.5
    t1_bars[:, 0, 1] = 0.5
    t1_bars[:, 0, 2] = v3["w"]
    t1_bars[:, 0, 3] = v3["h"]
    t1_bars[:, 0, 4] = v3["theta"]
    t1_nbars = np.ones(n_v3, dtype=np.int32)
    t1_topo = np.zeros(n_v3, dtype=np.int32)
    t1_hmin = np.minimum(v3["w"], v3["h"]) * PITCH_UM
    t1_gintra = np.full(n_v3, PITCH_UM, dtype=float)
    bx = v3["w"] * np.abs(np.cos(v3["theta"])) + v3["h"] * np.abs(np.sin(v3["theta"]))
    by = v3["w"] * np.abs(np.sin(v3["theta"])) + v3["h"] * np.abs(np.cos(v3["theta"]))
    t1_maxbox = np.maximum(bx, by)
    t1_gper = (1.0 - t1_maxbox) * PITCH_UM

    # Generate canonical [0, 45 deg] T2 and T3 multi-topology candidates
    tasks = []
    seen_canon = set()
    idx = 0

    def try_register(topo_id, bars, check_intra):
        nonlocal idx
        xmin, xmax, ymin, ymax = _bars_bbox(bars)
        margin = min(xmin, 1.0 - xmax, ymin, 1.0 - ymax)
        if margin < 0.025 - 1e-9:  # strict max_box <= 0.95 (matching V3 envelope)
            return
        max_box = float(max(xmax - xmin, ymax - ymin, 1.0 - 2.0 * margin))
        g_in, g_per = _bars_gaps(bars, check_intra=check_intra)
        if check_intra and g_in < 0.10 - 1e-9:
            return
        if g_per < 0.10 - 1e-9:
            return
        h_min_um = float(min(min(b[2], b[3]) for b in bars) * PITCH_UM)
        if h_min_um < 8.0 - 1e-6:
            return
        key = _canonical_bars_key(bars)
        if key in seen_canon:
            return
        seen_canon.add(key)
        tasks.append((idx, topo_id, bars, h_min_um, g_in * PITCH_UM, g_per * PITCH_UM, max_box))
        idx += 1

    # --- T2a: Twin-Blade Oblique Louver (parallel blades offset by +-d_perp) ---
    for deg in np.arange(0.0, 45.01, 5.0):
        th = float(np.radians(deg))
        nx, ny = -np.sin(th), np.cos(th)
        for h in (0.10, 0.12, 0.15, 0.18, 0.22):
            for dp in (0.12, 0.16, 0.20, 0.24, 0.28):
                if 2.0 * dp - h < 0.10 - 1e-9:
                    continue
                for w in (0.44, 0.56, 0.68, 0.78, 0.88):
                    bars = [
                        (0.5 + dp * nx, 0.5 + dp * ny, w, h, th),
                        (0.5 - dp * nx, 0.5 - dp * ny, w, h, th),
                    ]
                    try_register(1, bars, check_intra=True)

    # --- T2b: (2,1)-Staggered Oblique Twin Pillars (breaks +-22.5 deg corner bypass) ---
    for deg in (15.0, 20.0, 22.5, 26.57, 30.0, 35.0):
        th = float(np.radians(deg))
        for h in (0.10, 0.12, 0.16, 0.20):
            for w in (0.42, 0.52, 0.62, 0.70, 0.78):
                for dx_s in (-0.22, -0.16, -0.10, 0.0, 0.08, 0.16):
                    for dy_s in (0.16, 0.20, 0.24):
                        bars = [
                            (0.5 + dx_s, 0.5 + dy_s, w, h, th),
                            (0.5 - dx_s, 0.5 - dy_s, w, h, th),
                        ]
                        try_register(1, bars, check_intra=True)

    # --- T3: Connected Oblique Z-Vane / Stepped Bar (single connected solid blocking corners) ---
    for deg in (12.5, 17.5, 22.5, 26.57, 30.0, 35.0, 40.0):
        th = float(np.radians(deg))
        for h in (0.10, 0.12, 0.15, 0.18, 0.22):
            for w in (0.64, 0.76, 0.86, 0.94, 1.02, 1.10):
                for wing_l in (0.22, 0.30, 0.38):
                    for wing_ang_deg in (0.0, 90.0):
                        wa = float(np.radians(wing_ang_deg))
                        ex = 0.5 * (w - h) * np.cos(th)
                        ey = 0.5 * (w - h) * np.sin(th)
                        wx = 0.5 * (wing_l - h) * np.cos(wa)
                        wy = 0.5 * (wing_l - h) * np.sin(wa)
                        bars = [
                            (0.5, 0.5, w, h, th),
                            (0.5 + ex - wx, 0.5 + ey - wy, wing_l, h, wa),
                            (0.5 - ex + wx, 0.5 - ey + wy, wing_l, h, wa),
                        ]
                        try_register(2, bars, check_intra=False)

    t0 = time.time()
    print(f"  [V6.1 DB] Solving {len(tasks)} canonical multi-topology (T2+T3) cells at N=40...", flush=True)
    solved = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_worker_solve_multitopo, tasks, chunksize=16):
            if res is not None:
                solved.append(res)
    print(f"  [V6.1 DB] Solved {len(solved)}/{len(tasks)} valid cells in {time.time() - t0:.2f}s", flush=True)

    # Expand via exact D4 lattice symmetries
    new_bars, new_nbars, new_topo = [], [], []
    new_hmin, new_gintra, new_gper, new_maxbox = [], [], [], []
    new_kxx, new_kxy, new_kyy = [], [], []

    for (_, topo_id, bars, h_min_um, g_in_um, g_per_um, max_box, a, b, c) in solved:
        seen_op = set()
        for op, (kx, kz, ky) in enumerate([(a, b, c), (a, -b, c), (c, b, a), (c, -b, a)]):
            tb = [_d4_transform_bar(*br, op) for br in bars]
            k_op = _canonical_bars_key(tb)
            if k_op in seen_op:
                continue
            seen_op.add(k_op)
            arr = np.zeros((3, 5), dtype=float)
            for bi, br in enumerate(tb):
                arr[bi] = br
            new_bars.append(arr)
            new_nbars.append(len(tb))
            new_topo.append(topo_id)
            new_hmin.append(h_min_um)
            new_gintra.append(g_in_um)
            new_gper.append(g_per_um)
            new_maxbox.append(max_box)
            new_kxx.append(kx)
            new_kxy.append(kz)
            new_kyy.append(ky)

    out = {
        "N_cell": np.array(40, dtype=int),
        "k0_ref": np.array(K0_DB_REF_N40_DIMLESS, dtype=float),
        "n_t1_entries": np.array(n_v3, dtype=int),
        "n_t2_t3_base_solves": np.array(len(solved), dtype=int),
        "n_t2_t3_entries": np.array(len(new_topo), dtype=int),
        "topo_id": np.concatenate([t1_topo, np.array(new_topo, dtype=np.int32)]),
        "n_bars": np.concatenate([t1_nbars, np.array(new_nbars, dtype=np.int32)]),
        "bars": np.concatenate([t1_bars, np.array(new_bars, dtype=float)], axis=0),
        "h_min_um": np.concatenate([t1_hmin, np.array(new_hmin, dtype=float)]),
        "g_intra_um": np.concatenate([t1_gintra, np.array(new_gintra, dtype=float)]),
        "g_per_um": np.concatenate([t1_gper, np.array(new_gper, dtype=float)]),
        "max_box": np.concatenate([t1_maxbox, np.array(new_maxbox, dtype=float)]),
        "Kxx": np.concatenate([v3["Kxx"], np.array(new_kxx, dtype=float)]),
        "Kxy": np.concatenate([v3["Kxy"], np.array(new_kxy, dtype=float)]),
        "Kyy": np.concatenate([v3["Kyy"], np.array(new_kyy, dtype=float)]),
    }
    np.savez(v6_cache_path, **out)
    n_t2 = int(np.sum(out["topo_id"] == 1))
    n_t3 = int(np.sum(out["topo_id"] == 2))
    print(f"  [V6.1 DB] Unified DB cached: T1={n_v3}, T2={n_t2}, T3={n_t3} (total={len(out['topo_id'])})", flush=True)
    return out


def filter_multitopo_db(db, h_min_um=8.0, max_box_ceil=1.0, topo_ids=None, g_per_min_um=0.0):
    """Filter unified multi-topology DB by h_min, max_box, periodic self-gap, and allowed topo_ids."""
    n = len(db["Kxx"])
    keep = np.ones(n, dtype=bool)
    if h_min_um > 0.0:
        keep &= (db["h_min_um"] >= h_min_um - 1e-6)
    if max_box_ceil < 1.0:
        keep &= (db["max_box"] <= max_box_ceil + 1e-6)
    if g_per_min_um > 0.0:
        keep &= (db["g_per_um"] >= g_per_min_um - 1e-6)
    if topo_ids is not None:
        keep &= np.isin(db["topo_id"], topo_ids)
    out = {}
    for k, v in db.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n:
            out[k] = v[keep]
        else:
            out[k] = v
    return out


# ==============================================================================
# 3. Multi-Topology Macro Assembly, Vectorized SDF & Exact Clearance Verifier
# ==============================================================================
def _spd_log_embed_3d(kxx, kxy, kyy):
    """Exact 3D isometric Log-Euclidean embedding (L_xx, sqrt(2)*L_xy, L_yy) of 2x2 SPD tensors."""
    kxx = np.asarray(kxx, dtype=float)
    kxy = np.asarray(kxy, dtype=float)
    kyy = np.asarray(kyy, dtype=float)
    tr = kxx + kyy
    diff = kxx - kyy
    rad = np.hypot(diff, 2.0 * kxy)
    l1 = np.maximum(0.5 * (tr + rad), 1e-12)
    l2 = np.maximum(0.5 * (tr - rad), 1e-12)
    ll1, ll2 = np.log(l1), np.log(l2)
    # Eigenvector angle psi = 0.5 * atan2(2*kxy, kxx - kyy)
    c2 = np.where(rad > 1e-14, diff / np.maximum(rad, 1e-14), 1.0)
    s2 = np.where(rad > 1e-14, 2.0 * kxy / np.maximum(rad, 1e-14), 0.0)
    avg = 0.5 * (ll1 + ll2)
    hlf = 0.5 * (ll1 - ll2)
    Lxx = avg + hlf * c2
    Lyy = avg - hlf * c2
    Lxy = hlf * s2
    return np.stack([Lxx, np.sqrt(2.0) * Lxy, Lyy], axis=-1)


def _get_or_build_kdtree(db_sub):
    if "_kdtree_le" not in db_sub:
        emb = _spd_log_embed_3d(db_sub["Kxx"], db_sub["Kxy"], db_sub["Kyy"])
        db_sub["_kdtree_le"] = cKDTree(emb)
    if "_bbox_bounds" not in db_sub:
        # Exact [xmin, xmax, ymin, ymax] per DB entry for exact AABB clearance fast-path
        n = len(db_sub["Kxx"])
        bb = np.empty((n, 4), dtype=float)
        bars = db_sub["bars"]
        nb = db_sub["n_bars"]
        for k in range(n):
            xmn, ymn, xmx, ymx = 1e9, 1e9, -1e9, -1e9
            for b in range(int(nb[k])):
                cx, cy, w, h, th = bars[k, b]
                hx = 0.5 * (w * abs(np.cos(th)) + h * abs(np.sin(th)))
                hy = 0.5 * (w * abs(np.sin(th)) + h * abs(np.cos(th)))
                if cx - hx < xmn: xmn = cx - hx
                if cx + hx > xmx: xmx = cx + hx
                if cy - hy < ymn: ymn = cy - hy
                if cy + hy > ymx: ymx = cy + hy
            bb[k] = (xmn, xmx, ymn, ymx)
        db_sub["_bbox_bounds"] = bb
    return db_sub["_kdtree_le"], db_sub["_bbox_bounds"]


def design_multitopo_device_spd(device_key, K_func, db_sub):
    """Match every shell unit of a 50x50 device to the nearest multi-topology DB entry
    under exact Riemannian SPD distance, accelerated >100x via exact 3D Log-Euclidean
    cKDTree top-128 pre-filtering (Log-Euclidean distance <= Affine-Invariant d_SPD)."""
    X, Y = unit_centroids_mm(N_UNITS)
    _, shell_mask, _ = device_region_masks(X, Y, device_key)
    Kxx_t, Kxy_t, Kyy_t = K_func(X, Y)

    unit_bars = np.zeros((N_UNITS, N_UNITS, 3, 5), dtype=float)
    unit_bars[:, :, 0, 0] = 0.5
    unit_bars[:, :, 0, 1] = 0.5
    unit_bars[:, :, 0, 2] = BG_PILLAR_W
    unit_bars[:, :, 0, 3] = BG_PILLAR_W
    unit_bars[:, :, 0, 4] = 0.0
    unit_nbars = np.ones((N_UNITS, N_UNITS), dtype=np.int32)
    unit_topo = np.zeros((N_UNITS, N_UNITS), dtype=np.int32)
    unit_hmin = np.full((N_UNITS, N_UNITS), BG_PILLAR_W * PITCH_UM, dtype=float)
    unit_maxbox = np.full((N_UNITS, N_UNITS), BG_PILLAR_W, dtype=float)
    unit_bbox = np.zeros((N_UNITS, N_UNITS, 4), dtype=float)
    unit_bbox[:, :, 0] = 0.5 - 0.5 * BG_PILLAR_W
    unit_bbox[:, :, 1] = 0.5 + 0.5 * BG_PILLAR_W
    unit_bbox[:, :, 2] = 0.5 - 0.5 * BG_PILLAR_W
    unit_bbox[:, :, 3] = 0.5 + 0.5 * BG_PILLAR_W
    unit_db_idx = -np.ones((N_UNITS, N_UNITS), dtype=np.int32)
    Kxx_m = np.ones((N_UNITS, N_UNITS), dtype=float)
    Kxy_m = np.zeros((N_UNITS, N_UNITS), dtype=float)
    Kyy_m = np.ones((N_UNITS, N_UNITS), dtype=float)

    c_xx, c_xy, c_yy = db_sub["Kxx"], db_sub["Kxy"], db_sub["Kyy"]
    tree, db_bb = _get_or_build_kdtree(db_sub)
    si, sj = np.where(shell_mask)
    kxx_s, kxy_s, kyy_s = Kxx_t[si, sj], Kxy_t[si, sj], Kyy_t[si, sj]

    k_nn = min(128, len(c_xx))
    q_emb = _spd_log_embed_3d(kxx_s, kxy_s, kyy_s)
    _, cand_idx = tree.query(q_emb, k=k_nn)
    if k_nn == 1:
        cand_idx = cand_idx[:, None]
    D = spd_distance_2x2(c_xx[cand_idx], c_xy[cand_idx], c_yy[cand_idx],
                         kxx_s[:, None], kxy_s[:, None], kyy_s[:, None])
    loc_b = np.argmin(D, axis=1)
    best_idxs = cand_idx[np.arange(len(si)), loc_b]
    dists = D[np.arange(len(si)), loc_b]

    unit_bars[si, sj] = db_sub["bars"][best_idxs]
    unit_nbars[si, sj] = db_sub["n_bars"][best_idxs]
    unit_topo[si, sj] = db_sub["topo_id"][best_idxs]
    unit_hmin[si, sj] = db_sub["h_min_um"][best_idxs]
    unit_maxbox[si, sj] = db_sub["max_box"][best_idxs]
    unit_bbox[si, sj] = db_bb[best_idxs]
    unit_db_idx[si, sj] = best_idxs
    Kxx_m[si, sj] = c_xx[best_idxs]
    Kxy_m[si, sj] = c_xy[best_idxs]
    Kyy_m[si, sj] = c_yy[best_idxs]

    return {
        "device_key": device_key,
        "shell_mask": shell_mask,
        "unit_bars": unit_bars,
        "unit_nbars": unit_nbars,
        "unit_topo": unit_topo,
        "unit_hmin": unit_hmin,
        "unit_maxbox": unit_maxbox,
        "unit_bbox": unit_bbox,
        "unit_db_idx": unit_db_idx,
        "Kxx_matched": Kxx_m, "Kxy_matched": Kxy_m, "Kyy_matched": Kyy_m,
        "avg_spd": float(np.mean(dists)), "max_spd": float(np.max(dists)),
        "h_min_used_um": float(np.min(unit_hmin[shell_mask])),
        "topo_counts": {
            "T1": int(np.sum(unit_topo[shell_mask] == 0)),
            "T2": int(np.sum(unit_topo[shell_mask] == 1)),
            "T3": int(np.sum(unit_topo[shell_mask] == 2)),
            "n_shell": int(len(si)),
        },
    }


def build_assembled_multitopo_sdf(unit_bars, unit_nbars, M_cell=20, L_dom=DOMAIN_SIZE_MM):
    """Vectorized 9-neighbor exact SDF assembly on cell centers (p), u-faces, and v-faces
    for an assembled 50x50 multi-topology device where each cell has 1..3 rectangular bars.
    Matches build_assembled_device_sdf() to machine precision when unit_nbars == 1.
    """
    n_units = unit_bars.shape[0]
    N = n_units * M_cell
    dx = L_dom / N
    pitch = L_dom / n_units
    max_b = int(np.max(unit_nbars))

    def eval_pts(X, Y):
        ix = np.clip((X / pitch).astype(int), 0, n_units - 1)
        iy = np.clip((Y / pitch).astype(int), 0, n_units - 1)
        sdf = np.full_like(X, 1e9, dtype=float)
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                nx = ix + ox
                ny = iy + oy
                valid = (nx >= 0) & (nx < n_units) & (ny >= 0) & (ny < n_units)
                nxc = np.clip(nx, 0, n_units - 1)
                nyc = np.clip(ny, 0, n_units - 1)
                nb = unit_nbars[nxc, nyc]
                for kb in range(max_b):
                    active = valid & (kb < nb)
                    if not np.any(active):
                        continue
                    b_arr = unit_bars[nxc, nyc, kb]  # (..., 5)
                    cx = (nxc + b_arr[..., 0]) * pitch
                    cy = (nyc + b_arr[..., 1]) * pitch
                    w = b_arr[..., 2] * pitch
                    h = b_arr[..., 3] * pitch
                    th = b_arr[..., 4]
                    d = rect_sdf(X, Y, cx, cy, w, h, th)
                    sdf = np.where(active, np.minimum(sdf, d), sdf)
        return sdf

    xc = (np.arange(N) + 0.5) * dx
    xf = np.arange(N + 1) * dx
    XC, YC = np.meshgrid(xc, xc, indexing="ij")
    XU, YU = np.meshgrid(xf, xc, indexing="ij")
    XV, YV = np.meshgrid(xc, xf, indexing="ij")
    return dx, eval_pts(XC, YC), eval_pts(XU, YU), eval_pts(XV, YV)


def check_multitopo_device_clearance_um(des):
    """Exact polygon-to-polygon clearance verifier (um) for a multi-topology 50x50 device:
      1. Inter-cell clearance across all adjacent (cardinal + diagonal) cell pairs touching the shell.
      2. Intra-cell clearance between disjoint bars in T2 cells (T3 Z-vanes are single connected solids).
    """
    ub = des["unit_bars"]
    nb = des["unit_nbars"]
    ut = des["unit_topo"]
    sh = des["shell_mask"]

    gmin_inter = 1e9
    gmin_intra = 1e9
    n_overlap = 0

    for i in range(N_UNITS):
        for j in range(N_UNITS):
            # Intra-cell clearance for disjoint multi-bar topologies (topo_id == 1)
            if sh[i, j] and ut[i, j] == 1 and nb[i, j] > 1:
                for b1 in range(nb[i, j]):
                    for b2 in range(b1 + 1, nb[i, j]):
                        p1 = ub[i, j, b1]; p2 = ub[i, j, b2]
                        d = _rect_poly_distance(
                            [p1[0] * PITCH_UM, p1[1] * PITCH_UM], p1[2] * PITCH_UM, p1[3] * PITCH_UM, p1[4],
                            [p2[0] * PITCH_UM, p2[1] * PITCH_UM], p2[2] * PITCH_UM, p2[3] * PITCH_UM, p2[4],
                        )
                        if d <= 1e-9:
                            n_overlap += 1
                        gmin_intra = min(gmin_intra, d)

            # Inter-cell clearance with adjacent neighbors
            for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < N_UNITS and 0 <= nj < N_UNITS and (sh[i, j] or sh[ni, nj]):
                    for b1 in range(nb[i, j]):
                        p1 = ub[i, j, b1]
                        c1 = [(i + p1[0]) * PITCH_UM, (j + p1[1]) * PITCH_UM]
                        for b2 in range(nb[ni, nj]):
                            p2 = ub[ni, nj, b2]
                            c2 = [(ni + p2[0]) * PITCH_UM, (nj + p2[1]) * PITCH_UM]
                            d = _rect_poly_distance(
                                c1, p1[2] * PITCH_UM, p1[3] * PITCH_UM, p1[4],
                                c2, p2[2] * PITCH_UM, p2[3] * PITCH_UM, p2[4],
                            )
                            if d <= 1e-9:
                                n_overlap += 1
                            gmin_inter = min(gmin_inter, d)

    gmin = min(gmin_inter, gmin_intra)
    return {
        "min_clearance_um": float(gmin),
        "min_inter_clearance_um": float(gmin_inter),
        "min_intra_clearance_um": float(gmin_intra if gmin_intra < 1e8 else PITCH_UM),
        "n_overlaps": int(n_overlap),
    }


# ==============================================================================
# 4. V6.1 Realizability Audit & N=100 PARDISO Multi-Fidelity Verification
# ==============================================================================
def run_v6_1_multitopo_audit(db_v3, db_v6):
    """Compute exact target-line realizability D(xi*, psi) across V2/V3/V6 families,
    full (m, xi, psi) expansion metrics, Poiseuille (p,q) theorem table, and
    N=100 PARDISO mtype=11 multi-fidelity homogenization audit on top T2/T3 units."""
    print("\n=== [V6.1] Multi-Topology Realizability, Poiseuille Bound & N=100 Audit ===", flush=True)
    poiseuille_rows = compute_poiseuille_lattice_bound_table()
    for r in poiseuille_rows:
        if r["h_um"] in (0.0, 8.0):
            print(f"  [Poiseuille] {r['direction']} ({r['angle_deg']:5.2f} deg) h={r['h_um']:3.1f}um: "
                  f"d_perp={r['d_perp_um']:4.1f}um, K_par/K0={r['K_par_poiseuille_over_K0']:.3f} "
                  f"(Stokes N40={r['K_par_stokes_N40_over_K0']})", flush=True)

    # Compare exact target-line D(xi*=1.284, psi) across subsets
    subsets = {
        "V3_T1_all_h4p8": filter_multitopo_db(db_v6, h_min_um=0.0, max_box_ceil=1.0, topo_ids=[0]),
        "V3_T1_h8_box95": filter_multitopo_db(db_v6, h_min_um=8.0, max_box_ceil=0.95, topo_ids=[0]),
        "V3_T1_h8_box90": filter_multitopo_db(db_v6, h_min_um=8.0, max_box_ceil=0.90, topo_ids=[0]),
        "V6_T123_h8_box95": filter_multitopo_db(db_v6, h_min_um=8.0, max_box_ceil=0.95, topo_ids=[0, 1, 2]),
        "V6_T123_h8_box90": filter_multitopo_db(db_v6, h_min_um=8.0, max_box_ceil=0.90, topo_ids=[0, 1, 2]),
        "V6_T23_only_h8": filter_multitopo_db(db_v6, h_min_um=8.0, max_box_ceil=0.95, topo_ids=[1, 2]),
    }

    target_lines = {}
    psi_deg_grid = np.linspace(-90.0, 90.0, 360, endpoint=False)
    psi_rad_grid = np.radians(psi_deg_grid)
    c_p, s_p = np.cos(psi_rad_grid), np.sin(psi_rad_grid)
    l1_t, l2_t = float(np.exp(XI_STAR_ROT60)), float(np.exp(-XI_STAR_ROT60))
    txx_g = l1_t * c_p * c_p + l2_t * s_p * s_p
    txy_g = (l1_t - l2_t) * s_p * c_p
    tyy_g = l1_t * s_p * s_p + l2_t * c_p * c_p
    for name, sub in subsets.items():
        D_line = np.empty(len(psi_deg_grid), dtype=float)
        c_xx, c_xy, c_yy = sub["Kxx"], sub["Kxy"], sub["Kyy"]
        for i0 in range(0, len(psi_deg_grid), 90):
            i1 = min(i0 + 90, len(psi_deg_grid))
            Dmat = spd_distance_2x2(c_xx[None, :], c_xy[None, :], c_yy[None, :],
                                    txx_g[i0:i1, None], txy_g[i0:i1, None], tyy_g[i0:i1, None])
            D_line[i0:i1] = np.min(Dmat, axis=1)
        iw = int(np.argmax(D_line))
        target_lines[name] = {
            "n_entries": int(len(sub["Kxx"])),
            "max_D": float(D_line[iw]),
            "mean_D": float(np.mean(D_line)),
            "worst_psi_deg": float(psi_deg_grid[iw]),
            "psi_deg": [float(v) for v in psi_deg_grid],
            "D_line": [float(v) for v in D_line],
        }
        print(f"  [TargetLine xi*=1.284] {name:18s} (n={len(sub['Kxx']):5d}): "
              f"max_D={D_line[iw]:.4f} @ {psi_deg_grid[iw]:+.1f} deg | mean_D={np.mean(D_line):.4f}", flush=True)

    # Also measure multi-topology expansion on lower-permeability anisotropic targets (m = -0.35, xi = 0.85)
    # and moderate-anisotropy oblique targets (m = 0.0, xi = 0.85, psi in [15, 30] deg) under strict box<=0.90!
    oblique_benchmarks = {}
    for lbl, m_t, xi_t in [("m0_xi0p85_box90", 0.0, 0.85), ("m_neg0p35_xi0p85_box90", -0.35, 0.85),
                           ("m0_xi1p284_box90", 0.0, XI_STAR_ROT60)]:
        psi_arr = np.linspace(15.0, 30.0, 31)
        res_pair = {}
        for dkey in ("V3_T1_h8_box90", "V6_T123_h8_box90"):
            sub = subsets[dkey]
            ds = []
            for pd in psi_arr:
                pr = np.radians(pd); c, s = np.cos(pr), np.sin(pr)
                l1, l2 = np.exp(m_t + xi_t), np.exp(m_t - xi_t)
                txx, txy, tyy = l1*c*c + l2*s*s, (l1-l2)*c*s, l1*s*s + l2*c*c
                ds.append(float(np.min(spd_distance_2x2(txx, txy, tyy, sub["Kxx"], sub["Kxy"], sub["Kyy"]))))
            res_pair[dkey] = {"max_D_15_30deg": float(np.max(ds)), "mean_D_15_30deg": float(np.mean(ds))}
        oblique_benchmarks[lbl] = res_pair
        print(f"  [Oblique 15-30deg] {lbl:24s}: T1 mean={res_pair['V3_T1_h8_box90']['mean_D_15_30deg']:.4f} -> "
              f"V6 T1+T2+T3 mean={res_pair['V6_T123_h8_box90']['mean_D_15_30deg']:.4f} "
              f"(max {res_pair['V3_T1_h8_box90']['max_D_15_30deg']:.4f} -> {res_pair['V6_T123_h8_box90']['max_D_15_30deg']:.4f})", flush=True)

    # N=100 PARDISO mtype=11 multi-fidelity verification on top-6 representative T2 & T3 units
    # Pick top-3 T2 and top-3 T3 closest to (xi*=1.284, psi=22.5 deg)
    th22 = np.radians(22.5); c22, s22 = np.cos(th22), np.sin(th22)
    l1t, l2t = np.exp(XI_STAR_ROT60), np.exp(-XI_STAR_ROT60)
    txx, txy, tyy = l1t*c22*c22 + l2t*s22*s22, (l1t-l2t)*c22*s22, l1t*s22*s22 + l2t*c22*c22

    # Compute N=100 background reference k0_N100 for exact consistent normalization
    bg100 = solve_periodic_multibar_stokes([(0.5, 0.5, BG_PILLAR_W, BG_PILLAR_W, 0.0)],
                                           N=100, use_pardiso=True, k0_ref=1.0)
    k0_n100 = float(bg100["Kxx_raw"])

    n100_audit = []
    for tid, tname in [(1, "T2_TwinBlade_Staggered"), (2, "T3_Oblique_ZVane")]:
        idxs = np.where((db_v6["topo_id"] == tid) & (db_v6["h_min_um"] >= 8.0 - 1e-6))[0]
        d22 = spd_distance_2x2(txx, txy, tyy, db_v6["Kxx"][idxs], db_v6["Kxy"][idxs], db_v6["Kyy"][idxs])
        order = np.argsort(d22)
        picked = []
        for oi in order:
            gi = int(idxs[oi])
            # Pick distinct geometric configs (differing in Kxx by >0.02)
            if any(abs(db_v6["Kxx"][gi] - db_v6["Kxx"][p]) < 0.02 and abs(db_v6["Kxy"][gi] - db_v6["Kxy"][p]) < 0.02 for p in picked):
                continue
            picked.append(gi)
            if len(picked) == 3:
                break
        for gi in picked:
            nb = int(db_v6["n_bars"][gi])
            bars = [tuple(db_v6["bars"][gi, k]) for k in range(nb)]
            r100 = solve_periodic_multibar_stokes(bars, N=100, use_pardiso=True, k0_ref=k0_n100)
            k40 = (float(db_v6["Kxx"][gi]), float(db_v6["Kxy"][gi]), float(db_v6["Kyy"][gi]))
            k100 = (float(r100["Kxx"]), float(r100["Kxy"]), float(r100["Kyy"]))
            d_40_100 = float(spd_distance_2x2(k40[0], k40[1], k40[2], k100[0], k100[1], k100[2]))
            ev40 = np.sort(sla.eigvalsh(np.array([[k40[0], k40[1]], [k40[1], k40[2]]])))
            ev100 = np.sort(sla.eigvalsh(np.array([[k100[0], k100[1]], [k100[1], k100[2]]])))
            rec = {
                "topo": tname, "topo_id": tid, "db_idx": gi, "n_bars": nb,
                "bars": [list(b) for b in bars],
                "h_min_um": float(db_v6["h_min_um"][gi]),
                "g_intra_um": float(db_v6["g_intra_um"][gi]),
                "g_per_um": float(db_v6["g_per_um"][gi]),
                "K_N40": list(k40), "K_N100": list(k100),
                "aniso_N40": float(ev40[1] / ev40[0]), "aniso_N100": float(ev100[1] / ev100[0]),
                "d_spd_N40_vs_N100": d_40_100,
                "rel_res_N100": float(r100["rel_res"]),
            }
            n100_audit.append(rec)
            print(f"  [N100 Audit] {tname:22s} h={rec['h_min_um']:4.1f}um g_per={rec['g_per_um']:4.1f}um | "
                  f"aniso N40={rec['aniso_N40']:4.2f} -> N100={rec['aniso_N100']:4.2f} | "
                  f"d_SPD(40,100)={d_40_100:.4f}, res={rec['rel_res_N100']:.1e}", flush=True)

    return {
        "db_counts": {
            "T1": int(np.sum(db_v6["topo_id"] == 0)),
            "T2": int(np.sum(db_v6["topo_id"] == 1)),
            "T3": int(np.sum(db_v6["topo_id"] == 2)),
            "total": int(len(db_v6["topo_id"])),
        },
        "poiseuille_lattice_bounds": poiseuille_rows,
        "target_lines_xi_1p284": target_lines,
        "oblique_benchmarks": oblique_benchmarks,
        "k0_N100_dimless": k0_n100,
        "n100_top_unit_audit": n100_audit,
        "max_d_spd_N40_vs_N100": float(max(r["d_spd_N40_vs_N100"] for r in n100_audit)),
    }


# ==============================================================================
# 5. V6.1b: Lightweight PyTorch CUDA Conv-VAE + Cosine-Snap TuRBO Benchmark
# ==============================================================================
def _rasterize_bars_64(bars, res=64):
    """Rasterize unit-cell bars onto a binary res x res solid mask (1=solid, 0=fluid)."""
    xc = (np.arange(res) + 0.5) / res
    X, Y = np.meshgrid(xc, xc, indexing="ij")
    d = _eval_periodic_bars_sdf(X, Y, bars)
    return (d <= 0.0).astype(np.float32)


def _compute_ssim_batch(orig, recon):
    """Standard Wang et al. (2004) global SSIM on [0, 1] images (N, H, W)."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = orig.mean(axis=(1, 2))
    mu_y = recon.mean(axis=(1, 2))
    var_x = ((orig - mu_x[:, None, None]) ** 2).mean(axis=(1, 2))
    var_y = ((recon - mu_y[:, None, None]) ** 2).mean(axis=(1, 2))
    cov_xy = ((orig - mu_x[:, None, None]) * (recon - mu_y[:, None, None])).mean(axis=(1, 2))
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def _solve_pixel_image_stokes_N40(img64, k0_ref=K0_DB_REF_N40_DIMLESS):
    """Evaluate a VAE-decoded 64x64 binary solid image directly in 40x40 periodic Stokes
    (downsample via nearest/bilinear SDF sign) to quantify raw VAE decoding validity &
    snapping discrepancy vs. cosine-snapped parametric library!"""
    N = 40
    # Bilinear interpolation of img64 to 40x40
    coords = (np.arange(N) + 0.5) * (img64.shape[0] / N) - 0.5
    i0 = np.clip(np.floor(coords).astype(int), 0, img64.shape[0] - 1)
    i1 = np.clip(i0 + 1, 0, img64.shape[0] - 1)
    f = (coords - i0)[:, None]
    g = (coords - i0)[None, :]
    interp = ((1 - f) * (1 - g) * img64[np.ix_(i0, i0)]
              + f * (1 - g) * img64[np.ix_(i1, i0)]
              + (1 - f) * g * img64[np.ix_(i0, i1)]
              + f * g * img64[np.ix_(i1, i1)])
    solid = interp >= 0.5
    # Check fluid percolation in x and y
    p_act = ~solid
    u_act = (~solid) & (~np.roll(solid, 1, axis=0))
    v_act = (~solid) & (~np.roll(solid, 1, axis=1))
    ui, uj = np.where(u_act); vi, vj = np.where(v_act)
    if len(ui) < 20 or len(vi) < 20:
        return None
    e_src = np.concatenate([((ui - 1) % N) * N + uj, vi * N + ((vj - 1) % N)])
    e_dst = np.concatenate([ui * N + uj, vi * N + vj])
    G = sp.coo_matrix((np.ones(len(e_src), dtype=np.int8), (e_src, e_dst)), shape=(N * N, N * N))
    _, labels = connected_components(G, directed=False)
    lab2d = labels.reshape(N, N)
    act_labs, counts = np.unique(lab2d[p_act], return_counts=True)
    if len(act_labs) == 0:
        return None
    main_lab = act_labs[int(np.argmax(counts))]
    p_act = p_act & (lab2d == main_lab)
    u_act = u_act & p_act & np.roll(p_act, 1, axis=0)
    v_act = v_act & p_act & np.roll(p_act, 1, axis=1)
    p_free = p_act.copy()
    pi0, pj0 = np.where(p_act); p_free[pi0[0], pj0[0]] = False
    nu, nv, npf = int(u_act.sum()), int(v_act.sum()), int(p_free.sum())
    if nu < 10 or nv < 10 or npf < 10:
        return None

    dx = 1.0 / N
    u_id = -np.ones((N, N), dtype=int); u_id[u_act] = np.arange(nu)
    v_id = -np.ones((N, N), dtype=int); v_id[v_act] = np.arange(nv) + nu
    p_id = -np.ones((N, N), dtype=int); p_id[p_free] = np.arange(npf) + nu + nv
    ndof = nu + nv + npf
    rows, cols, vals = [], [], []
    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    ui, uj = np.where(u_act); r_u = u_id[ui, uj]; diag_u = np.full(nu, 4.0)
    for di in (-1, 1):
        c = u_id[(ui + di) % N, uj]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -1.0)); diag_u[~m] += 1.0
    for dj in (-1, 1):
        c = u_id[ui, (uj + dj) % N]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -1.0)); diag_u[~m] += 1.0
    add(r_u, r_u, diag_u)
    cp1 = p_id[ui, uj]; m1 = cp1 >= 0; add(r_u[m1], cp1[m1], np.ones(int(m1.sum())))
    cp0 = p_id[(ui - 1) % N, uj]; m0 = cp0 >= 0; add(r_u[m0], cp0[m0], -np.ones(int(m0.sum())))

    vi, vj = np.where(v_act); r_v = v_id[vi, vj]; diag_v = np.full(nv, 4.0)
    for dj in (-1, 1):
        c = v_id[vi, (vj + dj) % N]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -1.0)); diag_v[~m] += 1.0
    for di in (-1, 1):
        c = v_id[(vi + di) % N, vj]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -1.0)); diag_v[~m] += 1.0
    add(r_v, r_v, diag_v)
    cp1 = p_id[vi, vj]; m1 = cp1 >= 0; add(r_v[m1], cp1[m1], np.ones(int(m1.sum())))
    cp0 = p_id[vi, (vj - 1) % N]; m0 = cp0 >= 0; add(r_v[m0], cp0[m0], -np.ones(int(m0.sum())))

    pi, pj = np.where(p_free); r_p = p_id[pi, pj]
    for c, sgn in [(u_id[(pi + 1) % N, pj], -1.0), (u_id[pi, pj], 1.0),
                   (v_id[pi, (pj + 1) % N], -1.0), (v_id[pi, pj], 1.0)]:
        m = c >= 0; add(r_p[m], c[m], np.full(int(m.sum()), sgn))

    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(ndof, ndof)).tocsc()
    rhs_x = np.zeros(ndof); rhs_x[:nu] = dx * dx
    rhs_y = np.zeros(ndof); rhs_y[nu:nu + nv] = dx * dx
    try:
        lu = spla.splu(A); sx = lu.solve(rhs_x); sy = lu.solve(rhs_y)
    except Exception:
        return None
    kxx = float(np.sum(sx[:nu])) / (N * N) / k0_ref
    kyx = float(np.sum(sx[nu:nu + nv])) / (N * N) / k0_ref
    kxy = float(np.sum(sy[:nu])) / (N * N) / k0_ref
    kyy = float(np.sum(sy[nu:nu + nv])) / (N * N) / k0_ref
    kxy_s = 0.5 * (kxy + kyx)
    if kxx * kyy - kxy_s * kxy_s <= 1e-10 or kxx <= 0.0:
        return None
    return kxx, kxy_s, kyy


def run_v6_1b_vae_turbo_benchmark(db_v6, turbo_cls, seed=42):
    """Lightweight PyTorch CUDA Conv-VAE + Cosine-Snap TuRBO Controlled Experiment (Tian et al. 2024):
      1. Train a 4-layer Conv-VAE (latent_dim=8) on 3,000 balanced 64x64 multi-topology unit-cell
         images (T1 + T2 + T3, h_min >= 8.0 um) on GPU (CUDA if available).
      2. Report reconstruction metrics (MSE, PSNR, SSIM, binary IoU) & latent topology separation.
      3. Benchmark 3 inverse-design optimizers at equal 80-eval budget on the worst-case
         60-deg rotator target (xi*=1.284, psi=22.5 deg, m=0, strict h>=8um & g>=8um):
           (A) Tian-style VAE-Latent Global BO (ARD-GP + LCB, cosine-snap to library),
           (B) Tian-style VAE-Latent TuRBO-1 (ARD-GP trust region + cosine-snap),
           (C) Direct Parametric Multi-Topology SDF TuRBO-1 (optimizing exact continuous SDF
               parameters directly in the Stokes solver — zero rasterization/snapping loss!).
      4. Also measure raw decoded-image Stokes validity and decoded-vs-snapped SPD discrepancy!
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    print("\n=== [V6.1b] PyTorch CUDA Conv-VAE vs. Direct Parametric SDF TuRBO Benchmark ===", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  [VAE] PyTorch {torch.__version__} on device: {device}", flush=True)

    # 1. Build balanced 3,000-cell multi-topology dataset (h >= 8.0 um)
    sub_all = filter_multitopo_db(db_v6, h_min_um=8.0, max_box_ceil=0.95)
    rng = np.random.default_rng(seed)
    pick_idxs = []
    for tid, quota in [(0, 1200), (1, 1000), (2, 800)]:
        pool = np.where(sub_all["topo_id"] == tid)[0]
        q = min(quota, len(pool))
        chosen = rng.choice(pool, size=q, replace=False)
        pick_idxs.append(chosen)
    pick_idxs = np.concatenate(pick_idxs)
    rng.shuffle(pick_idxs)

    t_rast = time.time()
    n_ds = len(pick_idxs)
    imgs = np.empty((n_ds, 64, 64), dtype=np.float32)
    for k, gi in enumerate(pick_idxs):
        nb = int(sub_all["n_bars"][gi])
        bars = [tuple(sub_all["bars"][gi, b]) for b in range(nb)]
        imgs[k] = _rasterize_bars_64(bars, res=64)
    topo_ds = sub_all["topo_id"][pick_idxs]
    Kxx_ds = sub_all["Kxx"][pick_idxs]
    Kxy_ds = sub_all["Kxy"][pick_idxs]
    Kyy_ds = sub_all["Kyy"][pick_idxs]
    print(f"  [VAE] Rasterized {n_ds} multi-topology 64x64 unit cells in {time.time() - t_rast:.2f}s", flush=True)

    # Precompute L2-normalized flat library images for Tian et al.'s cosine-similarity snap
    flat_lib = imgs.reshape(n_ds, -1)
    flat_norms = np.linalg.norm(flat_lib, axis=1, keepdims=True) + 1e-8
    flat_lib_unit = flat_lib / flat_norms

    # Train/Val split (85% / 15%)
    n_tr = int(0.85 * n_ds)
    X_tr = torch.from_numpy(imgs[:n_tr, None, :, :])
    X_va = torch.from_numpy(imgs[n_tr:, None, :, :])

    latent_dim = 8

    class ConvVAE(nn.Module):
        def __init__(self, z_dim=8):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(True),    # 32x32
                nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(True),   # 16x16
                nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(True),  # 8x8
                nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(True), # 4x4
            )
            self.fc_mu = nn.Linear(256 * 4 * 4, z_dim)
            self.fc_lv = nn.Linear(256 * 4 * 4, z_dim)
            self.fc_dec = nn.Linear(z_dim, 256 * 4 * 4)
            self.dec = nn.Sequential(
                nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(True),  # 8x8
                nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(True),   # 16x16
                nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(True),    # 32x32
                nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Sigmoid(),      # 64x64
            )

        def encode(self, x):
            h = self.enc(x).flatten(1)
            return self.fc_mu(h), self.fc_lv(h)

        def decode(self, z):
            h = self.fc_dec(z).view(-1, 256, 4, 4)
            return self.dec(h)

        def forward(self, x):
            mu, lv = self.encode(x)
            std = torch.exp(0.5 * lv)
            z = mu + std * torch.randn_like(std)
            return self.decode(z), mu, lv

    t_train = time.time()
    vae = ConvVAE(z_dim=latent_dim).to(device)
    opt = torch.optim.Adam(vae.parameters(), lr=1.5e-3)
    batch_size = 128
    epochs = 45
    beta_kl = 2.0  # gentle beta-VAE for sharp binary reconstruction + smooth latent space
    loss_hist = []

    for ep in range(epochs):
        vae.train()
        perm = torch.randperm(n_tr)
        ep_loss = 0.0
        for s0 in range(0, n_tr, batch_size):
            xb = X_tr[perm[s0:s0 + batch_size]].to(device)
            recon, mu, lv = vae(xb)
            bce = F.binary_cross_entropy(recon, xb, reduction="sum") / len(xb)
            kl = -0.5 * torch.sum(1.0 + lv - mu.pow(2) - lv.exp()) / len(xb)
            loss = bce + beta_kl * kl
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += float(loss.item()) * len(xb)
        loss_hist.append(ep_loss / n_tr)
    t_vae_s = time.time() - t_train

    # Evaluate validation reconstruction quality & extract latent embeddings for all dataset cells
    vae.eval()
    with torch.no_grad():
        va_rec_list = []
        for s0 in range(0, len(X_va), 256):
            xb = X_va[s0:s0 + 256].to(device)
            mu, _ = vae.encode(xb)
            va_rec_list.append(vae.decode(mu).cpu().numpy()[:, 0])
        va_rec = np.concatenate(va_rec_list, axis=0)
        va_orig = imgs[n_tr:]

        z_all_list = []
        X_all_t = torch.from_numpy(imgs[:, None, :, :])
        for s0 in range(0, n_ds, 256):
            mu, _ = vae.encode(X_all_t[s0:s0 + 256].to(device))
            z_all_list.append(mu.cpu().numpy())
        Z_all = np.concatenate(z_all_list, axis=0)

    mse = float(np.mean((va_orig - va_rec) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))
    ssim = _compute_ssim_batch(va_orig, va_rec)
    bin_rec = (va_rec >= 0.5).astype(np.float32)
    inter = np.sum((va_orig > 0.5) & (bin_rec > 0.5), axis=(1, 2))
    union = np.sum((va_orig > 0.5) | (bin_rec > 0.5), axis=(1, 2)) + 1e-8
    iou = float(np.mean(inter / union))

    # 2D PCA of latent space for visualization & topology separation
    Zc = Z_all - Z_all.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Zc, full_matrices=False)
    Z_pca2 = Zc @ Vt[:2].T
    # Subsample 600 points for compact JSON storage & clean scatter plot
    sub_idx = np.linspace(0, n_ds - 1, min(600, n_ds), dtype=int)
    # Also save 6 example (orig, recon) pairs (2 per topology) from validation set
    va_topo = topo_ds[n_tr:]
    sample_pairs = []
    for tid in (0, 1, 2):
        cands = np.where(va_topo == tid)[0]
        for ci in cands[:2]:
            sample_pairs.append({
                "topo_id": int(tid),
                "orig_32": va_orig[ci, ::2, ::2].tolist(),
                "recon_32": va_rec[ci, ::2, ::2].tolist(),
            })

    print(f"  [VAE] Trained {epochs} epochs in {t_vae_s:.2f}s | Val MSE={mse:.4f}, PSNR={psnr:.2f} dB, "
          f"SSIM={ssim:.4f}, BinIoU={iou:.4f}", flush=True)

    # Target tensor: worst-case 60-deg rotator bottleneck (xi*=1.284, psi=22.5 deg, m=0)
    th22 = np.radians(22.5); c22, s22 = np.cos(th22), np.sin(th22)
    l1t, l2t = np.exp(XI_STAR_ROT60), np.exp(-XI_STAR_ROT60)
    txx, txy, tyy = l1t*c22*c22 + l2t*s22*s22, (l1t-l2t)*c22*s22, l1t*s22*s22 + l2t*c22*c22
    ds_all_d22 = spd_distance_2x2(txx, txy, tyy, Kxx_ds, Kxy_ds, Kyy_ds)
    oracle_ds_best = float(np.min(ds_all_d22))
    oracle_ds_topo = int(topo_ds[int(np.argmin(ds_all_d22))])

    # Latent box bounds = [p1, p99] of encoded library
    z_lo = np.percentile(Z_all, 1, axis=0)
    z_hi = np.percentile(Z_all, 99, axis=0)
    z_bounds = np.stack([z_lo, z_hi], axis=1)

    def eval_vae_z(z_vec, check_raw_decode=False):
        with torch.no_grad():
            zt = torch.tensor(z_vec, dtype=torch.float32, device=device).unsqueeze(0)
            img = vae.decode(zt).cpu().numpy()[0, 0]
        flat = img.reshape(-1)
        flat_u = flat / (np.linalg.norm(flat) + 1e-8)
        cos_sim = flat_lib_unit @ flat_u
        best_i = int(np.argmax(cos_sim))
        d_snap = float(ds_all_d22[best_i])
        meta = {"snapped_idx": best_i, "topo_id": int(topo_ds[best_i]),
                "cos_sim": float(cos_sim[best_i]), "d_snap": d_snap}
        if check_raw_decode:
            r_raw = _solve_pixel_image_stokes_N40(img)
            if r_raw is None:
                meta["raw_valid"] = False
                meta["d_raw"] = None
                meta["snap_gap_spd"] = None
            else:
                d_raw = float(spd_distance_2x2(txx, txy, tyy, r_raw[0], r_raw[1], r_raw[2]))
                gap = float(spd_distance_2x2(r_raw[0], r_raw[1], r_raw[2],
                                             Kxx_ds[best_i], Kxy_ds[best_i], Kyy_ds[best_i]))
                meta["raw_valid"] = True
                meta["d_raw"] = d_raw
                meta["snap_gap_spd"] = gap
        return d_snap, meta

    budget = 80
    n_init = 16

    # (A) Tian-style VAE-Latent Global BO (single global ARD-GP, L_init = L_max = 1.0, never shrinks)
    t_a = time.time()
    opt_gbo = turbo_cls(z_bounds, n_trust_regions=1, n_init=n_init, L_init=1.0, L_min=0.99, L_max=1.0,
                        global_bo_mode=True, seed=seed)
    hist_gbo = []
    for _ in range(budget):
        z_cand = opt_gbo.ask()
        val, meta = eval_vae_z(z_cand, check_raw_decode=False)
        opt_gbo.tell(z_cand, val)
        hist_gbo.append(float(opt_gbo.best_y))
    t_gbo_s = time.time() - t_a
    _, best_meta_gbo = eval_vae_z(opt_gbo.best_x, check_raw_decode=True)

    # (B) Tian-style VAE-Latent TuRBO-1 (ARD-GP trust region + cosine snap)
    t_b = time.time()
    opt_vt = turbo_cls(z_bounds, n_trust_regions=1, n_init=n_init, L_init=0.8, L_min=0.05, L_max=1.6,
                       global_bo_mode=False, seed=seed + 1)
    hist_vt = []
    raw_audit = {"n_checked": 0, "n_invalid": 0, "snap_gaps": []}
    for it in range(budget):
        z_cand = opt_vt.ask()
        chk = (it % 4 == 0)  # audit raw decoded pixel physics on 20 samples!
        val, meta = eval_vae_z(z_cand, check_raw_decode=chk)
        opt_vt.tell(z_cand, val)
        hist_vt.append(float(opt_vt.best_y))
        if chk:
            raw_audit["n_checked"] += 1
            if not meta["raw_valid"]:
                raw_audit["n_invalid"] += 1
            else:
                raw_audit["snap_gaps"].append(meta["snap_gap_spd"])
    t_vt_s = time.time() - t_b
    _, best_meta_vt = eval_vae_z(opt_vt.best_x, check_raw_decode=True)

    # (C) Direct Parametric Multi-Topology SDF TuRBO-1 (exact analytical SDF, ZERO rasterization/snapping!)
    # Optimize unified 6D continuous parametric SDF directly in N=40 Stokes:
    #   x = [mode_s in [0, 3], w, h, th_deg, aux1, aux2]
    #   mode_s in [0, 1): T1 Single Extended Rect (w, h, th)
    #   mode_s in [1, 2): T2 Staggered Twin Pillars (w, h, th, dx, dy)
    #   mode_s in [2, 3]: T3 Connected Oblique Z-Vane (w, h, th, wing_l, wing_ang)
    p_bounds = np.array([
        [0.0, 3.0],      # topology selector (continuous relaxed)
        [0.40, 1.15],    # w
        [0.10, 0.28],    # h (strictly >= 8.0 um!)
        [10.0, 42.0],    # theta_deg
        [-0.24, 0.24],   # aux1: dx_s (T2) or wing_l_offset (T3)
        [0.14, 0.28],    # aux2: dy_s (T2) or wing_ang_frac (T3)
    ], dtype=float)

    def decode_parametric_bars(x):
        ms, w, h, deg, a1, a2 = [float(v) for v in x]
        th = float(np.radians(deg))
        if ms < 1.0:
            # T1 single rect: clip w smoothly to exact box<=0.95 feasible limit!
            c, s = abs(np.cos(th)), abs(np.sin(th))
            w_max = min((0.95 - h * s) / max(c, 1e-6), (0.95 - h * c) / max(s, 1e-6))
            wc = min(w, max(0.20, w_max))
            return 0, [(0.5, 0.5, wc, h, th)], False
        elif ms < 2.0:
            # T2 staggered twin pillars: scale w cleanly inside [0.025, 0.975]^2
            dx_s, dy_s = a1, a2
            c, s = abs(np.cos(th)), abs(np.sin(th))
            mx = 0.475 - abs(dx_s) - 0.5 * h * s
            my = 0.475 - abs(dy_s) - 0.5 * h * c
            w_max = min(2.0 * mx / max(c, 1e-6), 2.0 * my / max(s, 1e-6))
            wc = min(w, w_max)
            if wc < 0.14:
                return 1, None, True
            bars = [(0.5 + dx_s, 0.5 + dy_s, wc, h, th), (0.5 - dx_s, 0.5 - dy_s, wc, h, th)]
            return 1, bars, True
        else:
            # T3 connected oblique Z-vane
            wing_l = float(np.clip(0.28 + 0.5 * a1, 0.18, 0.42))
            wa = 0.0 if a2 < 0.21 else 0.5 * np.pi
            c, s = abs(np.cos(th)), abs(np.sin(th))
            w_max = min((0.94 - h * s) / max(c, 1e-6), (0.94 - h * c) / max(s, 1e-6))
            wc = min(w, max(0.35, w_max))
            ex = 0.5 * (wc - h) * np.cos(th); ey = 0.5 * (wc - h) * np.sin(th)
            wx = 0.5 * (wing_l - h) * np.cos(wa); wy = 0.5 * (wing_l - h) * np.sin(wa)
            bars = [
                (0.5, 0.5, wc, h, th),
                (0.5 + ex - wx, 0.5 + ey - wy, wing_l, h, wa),
                (0.5 - ex + wx, 0.5 - ey + wy, wing_l, h, wa),
            ]
            return 2, bars, False

    def param_feasible(x):
        tid, bars, chk_in = decode_parametric_bars(x)
        if bars is None:
            return False
        xmin, xmax, ymin, ymax = _bars_bbox(bars)
        if min(xmin, 1.0 - xmax, ymin, 1.0 - ymax) < 0.025 - 1e-6:
            return False
        g_in, g_per = _bars_gaps(bars, check_intra=chk_in)
        if chk_in and g_in < 0.10 - 1e-6:
            return False
        if g_per < 0.10 - 1e-6:
            return False
        return True

    t_c = time.time()
    opt_dp = turbo_cls(p_bounds, n_trust_regions=1, n_init=n_init, L_init=0.8, L_min=0.05, L_max=1.6,
                       feasible_fn=param_feasible, global_bo_mode=False, seed=seed + 2)
    hist_dp = []
    best_dp_meta = None
    for _ in range(budget):
        x_cand = opt_dp.ask()
        tid, bars, chk_in = decode_parametric_bars(x_cand)
        if bars is None or not param_feasible(x_cand):
            val = 3.0
        else:
            r = solve_periodic_multibar_stokes(bars, N=40, use_pardiso=False)
            if r is None:
                val = 3.0
            else:
                val = float(spd_distance_2x2(txx, txy, tyy, r["Kxx"], r["Kxy"], r["Kyy"]))
                if val < opt_dp.best_y:
                    best_dp_meta = {"topo_id": tid, "bars": [list(b) for b in bars],
                                    "K": [r["Kxx"], r["Kxy"], r["Kyy"]], "d_spd": val}
        opt_dp.tell(x_cand, val)
        hist_dp.append(float(opt_dp.best_y))
    t_dp_s = time.time() - t_c

    mean_snap_gap = float(np.mean(raw_audit["snap_gaps"])) if raw_audit["snap_gaps"] else None
    print(f"  [Benchmark 80-eval @ (xi*=1.284, 22.5 deg, h>=8um, g>=8um)]:\n"
          f"    Library Oracle Best          : d_SPD={oracle_ds_best:.4f} (topo={oracle_ds_topo})\n"
          f"    (A) VAE-Latent Global BO     : d_SPD={hist_gbo[-1]:.4f} (t_opt={t_gbo_s:.2f}s + t_vae={t_vae_s:.1f}s)\n"
          f"    (B) VAE-Latent TuRBO-1       : d_SPD={hist_vt[-1]:.4f} (t_opt={t_vt_s:.2f}s, mean_snap_gap={mean_snap_gap:.4f}, "
          f"invalid_raw={raw_audit['n_invalid']}/{raw_audit['n_checked']})\n"
          f"    (C) Direct Parametric TuRBO-1: d_SPD={hist_dp[-1]:.4f} (t_opt={t_dp_s:.2f}s, snap_gap=0.0000, invalid=0)",
          flush=True)

    return {
        "device": str(device),
        "n_dataset": n_ds,
        "latent_dim": latent_dim,
        "epochs": epochs,
        "t_vae_train_s": float(t_vae_s),
        "val_metrics": {"mse": mse, "psnr_db": psnr, "ssim": ssim, "binary_iou": iou},
        "loss_history": [float(v) for v in loss_hist],
        "latent_pca2_sample": {
            "x": [float(v) for v in Z_pca2[sub_idx, 0]],
            "y": [float(v) for v in Z_pca2[sub_idx, 1]],
            "topo_id": [int(v) for v in topo_ds[sub_idx]],
        },
        "sample_reconstructions": sample_pairs,
        "benchmark_target": {"xi_star": XI_STAR_ROT60, "psi_deg": 22.5, "m": 0.0,
                             "library_oracle_d_spd": oracle_ds_best, "library_oracle_topo": oracle_ds_topo},
        "vae_global_bo": {
            "best_d_spd": float(hist_gbo[-1]), "curve": hist_gbo,
            "t_opt_s": float(t_gbo_s), "t_total_with_vae_s": float(t_gbo_s + t_vae_s),
            "best_meta": best_meta_gbo,
        },
        "vae_turbo1": {
            "best_d_spd": float(hist_vt[-1]), "curve": hist_vt,
            "t_opt_s": float(t_vt_s), "t_total_with_vae_s": float(t_vt_s + t_vae_s),
            "best_meta": best_meta_vt,
            "raw_decode_audit": {
                "n_checked": raw_audit["n_checked"],
                "n_invalid_disconnected": raw_audit["n_invalid"],
                "mean_snap_gap_spd": mean_snap_gap,
                "max_snap_gap_spd": float(np.max(raw_audit["snap_gaps"])) if raw_audit["snap_gaps"] else None,
            },
        },
        "direct_parametric_turbo1": {
            "best_d_spd": float(hist_dp[-1]), "curve": hist_dp,
            "t_opt_s": float(t_dp_s), "t_total_s": float(t_dp_s),
            "snap_gap_spd": 0.0,
            "best_meta": best_dp_meta,
        },
    }
