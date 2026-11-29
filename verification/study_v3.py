"""V3 Realizability-Aware Geometry Expansion & Coordinate-Map Co-Design Suite:
  - V3.1: Angle-aware extended rectangle DB removing the artificial w <= 0.94a truncation
          while strictly preserving the Cartesian bounding-box non-collision constraint
          max(w cos(th) + h sin(th), w sin(th) + h cos(th)) <= 0.95a, plus 2.5-deg
          angular refinement in the rapid principal-axis transition zone [27.5, 45] deg.
  - V3.2: Centered-window sampled directional realizable envelope xi_max^sampled(psi; eps_m, dpsi)
          comparing Original V2 DB (w <= 0.94a) vs Extended V3 DB, plus exact polygon-to-polygon
          minimum inter-pillar clearance verification across all assembled devices.
  - V3.3: Full 1000x1000 (M_cell=20) exact 2-basis continuous omnidirectional 2D Stokes EM
          benchmark across all 6 devices comparing Gen 2 (Exp/Eq10) vs Gen 3 (Power-Law/Log-Model-C)
          on BOTH V2 DB and Extended V3 DB — directly testing whether power-law regains the lead
          once the rectangle feasible space is completed — PLUS a 1250x1250 (M_cell=25) grid
          convergence verification on the 60-deg circular rotator!
  - V3.4: Continuous coordinate-map interpolation (tau in [0, 1] between Exponential & Power-Law
          for cloaks/concentrators, and between Linear & Logarithmic for rotators) Pareto frontier
          on BOTH V2 DB and Extended V3 DB.
  - V3.5: First numerical investigation of lattice-symmetry-aware 4th-harmonic coordinate
          transformations (beta * s(1-s) * cos(4*theta') / sin(4*theta')) preserving exact
          inner/outer boundaries and det(K*/k0) = 1 identically, tested via Darcy sweep and
          full 1000x1000 2D Stokes EM!
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from reproduction.geometry import (
    DOMAIN_SIZE_MM, N_UNITS, BG_PILLAR_N, CIRC_R1, CIRC_R2,
    CIRC_ROT_ANGLE, COMP_ROT_ANGLE,
    unit_centroids_mm, get_device_boundaries, device_region_masks,
)
from reproduction.transforms import (
    permeability_tensor_field, rotate_polar_tensor, _exp_radial_tensor_shell,
)
from reproduction.em_solver import build_assembled_device_sdf

from .study_theory import (
    power_law_radial_field,
    log_inverse_rotator_field,
    minimum_distortion_tensor_field,
    _principal_eigs,
)
from .study_microscale import (
    _init_worker,
    _worker_full_tensor,
    spd_distance_2x2,
)
from .study_v2 import (
    design_device_custom_field_spd,
    solve_stokes_mac_two_basis,
    evaluate_continuous_omnidirectional,
)


# ==============================================================================
# V3.1: Angle-Aware Extended Rectangle Database (Zero Collision: max_box <= 0.95a)
# ==============================================================================
def build_or_load_v3_extended_db(v2_cache_path, v3_cache_path, N_cell=40, n_workers=16, force_rebuild=False):
    """Extend the cached V2 three-parameter 2D full-tensor database (8,860 entries, w <= 0.94a)
    to the true angle-aware bounding-box feasible region:
      1) Long-edge extension: w/a in [0.96, 1.28] (step 0.02), h/a in [0.06, 0.42] (step 0.02),
         theta in [0, 45] deg (step 2.5 deg), subject to max(bx, by) <= 0.95a.
      2) Angular refinement in the steep principal-axis locking zone:
         w/a in [0.70, 0.94] (step 0.04), h/a in [0.06, 0.34] (step 0.04),
         half-step angles {27.5, 32.5, 37.5, 42.5} deg, subject to max(bx, by) <= 0.95a.
    Reuses the exact V2 k0_ref and SciPy SuperLU N=40 solver for 100% consistent normalization.
    """
    if (not force_rebuild) and os.path.exists(v3_cache_path):
        d = np.load(v3_cache_path)
        return {k: d[k] for k in d.files}

    os.makedirs(os.path.dirname(v3_cache_path), exist_ok=True)
    v2 = dict(np.load(v2_cache_path))
    k0_ref = float(v2["k0_ref"])

    # Collect existing canonical keys (w, h, theta_deg) in [0, 45] to avoid redundant solves
    existing = set()
    for w, h, th in zip(v2["w"], v2["h"], v2["theta"]):
        deg = abs(float(np.degrees(th)))
        deg = min(deg, 180.0 - deg)
        deg = min(deg, 90.0 - deg)
        existing.add((round(float(w), 4), round(float(h), 4), round(deg, 3)))

    tasks = []
    params = []
    idx = 0

    def try_add(w, h, deg):
        nonlocal idx
        w = round(float(w), 4); h = round(float(h), 4); deg = round(float(deg), 3)
        if h > w + 1e-9:
            return
        key = (w, h, deg)
        if key in existing:
            return
        th = float(np.radians(deg))
        bx = w * np.cos(th) + h * np.sin(th)
        by = w * np.sin(th) + h * np.cos(th)
        if max(bx, by) > 0.95 + 1e-12:
            return
        existing.add(key)
        tasks.append((idx, w, h, th, N_cell))
        params.append((w, h, th))
        idx += 1

    # 1. Angle-aware extended long-edge region w in [0.96, 1.28] (including exact 1.15!)
    w_ext = sorted(set(list(np.round(np.arange(0.96, 1.281, 0.02), 4)) + [1.15]))
    h_ext = np.round(np.arange(0.06, 0.421, 0.02), 4)
    ang_ext = np.arange(0.0, 45.01, 2.5)
    for w in w_ext:
        for h in h_ext:
            for deg in ang_ext:
                try_add(w, h, deg)

    # 2. Angular transition-zone refinement (27.5, 32.5, 37.5, 42.5 deg) for w in [0.70, 0.94]
    for w in np.round(np.arange(0.70, 0.941, 0.04), 4):
        for h in np.round(np.arange(0.06, 0.341, 0.04), 4):
            for deg in (27.5, 32.5, 37.5, 42.5):
                try_add(w, h, deg)

    t0 = time.time()
    base_kxx = np.zeros(len(tasks))
    base_kxy = np.zeros(len(tasks))
    base_kyy = np.zeros(len(tasks))
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for i_r, kxx, kxy, kyy, _ in ex.map(_worker_full_tensor, tasks, chunksize=20):
            base_kxx[i_r] = kxx / k0_ref
            base_kxy[i_r] = kxy / k0_ref
            base_kyy[i_r] = kyy / k0_ref

    # Expand new entries via exact D4 lattice symmetries
    w_new, h_new, th_new, xx_new, xy_new, yy_new = [], [], [], [], [], []
    for (w, h, th), a, b, c in zip(params, base_kxx, base_kxy, base_kyy):
        if a * c - b * b <= 1e-18 or a <= 0.0:
            continue
        seen = set()
        for tv, x, z, y in [
            (th, a, b, c), (0.5 * np.pi - th, c, b, a),
            (-th, a, -b, c), (th - 0.5 * np.pi, c, -b, a),
        ]:
            if tv <= -0.5 * np.pi + 1e-9:
                tv += np.pi
            if tv > 0.5 * np.pi + 1e-9:
                tv -= np.pi
            k_a = round(tv, 6)
            if k_a in seen:
                continue
            seen.add(k_a)
            w_new.append(w); h_new.append(h); th_new.append(tv)
            xx_new.append(x); xy_new.append(z); yy_new.append(y)

    out = {
        "N_cell": np.array(N_cell, dtype=int),
        "k0_ref": np.array(k0_ref, dtype=float),
        "n_v2_entries": np.array(len(v2["w"]), dtype=int),
        "n_added_base_solves": np.array(len(tasks), dtype=int),
        "n_added_entries": np.array(len(w_new), dtype=int),
        "w": np.concatenate([v2["w"], np.array(w_new, dtype=float)]),
        "h": np.concatenate([v2["h"], np.array(h_new, dtype=float)]),
        "theta": np.concatenate([v2["theta"], np.array(th_new, dtype=float)]),
        "Kxx": np.concatenate([v2["Kxx"], np.array(xx_new, dtype=float)]),
        "Kxy": np.concatenate([v2["Kxy"], np.array(xy_new, dtype=float)]),
        "Kyy": np.concatenate([v2["Kyy"], np.array(yy_new, dtype=float)]),
    }
    np.savez(v3_cache_path, **out)
    print(f"[V3.1] Extended DB built: +{len(tasks)} solves -> +{len(w_new)} entries "
          f"(total {len(out['w'])}) in {time.time() - t0:.2f}s", flush=True)
    return out


# ==============================================================================
# V3.2: Exact Polygon Minimum-Clearance Check & Centered-Window Directional Envelope
# ==============================================================================
def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-30), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def _rect_poly_distance(c1, w1, h1, t1, c2, w2, h2, t2):
    """Exact Euclidean distance between two convex rotated rectangles (0.0 if overlapping)."""
    def corners(c, w, h, t):
        co, si = np.cos(t), np.sin(t)
        R = np.array([[co, -si], [si, co]])
        pts = np.array([[-0.5*w, -0.5*h], [0.5*w, -0.5*h], [0.5*w, 0.5*h], [-0.5*w, 0.5*h]])
        return c[None, :] + pts @ R.T

    P1 = corners(np.asarray(c1), w1, h1, t1)
    P2 = corners(np.asarray(c2), w2, h2, t2)
    # Separating Axis Theorem check for overlap
    axes = [P1[1] - P1[0], P1[3] - P1[0], P2[1] - P2[0], P2[3] - P2[0]]
    separated = False
    for ax in axes:
        n = np.linalg.norm(ax)
        if n < 1e-15:
            continue
        u = ax / n
        p1 = P1 @ u; p2 = P2 @ u
        if p1.max() < p2.min() or p2.max() < p1.min():
            separated = True
            break
    if not separated:
        return 0.0

    dmin = 1e9
    for p in P1:
        for k in range(4):
            dmin = min(dmin, _seg_dist(p, P2[k], P2[(k + 1) % 4]))
    for p in P2:
        for k in range(4):
            dmin = min(dmin, _seg_dist(p, P1[k], P1[(k + 1) % 4]))
    return dmin


def check_device_min_clearance_um(des):
    """Compute exact minimum polygon-to-polygon distance (um) among all adjacent pairs
    (including diagonals) in an assembled 50x50 metamaterial device."""
    pitch_um = (DOMAIN_SIZE_MM / N_UNITS) * 1000.0  # 80 um
    W, H, TH = des["unit_w"] * pitch_um, des["unit_h"] * pitch_um, des["unit_th"]
    sh = des["shell_mask"]
    gmin = 1e9
    n_overlap = 0
    for i in range(N_UNITS):
        for j in range(N_UNITS):
            for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < N_UNITS and 0 <= nj < N_UNITS and (sh[i, j] or sh[ni, nj]):
                    d = _rect_poly_distance(
                        [i * pitch_um, j * pitch_um], W[i, j], H[i, j], TH[i, j],
                        [ni * pitch_um, nj * pitch_um], W[ni, nj], H[ni, nj], TH[ni, nj],
                    )
                    if d <= 1e-9:
                        n_overlap += 1
                    gmin = min(gmin, d)
    max_box = float(np.max(np.maximum(
        des["unit_w"] * np.abs(np.cos(TH)) + des["unit_h"] * np.abs(np.sin(TH)),
        des["unit_w"] * np.abs(np.sin(TH)) + des["unit_h"] * np.abs(np.cos(TH)),
    )))
    return {"min_clearance_um": float(gmin), "n_overlaps": int(n_overlap), "max_bbox_over_a": max_box}


def compute_centered_directional_envelope(db, eps_m=0.15, half_win_deg=2.5):
    """Compute centered-window sampled directional realizable envelope:
        xi_max^sampled(psi_0; eps_m, half_win_deg)
    on psi_0 = -90, -87.5, ..., +90 deg (explicitly including exact 0 and +-45 deg!).
    """
    kxx, kxy, kyy = db["Kxx"], db["Kxy"], db["Kyy"]
    l1, l2 = _principal_eigs(kxx, kxy, kyy)
    valid = (l1 > 1e-12) & (l2 > 1e-12)
    m = 0.5 * np.log(l1[valid] * l2[valid])
    xi = 0.5 * np.log(l1[valid] / l2[valid])
    psi = np.degrees(0.5 * np.arctan2(2.0 * kxy[valid], kxx[valid] - kyy[valid]))

    # Periodic angular distance modulo 180 deg
    psi_grid = np.linspace(-90.0, 90.0, 73)  # every 2.5 deg, hits 0 and +-45 exactly!
    env_strict = []
    env_relaxed = []
    for p0 in psi_grid:
        dpsi = np.abs(((psi - p0 + 90.0) % 180.0) - 90.0)
        in_w = dpsi <= half_win_deg + 1e-9
        ms = in_w & (np.abs(m) <= eps_m)
        mr = in_w & (np.abs(m) <= 0.35)
        env_strict.append(float(np.max(xi[ms])) if np.any(ms) else 0.0)
        env_relaxed.append(float(np.max(xi[mr])) if np.any(mr) else 0.0)

    i0 = int(np.argmin(np.abs(psi_grid - 0.0)))
    i45 = int(np.argmin(np.abs(psi_grid - 45.0)))
    return {
        "eps_m": eps_m, "half_win_deg": half_win_deg,
        "n_total": int(len(kxx)),
        "n_within_eps_m": int(np.sum(np.abs(m) <= eps_m)),
        "psi_grid_deg": psi_grid.tolist(),
        "xi_max_strict": env_strict,
        "xi_max_relaxed": env_relaxed,
        "xi_at_0deg": env_strict[i0],
        "aniso_at_0deg": float(np.exp(2.0 * env_strict[i0])),
        "xi_at_45deg": env_strict[i45],
        "aniso_at_45deg": float(np.exp(2.0 * env_strict[i45])),
        "ratio_0_to_45": float(np.exp(2.0 * (env_strict[i0] - env_strict[i45]))),
    }


# ==============================================================================
# V3.4 & V3.5: Continuous Interpolated Maps (tau) & 4th-Harmonic Lattice-Aware Maps (beta)
# ==============================================================================
def interpolated_radial_field(X, Y, device_key, tau, eta=None):
    """Exact log-space coordinate interpolation between Exponential (tau=0) and Power-Law (tau=1):
        ln r_tau = (1 - tau) ln r_exp + tau ln r_pow,   theta = theta'
    Preserves exact inner/outer boundaries, isotropic core kappa_0*I, core gradient ratio eta,
    and det(K*/k0) = 1 identically for all tau in [0, 1].
    """
    if eta is None:
        if "cloak" in device_key:
            eta = float(np.exp(-1.0))
        elif device_key == "circ_conc":
            eta = 1.5
        elif device_key == "comp_conc":
            eta = float(np.exp(0.5))
        else:
            raise ValueError(device_key)

    X = np.asarray(X, dtype=float); Y = np.asarray(Y, dtype=float)
    R = np.hypot(X, Y); TH = np.arctan2(Y, X)
    r1_fn, r2_fn, dr1_fn, dr2_fn = get_device_boundaries(device_key)
    R1, R2 = r1_fn(TH), r2_fn(TH)
    shell = (R > R1) & (R < R2)
    Kxx = np.ones_like(X); Kxy = np.zeros_like(X); Kyy = np.ones_like(X)
    if np.any(shell):
        rs, ths = R[shell], TH[shell]
        R1s, R2s = R1[shell], R2[shell]
        dR1s, dR2s = dr1_fn(ths), dr2_fn(ths)
        # Exponential branch (alpha = ln(eta))
        alpha = float(np.log(eta))
        denom = R2s - R1s
        c = alpha * R1s * R2s / denom
        dc = alpha * (R2s * R2s * dR1s - R1s * R1s * dR2s) / (denom * denom)
        f_exp = 1.0 - c / rs
        g_exp = dc * (1.0 / rs - 1.0 / R2s) + c * dR2s / (R2s * R2s)
        # Power-law branch
        D = np.log(R2s / R1s)
        dD = dR2s / R2s - dR1s / R1s
        q = 1.0 - alpha / D
        dq = (alpha / (D * D)) * dD
        f_pow = q
        g_pow = (1.0 - q) * (dR2s / R2s) + dq * np.log(rs / R2s)
        # Exact convex combination in log-radius derivative space
        f_tau = (1.0 - tau) * f_exp + tau * f_pow
        g_tau = (1.0 - tau) * g_exp + tau * g_pow
        k11 = (1.0 + g_tau * g_tau) / f_tau
        k12 = -g_tau
        k22 = f_tau
        Kxx[shell], Kxy[shell], Kyy[shell] = rotate_polar_tensor(k11, k12, k22, ths)
    return Kxx, Kxy, Kyy


def interpolated_rotator_field(X, Y, device_key, tau, theta0=None):
    """Exact closed-form inverse rotator interpolation between Linear (tau=0) and Logarithmic (tau=1):
        theta = theta' - theta0 * [ (1 - tau)*(R2 - r')/(R2 - R1) + tau*ln(R2/r')/ln(R2/R1) ]
    Preserves exact physical boundaries R1(theta'), R2(theta'), zero scattering, and det = 1.
    """
    if theta0 is None:
        theta0 = CIRC_ROT_ANGLE if "circ" in device_key else COMP_ROT_ANGLE
    X = np.asarray(X, dtype=float); Y = np.asarray(Y, dtype=float)
    R = np.hypot(X, Y); TH = np.arctan2(Y, X)
    r1_fn, r2_fn, dr1_fn, dr2_fn = get_device_boundaries(device_key)
    R1, R2 = r1_fn(TH), r2_fn(TH)
    shell = (R > R1) & (R < R2)
    Kxx = np.ones_like(X); Kxy = np.zeros_like(X); Kyy = np.ones_like(X)
    if np.any(shell):
        rs, ths = R[shell], TH[shell]
        R1s, R2s = R1[shell], R2[shell]
        dR1s, dR2s = dr1_fn(ths), dr2_fn(ths)
        # Linear inverse branch
        denom = R2s - R1s
        c_lin = theta0 * rs / denom
        D1_lin = 1.0 - theta0 * (dR2s * denom - (dR2s - dR1s) * (R2s - rs)) / (denom * denom)
        # Logarithmic inverse branch
        D = np.log(R2s / R1s)
        dD = dR2s / R2s - dR1s / R1s
        c_log = theta0 / D
        D1_log = 1.0 - theta0 * ((dR2s / R2s) * D - dD * np.log(R2s / rs)) / (D * D)
        c_t = (1.0 - tau) * c_lin + tau * c_log
        D1_t = (1.0 - tau) * D1_lin + tau * D1_log
        k11 = D1_t
        k12 = -c_t
        k22 = (1.0 + c_t * c_t) / D1_t
        Kxx[shell], Kxy[shell], Kyy[shell] = rotate_polar_tensor(k11, k12, k22, ths)
    return Kxx, Kxy, Kyy


def harmonic4_circular_radial_field(X, Y, device_key, beta, base="power_law"):
    """Lattice-symmetry-aware 4th-harmonic radial map for circular cloak/concentrator:
        ln r(r', th') = ln r_base(r') + beta * s(1 - s) * cos(4*th'),   s = ln(r'/R1)/ln(R2/R1)
    Vanishes identically on r'=R1 and r'=R2 (zero boundary mismatch, zero scattering, det=1),
    redistributing anisotropy demand between axis-aligned (4*th'=0) and diagonal (4*th'=pi) sectors!
    """
    eta = float(np.exp(-1.0)) if "cloak" in device_key else 1.5
    X = np.asarray(X, dtype=float); Y = np.asarray(Y, dtype=float)
    R = np.hypot(X, Y); TH = np.arctan2(Y, X)
    shell = (R > CIRC_R1) & (R < CIRC_R2)
    Kxx = np.ones_like(X); Kxy = np.zeros_like(X); Kyy = np.ones_like(X)
    if np.any(shell):
        rs, ths = R[shell], TH[shell]
        D = np.log(CIRC_R2 / CIRC_R1)
        s = np.log(rs / CIRC_R1) / D
        if base == "power_law":
            f_base = 1.0 - np.log(eta) / D
        else:
            c = np.log(eta) * CIRC_R1 * CIRC_R2 / (CIRC_R2 - CIRC_R1)
            f_base = 1.0 - c / rs
        f_r = f_base + beta * ((1.0 - 2.0 * s) / D) * np.cos(4.0 * ths)
        g_th = -4.0 * beta * s * (1.0 - s) * np.sin(4.0 * ths)
        if np.any(f_r <= 0.05):
            raise ValueError(f"Non-positive radial Jacobian f_r min={f_r.min():.3f} for beta={beta}")
        k11 = (1.0 + g_th * g_th) / f_r
        k12 = -g_th
        k22 = f_r
        Kxx[shell], Kxy[shell], Kyy[shell] = rotate_polar_tensor(k11, k12, k22, ths)
    return Kxx, Kxy, Kyy


def harmonic4_circular_rotator_field(X, Y, beta, theta0=CIRC_ROT_ANGLE):
    """Lattice-symmetry-aware 4th-harmonic angular map for circular rotator:
        theta(r', th') = th' - theta0 * ln(R2/r')/ln(R2/R1) + beta * s(1 - s) * sin(4*th')
    where s = ln(r'/R1)/D, D = ln(R2/R1). Vanishes identically on r'=R1 and r'=R2
    (exact +theta0 rotation, zero scattering, normalized tensor det(K*/k0) = 1).

    Radial derivative:
        r' * d(theta)/d(r') = theta0/D + beta * (1 - 2s)/D * sin(4*th')
    Angular derivative:
        d(theta)/d(th')     = 1 + 4*beta * s*(1 - s) * cos(4*th')
    Satisfies exact curl-free compatibility d(c)/d(th') == r' * d(D1)/d(r').
    """
    X = np.asarray(X, dtype=float); Y = np.asarray(Y, dtype=float)
    R = np.hypot(X, Y); TH = np.arctan2(Y, X)
    shell = (R > CIRC_R1) & (R < CIRC_R2)
    Kxx = np.ones_like(X); Kxy = np.zeros_like(X); Kyy = np.ones_like(X)
    if np.any(shell):
        rs, ths = R[shell], TH[shell]
        D = np.log(CIRC_R2 / CIRC_R1)
        s = np.log(rs / CIRC_R1) / D
        c = theta0 / D + beta * ((1.0 - 2.0 * s) / D) * np.sin(4.0 * ths)
        D1 = 1.0 + 4.0 * beta * s * (1.0 - s) * np.cos(4.0 * ths)
        if np.any(D1 <= 0.05):
            raise ValueError(f"Non-positive angular Jacobian D1 min={D1.min():.3f} for beta={beta}")
        k11 = D1
        k12 = -c
        k22 = (1.0 + c * c) / D1
        Kxx[shell], Kxy[shell], Kyy[shell] = rotate_polar_tensor(k11, k12, k22, ths)
    return Kxx, Kxy, Kyy


# Fast reusable 2-basis Q1 Darcy evaluator for sweeping tau and beta cleanly
def _setup_darcy_two_basis(N=150):
    h = DOMAIN_SIZE_MM / N
    M = N + 1
    co = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    g = [np.zeros((4, 4)) for _ in range(3)]
    gp = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
    for a in gp:
        for b in gp:
            dNx = np.array([0.25 * c[0] * (1.0 + c[1] * b) for c in co]) * (2.0 / h)
            dNy = np.array([0.25 * c[1] * (1.0 + c[0] * a) for c in co]) * (2.0 / h)
            w = 0.25 * h * h
            g[0] += w * np.outer(dNx, dNx)
            g[1] += w * (np.outer(dNx, dNy) + np.outer(dNy, dNx))
            g[2] += w * np.outer(dNy, dNy)
    ii, jj = np.indices((N, N))
    en = np.stack([ii * M + jj, (ii + 1) * M + jj, (ii + 1) * M + jj + 1, ii * M + jj + 1], -1).reshape(-1, 4)
    I = np.repeat(en, 4, axis=1).ravel()
    J = np.tile(en, (1, 4)).ravel()
    xs = np.linspace(-2.0, 2.0, M)
    XN, YN = np.meshgrid(xs, xs, indexing="ij")
    bc = ((np.abs(XN) == 2.0) | (np.abs(YN) == 2.0)).ravel()
    free = np.flatnonzero(~bc)
    P0 = np.stack([-XN.ravel() / DOMAIN_SIZE_MM, -YN.ravel() / DOMAIN_SIZE_MM], axis=1)
    return (N, h, M, g, I, J, bc, free, P0)


def _eval_darcy_two_basis(K_grid, device_key, setup_data):
    N, h, M, g, I, J, bc, free, P0 = setup_data
    rep = N // N_UNITS
    k = [np.repeat(np.repeat(v, rep, axis=0), rep, axis=1) for v in K_grid]
    val = sum(v.ravel()[:, None] * gg.ravel()[None, :] for v, gg in zip(k, g))
    A = sp.coo_matrix((val.ravel(), (I, J)), shape=(M * M, M * M)).tocsr()
    P = P0.copy()
    rhs = -A[free, :][:, bc] @ P[bc]
    lu = spla.splu(A[free, :][:, free].tocsc())
    P[free] = lu.solve(rhs)
    P = P.reshape(M, M, 2)
    gx = 0.5 * ((P[1:, :-1] - P[:-1, :-1]) + (P[1:, 1:] - P[:-1, 1:])) / h
    gy = 0.5 * ((P[:-1, 1:] - P[:-1, :-1]) + (P[1:, 1:] - P[1:, :-1])) / h
    u = -DOMAIN_SIZE_MM * np.stack([
        k[0][..., None] * gx + k[1][..., None] * gy,
        k[1][..., None] * gx + k[2][..., None] * gy,
    ], axis=-2)
    u = u.reshape(N_UNITS, rep, N_UNITS, rep, 2, 2).mean(axis=(1, 3))

    X, Y = unit_centroids_mm(N_UNITS)
    core, _, bg = device_region_masks(X, Y, device_key)
    mask = bg & (np.abs(X) < 1.84) & (np.abs(Y) < 1.84)
    du = u[mask] - np.eye(2)[None, :, :]
    A_m = np.einsum("nki,nkj->ij", du, du) / mask.sum()
    E_worst = float(np.sqrt(max(sla.eigvalsh(A_m)[-1], 0.0)))
    C = u[core].mean(axis=0)
    if "cloak" in device_key:
        C_t = float(np.exp(-1.0)) * np.eye(2)
    elif device_key == "circ_conc":
        C_t = 1.5 * np.eye(2)
    elif device_key == "comp_conc":
        C_t = float(np.exp(0.5)) * np.eye(2)
    else:
        t0 = CIRC_ROT_ANGLE if "circ" in device_key else COMP_ROT_ANGLE
        C_t = np.array([[np.cos(t0), -np.sin(t0)], [np.sin(t0), np.cos(t0)]])
    J_spec = float(np.linalg.norm(C - C_t, ord=2))
    R_C, S_C = sla.polar(C)
    rot_deg = float(np.degrees(np.arctan2(R_C[1, 0], R_C[0, 0])))
    gain = float(np.sqrt(max(np.linalg.det(S_C), 0.0)))
    return {"E_worst": E_worst, "J_core_spectral": J_spec, "polar_rot_deg": rot_deg, "polar_iso_gain": gain}


def _match_and_eval_darcy(device_key, K_func, db, setup_data):
    X, Y = unit_centroids_mm(N_UNITS)
    _, sh, _ = device_region_masks(X, Y, device_key)
    Kxx, Kxy, Kyy = K_func(X, Y)
    kxx_s, kxy_s, kyy_s = Kxx[sh], Kxy[sh], Kyy[sh]
    c_xx, c_xy, c_yy = db["Kxx"], db["Kxy"], db["Kyy"]
    n_s = len(kxx_s)
    best_idx = np.empty(n_s, dtype=int)
    best_spd = np.empty(n_s, dtype=float)
    for i0 in range(0, n_s, 100):
        i1 = min(i0 + 100, n_s)
        D = spd_distance_2x2(c_xx[None, :], c_xy[None, :], c_yy[None, :],
                             kxx_s[i0:i1, None], kxy_s[i0:i1, None], kyy_s[i0:i1, None])
        bi = np.argmin(D, axis=1)
        best_idx[i0:i1] = bi
        best_spd[i0:i1] = D[np.arange(i1 - i0), bi]
    g_xx = np.ones((N_UNITS, N_UNITS)); g_xy = np.zeros((N_UNITS, N_UNITS)); g_yy = np.ones((N_UNITS, N_UNITS))
    g_xx[sh], g_xy[sh], g_yy[sh] = c_xx[best_idx], c_xy[best_idx], c_yy[best_idx]
    m = _eval_darcy_two_basis([g_xx, g_xy, g_yy], device_key, setup_data)
    m["mean_spd"] = float(best_spd.mean())
    return m


# ==============================================================================
# V3.3, V3.4, V3.5 Master Runners
# ==============================================================================
def run_v3_3_full_1000x1000_em(db_v3, v2_em_results, M_cell=20):
    """Run FULL 1000x1000 (M_cell=20) exact 2-basis continuous omnidirectional Stokes EM
    on the Extended V3 DB for ALL 6 devices under BOTH:
      - V3_Exp_or_Eq10:   Inferred Exponential / Linear Eq10 + Extended V3 DB + d_SPD
      - V3_MinDist:       Power-Law / Logarithmic Model-C    + Extended V3 DB + d_SPD
    Directly answers whether Power-Law regains the lead over Exponential once the rectangle
    feasible space is completed, AND validates circular rotator EM deflection at M_cell=20 & 25!
    """
    print(f"  Solving 1000x1000 (M_cell={M_cell}) 2-basis uniform background reference...", flush=True)
    uw_bg = np.full((N_UNITS, N_UNITS), BG_PILLAR_N / 50.0)
    dx_bg, sp_b, su_b, sv_b = build_assembled_device_sdf(uw_bg, uw_bg, np.zeros((N_UNITS, N_UNITS)), M_cell=M_cell)
    bg_res = solve_stokes_mac_two_basis(dx_bg, sp_b, su_b, sv_b)

    n_v2 = int(db_v3["n_v2_entries"])
    devices = ["circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot"]
    out = {"M_cell": M_cell, "bg_rel_res": bg_res["rel_res"], "devices": {}}

    for dev in devices:
        out["devices"][dev] = {}
        des_exp = design_device_custom_field_spd(
            dev, lambda X, Y, d=dev: permeability_tensor_field(X, Y, d, mode="inferred_exponential"), db_v3
        )
        des_min = design_device_custom_field_spd(
            dev, lambda X, Y, d=dev: minimum_distortion_tensor_field(X, Y, d), db_v3
        )

        for tag, des in [("V3_ext_exp_or_eq10", des_exp), ("V3_ext_mindist", des_min)]:
            clr = check_device_min_clearance_um(des)
            dx, sp_, su_, sv_ = build_assembled_device_sdf(des["unit_w"], des["unit_h"], des["unit_th"], M_cell=M_cell)
            res = solve_stokes_mac_two_basis(dx, sp_, su_, sv_)
            m = evaluate_continuous_omnidirectional(res, bg_res, dev)
            m["avg_unit_d_spd"] = des["avg_spd"]
            m["max_unit_d_spd"] = des["max_spd"]
            m["rel_res"] = res["rel_res"]
            m["t_solve_s"] = res["t_total"]
            m["clearance"] = clr
            m["n_long_pillars_w_gt_0p94"] = int(np.sum(des["unit_w"][des["shell_mask"]] > 0.941))
            out["devices"][dev][tag] = m

        v2_g2 = v2_em_results["devices"][dev]["Gen2_fixed_lattice_spd"]
        v2_g3 = v2_em_results["devices"][dev]["Gen3_mindist_lattice_spd"]
        v3_g2 = out["devices"][dev]["V3_ext_exp_or_eq10"]
        v3_g3 = out["devices"][dev]["V3_ext_mindist"]
        print(
            f"  {dev:10s} | E_worst: V2(Exp={v2_g2['E_worst']:.4f}, MinD={v2_g3['E_worst']:.4f}) -> "
            f"V3(Exp={v3_g2['E_worst']:.4f}, MinD={v3_g3['E_worst']:.4f}) | "
            f"||C-C*||_2: V2({v2_g2['J_core_spectral']:.3f}/{v2_g3['J_core_spectral']:.3f}) -> "
            f"V3({v3_g2['J_core_spectral']:.3f}/{v3_g3['J_core_spectral']:.3f}) | "
            f"gain={v3_g3['polar_iso_gain']:.3f}, rot={v3_g3['polar_rot_deg']:+5.1f} deg, "
            f"g_min={v3_g3['clearance']['min_clearance_um']:.1f} um (ovlp={v3_g3['clearance']['n_overlaps']})",
            flush=True,
        )

    # Extra grid-convergence check at M_cell=25 (1250x1250 = ~3.1M DOFs!) on circ_rot V3_ext_mindist
    print("  Running 1250x1250 (M_cell=25) high-res grid-convergence check on circ_rot V3_ext_mindist...", flush=True)
    des_cr = design_device_custom_field_spd("circ_rot", lambda X, Y: minimum_distortion_tensor_field(X, Y, "circ_rot"), db_v3)
    dx_b25, sp_b25, su_b25, sv_b25 = build_assembled_device_sdf(uw_bg, uw_bg, np.zeros((N_UNITS, N_UNITS)), M_cell=25)
    bg_25 = solve_stokes_mac_two_basis(dx_b25, sp_b25, su_b25, sv_b25)
    dx_c25, sp_c25, su_c25, sv_c25 = build_assembled_device_sdf(des_cr["unit_w"], des_cr["unit_h"], des_cr["unit_th"], M_cell=25)
    cr_25 = solve_stokes_mac_two_basis(dx_c25, sp_c25, su_c25, sv_c25)
    m25 = evaluate_continuous_omnidirectional(cr_25, bg_25, "circ_rot")
    m25["ndof"] = cr_25["ndof"]; m25["rel_res"] = cr_25["rel_res"]; m25["t_solve_s"] = cr_25["t_total"]
    out["circ_rot_M25_grid_check"] = m25
    print(f"    circ_rot M25 (1250x1250, ndof={m25['ndof']}, res={m25['rel_res']:.1e}): "
          f"E_worst={m25['E_worst']:.4f}, rot={m25['polar_rot_deg']:+.2f} deg, gain={m25['polar_iso_gain']:.3f}, ||C-C*||_2={m25['J_core_spectral']:.3f}",
          flush=True)

    return out, bg_res


def run_v3_4_tau_pareto(db_v2, db_v3):
    """Sweep continuous interpolation parameter tau in [0, 1] on BOTH V2 and V3 DBs."""
    setup_data = _setup_darcy_two_basis(N=150)
    taus = np.linspace(0.0, 1.0, 9)
    out = {}
    for dev in ("circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot"):
        out[dev] = {"V2_db": [], "V3_db": []}
        for db_lbl, db in (("V2_db", db_v2), ("V3_db", db_v3)):
            for tau in taus:
                if "rot" in dev:
                    fn = lambda X, Y, d=dev, t=float(tau): interpolated_rotator_field(X, Y, d, t)
                else:
                    fn = lambda X, Y, d=dev, t=float(tau): interpolated_radial_field(X, Y, d, t)
                m = _match_and_eval_darcy(dev, fn, db, setup_data)
                m["tau"] = float(tau)
                out[dev][db_lbl].append(m)
    return out


def run_v3_5_harmonic4_codesign(db_v3, bg_em_res, M_cell=20):
    """Test 4th-harmonic lattice-symmetry-aware coordinate maps (cos(4*th') / sin(4*th'))
    on Extended V3 DB via Darcy sweep, and verify the best non-zero beta* in FULL 1000x1000 EM!
    """
    setup_data = _setup_darcy_two_basis(N=150)
    betas_rad = np.linspace(-0.20, 0.20, 9)
    betas_rot = np.linspace(-0.50, 0.50, 11)
    out = {"darcy_sweeps": {}, "em_1000x1000_check": {}}

    for dev, betas, fn_builder in [
        ("circ_cloak", betas_rad, lambda b: (lambda X, Y: harmonic4_circular_radial_field(X, Y, "circ_cloak", b, base="power_law"))),
        ("circ_conc",  betas_rad, lambda b: (lambda X, Y: harmonic4_circular_radial_field(X, Y, "circ_conc",  b, base="power_law"))),
        ("circ_rot",   betas_rot, lambda b: (lambda X, Y: harmonic4_circular_rotator_field(X, Y, b))),
    ]:
        rows = []
        for b in betas:
            try:
                m = _match_and_eval_darcy(dev, fn_builder(float(b)), db_v3, setup_data)
                m["beta"] = float(b)
                rows.append(m)
            except ValueError:
                continue
        out["darcy_sweeps"][dev] = rows

        # Pick best beta minimizing combined normalized objective (E_worst^2 + J_core^2)
        best_row = min(rows, key=lambda r: r["E_worst"]**2 + r["J_core_spectral"]**2)
        b_star = best_row["beta"]
        row0 = next(r for r in rows if abs(r["beta"]) < 1e-9)
        print(f"  [V3.5 4-theta Darcy] {dev:10s}: beta=0 (E={row0['E_worst']:.4f}, J={row0['J_core_spectral']:.4f}, rot={row0['polar_rot_deg']:+.1f}) "
              f"-> best beta*={b_star:+.3f} (E={best_row['E_worst']:.4f}, J={best_row['J_core_spectral']:.4f}, rot={best_row['polar_rot_deg']:+.1f})", flush=True)

        # Full 1000x1000 EM verification at beta* if beta* != 0 (otherwise test a representative nonzero beta)
        b_test = b_star if abs(b_star) > 1e-6 else float(betas[len(betas) // 2 + 1])
        des_h = design_device_custom_field_spd(dev, fn_builder(b_test), db_v3)
        dx, sp_, su_, sv_ = build_assembled_device_sdf(des_h["unit_w"], des_h["unit_h"], des_h["unit_th"], M_cell=M_cell)
        res = solve_stokes_mac_two_basis(dx, sp_, su_, sv_)
        m_em = evaluate_continuous_omnidirectional(res, bg_em_res, dev)
        m_em["beta_tested"] = b_test
        m_em["beta_darcy_best"] = b_star
        m_em["avg_unit_d_spd"] = des_h["avg_spd"]
        m_em["rel_res"] = res["rel_res"]
        m_em["clearance"] = check_device_min_clearance_um(des_h)
        out["em_1000x1000_check"][dev] = m_em
        print(f"    [V3.5 1000x1000 EM] {dev:10s} beta={b_test:+.3f}: E_worst={m_em['E_worst']:.4f}, "
              f"||C-C*||_2={m_em['J_core_spectral']:.4f}, gain={m_em['polar_iso_gain']:.3f}, rot={m_em['polar_rot_deg']:+.2f} deg", flush=True)

    return out
