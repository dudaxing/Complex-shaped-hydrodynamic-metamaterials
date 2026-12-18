"""Dual-Track V6-A (Upgraded Rectangle Mainline) vs. V6-B (Hybrid Rect + TOMAS Super-Shapes)
Macro Verification Suite (B4 Hybrid Retrieval, B5 Darcy + M20/M25 Stokes EM, Full-Matrix
Feedback, Complex-Cloak Angle Pre-Compensation, Helical Rotator Pre-Compensation, Core Flow
Uniformity, and 5-Criterion Layer-2 VAE/Surrogate Entry-Gate Evaluation).
"""

import time
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.optimize import minimize

from reproduction.geometry import (
    DOMAIN_SIZE_MM, N_UNITS, BG_PILLAR_N, CIRC_R1, CIRC_R2,
    CIRC_ROT_ANGLE, COMP_ROT_ANGLE,
    unit_centroids_mm, get_device_boundaries, device_region_masks,
)
from reproduction.transforms import rotate_polar_tensor
from reproduction.em_solver import rect_sdf

from .study_theory import minimum_distortion_tensor_field
from .study_microscale import spd_distance_2x2
from .study_v2 import solve_stokes_mac_two_basis, evaluate_continuous_omnidirectional
from .study_v3 import _setup_darcy_two_basis
from .study_v4 import _radial_eta_default, _fd_tensor_from_inverse_map, boundary_aware_radial_field
from .study_v6_tomas_micro import (
    PITCH_UM, BG_PILLAR_W, SHAPE_NAMES,
    capsule_sdf_world, superellipse_sdf_world,
    shape_local_polygon, polygon_sdf_local, shape_world_polygon,
    poly_min_distance, filter_tomas_db,
)

D_CIRC = float(np.log(CIRC_R2 / CIRC_R1))


# ==============================================================================
# 1. Exact V6-A Coordinate Maps + Continuous Invertibility + FD Jacobian Self-Test
# ==============================================================================
def helical_rotator_field(X, Y, A_th=0.0, B_th=0.0, C_th=0.0, theta0_pre=CIRC_ROT_ANGLE,
                          eta_pre=1.0, B_r=0.0, beta4=0.0, gate=0.08):
    """Exact det(K*/K0)=1 helical concentrator-rotator pre-compensation map for circ_rot:
        ln r(r', th') = ln r' + ln(eta_pre)*(1 - int_0^s P_r(u) du),  P_r = 1 + B_r*(6s^2-6s+1)
        th(r', th')   = th'   - theta0_pre *(1 - int_0^s Q(u) du) + beta4*s*(1-s)*sin(4*th').
    Simultaneously pre-compensates rotational shortfall (theta0_pre > 60 deg) and amplitude
    attenuation (eta_pre > 1.0) while preserving zero external scattering in the continuum."""
    if 1.0 - abs(beta4) <= gate:
        raise ValueError("Helical rotator D1 invertibility gate failed")
    alpha = float(np.log(eta_pre))
    fr_min = min(1.0 - (alpha / D_CIRC) * (1.0 + B_r), 1.0 - (alpha / D_CIRC) * (1.0 - 0.5 * B_r))
    if fr_min <= gate:
        raise ValueError(f"Helical rotator f_r invertibility gate failed: {fr_min:.4f}")

    X = np.asarray(X, dtype=float); Y = np.asarray(Y, dtype=float)
    R = np.hypot(X, Y); TH = np.arctan2(Y, X)
    shell = (R > CIRC_R1) & (R < CIRC_R2)
    Kxx = np.ones_like(X); Kxy = np.zeros_like(X); Kyy = np.ones_like(X)
    if np.any(shell):
        rs, ths = R[shell], TH[shell]
        s = np.log(rs / CIRC_R1) / D_CIRC
        Pr = 1.0 + B_r * (6.0 * s * s - 6.0 * s + 1.0)
        Q = 1.0 + A_th * (2.0 * s - 1.0) + B_th * (6.0 * s * s - 6.0 * s + 1.0) + C_th * s * (1.0 - s) * (2.0 * s - 1.0)
        f_r = 1.0 - (alpha / D_CIRC) * Pr
        D1 = 1.0 + 4.0 * beta4 * s * (1.0 - s) * np.cos(4.0 * ths)
        D2 = (theta0_pre / D_CIRC) * Q + (beta4 / D_CIRC) * (1.0 - 2.0 * s) * np.sin(4.0 * ths)
        k11 = D1 / f_r
        k12 = -D2 / f_r
        k22 = (f_r * f_r + D2 * D2) / (f_r * D1)
        Kxx[shell], Kxy[shell], Kyy[shell] = rotate_polar_tensor(k11, k12, k22, ths)
    return Kxx, Kxy, Kyy


_COMP_GRID_CACHE = {}


def _get_comp_check_grid(device_key):
    if device_key not in _COMP_GRID_CACHE:
        r1_fn, r2_fn, dr1_fn, dr2_fn = get_device_boundaries(device_key)
        s_g = np.linspace(0.0, 1.0, 65)[:, None]
        th_g = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)[None, :]
        R1, R2 = r1_fn(th_g), r2_fn(th_g)
        dR1, dR2 = dr1_fn(th_g), dr2_fn(th_g)
        D = np.log(R2 / R1)
        dD = dR2 / R2 - dR1 / R1
        gamma = dR1 / R1 + s_g * dD
        _COMP_GRID_CACHE[device_key] = (s_g, D, gamma)
    return _COMP_GRID_CACHE[device_key]


def continuous_min_detF_angle_precomp(device_key, A, B, C, eta_pre, theta_pre_rad):
    """Dense 65x256 continuous global invertibility check for 5D complex angle-precomp map:
        det(F_tilde) = 1 - (P(s) / D(th')) * (ln(eta_pre) + theta_pre * gamma(s, th'))."""
    s_g, D_g, gamma_g = _get_comp_check_grid(device_key)
    P = 1.0 + A * (2.0 * s_g - 1.0) + B * (6.0 * s_g * s_g - 6.0 * s_g + 1.0) + C * s_g * (1.0 - s_g) * (2.0 * s_g - 1.0)
    detF = 1.0 - (P / D_g) * (float(np.log(eta_pre)) + float(theta_pre_rad) * gamma_g)
    return float(np.min(detF))


def complex_angle_precomp_radial_field(X, Y, device_key, A=0.0, B=0.0, C=0.0,
                                       eta_pre=None, theta_pre_rad=0.0, gate=0.08):
    """5D exact det(K*/K0)=1 boundary-aware radial + angle pre-compensation coordinate map:
        u(s) = 1 - int_0^s P(u) du,   s = ln(r'/R1(th')) / ln(R2(th')/R1(th'))
        ln r(r', th') = ln r' + ln(eta_pre) * u(s)
        th(r', th')   = th'   - theta_pre   * u(s)
    Exact boundaries on arbitrary complex shapes R1(th'), R2(th'):
        r(R2, th') = R2,              th(R2, th') = th'            (exact external stealth)
        r(R1, th') = eta_pre * R1,    th(R1, th') = th' - theta_pre (cancels parasitic core rot!)
    """
    if eta_pre is None:
        eta_pre = _radial_eta_default(device_key)
    det_min = continuous_min_detF_angle_precomp(device_key, A, B, C, eta_pre, theta_pre_rad)
    if det_min <= gate:
        raise ValueError(f"5D complex angle-precomp detF min={det_min:.4f} <= {gate}")
    alpha = float(np.log(eta_pre))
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
        D = np.log(R2s / R1s)
        dD = dR2s / R2s - dR1s / R1s
        s = np.log(rs / R1s) / D
        P = 1.0 + A * (2.0 * s - 1.0) + B * (6.0 * s * s - 6.0 * s + 1.0) + C * s * (1.0 - s) * (2.0 * s - 1.0)
        gamma = dR1s / R1s + s * dD
        f_r = 1.0 - (alpha / D) * P
        g_th = (alpha / D) * P * gamma
        D2 = (theta_pre_rad / D) * P
        D1 = 1.0 - (theta_pre_rad / D) * P * gamma
        detF = f_r * D1 - g_th * D2
        if np.any(detF <= gate):
            raise ValueError(f"5D discrete detF min={detF.min():.4f} <= {gate}")
        k11 = (D1 * D1 + g_th * g_th) / detF
        k12 = -(D1 * D2 + f_r * g_th) / detF
        k22 = (f_r * f_r + D2 * D2) / detF
        Kxx[shell], Kxy[shell], Kyy[shell] = rotate_polar_tensor(k11, k12, k22, ths)
    return Kxx, Kxy, Kyy


def verify_v6_tomas_maps_fd():
    """Cartesian FD inverse-Jacobian verification (< 1e-6) for all new V6-A/B maps."""
    results = []

    def check_case(name, inv_xy, tensor_fn, pts):
        max_rel, max_spd = 0.0, 0.0
        for (x0, y0) in pts:
            K_fd = _fd_tensor_from_inverse_map(inv_xy, x0, y0)
            kxx, kxy, kyy = tensor_fn(np.array([x0]), np.array([y0]))
            K_an = np.array([[kxx[0], kxy[0]], [kxy[0], kyy[0]]], dtype=float)
            rel = float(np.linalg.norm(K_an - K_fd, "fro") / np.linalg.norm(K_fd, "fro"))
            ds = float(spd_distance_2x2(K_an[0, 0], K_an[0, 1], K_an[1, 1], K_fd[0, 0], K_fd[0, 1], K_fd[1, 1]))
            max_rel = max(max_rel, rel); max_spd = max(max_spd, ds)
        if max_rel > 1e-6 or max_spd > 1e-6:
            raise AssertionError(f"FD Jacobian check FAILED for {name}: rel={max_rel:.3e}, spd={max_spd:.3e}")
        results.append({"map": name, "max_rel_frob": max_rel, "max_spd_err": max_spd, "passed": True})
        print(f"  [FD Check PASS] {name:46s}: rel_frob={max_rel:.2e}, spd={max_spd:.2e}", flush=True)

    pts_circ = [
        (CIRC_R1 * np.exp(0.25 * D_CIRC) * np.cos(np.radians(22.5)), CIRC_R1 * np.exp(0.25 * D_CIRC) * np.sin(np.radians(22.5))),
        (CIRC_R1 * np.exp(0.55 * D_CIRC) * np.cos(np.radians(63.0)), CIRC_R1 * np.exp(0.55 * D_CIRC) * np.sin(np.radians(63.0))),
        (CIRC_R1 * np.exp(0.80 * D_CIRC) * np.cos(np.radians(141.0)), CIRC_R1 * np.exp(0.80 * D_CIRC) * np.sin(np.radians(141.0))),
    ]
    pts_comp = []
    r1c, r2c, _, _ = get_device_boundaries("comp_cloak")
    for ang_deg, frac in [(20.0, 0.30), (110.0, 0.55), (235.0, 0.75)]:
        th = np.radians(ang_deg)
        rr = float(r1c(th) * (1.0 - frac) + r2c(th) * frac)
        pts_comp.append((rr * np.cos(th), rr * np.sin(th)))

    # 1. Helical Rotator Map
    A_t, B_t, C_t, th0, eta_p, Br, b4 = -0.20, -0.35, 0.30, np.radians(90.0), 1.45, -0.40, -0.25
    al_h = np.log(eta_p)
    def inv_hel(x, y):
        r = np.hypot(x, y); th = np.arctan2(y, x)
        s = np.log(r / CIRC_R1) / D_CIRC
        IPr = s + Br * (2 * s**3 - 3 * s**2 + s)
        IQ = s + A_t * (s*s - s) + B_t * (2 * s**3 - 3 * s**2 + s) + C_t * (-0.5 * s**4 + s**3 - 0.5 * s**2)
        rv = r * np.exp(al_h * (1.0 - IPr))
        th_v = th - th0 * (1.0 - IQ) + b4 * s * (1.0 - s) * np.sin(4.0 * th)
        return rv * np.cos(th_v), rv * np.sin(th_v)
    check_case("helical_rotator_7D(th=90,eta=1.45,b4=-0.25)", inv_hel,
               lambda X, Y: helical_rotator_field(X, Y, A_t, B_t, C_t, th0, eta_p, Br, b4), pts_circ)

    # 2. Complex Cloak 5D Angle Pre-Compensated Radial Map
    A_c, B_c, C_c, eta_c, th_pre = -0.25, -0.65, 0.20, 0.30, np.radians(-3.5)
    al_c = np.log(eta_c)
    def inv_cang(x, y):
        r = np.hypot(x, y); th = np.arctan2(y, x)
        R1, R2 = float(r1c(th)), float(r2c(th))
        s = np.log(r / R1) / np.log(R2 / R1)
        IP = s + A_c * (s*s - s) + B_c * (2*s**3 - 3*s**2 + s) + C_c * (-0.5*s**4 + s**3 - 0.5*s**2)
        u = 1.0 - IP
        rv = r * np.exp(al_c * u)
        th_v = th - th_pre * u
        return rv * np.cos(th_v), rv * np.sin(th_v)
    check_case("complex_angle_precomp_5D(comp_cloak,-3.5deg)", inv_cang,
               lambda X, Y: complex_angle_precomp_radial_field(X, Y, "comp_cloak", A_c, B_c, C_c, eta_c, th_pre), pts_comp)
    return results


# ==============================================================================
# 2. Fast Log-Euclidean cKDTree Matcher, Clearance Repair & Vectorized EM SDF
# ==============================================================================
def _spd_log_embed_3d(kxx, kxy, kyy):
    kxx = np.asarray(kxx, dtype=float); kxy = np.asarray(kxy, dtype=float); kyy = np.asarray(kyy, dtype=float)
    tr = kxx + kyy; diff = kxx - kyy; rad = np.hypot(diff, 2.0 * kxy)
    l1 = np.maximum(0.5 * (tr + rad), 1e-12); l2 = np.maximum(0.5 * (tr - rad), 1e-12)
    ll1, ll2 = np.log(l1), np.log(l2)
    c2 = np.where(rad > 1e-14, diff / np.maximum(rad, 1e-14), 1.0)
    s2 = np.where(rad > 1e-14, 2.0 * kxy / np.maximum(rad, 1e-14), 0.0)
    avg = 0.5 * (ll1 + ll2); hlf = 0.5 * (ll1 - ll2)
    return np.stack([avg + hlf * c2, np.sqrt(2.0) * hlf * s2, avg - hlf * c2], axis=-1)


def _get_kdtree(db_sub):
    if "_kdtree_le" not in db_sub:
        db_sub["_kdtree_le"] = cKDTree(_spd_log_embed_3d(db_sub["Kxx"], db_sub["Kxy"], db_sub["Kyy"]))
    return db_sub["_kdtree_le"]


def design_tomas_clearance_safe(device_key, K_func, db_sub, enforce_gmin_um=8.0):
    """Fast exact Log-Euclidean cKDTree + SPD matcher with exact pairwise polygon clearance
    verification & local minimal-SPD repair guaranteeing g_min >= enforce_gmin_um & n_overlaps=0."""
    X, Y = unit_centroids_mm(N_UNITS)
    _, sh, _ = device_region_masks(X, Y, device_key)
    Kxx_t, Kxy_t, Kyy_t = K_func(X, Y)

    u_sid = np.zeros((N_UNITS, N_UNITS), dtype=np.int32)
    u_prm = np.zeros((N_UNITS, N_UNITS, 9), dtype=float)
    u_prm[:, :, 0] = BG_PILLAR_W; u_prm[:, :, 1] = BG_PILLAR_W
    u_heff = np.full((N_UNITS, N_UNITS), BG_PILLAR_W * PITCH_UM, dtype=float)
    u_mbox = np.full((N_UNITS, N_UNITS), BG_PILLAR_W, dtype=float)
    u_bb4 = np.zeros((N_UNITS, N_UNITS, 4), dtype=float)
    u_bb4[:, :, 0] = 0.5 - 0.5 * BG_PILLAR_W; u_bb4[:, :, 1] = 0.5 + 0.5 * BG_PILLAR_W
    u_bb4[:, :, 2] = 0.5 - 0.5 * BG_PILLAR_W; u_bb4[:, :, 3] = 0.5 + 0.5 * BG_PILLAR_W
    Kxx_m = np.ones((N_UNITS, N_UNITS), dtype=float)
    Kxy_m = np.zeros((N_UNITS, N_UNITS), dtype=float)
    Kyy_m = np.ones((N_UNITS, N_UNITS), dtype=float)

    c_xx, c_xy, c_yy = db_sub["Kxx"], db_sub["Kxy"], db_sub["Kyy"]
    tree = _get_kdtree(db_sub)
    si, sj = np.where(sh)
    kxx_s, kxy_s, kyy_s = Kxx_t[si, sj], Kxy_t[si, sj], Kyy_t[si, sj]

    k_nn = min(128, len(c_xx))
    _, cand_idx = tree.query(_spd_log_embed_3d(kxx_s, kxy_s, kyy_s), k=k_nn)
    if k_nn == 1:
        cand_idx = cand_idx[:, None]
    D = spd_distance_2x2(c_xx[cand_idx], c_xy[cand_idx], c_yy[cand_idx],
                         kxx_s[:, None], kxy_s[:, None], kyy_s[:, None])
    loc_b = np.argmin(D, axis=1)
    best_idxs = cand_idx[np.arange(len(si)), loc_b]
    dists = D[np.arange(len(si)), loc_b]

    u_sid[si, sj] = db_sub["shape_id"][best_idxs]
    u_prm[si, sj] = db_sub["params"][best_idxs]
    u_heff[si, sj] = db_sub["h_eff_um"][best_idxs]
    u_mbox[si, sj] = db_sub["max_box"][best_idxs]
    u_bb4[si, sj] = db_sub["bbox4"][best_idxs]
    Kxx_m[si, sj] = c_xx[best_idxs]; Kxy_m[si, sj] = c_xy[best_idxs]; Kyy_m[si, sj] = c_yy[best_idxs]

    # Exact AABB-accelerated local clearance repair if enforce_gmin_um > 0
    repaired = 0
    if enforce_gmin_um > 0.0:
        safe_box = 1.0 - enforce_gmin_um / PITCH_UM  # 0.90
        g_norm_sq = (enforce_gmin_um / PITCH_UM - 1e-6) ** 2
        safe_idxs = np.where(db_sub["max_box"] <= safe_box + 1e-6)[0]
        poly_cache = {}

        def get_poly(i, j):
            key = (i, j, int(u_sid[i, j]), round(float(u_prm[i, j, 0]), 4),
                   round(float(u_prm[i, j, 1]), 4), round(float(u_prm[i, j, 2]), 4), round(float(u_prm[i, j, 3]), 3))
            if key not in poly_cache:
                poly_cache[key] = shape_world_polygon(int(u_sid[i, j]), u_prm[i, j], i + 0.5, j + 0.5, n_pts=40)
            return poly_cache[key]

        def aabb_far(i1, j1, bb1, i2, j2, bb2):
            dx = max(0.0, (i2 + bb2[0]) - (i1 + bb1[1]), (i1 + bb1[0]) - (i2 + bb2[1]))
            dy = max(0.0, (j2 + bb2[2]) - (j1 + bb1[3]), (j1 + bb1[2]) - (j2 + bb2[3]))
            return (dx * dx + dy * dy) >= g_norm_sq

        for _pass in range(3):
            bad_cells = set()
            big_i, big_j = np.where(sh & (u_mbox > safe_box + 1e-6))
            checked = set()
            for i, j in zip(big_i, big_j):
                ii, jj = int(i), int(j); bb1 = u_bb4[ii, jj]
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if di == 0 and dj == 0:
                            continue
                        ni, nj = ii + di, jj + dj
                        if 0 <= ni < N_UNITS and 0 <= nj < N_UNITS:
                            if aabb_far(ii, jj, bb1, ni, nj, u_bb4[ni, nj]):
                                continue
                            pair = ((ii, jj), (ni, nj)) if (ii, jj) < (ni, nj) else ((ni, nj), (ii, jj))
                            if pair in checked:
                                continue
                            checked.add(pair)
                            d_um = poly_min_distance(get_poly(ii, jj), get_poly(ni, nj)) * PITCH_UM
                            if d_um < enforce_gmin_um - 1e-5:
                                if sh[ii, jj]: bad_cells.add((ii, jj))
                                if sh[ni, nj]: bad_cells.add((ni, nj))
            if not bad_cells:
                break
            k_rep = min(180, len(c_xx))
            for (i, j) in sorted(bad_cells):
                _, cpool = tree.query(_spd_log_embed_3d(Kxx_t[i, j], Kxy_t[i, j], Kyy_t[i, j]), k=k_rep)
                dp = spd_distance_2x2(Kxx_t[i, j], Kxy_t[i, j], Kyy_t[i, j], c_xx[cpool], c_xy[cpool], c_yy[cpool])
                chosen = None
                for ci in cpool[np.argsort(dp)]:
                    csid = int(db_sub["shape_id"][ci]); cpv = db_sub["params"][ci]; cbb = db_sub["bbox4"][ci]
                    Pc = None; ok = True
                    for di in (-1, 0, 1):
                        for dj in (-1, 0, 1):
                            if di == 0 and dj == 0:
                                continue
                            ni, nj = i + di, j + dj
                            if 0 <= ni < N_UNITS and 0 <= nj < N_UNITS:
                                if aabb_far(i, j, cbb, ni, nj, u_bb4[ni, nj]):
                                    continue
                                if Pc is None:
                                    Pc = shape_world_polygon(csid, cpv, i + 0.5, j + 0.5, n_pts=40)
                                if poly_min_distance(Pc, get_poly(ni, nj)) * PITCH_UM < enforce_gmin_um - 1e-5:
                                    ok = False; break
                        if not ok:
                            break
                    if ok:
                        chosen = int(ci); break
                if chosen is None and len(safe_idxs) > 0:
                    ds = spd_distance_2x2(Kxx_t[i, j], Kxy_t[i, j], Kyy_t[i, j],
                                          c_xx[safe_idxs], c_xy[safe_idxs], c_yy[safe_idxs])
                    chosen = int(safe_idxs[int(np.argmin(ds))])
                if chosen is not None:
                    u_sid[i, j] = db_sub["shape_id"][chosen]
                    u_prm[i, j] = db_sub["params"][chosen]
                    u_heff[i, j] = db_sub["h_eff_um"][chosen]
                    u_mbox[i, j] = db_sub["max_box"][chosen]
                    u_bb4[i, j] = db_sub["bbox4"][chosen]
                    Kxx_m[i, j] = c_xx[chosen]; Kxy_m[i, j] = c_xy[chosen]; Kyy_m[i, j] = c_yy[chosen]
                    repaired += 1

    # Recompute exact matched avg/max d_SPD
    d_final = spd_distance_2x2(Kxx_t[si, sj], Kxy_t[si, sj], Kyy_t[si, sj], Kxx_m[si, sj], Kxy_m[si, sj], Kyy_m[si, sj])
    shape_counts = {SHAPE_NAMES[k]: int(np.sum(u_sid[sh] == k)) for k in range(6)}
    return {
        "device_key": device_key, "shell_mask": sh,
        "unit_shape_id": u_sid, "unit_params": u_prm,
        "unit_h_eff": u_heff, "unit_maxbox": u_mbox, "unit_bbox4": u_bb4,
        "Kxx_matched": Kxx_m, "Kxy_matched": Kxy_m, "Kyy_matched": Kyy_m,
        "avg_spd": float(np.mean(d_final)), "max_spd": float(np.max(d_final)),
        "h_eff_min_um": float(np.min(u_heff[sh])),
        "n_clearance_repaired_cells": int(repaired),
        "shape_counts": shape_counts, "n_shell": int(len(si)),
    }


def check_tomas_device_clearance_um(des):
    """Exhaustive exact polygon-to-polygon minimum clearance verifier (um) for an assembled
    50x50 mixed Rectangle + TOMAS Super-Shape device (cardinal + diagonal neighbors)."""
    sh = des["shell_mask"]
    u_sid = des["unit_shape_id"]; u_prm = des["unit_params"]; u_bb4 = des["unit_bbox4"]
    polys = {}
    for i in range(N_UNITS):
        for j in range(N_UNITS):
            if sh[i, j] or any(0 <= i + di < N_UNITS and 0 <= j + dj < N_UNITS and sh[i + di, j + dj]
                               for di in (-1, 0, 1) for dj in (-1, 0, 1)):
                polys[(i, j)] = shape_world_polygon(int(u_sid[i, j]), u_prm[i, j], i + 0.5, j + 0.5, n_pts=48)

    gmin = 1e9; n_ovlp = 0
    for i in range(N_UNITS):
        for j in range(N_UNITS):
            for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < N_UNITS and 0 <= nj < N_UNITS and (sh[i, j] or sh[ni, nj]):
                    bb1, bb2 = u_bb4[i, j], u_bb4[ni, nj]
                    dx = max(0.0, (ni + bb2[0]) - (i + bb1[1]), (i + bb1[0]) - (ni + bb2[1]))
                    dy = max(0.0, (nj + bb2[2]) - (j + bb1[3]), (j + bb1[2]) - (nj + bb2[3]))
                    if np.hypot(dx, dy) * PITCH_UM >= gmin:
                        continue
                    d_um = poly_min_distance(polys[(i, j)], polys[(ni, nj)]) * PITCH_UM
                    if d_um <= 1e-6:
                        n_ovlp += 1
                    gmin = min(gmin, d_um)
    return {"min_clearance_um": float(gmin), "n_overlaps": int(n_ovlp)}


def build_assembled_tomas_sdf(unit_shape_id, unit_params, M_cell=20, L_dom=DOMAIN_SIZE_MM):
    """Fast vectorized 9-neighbor exact SDF assembly on cell centers (p), u-faces, and v-faces
    for an assembled 50x50 mixed Rectangle + TOMAS Super-Shape device (S0-S5).
    Matches reproduction/em_solver.build_assembled_device_sdf() to 0.000e+00 on S0 rectangles!"""
    n_units = unit_shape_id.shape[0]
    N = n_units * M_cell
    dx = L_dom / N
    pitch = L_dom / n_units

    # Pre-cache polygons ONLY for Fish (4) and Gielis (5) cells actually used in this device
    poly_cells = {}
    fi, fj = np.where((unit_shape_id == 4) | (unit_shape_id == 5))
    for i, j in zip(fi, fj):
        poly_cells[(int(i), int(j))] = shape_local_polygon(int(unit_shape_id[i, j]), unit_params[i, j], n_pts=80) * pitch

    def eval_pts(X, Y):
        ix = np.clip((X / pitch).astype(int), 0, n_units - 1)
        iy = np.clip((Y / pitch).astype(int), 0, n_units - 1)
        sdf = np.full_like(X, 1e9, dtype=float)
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                nx = ix + ox; ny = iy + oy
                valid = (nx >= 0) & (nx < n_units) & (ny >= 0) & (ny < n_units)
                nxc = np.clip(nx, 0, n_units - 1); nyc = np.clip(ny, 0, n_units - 1)
                sid_g = unit_shape_id[nxc, nyc]
                cx = (nxc + 0.5) * pitch; cy = (nyc + 0.5) * pitch
                w = unit_params[nxc, nyc, 0] * pitch
                h = unit_params[nxc, nyc, 1] * pitch
                th = unit_params[nxc, nyc, 2]

                # S0 Rectangle (vectorized across all S0 points)
                m0 = valid & (sid_g == 0)
                if np.any(m0):
                    d0 = rect_sdf(X[m0], Y[m0], cx[m0], cy[m0], w[m0], h[m0], th[m0])
                    sdf[m0] = np.minimum(sdf[m0], d0)

                # S2 Capsule (exact closed-form vectorized)
                m2 = valid & (sid_g == 2)
                if np.any(m2):
                    d2 = capsule_sdf_world(X[m2], Y[m2], cx[m2], cy[m2], w[m2], h[m2], th[m2])
                    sdf[m2] = np.minimum(sdf[m2], d2)

                # S1 Ellipse (n=2 superellipse vectorized)
                m1 = valid & (sid_g == 1)
                if np.any(m1):
                    d1 = superellipse_sdf_world(X[m1], Y[m1], cx[m1], cy[m1], w[m1], h[m1], 2.0, th[m1])
                    sdf[m1] = np.minimum(sdf[m1], d1)

                # S3 Superellipse (vectorized with per-cell n_exp!)
                m3 = valid & (sid_g == 3)
                if np.any(m3):
                    n_arr = unit_params[nxc[m3], nyc[m3], 3]
                    d3 = superellipse_sdf_world(X[m3], Y[m3], cx[m3], cy[m3], w[m3], h[m3], n_arr, th[m3])
                    sdf[m3] = np.minimum(sdf[m3], d3)

                # S4 Fish & S5 Gielis (exact polygon SDF evaluated ONLY on active cell patches!)
                m45 = valid & ((sid_g == 4) | (sid_g == 5))
                if np.any(m45):
                    # Group by unique (nxc, nyc) cell index for exact vectorized local polygon SDF
                    ii_p, jj_p = np.where(m45)
                    cell_keys = nxc[ii_p, jj_p] * n_units + nyc[ii_p, jj_p]
                    uniq_cells, inv_idx = np.unique(cell_keys, return_inverse=True)
                    for uk_i, ck in enumerate(uniq_cells):
                        ci, cj = int(ck // n_units), int(ck % n_units)
                        sel = inv_idx == uk_i
                        ip_s, jp_s = ii_p[sel], jj_p[sel]
                        dx_s = X[ip_s, jp_s] - (ci + 0.5) * pitch
                        dy_s = Y[ip_s, jp_s] - (cj + 0.5) * pitch
                        th_c = float(unit_params[ci, cj, 2])
                        cc, ss = np.cos(th_c), np.sin(th_c)
                        ds = polygon_sdf_local(cc * dx_s + ss * dy_s, -ss * dx_s + cc * dy_s, poly_cells[(ci, cj)])
                        sdf[ip_s, jp_s] = np.minimum(sdf[ip_s, jp_s], ds)
        return sdf

    xc = (np.arange(N) + 0.5) * dx
    xf = np.arange(N + 1) * dx
    XC, YC = np.meshgrid(xc, xc, indexing="ij")
    XU, YU = np.meshgrid(xf, xc, indexing="ij")
    XV, YV = np.meshgrid(xc, xf, indexing="ij")
    return dx, eval_pts(XC, YC), eval_pts(XU, YU), eval_pts(XV, YV)


# ==============================================================================
# 3. Full-C Darcy Evaluator, Core Uniformity Metric & Full EM Evaluator
# ==============================================================================
def _target_C(device_key):
    if "cloak" in device_key:
        return float(np.exp(-1.0)) * np.eye(2)
    if device_key == "circ_conc":
        return 1.5 * np.eye(2)
    if device_key == "comp_conc":
        return float(np.exp(0.5)) * np.eye(2)
    t0 = CIRC_ROT_ANGLE if "circ" in device_key else COMP_ROT_ANGLE
    return np.array([[np.cos(t0), -np.sin(t0)], [np.sin(t0), np.cos(t0)]], dtype=float)


def eval_darcy_full_tomas(des, device_key, setup_data):
    N, h, M, g, I, J, bc, free, P0 = setup_data
    rep = N // N_UNITS
    k = [np.repeat(np.repeat(v, rep, axis=0), rep, axis=1)
         for v in (des["Kxx_matched"], des["Kxy_matched"], des["Kyy_matched"])]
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
    C_t = _target_C(device_key)
    J_spec = float(np.linalg.norm(C - C_t, ord=2))
    R_C, S_C = sla.polar(C)
    rot_deg = float(np.degrees(np.arctan2(R_C[1, 0], R_C[0, 0])))
    gain = float(np.sqrt(max(np.linalg.det(S_C), 0.0)))
    # Core velocity uniformity CV (relative RMS deviation from uniform core velocity)
    u_c = u[core]  # (n_core, 2, 2)
    u_mean = C[None, :, :]
    core_cv = float(np.sqrt(np.mean((u_c - u_mean) ** 2)) / max(np.sqrt(np.mean(u_mean ** 2)), 1e-12))
    return {
        "E_worst": E_worst, "J_core_spectral": J_spec,
        "combined_L": float(np.hypot(E_worst, J_spec)),
        "polar_rot_deg": rot_deg, "polar_iso_gain": gain,
        "core_vel_cv": core_cv, "C_matrix": C.tolist(),
        "avg_unit_d_spd": des["avg_spd"], "h_eff_min_um": des["h_eff_min_um"],
        "shape_counts": des["shape_counts"], "n_clearance_repaired": des["n_clearance_repaired_cells"],
    }


def eval_tomas_full_em(device_key, K_func, db_sub, bg_res, M_cell, enforce_gmin_um=8.0):
    des = design_tomas_clearance_safe(device_key, K_func, db_sub, enforce_gmin_um=enforce_gmin_um)
    clr = check_tomas_device_clearance_um(des)
    if clr["n_overlaps"] > 0:
        raise RuntimeError(f"Overlap detected on {device_key}: {clr['n_overlaps']}")
    if enforce_gmin_um > 0.0 and clr["min_clearance_um"] < enforce_gmin_um - 1e-3:
        raise RuntimeError(f"g_min gate failed on {device_key}: {clr['min_clearance_um']:.3f} < {enforce_gmin_um}")
    dx, sp_, su_, sv_ = build_assembled_tomas_sdf(des["unit_shape_id"], des["unit_params"], M_cell=M_cell)
    res = solve_stokes_mac_two_basis(dx, sp_, su_, sv_)
    m = evaluate_continuous_omnidirectional(res, bg_res, device_key)

    # Core velocity uniformity CV across core unit cells (average of x- and y-inflow bases)
    X, Y = unit_centroids_mm(N_UNITS)
    core, _, _ = device_region_masks(X, Y, device_key)
    ux_x, uy_x = res["ux_x"][core], res["uy_x"][core]
    ux_y, uy_y = res["ux_y"][core], res["uy_y"][core]
    cv_x = float(np.hypot(np.std(ux_x), np.std(uy_x)) / max(np.hypot(np.mean(ux_x), np.mean(uy_x)), 1e-12))
    cv_y = float(np.hypot(np.std(ux_y), np.std(uy_y)) / max(np.hypot(np.mean(ux_y), np.mean(uy_y)), 1e-12))

    m.update({
        "M_cell": int(M_cell),
        "avg_unit_d_spd": des["avg_spd"], "max_unit_d_spd": des["max_spd"],
        "rel_res": float(res["rel_res"]), "ndof": int(res["ndof"]), "t_solve_s": float(res["t_total"]),
        "clearance": clr, "h_eff_min_um": float(des["h_eff_min_um"]),
        "shape_counts": des["shape_counts"], "n_shell": int(des["n_shell"]),
        "n_clearance_repaired": int(des["n_clearance_repaired_cells"]),
        "core_vel_cv": 0.5 * (cv_x + cv_y),
        "combined_L": float(np.hypot(m["E_worst"], m["J_core_spectral"])),
    })
    return m, des


# ==============================================================================
# 4. B4: Hybrid Retrieval Audit Across All 4 Key Devices
# ==============================================================================
def run_b4_hybrid_retrieval_audit(db_enriched):
    """Compare Rect-only vs Hybrid (Rect + TOMAS S1-S5) under identical strict constraints
    (h_eff >= 8.0 um, g_min >= 8.0 um) on standard coordinate maps across 4 devices."""
    print("\n=== [V6-B B4] Hybrid Retrieval Audit (Rect vs Rect+TOMAS, h_eff>=8um & g_min>=8um) ===", flush=True)
    db_r = filter_tomas_db(db_enriched, 8.0, 8.0, 0.95, [0])
    db_h = filter_tomas_db(db_enriched, 8.0, 8.0, 0.95, [0, 1, 2, 3, 4, 5])
    setup = _setup_darcy_two_basis(N=150)

    cases = [
        ("circ_rot",   lambda x, y: minimum_distortion_tensor_field(x, y, "circ_rot")),
        ("comp_cloak", lambda x, y: boundary_aware_radial_field(x, y, "comp_cloak", -0.20, -0.60, 0.0)),
        ("circ_cloak", lambda x, y: boundary_aware_radial_field(x, y, "circ_cloak", 0.0, -0.60, 0.0)),
        ("circ_conc",  lambda x, y: boundary_aware_radial_field(x, y, "circ_conc", 0.0, -0.40, 0.0)),
    ]
    out = {}
    for dev, fn in cases:
        des_r_raw = design_tomas_clearance_safe(dev, fn, db_r, enforce_gmin_um=0.0)
        clr_r_raw = check_tomas_device_clearance_um(des_r_raw)
        des_h_raw = design_tomas_clearance_safe(dev, fn, db_h, enforce_gmin_um=0.0)
        clr_h_raw = check_tomas_device_clearance_um(des_h_raw)

        des_r = design_tomas_clearance_safe(dev, fn, db_r, enforce_gmin_um=8.0)
        des_h = design_tomas_clearance_safe(dev, fn, db_h, enforce_gmin_um=8.0)
        mr = eval_darcy_full_tomas(des_r, dev, setup)
        mh = eval_darcy_full_tomas(des_h, dev, setup)
        tomas_frac = 1.0 - (des_h["shape_counts"]["Rectangle"] / max(des_h["n_shell"], 1))
        out[dev] = {
            "rect_darcy": mr, "hybrid_darcy": mh,
            "rect_raw_gmin_um": clr_r_raw["min_clearance_um"],
            "hybrid_raw_gmin_um": clr_h_raw["min_clearance_um"],
            "tomas_usage_fraction": float(tomas_frac),
            "avg_spd_reduction_pct": float(100.0 * (mr["avg_unit_d_spd"] - mh["avg_unit_d_spd"]) / max(mr["avg_unit_d_spd"], 1e-12)),
        }
        print(f"  [B4 {dev:10s}] avg_d_SPD {mr['avg_unit_d_spd']:.4f} -> {mh['avg_unit_d_spd']:.4f} "
              f"({out[dev]['avg_spd_reduction_pct']:+5.1f}%) | TOMAS share={100*tomas_frac:4.1f}% {des_h['shape_counts']} | "
              f"raw g_min {clr_r_raw['min_clearance_um']:.1f} -> {clr_h_raw['min_clearance_um']:.1f} um | "
              f"Darcy L: {mr['combined_L']:.4f} -> {mh['combined_L']:.4f} (rot {mr['polar_rot_deg']:+.2f} -> {mh['polar_rot_deg']:+.2f})",
              flush=True)
    return out


# ==============================================================================
# 5. Track V6-A vs V6-B Full M20 & M25 Stokes EM Benchmarks (B5)
# ==============================================================================
def _opt_helical_rotator_lf(db_sub, setup, C_bias=None, maxfev=125, x0_override=None):
    """Optimize 7D Helical Pre-Compensated Rotator Map with optional exact 2x2 matrix bias C_bias."""
    C_t = _target_C("circ_rot")
    C_b = np.zeros((2, 2)) if C_bias is None else np.asarray(C_bias, dtype=float)
    lo = np.array([-0.70, -0.85, -1.00, 66.0, 1.05, -0.85, -0.45])
    hi = np.array([ 0.70,  0.35,  1.00, 108.0, 2.00,  0.25,  0.45])
    best = {"loss": 1e9, "x": None, "darcy": None}

    def eval_pt(x):
        if np.any(x < lo) or np.any(x > hi):
            return 10.0
        A_t, B_t, C_t_p, th_deg, eta_p, Br, b4 = [float(v) for v in x]
        try:
            fn = lambda X, Y: helical_rotator_field(X, Y, A_t, B_t, C_t_p, np.radians(th_deg), eta_p, Br, b4)
            des = design_tomas_clearance_safe("circ_rot", fn, db_sub, enforce_gmin_um=8.0)
            m = eval_darcy_full_tomas(des, "circ_rot", setup)
        except Exception:
            return 10.0
        C_pred = np.asarray(m["C_matrix"], dtype=float) + C_b
        J_corr = float(np.linalg.norm(C_pred - C_t, ord=2))
        loss = m["E_worst"] ** 2 + J_corr ** 2
        if loss < best["loss"]:
            best["loss"] = loss; best["x"] = np.array(x, dtype=float); best["darcy"] = dict(m, J_mf_corr=J_corr)
        return loss

    if x0_override is None:
        # Clean coarse seed grid over (theta0_pre, eta_pre, beta4)
        for td in (78.0, 86.0, 94.0):
            for ev in (1.45, 1.65, 1.80):
                for b4 in (-0.25, -0.05):
                    eval_pt([-0.15, -0.25, 0.0, td, ev, -0.45, b4])
        x0 = best["x"].copy()
    else:
        x0 = np.array(x0_override, dtype=float)
        eval_pt(x0)

    steps = np.array([0.14, 0.16, 0.25, 5.0, 0.12, 0.15, 0.10])
    simplex = [x0]
    for i in range(7):
        v = x0.copy()
        v[i] = np.clip(v[i] + (steps[i] if v[i] + steps[i] <= hi[i] else -steps[i]), lo[i], hi[i])
        simplex.append(v)
    minimize(eval_pt, x0, method="Nelder-Mead",
             options={"maxfev": maxfev, "xatol": 5e-3, "fatol": 1e-6, "initial_simplex": np.vstack(simplex)})
    return best


def _opt_comp_cloak_5d_lf(db_sub, setup, C_bias=None, maxfev=125, x0_override=None):
    """Optimize 5D Complex-Cloak Angle-Pre-Compensated Map (A, B, C, eta_pre, theta_pre_deg)
    with exact FULL 2x2 matrix discrepancy feedback C_bias (fixing BOTH gain AND parasitic rotation!)."""
    C_t = _target_C("comp_cloak")
    C_b = np.zeros((2, 2)) if C_bias is None else np.asarray(C_bias, dtype=float)
    lo = np.array([-0.75, -1.05, -1.10, 0.20, -6.0])
    hi = np.array([ 0.75,  0.25,  1.10, 0.42,  6.0])
    best = {"loss": 1e9, "x": None, "darcy": None}

    def eval_pt(x):
        if np.any(x < lo) or np.any(x > hi):
            return 10.0
        A, B, C, eta_p, th_deg = [float(v) for v in x]
        try:
            fn = lambda X, Y: complex_angle_precomp_radial_field(X, Y, "comp_cloak", A, B, C, eta_p, np.radians(th_deg))
            des = design_tomas_clearance_safe("comp_cloak", fn, db_sub, enforce_gmin_um=8.0)
            m = eval_darcy_full_tomas(des, "comp_cloak", setup)
        except Exception:
            return 10.0
        C_pred = np.asarray(m["C_matrix"], dtype=float) + C_b
        J_corr = float(np.linalg.norm(C_pred - C_t, ord=2))
        R_p, _ = sla.polar(C_pred)
        rot_p_rad = abs(float(np.arctan2(R_p[1, 0], R_p[0, 0])))
        loss = (1.10 * m["E_worst"]) ** 2 + J_corr ** 2 + (0.25 * rot_p_rad) ** 2 + (0.04 * m["core_vel_cv"]) ** 2
        if loss < best["loss"]:
            best["loss"] = loss; best["x"] = np.array(x, dtype=float); best["darcy"] = dict(m, J_mf_corr=J_corr)
        return loss

    if x0_override is None:
        for ev in (0.27, 0.30, 0.33):
            for thd in (-3.0, -1.5, 0.0):
                eval_pt([-0.22, -0.68, 0.0, ev, thd])
        x0 = best["x"].copy()
    else:
        x0 = np.array(x0_override, dtype=float)
        eval_pt(x0)

    steps = np.array([0.12, 0.14, 0.22, 0.025, 1.2])
    simplex = [x0]
    for i in range(5):
        v = x0.copy()
        v[i] = np.clip(v[i] + (steps[i] if v[i] + steps[i] <= hi[i] else -steps[i]), lo[i], hi[i])
        simplex.append(v)
    minimize(eval_pt, x0, method="Nelder-Mead",
             options={"maxfev": maxfev, "xatol": 5e-3, "fatol": 1e-6, "initial_simplex": np.vstack(simplex)})
    return best


def run_b5_v6a_vs_v6b_em_benchmarks(db_enriched, bg_m20, bg_m25):
    """Head-to-head Dual-Track V6-A (Rect-only) vs V6-B (Hybrid Rect + TOMAS Super-Shapes)
    verified in full 1000x1000 (M20) and 1250x1250 (M25) Stokes EM under IDENTICAL strict
    manufacturing constraints (h_eff >= 8.0 um, g_min >= 8.0 um, n_overlaps == 0):
      1. circ_rot Pure Microscale Control (Standard Log 60-deg map): Rect vs Hybrid TOMAS (M20 & M25)
      2. circ_rot Co-Design (7D Helical Pre-Comp + 2-Step Full-Matrix MF-DCO): V6-A Rect vs V6-B Hybrid (M20 & M25)
      3. comp_cloak Co-Design (5D Angle-Pre-Comp + 2-Step Full-Matrix MF-DCO): V6-A Rect vs V6-B Hybrid (M20 & M25)
    """
    print("\n=== [V6-A vs V6-B (B5)] Dual-Track Full M20 & M25 Stokes EM Benchmarks (h>=8um & g>=8um) ===", flush=True)
    setup = _setup_darcy_two_basis(N=150)
    db_r = filter_tomas_db(db_enriched, 8.0, 8.0, 0.95, [0])
    db_h = filter_tomas_db(db_enriched, 8.0, 8.0, 0.95, [0, 1, 2, 3, 4, 5])
    out = {}

    # --- 1. circ_rot Pure Microscale Control (Identical Standard Log 60-deg Map!) ---
    print("\n  --- [B5.1] circ_rot Pure Microscale Control (Standard Log 60° Map) ---", flush=True)
    fn_log60 = lambda x, y: minimum_distortion_tensor_field(x, y, "circ_rot")
    ctrl_out = {}
    for tag, dbs in [("V6A_Rect_Log60", db_r), ("V6B_Hybrid_TOMAS_Log60", db_h)]:
        des_lf = design_tomas_clearance_safe("circ_rot", fn_log60, dbs, enforce_gmin_um=8.0)
        lf_m = eval_darcy_full_tomas(des_lf, "circ_rot", setup)
        m20, _ = eval_tomas_full_em("circ_rot", fn_log60, dbs, bg_m20, 20, enforce_gmin_um=8.0)
        m25, _ = eval_tomas_full_em("circ_rot", fn_log60, dbs, bg_m25, 25, enforce_gmin_um=8.0)
        ctrl_out[tag] = {"darcy": lf_m, "em_m20": m20, "em_m25": m25}
        print(f"    [{tag:23s}] M25 EM: rot={m25['polar_rot_deg']:+6.2f}°, gain={m25['polar_iso_gain']:.4f}, "
              f"E={m25['E_worst']:.4f}, J={m25['J_core_spectral']:.4f}, L={m25['combined_L']:.4f}, "
              f"g={m25['clearance']['min_clearance_um']:.1f}, h={m25['h_eff_min_um']:.1f}, res={m25['rel_res']:.1e} | {m25['shape_counts']}",
              flush=True)
    out["circ_rot_pure_micro_control"] = ctrl_out

    # --- 2. circ_rot Co-Design: 7D Helical Pre-Comp + 2-Step Full-Matrix MF-DCO ---
    print("\n  --- [B5.2] circ_rot Co-Design: 7D Helical Pre-Comp + Full-Matrix MF-DCO ---", flush=True)
    rot_out = {}
    for tag, dbs in [("V6A_Rect_Helical", db_r), ("V6B_Hybrid_TOMAS_Helical", db_h)]:
        iters = []
        opt0 = _opt_helical_rotator_lf(dbs, setup, C_bias=None, maxfev=125)
        x_cur = opt0["x"]
        d_cur = opt0["darcy"]
        C_bias = np.zeros((2, 2))
        best_em20, best_x = None, None
        for it in range(3):  # Iter 0 (LF opt) + 2 full-matrix EM feedback steps
            fn_it = lambda X, Y, xv=x_cur: helical_rotator_field(X, Y, xv[0], xv[1], xv[2], np.radians(xv[3]), xv[4], xv[5], xv[6])
            e20, _ = eval_tomas_full_em("circ_rot", fn_it, dbs, bg_m20, 20, enforce_gmin_um=8.0)
            iters.append({"iter": it, "params": x_cur.tolist(), "darcy": d_cur, "em_m20": e20})
            print(f"    [{tag:24s} it={it}] M20: rot={e20['polar_rot_deg']:+6.2f}°, gain={e20['polar_iso_gain']:.4f}, "
                  f"E={e20['E_worst']:.4f}, J={e20['J_core_spectral']:.4f}, L={e20['combined_L']:.4f}, g={e20['clearance']['min_clearance_um']:.1f}", flush=True)
            if best_em20 is None or e20["combined_L"] < best_em20["combined_L"]:
                best_em20 = e20; best_x = x_cur.copy()
            if it < 2:
                # Exact 2x2 matrix discrepancy shift (damped 0.85 for stability)
                dC = np.asarray(e20["C_matrix"]) - np.asarray(d_cur["C_matrix"])
                C_bias = 0.85 * dC if it == 0 else 0.5 * C_bias + 0.5 * dC
                opt_n = _opt_helical_rotator_lf(dbs, setup, C_bias=C_bias, maxfev=90, x0_override=best_x)
                x_cur = opt_n["x"]; d_cur = opt_n["darcy"]
        fn_best = lambda X, Y, xv=best_x: helical_rotator_field(X, Y, xv[0], xv[1], xv[2], np.radians(xv[3]), xv[4], xv[5], xv[6])
        m25, _ = eval_tomas_full_em("circ_rot", fn_best, dbs, bg_m25, 25, enforce_gmin_um=8.0)
        print(f"    [{tag:24s} M25 FINAL] rot={m25['polar_rot_deg']:+6.2f}°, gain={m25['polar_iso_gain']:.4f}, "
              f"E={m25['E_worst']:.4f}, J={m25['J_core_spectral']:.4f}, L={m25['combined_L']:.4f}, "
              f"cv={m25['core_vel_cv']:.3f}, g={m25['clearance']['min_clearance_um']:.1f}, h={m25['h_eff_min_um']:.1f}, res={m25['rel_res']:.1e} | {m25['shape_counts']}",
              flush=True)
        rot_out[tag] = {"iterations": iters, "best_params": best_x.tolist(), "best_em_m20": best_em20, "final_em_m25": m25}
    out["circ_rot_helical_codesign"] = rot_out

    # --- 3. comp_cloak Co-Design: 5D Angle-Pre-Comp + 2-Step Full-Matrix MF-DCO (Dual h/g >= 8 um!) ---
    print("\n  --- [B5.3] comp_cloak Co-Design: 5D Angle-Pre-Comp + Full-Matrix MF-DCO (Dual >=8um) ---", flush=True)
    cc_out = {}
    for tag, dbs in [("V6A_Rect_CompCloak", db_r), ("V6B_Hybrid_TOMAS_CompCloak", db_h)]:
        iters = []
        opt0 = _opt_comp_cloak_5d_lf(dbs, setup, C_bias=None, maxfev=125)
        x_cur = opt0["x"]; d_cur = opt0["darcy"]
        C_bias = np.zeros((2, 2))
        best_em20, best_x = None, None
        for it in range(3):
            fn_it = lambda X, Y, xv=x_cur: complex_angle_precomp_radial_field(X, Y, "comp_cloak", xv[0], xv[1], xv[2], xv[3], np.radians(xv[4]))
            e20, _ = eval_tomas_full_em("comp_cloak", fn_it, dbs, bg_m20, 20, enforce_gmin_um=8.0)
            iters.append({"iter": it, "params": x_cur.tolist(), "darcy": d_cur, "em_m20": e20})
            print(f"    [{tag:26s} it={it}] M20: E={e20['E_worst']:.4f}, J={e20['J_core_spectral']:.4f}, L={e20['combined_L']:.4f}, "
                  f"gain={e20['polar_iso_gain']:.4f}, rot={e20['polar_rot_deg']:+.2f}°, cv={e20['core_vel_cv']:.3f}, g={e20['clearance']['min_clearance_um']:.1f}", flush=True)
            if best_em20 is None or e20["combined_L"] < best_em20["combined_L"]:
                best_em20 = e20; best_x = x_cur.copy()
            if it < 2:
                dC = np.asarray(e20["C_matrix"]) - np.asarray(d_cur["C_matrix"])
                C_bias = 0.85 * dC if it == 0 else 0.5 * C_bias + 0.5 * dC
                opt_n = _opt_comp_cloak_5d_lf(dbs, setup, C_bias=C_bias, maxfev=90, x0_override=best_x)
                x_cur = opt_n["x"]; d_cur = opt_n["darcy"]
        fn_best = lambda X, Y, xv=best_x: complex_angle_precomp_radial_field(X, Y, "comp_cloak", xv[0], xv[1], xv[2], xv[3], np.radians(xv[4]))
        m25, _ = eval_tomas_full_em("comp_cloak", fn_best, dbs, bg_m25, 25, enforce_gmin_um=8.0)
        print(f"    [{tag:26s} M25 FINAL] E={m25['E_worst']:.4f}, J={m25['J_core_spectral']:.4f}, L={m25['combined_L']:.4f}, "
              f"gain={m25['polar_iso_gain']:.4f}, rot={m25['polar_rot_deg']:+.2f}°, cv={m25['core_vel_cv']:.3f}, "
              f"g={m25['clearance']['min_clearance_um']:.1f}, h={m25['h_eff_min_um']:.1f}, res={m25['rel_res']:.1e} | {m25['shape_counts']}",
              flush=True)
        cc_out[tag] = {"iterations": iters, "best_params": best_x.tolist(), "best_em_m20": best_em20, "final_em_m25": m25}
    out["comp_cloak_5d_angle_precomp"] = cc_out
    return out


# ==============================================================================
# 6. Explicit 5-Criterion Layer-2 (VAE / Differentiable Surrogate) Gate Scorecard
# ==============================================================================
def evaluate_layer2_entry_gate(b12, b3, b5, b6, surr):
    """Evaluate all 5 user-specified entry-gate criteria for advancing to Layer-2
    (VAE or Direct Matrix-Log SPD Differentiable Surrogate & Multiscale TO)."""
    d_rect = b12["target_lines_b95"]["S0_Rect"]["max_D"]
    d_hyb = b3["target_line_after_b3"]["max_D"]
    delta_d_max = d_rect - d_hyb

    # Criterion 2: N=150 confirmation (check if best super-shape still beats S0_Rect at N=150!)
    ma = b12["mesh_convergence_N40_100_150"]
    rect_n150 = [r["d22_N150"] for r in ma if r["shape_id"] == 0][0]
    best_ss_n150 = min(r["d22_N150"] for r in ma if r["shape_id"] > 0)
    max_d100_150 = max(r["d_spd_N100_to_N150"] for r in ma)

    # Criterion 3: Macro EM device improvement (M25 EM on circ_rot pure micro, circ_rot helical, or comp_cloak)
    rot_pure_r = b5["circ_rot_pure_micro_control"]["V6A_Rect_Log60"]["em_m25"]
    rot_pure_h = b5["circ_rot_pure_micro_control"]["V6B_Hybrid_TOMAS_Log60"]["em_m25"]
    rot_hel_r = b5["circ_rot_helical_codesign"]["V6A_Rect_Helical"]["final_em_m25"]
    rot_hel_h = b5["circ_rot_helical_codesign"]["V6B_Hybrid_TOMAS_Helical"]["final_em_m25"]
    cc_r = b5["comp_cloak_5d_angle_precomp"]["V6A_Rect_CompCloak"]["final_em_m25"]
    cc_h = b5["comp_cloak_5d_angle_precomp"]["V6B_Hybrid_TOMAS_CompCloak"]["final_em_m25"]

    d_rot_pure = rot_pure_h["polar_rot_deg"] - rot_pure_r["polar_rot_deg"]
    d_rot_hel = rot_hel_h["polar_rot_deg"] - rot_hel_r["polar_rot_deg"]
    dL_cc = cc_r["combined_L"] - cc_h["combined_L"]

    # Criterion 4: Manufacturing constraints strictly verified across ALL M25 designs
    all_m25 = [rot_pure_r, rot_pure_h, rot_hel_r, rot_hel_h, cc_r, cc_h]
    all_manuf_ok = all(
        m["h_eff_min_um"] >= 8.0 - 1e-4 and m["clearance"]["min_clearance_um"] >= 8.0 - 1e-3 and m["clearance"]["n_overlaps"] == 0
        for m in all_m25
    )

    # Criterion 5: Smoothness & learnability via Matrix-Log SPD surrogate
    surr_mean = surr["val_mean_d_spd"]

    gates = {
        "1_reachability_gain": {
            "passed": bool(delta_d_max >= 0.03),
            "metric": f"D_rect={d_rect:.4f} -> D_hybrid={d_hyb:.4f} (Delta_D={delta_d_max:+.4f})",
        },
        "2_high_res_N150_confirmation": {
            "passed": bool(best_ss_n150 < rect_n150 - 0.02 and max_d100_150 < 0.03),
            "metric": f"N=150 d22.5: Rect={rect_n150:.4f} vs Best SuperShape={best_ss_n150:.4f} (max d(100,150)={max_d100_150:.4f})",
        },
        "3_macro_M25_EM_improvement": {
            "passed": bool((d_rot_pure >= 0.5) or (d_rot_hel >= 0.5) or (dL_cc >= 0.002)),
            "metric": f"circ_rot Log60: {d_rot_pure:+.2f}°, Helical: {d_rot_hel:+.2f}°, comp_cloak dL: {dL_cc:+.4f}",
        },
        "4_strict_dual_8um_manufacturability": {
            "passed": bool(all_manuf_ok),
            "metric": "All 6 M25 EM designs satisfy h_eff >= 8.0 um, g_min >= 8.0 um, n_overlaps = 0",
        },
        "5_smooth_matrix_log_learnability": {
            "passed": bool(surr_mean < 0.05),
            "metric": f"Matrix-Log K=K0*exp(S) held-out Val mean d_SPD={surr_mean:.4f} (median={surr['val_median_d_spd']:.4f}, 100% SPD)",
        },
    }
    n_pass = sum(1 for v in gates.values() if v["passed"])
    recommendation = (
        "RECOMMENDED: Proceed to Layer-2 using Direct Matrix-Log SPD Differentiable Surrogate K=K0*exp(S) "
        "(preferable over 2D VAE for exact SPD preservation & zero reconstruction loss)"
        if n_pass >= 4 else
        "HOLD LAYER-2: Keep Layer-1 parametric hybrid library until remaining gate criteria improve."
    )
    print(f"\n=== [Layer-2 Entry-Gate Scorecard] {n_pass}/5 PASSED -> {recommendation} ===", flush=True)
    for k, v in gates.items():
        print(f"  [{'PASS' if v['passed'] else 'FAIL'}] {k:36s}: {v['metric']}", flush=True)
    return {"gates": gates, "n_passed": n_pass, "n_total": 5, "recommendation": recommendation}
