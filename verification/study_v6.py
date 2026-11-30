"""V6 High-Dimensional Bayesian Optimization (ARD-GP TuRBO) & Multi-Fidelity Co-Kriging
(MF-TuRBO) Macro Co-Design Suite:
  - Self-contained ARD-GP surrogate & TuRBO-m (m=1, 3) engine (sklearn/scipy, zero external
    gpytorch/botorch dependency) with lengthscale-scaled trust regions L_i ~ lambda_i,
    Sobol/LHS sampling, Thompson Sampling + LCB selection, and normalized ARD sensitivity.
  - Multi-Output Co-Kriging Discrepancy GP (MF-TuRBO) modeling ALL FIVE Darcy-to-EM
    discrepancies (delta_E, delta_C_xx, delta_C_xy, delta_C_yx, delta_C_yy) simultaneously.
  - Exact analytical V6 coordinate maps (ALL verified via Cartesian FD inverse-Jacobian
    self-test < 1e-6 and global continuous invertibility gates):
      1. 7D Helical Concentrator-Rotator Pre-Compensation Map (circ_rot, strict det=1)
      2. 10D Azimuthal-Harmonic Complex Radial Map (comp_cloak & comp_conc, strict det=1)
      3. 8D Extended Circular Radial Testbed (V6.2 optimizer ablation)
  - Local Pairwise-Clearance-Aware SPD Matching guaranteeing h_min >= 8.0 um, g_min >= 8.0 um,
    and n_overlaps == 0 consistently in BOTH Darcy LF and M20/M25 Stokes EM!
  - Macro Experiments:
      V6.2: 8D Optimizer Ablation (Nelder-Mead vs TuRBO-1 vs TuRBO-3, 3 seeds, 100 evals) + ARD spectrum
      V6.3: Breaking the 60-deg Circular Rotator Ceiling (7D Helical Map + V3 vs V6 Multi-Topo DB +
            MF-TuRBO, verified in 1000x1000 M20 and 1250x1250 M25 Stokes EM)
      V6.4: Complex-Shape 10D Azimuthal-Harmonic MF-TuRBO (comp_cloak & comp_conc, strict
            h_min >= 8.0 um & g_min >= 8.0 um, verified in M20 & M25 Stokes EM)
      V6.5: Multi-Output Co-Kriging MF-TuRBO vs V5.3 Scalar-Bias MF-DCO on circ_cloak & circ_conc
            under h_min >= 8.0 um & g_min >= 8.0 um, verified in M25 Stokes EM.
"""

import warnings
import time
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize
from scipy.stats.qmc import Sobol, LatinHypercube
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.exceptions import ConvergenceWarning

from reproduction.geometry import (
    DOMAIN_SIZE_MM, N_UNITS, BG_PILLAR_N, CIRC_R1, CIRC_R2,
    CIRC_ROT_ANGLE, COMP_ROT_ANGLE,
    unit_centroids_mm, get_device_boundaries, device_region_masks,
)
from reproduction.transforms import rotate_polar_tensor

from .study_microscale import spd_distance_2x2
from .study_v2 import solve_stokes_mac_two_basis, evaluate_continuous_omnidirectional
from .study_v3 import _setup_darcy_two_basis, _rect_poly_distance
from .study_v4 import (
    _radial_eta_default,
    _fd_tensor_from_inverse_map,
    continuous_min_fr_boundary_aware,
    boundary_aware_radial_field,
)
from .study_v6_micro import (
    PITCH_UM,
    _spd_log_embed_3d,
    filter_multitopo_db,
    design_multitopo_device_spd,
    build_assembled_multitopo_sdf,
    check_multitopo_device_clearance_um,
)

D_CIRC = float(np.log(CIRC_R2 / CIRC_R1))


# ==============================================================================
# 1. Exact V6 Coordinate Maps + Continuous Invertibility + FD Jacobian Self-Test
# ==============================================================================
def helical_rotator_field(X, Y, A_th=0.0, B_th=0.0, C_th=0.0, theta0_pre=CIRC_ROT_ANGLE,
                          eta_pre=1.0, B_r=0.0, beta4=0.0, gate=0.08):
    """7D exact det(K*/K0)=1 helical concentrator-rotator pre-compensation coordinate map:
        ln r(r', th') = ln r' + ln(eta_pre) * (1 - int_0^s P_r(u) du),
            P_r(s) = 1 + B_r*(6s^2 - 6s + 1)
        th(r', th')   = th'   - theta0_pre  * (1 - int_0^s Q(u) du) + beta4 * s*(1 - s)*sin(4*th'),
            Q(s)   = 1 + A_th*(2s - 1) + B_th*(6s^2 - 6s + 1) + C_th*s*(1 - s)*(2s - 1)
    Exact continuous boundary conditions:
        r(R2, th') = R2,              th(R2, th') = th'            (zero external scattering)
        r(R1, th') = eta_pre * R1,    th(R1, th') = th' - theta0_pre
    Simultaneously pre-compensates finite-lattice rotational shortfall (theta0_pre > 60 deg)
    and lattice-clipping amplitude attenuation (eta_pre > 1.0) while preserving det(K*/K0) = 1!
    """
    d1_min = 1.0 - abs(beta4)
    if d1_min <= gate:
        raise ValueError(f"Helical rotator D1 min={d1_min:.4f} <= {gate}")
    alpha = float(np.log(eta_pre))
    # Analytical extrema of P_r(s) = 1 + B_r*(6s^2 - 6s + 1) on [0, 1] are at s in {0, 0.5, 1}
    fr_min = min(1.0 - (alpha / D_CIRC) * (1.0 + B_r), 1.0 - (alpha / D_CIRC) * (1.0 - 0.5 * B_r))
    if fr_min <= gate:
        raise ValueError(f"Helical rotator f_r min={fr_min:.4f} <= {gate}")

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


def continuous_min_jac_helical_rotator(eta_pre, B_r, beta4):
    alpha = float(np.log(eta_pre))
    fr_min = min(1.0 - (alpha / D_CIRC) * (1.0 + B_r), 1.0 - (alpha / D_CIRC) * (1.0 - 0.5 * B_r))
    d1_min = 1.0 - abs(beta4)
    return float(min(fr_min, d1_min))


_AZ_GRID_CACHE = {}


def _get_az_check_grid(device_key):
    if device_key not in _AZ_GRID_CACHE:
        r1_fn, r2_fn, _, _ = get_device_boundaries(device_key)
        s_g = np.linspace(0.0, 1.0, 65)[:, None]
        th_g = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)[None, :]
        D_g = np.log(r2_fn(th_g) / r1_fn(th_g))
        cos_m = [np.cos(m * th_g) for m in (1, 2, 3)]
        sin_m = [np.sin(m * th_g) for m in (1, 2, 3)]
        _AZ_GRID_CACHE[device_key] = (s_g, D_g, cos_m, sin_m)
    return _AZ_GRID_CACHE[device_key]


def continuous_min_fr_azimuthal_harmonic(device_key, A, B, C, eta_pre, a1=0.0, b1=0.0,
                                         a2=0.0, b2=0.0, a3=0.0, b3=0.0):
    """Dense continuous global minimum check of f_r(s, th') over 65 x 256 (s, th') grid."""
    s_g, D_g, cos_m, sin_m = _get_az_check_grid(device_key)
    alpha = float(np.log(eta_pre))
    P = 1.0 + A * (2.0 * s_g - 1.0) + B * (6.0 * s_g * s_g - 6.0 * s_g + 1.0) + C * s_g * (1.0 - s_g) * (2.0 * s_g - 1.0)
    H = (a1 * cos_m[0] + b1 * sin_m[0]
         + a2 * cos_m[1] + b2 * sin_m[1]
         + a3 * cos_m[2] + b3 * sin_m[2])
    fr = 1.0 + (-alpha * P + (1.0 - 2.0 * s_g) * H) / D_g
    return float(np.min(fr))


def azimuthal_harmonic_radial_field(X, Y, device_key, A=0.0, B=0.0, C=0.0, eta_pre=None,
                                    a1=0.0, b1=0.0, a2=0.0, b2=0.0, a3=0.0, b3=0.0, f_r_min_gate=0.08):
    """10D exact det(K*/K0)=1 boundary-preserving azimuthal-harmonic radial map for complex shapes:
        ln r(r', th') = ln r' + ln(eta_pre) * (1 - int_0^s P(u) du) + s*(1 - s) * H(th'),
        H(th') = sum_{m=1}^3 [a_m cos(m*th') + b_m sin(m*th')],   theta = th'.
    Exact boundary conditions on arbitrary star-shaped R1(th'), R2(th'):
        r(R1(th'), th') = eta_pre * R1(th'),   r(R2(th'), th') = R2(th').
    Breaks directional asymmetry in 3-lobe complex shells to cancel parasitic rotation & dipole leakage!
    """
    if eta_pre is None:
        eta_pre = _radial_eta_default(device_key)
    fr_min = continuous_min_fr_azimuthal_harmonic(device_key, A, B, C, eta_pre, a1, b1, a2, b2, a3, b3)
    if fr_min <= f_r_min_gate:
        raise ValueError(f"10D azimuthal-harmonic map continuous min(f_r)={fr_min:.4f} <= {f_r_min_gate}")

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
        H = (a1 * np.cos(ths) + b1 * np.sin(ths)
             + a2 * np.cos(2.0 * ths) + b2 * np.sin(2.0 * ths)
             + a3 * np.cos(3.0 * ths) + b3 * np.sin(3.0 * ths))
        dH = (-a1 * np.sin(ths) + b1 * np.cos(ths)
              - 2.0 * a2 * np.sin(2.0 * ths) + 2.0 * b2 * np.cos(2.0 * ths)
              - 3.0 * a3 * np.sin(3.0 * ths) + 3.0 * b3 * np.cos(3.0 * ths))
        dPhi_ds = -alpha * P + (1.0 - 2.0 * s) * H
        f_r = 1.0 + dPhi_ds / D
        if np.any(f_r <= f_r_min_gate):
            raise ValueError(f"10D discrete min(f_r)={f_r.min():.4f} <= {f_r_min_gate}")
        gamma = dR1s / R1s + s * dD
        g_th = -dPhi_ds * (gamma / D) + s * (1.0 - s) * dH
        k11 = (1.0 + g_th * g_th) / f_r
        k12 = -g_th
        k22 = f_r
        Kxx[shell], Kxy[shell], Kyy[shell] = rotate_polar_tensor(k11, k12, k22, ths)
    return Kxx, Kxy, Kyy


def continuous_min_fr_extended_8d(device_key, A, B, C, eta_pre, beta4c=0.0):
    """Exact global min check of f_r on circular shell with 4th-harmonic cos(4*th') term."""
    s_g = np.linspace(0.0, 1.0, 129)
    alpha = float(np.log(eta_pre))
    P = 1.0 + A * (2.0 * s_g - 1.0) + B * (6.0 * s_g * s_g - 6.0 * s_g + 1.0) + C * s_g * (1.0 - s_g) * (2.0 * s_g - 1.0)
    # Worst cos(4*th') is +-1
    fr_lo = 1.0 - (alpha / D_CIRC) * P - abs(beta4c) * np.abs(1.0 - 2.0 * s_g) / D_CIRC
    return float(np.min(fr_lo))


def extended_8d_radial_field(X, Y, device_key, A=0.0, B=0.0, C=0.0, eta_pre=None,
                             beta4c=0.0, d_in=0.0, d_out=0.0, s_split=0.22, f_r_min_gate=0.08):
    """8D circular radial testbed for V6.2 high-dimensional optimizer ablation:
        (A, B, C, eta_pre, beta4c, d_in, d_out, s_split)
    Combines exact continuous boundary-aware radial map + 4th-harmonic lattice modulation
    + active inner/outer rim anisotropy scaling (d_in, d_out) with adaptive rim width s_split
    while strictly preserving det(K*/K0) = 1 everywhere!
    """
    if eta_pre is None:
        eta_pre = _radial_eta_default(device_key)
    fr_min = continuous_min_fr_extended_8d(device_key, A, B, C, eta_pre, beta4c)
    if fr_min <= f_r_min_gate:
        raise ValueError(f"8D radial map min(f_r)={fr_min:.4f} <= {f_r_min_gate}")
    alpha = float(np.log(eta_pre))
    X = np.asarray(X, dtype=float); Y = np.asarray(Y, dtype=float)
    R = np.hypot(X, Y); TH = np.arctan2(Y, X)
    shell = (R > CIRC_R1) & (R < CIRC_R2)
    Kxx = np.ones_like(X); Kxy = np.zeros_like(X); Kyy = np.ones_like(X)
    if np.any(shell):
        rs, ths = R[shell], TH[shell]
        s = np.log(rs / CIRC_R1) / D_CIRC
        P = 1.0 + A * (2.0 * s - 1.0) + B * (6.0 * s * s - 6.0 * s + 1.0) + C * s * (1.0 - s) * (2.0 * s - 1.0)
        f_r = 1.0 - (alpha / D_CIRC) * P + (beta4c / D_CIRC) * (1.0 - 2.0 * s) * np.cos(4.0 * ths)
        g_th = -4.0 * beta4c * s * (1.0 - s) * np.sin(4.0 * ths)
        k11 = (1.0 + g_th * g_th) / f_r
        k12 = -g_th
        k22 = f_r
        # Apply det-preserving rim anisotropy boost on s < s_split and s > 1 - s_split
        if abs(d_in) > 1e-12 or abs(d_out) > 1e-12:
            # Diagonalize 2x2 polar tensor, scale log-anisotropy xi -> xi*(1 + d_rim), preserve det=1
            tr = k11 + k22
            diff = k11 - k22
            rad = np.hypot(diff, 2.0 * k12)
            l1 = np.maximum(0.5 * (tr + rad), 1e-12)
            l2 = np.maximum(0.5 * (tr - rad), 1e-12)
            xi = 0.5 * np.log(l1 / l2)
            psi = 0.5 * np.arctan2(2.0 * k12, diff)
            scale = np.ones_like(s)
            scale = np.where(s < s_split, 1.0 + d_in, scale)
            scale = np.where(s > 1.0 - s_split, 1.0 + d_out, scale)
            xi_new = xi * scale
            nl1 = np.exp(xi_new); nl2 = np.exp(-xi_new)
            c, sn = np.cos(psi), np.sin(psi)
            k11 = nl1 * c * c + nl2 * sn * sn
            k12 = (nl1 - nl2) * c * sn
            k22 = nl1 * sn * sn + nl2 * c * c
        Kxx[shell], Kxy[shell], Kyy[shell] = rotate_polar_tensor(k11, k12, k22, ths)
    return Kxx, Kxy, Kyy


def verify_v6_coordinate_maps_fd():
    """Verify ALL new V6 continuous coordinate maps against direct Cartesian finite-difference
    inverse Jacobians. Raises AssertionError if any map exceeds 1e-6 relative Frobenius or SPD error.
    """
    results = []

    def check_case(name, inv_map_xy, tensor_fn, test_pts):
        max_rel, max_spd = 0.0, 0.0
        for (x0, y0) in test_pts:
            K_fd = _fd_tensor_from_inverse_map(inv_map_xy, x0, y0)
            kxx, kxy, kyy = tensor_fn(np.array([x0]), np.array([y0]))
            K_an = np.array([[kxx[0], kxy[0]], [kxy[0], kyy[0]]], dtype=float)
            rel = float(np.linalg.norm(K_an - K_fd, "fro") / np.linalg.norm(K_fd, "fro"))
            ds = float(spd_distance_2x2(K_an[0, 0], K_an[0, 1], K_an[1, 1], K_fd[0, 0], K_fd[0, 1], K_fd[1, 1]))
            max_rel = max(max_rel, rel)
            max_spd = max(max_spd, ds)
        if max_rel > 1e-6 or max_spd > 1e-6:
            raise AssertionError(f"V6 FD Jacobian check FAILED for {name}: rel_frob={max_rel:.3e}, spd={max_spd:.3e}")
        results.append({"map": name, "max_rel_frob": max_rel, "max_spd_err": max_spd, "passed": True})
        print(f"  [FD Check PASS] {name:44s}: rel_frob={max_rel:.2e}, spd={max_spd:.2e}", flush=True)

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

    # 1. 7D Helical Concentrator-Rotator Map
    A_t, B_t, C_t, th0, eta_p, Br, b4 = -0.25, -0.35, 0.40, np.radians(92.0), 1.45, -0.45, -0.28
    alpha_h = np.log(eta_p)
    def inv_helical(x, y):
        r = np.hypot(x, y); th = np.arctan2(y, x)
        s = np.log(r / CIRC_R1) / D_CIRC
        IPr = s + Br * (2 * s**3 - 3 * s**2 + s)
        IQ = s + A_t * (s*s - s) + B_t * (2 * s**3 - 3 * s**2 + s) + C_t * (-0.5 * s**4 + s**3 - 0.5 * s**2)
        rv = r * np.exp(alpha_h * (1.0 - IPr))
        th_v = th - th0 * (1.0 - IQ) + b4 * s * (1.0 - s) * np.sin(4.0 * th)
        return rv * np.cos(th_v), rv * np.sin(th_v)
    check_case("helical_rotator_7D(th=92,eta=1.45,b4=-0.28)", inv_helical,
               lambda X, Y: helical_rotator_field(X, Y, A_t, B_t, C_t, th0, eta_p, Br, b4), pts_circ)

    # 2. 10D Azimuthal-Harmonic Complex Radial Map (comp_cloak & comp_conc)
    for dev, eta_v in [("comp_cloak", 0.31), ("comp_conc", 1.72)]:
        r1f, r2f, _, _ = get_device_boundaries(dev)
        A, B, C = -0.22, -0.55, 0.30
        a1, b1, a2, b2, a3, b3 = 0.08, -0.06, -0.05, 0.07, 0.10, -0.08
        al = np.log(eta_v)
        def inv_az(x, y, r1=r1f, r2=r2f, a=al):
            r = np.hypot(x, y); th = np.arctan2(y, x)
            R1, R2 = float(r1(th)), float(r2(th))
            D = np.log(R2 / R1)
            s = np.log(r / R1) / D
            IP = s + A * (s*s - s) + B * (2*s**3 - 3*s**2 + s) + C * (-0.5*s**4 + s**3 - 0.5*s**2)
            H = a1*np.cos(th) + b1*np.sin(th) + a2*np.cos(2*th) + b2*np.sin(2*th) + a3*np.cos(3*th) + b3*np.sin(3*th)
            rv = r * np.exp(a * (1.0 - IP) + s * (1.0 - s) * H)
            return rv * np.cos(th), rv * np.sin(th)
        check_case(f"azimuthal_harmonic_10D({dev})", inv_az,
                   lambda X, Y, d=dev, ev=eta_v: azimuthal_harmonic_radial_field(
                       X, Y, d, A, B, C, ev, a1, b1, a2, b2, a3, b3), pts_comp)

    # 3. 8D Extended Circular Radial Map (continuous core with d_in=d_out=0)
    for dev, eta_v, b4c in [("circ_cloak", 0.29, -0.14), ("circ_conc", 1.58, +0.12)]:
        A, B, C = -0.20, -0.50, 0.25
        al = np.log(eta_v)
        def inv_8d(x, y, a=al, b=b4c):
            r = np.hypot(x, y); th = np.arctan2(y, x)
            s = np.log(r / CIRC_R1) / D_CIRC
            IP = s + A * (s*s - s) + B * (2*s**3 - 3*s**2 + s) + C * (-0.5*s**4 + s**3 - 0.5*s**2)
            rv = r * np.exp(a * (1.0 - IP) + b * s * (1.0 - s) * np.cos(4.0 * th))
            return rv * np.cos(th), rv * np.sin(th)
        check_case(f"extended_8D_continuous({dev}, b4c={b4c:+.2f})", inv_8d,
                   lambda X, Y, d=dev, ev=eta_v, b=b4c: extended_8d_radial_field(
                       X, Y, d, A, B, C, ev, b, 0.0, 0.0, 0.22), pts_circ)

    return results


# ==============================================================================
# 2. Self-Contained ARD-GP Surrogate & TuRBO-m Optimizer + Multi-Fidelity GP
# ==============================================================================
class ARDGaussianProcess:
    """Anisotropic ARD Matern-5/2 Gaussian Process Regressor on standardized [0, 1]^d inputs."""
    def __init__(self, d, seed=0):
        self.d = int(d)
        self.seed = int(seed)
        self.gp = None
        self.y_mean = 0.0
        self.y_std = 1.0
        self.lengthscales = np.ones(d, dtype=float)

    def fit(self, X_unit, y, init_lengthscales=None, n_restarts=1):
        X_u = np.asarray(X_unit, dtype=float)
        y_a = np.asarray(y, dtype=float)
        self.y_mean = float(np.mean(y_a))
        self.y_std = float(np.std(y_a))
        if self.y_std < 1e-9:
            self.y_std = 1.0
        y_n = (y_a - self.y_mean) / self.y_std

        ls0 = np.ones(self.d, dtype=float) if init_lengthscales is None else np.clip(np.asarray(init_lengthscales, dtype=float), 0.05, 10.0)
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=ls0, length_scale_bounds=(0.04, 15.0), nu=2.5)
            + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-7, 0.5))
        )
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=int(n_restarts),
            normalize_y=False,
            random_state=self.seed,
            alpha=1e-6,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            try:
                self.gp.fit(X_u, y_n)
                ls = np.asarray(self.gp.kernel_.k1.k2.length_scale, dtype=float)
                self.lengthscales = np.clip(ls, 0.04, 15.0)
            except Exception:
                self.gp = GaussianProcessRegressor(
                    kernel=ConstantKernel(1.0) * Matern(length_scale=ls0, nu=2.5) + WhiteKernel(1e-3),
                    optimizer=None, normalize_y=False, alpha=1e-5,
                )
                self.gp.fit(X_u, y_n)
                self.lengthscales = ls0.copy()
        return self

    def predict(self, X_unit, return_std=True, return_cov=False):
        X_u = np.asarray(X_unit, dtype=float)
        if return_cov:
            mu_n, cov_n = self.gp.predict(X_u, return_cov=True)
            return mu_n * self.y_std + self.y_mean, cov_n * (self.y_std ** 2)
        if return_std:
            mu_n, sd_n = self.gp.predict(X_u, return_std=True)
            return mu_n * self.y_std + self.y_mean, sd_n * self.y_std
        mu_n = self.gp.predict(X_u, return_std=False)
        return mu_n * self.y_std + self.y_mean

    def ard_relevance(self):
        inv_l = 1.0 / np.maximum(self.lengthscales, 1e-6)
        return (inv_l / np.sum(inv_l)).tolist()


class _TrustRegionState:
    def __init__(self, tr_id, d, L_init=0.8, L_min=0.04, L_max=1.6):
        self.tr_id = tr_id
        self.d = d
        self.L = float(L_init)
        self.L_init = float(L_init)
        self.L_min = float(L_min)
        self.L_max = float(L_max)
        self.succ = 0
        self.fail = 0
        self.succ_tol = 3
        self.fail_tol = max(3, int(np.ceil(d / 3.0)))
        self.X = []
        self.Y = []
        self.best_y = 1e18
        self.best_x = None
        self.gp = None
        self.dirty = True
        self.restarts = 0


class TuRBOOptimizer:
    """Self-contained ARD-GP Trust-Region Bayesian Optimizer (TuRBO-1 / TuRBO-m / Global BO)
    implementing Eriksson et al. (2019) & Tian et al. (2024) Section 2.4:
      - ARD lengthscale-scaled trust hyperrectangles L_i = lambda_i * L / geom_mean(lambda)
      - Hard feasibility pre-filtering (feasible_fn) so zero evaluations are wasted on
        non-invertible or colliding designs
      - Thompson Sampling (exact Cholesky draw on Sobol candidates) with LCB fallback.
    """
    def __init__(self, bounds, n_trust_regions=1, n_init=12, L_init=0.8, L_min=0.04, L_max=1.6,
                 feasible_fn=None, global_bo_mode=False, seed=0, n_candidates=256):
        self.bounds = np.asarray(bounds, dtype=float)
        self.lo = self.bounds[:, 0]
        self.hi = self.bounds[:, 1]
        self.span = np.maximum(self.hi - self.lo, 1e-12)
        self.d = self.bounds.shape[0]
        self.m = int(n_trust_regions)
        self.n_init_per_tr = max(4, int(n_init))
        self.feasible_fn = feasible_fn
        self.global_bo_mode = bool(global_bo_mode)
        self.rng = np.random.default_rng(seed)
        self.seed = int(seed)
        self.n_candidates = int(n_candidates)

        self.trs = [_TrustRegionState(k, self.d, L_init, L_min, L_max) for k in range(self.m)]
        self.init_queues = [self._sample_feasible_global(self.n_init_per_tr) for _ in range(self.m)]
        self._last_tr_id = 0
        self.all_X = []
        self.all_Y = []
        self.best_y = 1e18
        self.best_x = None
        self.last_ard_lengthscales = np.ones(self.d, dtype=float)

    def _to_unit(self, x):
        return (np.asarray(x, dtype=float) - self.lo) / self.span

    def _from_unit(self, u):
        return self.lo + np.clip(u, 0.0, 1.0) * self.span

    def _is_feasible(self, x):
        if self.feasible_fn is None:
            return True
        try:
            return bool(self.feasible_fn(x))
        except Exception:
            return False

    def _sample_feasible_global(self, n_pts):
        pts = []
        # Latin Hypercube batch draws until n_pts feasible points collected
        for attempt in range(30):
            lhs = LatinHypercube(d=self.d, seed=int(self.rng.integers(0, 10**7)))
            U = lhs.random(max(n_pts * 3, 24))
            for u in U:
                x = self._from_unit(u)
                if self._is_feasible(x):
                    pts.append(u)
                    if len(pts) >= n_pts:
                        return pts
        # Fallback if feasible region is very narrow
        while len(pts) < n_pts:
            pts.append(self.rng.random(self.d))
        return pts

    def _sample_tr_candidates(self, tr):
        if self.global_bo_mode:
            lb = np.zeros(self.d)
            ub = np.ones(self.d)
            center = tr.best_x if tr.best_x is not None else np.full(self.d, 0.5)
        else:
            center = tr.best_x
            ls = tr.gp.lengthscales if tr.gp is not None else np.ones(self.d)
            w = ls / float(np.exp(np.mean(np.log(np.maximum(ls, 1e-6)))))
            half = 0.5 * tr.L * w
            lb = np.clip(center - half, 0.0, 1.0)
            ub = np.clip(center + half, 0.0, 1.0)

        # Sobol quasi-random perturbations inside trust box (with per-dim mask prob min(20/d, 1))
        n_draw = self.n_candidates
        pow2 = int(np.ceil(np.log2(max(n_draw, 32))))
        sobol = Sobol(d=self.d, scramble=True, seed=int(self.rng.integers(0, 10**7)))
        U_raw = sobol.random_base2(m=pow2)[:n_draw]
        pert = lb[None, :] + U_raw * (ub - lb)[None, :]
        if (not self.global_bo_mode) and self.d > 4:
            p_mask = min(20.0 / self.d, 1.0)
            mask = self.rng.random((n_draw, self.d)) < p_mask
            # Guarantee at least 1 coordinate perturbed per candidate
            none_m = ~np.any(mask, axis=1)
            if np.any(none_m):
                cols = self.rng.integers(0, self.d, size=int(none_m.sum()))
                mask[none_m, cols] = True
            cand = np.where(mask, pert, center[None, :])
        else:
            cand = pert

        if self.feasible_fn is not None:
            feas = [u for u in cand if self._is_feasible(self._from_unit(u))]
            if len(feas) >= 8:
                cand = np.asarray(feas, dtype=float)
        return cand

    def ask(self):
        # 1. Serve initialization queues round-robin across trust regions
        for tr in self.trs:
            if len(self.init_queues[tr.tr_id]) > 0:
                u = self.init_queues[tr.tr_id].pop(0)
                self._last_tr_id = tr.tr_id
                return self._from_unit(u)

        # 2. Fit ARD GP ONLY for dirty trust regions (warm-started lengthscales -> ~10x faster!)
        best_score = 1e18
        best_u = None
        best_tr_id = 0
        for tr in self.trs:
            if len(tr.X) == 0:
                continue
            if tr.gp is None or tr.dirty:
                prev_ls = tr.gp.lengthscales if tr.gp is not None else None
                n_rst = 1 if (prev_ls is None or len(tr.X) % 6 == 0) else 0
                tr.gp = ARDGaussianProcess(self.d, seed=int(self.rng.integers(0, 10**6))).fit(
                    np.asarray(tr.X), np.asarray(tr.Y), init_lengthscales=prev_ls, n_restarts=n_rst
                )
                tr.dirty = False
            if tr.best_y <= self.best_y + 1e-12:
                self.last_ard_lengthscales = tr.gp.lengthscales.copy()
            cands = self._sample_tr_candidates(tr)
            if len(cands) > 128:
                sel = self.rng.choice(len(cands), size=128, replace=False)
                cands = cands[sel]
            try:
                mu, cov = tr.gp.predict(cands, return_cov=True)
                cov_reg = 0.5 * (cov + cov.T) + 1e-6 * np.eye(len(cands))
                L_chol = np.linalg.cholesky(cov_reg)
                scores = mu + L_chol @ self.rng.standard_normal(len(cands))
            except Exception:
                mu, sd = tr.gp.predict(cands, return_std=True)
                scores = mu - 1.5 * sd
            idx = int(np.argmin(scores))
            if float(scores[idx]) < best_score:
                best_score = float(scores[idx])
                best_u = cands[idx]
                best_tr_id = tr.tr_id

        self._last_tr_id = best_tr_id
        return self._from_unit(best_u)

    def tell(self, x, y, tr_id=None):
        u = self._to_unit(x)
        yv = float(y)
        tid = self._last_tr_id if tr_id is None else int(tr_id)
        tr = self.trs[tid]
        tr.dirty = True

        tr.X.append(u)
        tr.Y.append(yv)
        self.all_X.append(np.asarray(x, dtype=float))
        self.all_Y.append(yv)

        if yv < self.best_y:
            self.best_y = yv
            self.best_x = np.asarray(x, dtype=float).copy()

        if yv < tr.best_y - 1e-4 * max(abs(tr.best_y), 1.0):
            tr.best_y = yv
            tr.best_x = u.copy()
            tr.succ += 1
            tr.fail = 0
        else:
            if yv < tr.best_y:
                tr.best_y = yv
                tr.best_x = u.copy()
            if len(tr.Y) > self.n_init_per_tr:
                tr.fail += 1
                tr.succ = 0

        if not self.global_bo_mode and len(tr.Y) > self.n_init_per_tr:
            if tr.succ >= tr.succ_tol:
                tr.L = min(2.0 * tr.L, tr.L_max)
                tr.succ = 0
            elif tr.fail >= tr.fail_tol:
                tr.L = 0.5 * tr.L
                tr.fail = 0
            if tr.L < tr.L_min:
                # Restart trust region cleanly!
                tr.restarts += 1
                tr.L = tr.L_init
                tr.succ = 0
                tr.fail = 0
                tr.X = []
                tr.Y = []
                tr.best_y = 1e18
                tr.best_x = None
                tr.gp = None
                tr.dirty = True
                self.init_queues[tid] = self._sample_feasible_global(max(6, self.n_init_per_tr // 2))

    def get_ard_summary(self, param_names):
        # Fit one final ARD GP on all valid evaluations for clean sensitivity report
        X_arr = np.asarray([self._to_unit(x) for x in self.all_X], dtype=float)
        Y_arr = np.asarray(self.all_Y, dtype=float)
        ok = np.isfinite(Y_arr) & (Y_arr < 5.0)
        if int(ok.sum()) >= max(6, self.d + 2):
            gp = ARDGaussianProcess(self.d, seed=self.seed).fit(X_arr[ok], Y_arr[ok])
            ls = gp.lengthscales
            rel = gp.ard_relevance()
        else:
            ls = self.last_ard_lengthscales
            inv_l = 1.0 / np.maximum(ls, 1e-6)
            rel = (inv_l / np.sum(inv_l)).tolist()
        return {
            "param_names": list(param_names),
            "lengthscales": [float(v) for v in ls],
            "normalized_relevance": [float(v) for v in rel],
        }


class MultiFidelityDiscrepancyGP:
    """Multi-Output Co-Kriging Discrepancy Surrogate modeling ALL FIVE physical
    Darcy-to-EM discrepancies simultaneously:
        delta_E(z)    = E_EM(z) - E_LF(z)
        delta_C_ij(z) = C_EM,ij(z) - C_LF,ij(z)   for (i,j) in {(0,0),(0,1),(1,0),(1,1)}
    Enables MF-TuRBO: combines fast LF Darcy predictions with GP-predicted discrepancy
    + uncertainty to select the next high-fidelity M20 Stokes EM point!
    """
    def __init__(self, bounds, seed=0):
        self.bounds = np.asarray(bounds, dtype=float)
        self.lo = self.bounds[:, 0]
        self.span = np.maximum(self.bounds[:, 1] - self.bounds[:, 0], 1e-12)
        self.d = self.bounds.shape[0]
        self.seed = int(seed)
        self.X_u = []
        self.dY = []   # each row: [dE, dC00, dC01, dC10, dC11]
        self.gps = None

    def _to_unit(self, z):
        return (np.asarray(z, dtype=float) - self.lo) / self.span

    def add_observation(self, z, lf_res, hf_res):
        u = self._to_unit(z)
        C_lf = np.asarray(lf_res["C_matrix"], dtype=float)
        C_hf = np.asarray(hf_res["C_matrix"], dtype=float)
        dC = C_hf - C_lf
        dE = float(hf_res["E_worst"] - lf_res["E_worst"])
        self.X_u.append(u)
        self.dY.append([dE, float(dC[0, 0]), float(dC[0, 1]), float(dC[1, 0]), float(dC[1, 1])])

    def fit(self):
        X = np.asarray(self.X_u, dtype=float)
        Y = np.asarray(self.dY, dtype=float)
        n = len(X)
        self.gps = []
        for k in range(5):
            if n < 3:
                # Constant bias model until >=3 HF solves are collected
                self.gps.append(float(np.mean(Y[:, k])))
            else:
                # Use smooth isotropic/ARD Matern-5/2 with regularized lengthscale for small HF n
                kernel = (
                    ConstantKernel(1.0, (1e-3, 1e2))
                    * Matern(length_scale=np.full(self.d, 1.0), length_scale_bounds=(0.15, 10.0), nu=2.5)
                    + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-6, 0.1))
                )
                y_col = Y[:, k]
                ym = float(np.mean(y_col))
                ys = float(np.std(y_col))
                if ys < 1e-6:
                    self.gps.append(ym)
                else:
                    gp = GaussianProcessRegressor(
                        kernel=kernel, n_restarts_optimizer=1, normalize_y=False,
                        random_state=self.seed + k, alpha=1e-5,
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        warnings.simplefilter("ignore", UserWarning)
                        try:
                            gp.fit(X, (y_col - ym) / ys)
                            self.gps.append((gp, ym, ys))
                        except Exception:
                            self.gps.append(ym)
        return self

    def predict_discrepancy(self, z):
        u = self._to_unit(z)[None, :]
        mus, sds = np.zeros(5), np.zeros(5)
        for k, model in enumerate(self.gps):
            if isinstance(model, float):
                mus[k] = model
                sds[k] = 0.015
            else:
                gp, ym, ys = model
                mn, sn = gp.predict(u, return_std=True)
                mus[k] = float(mn[0] * ys + ym)
                sds[k] = float(sn[0] * ys)
        return mus, sds

    def predict_hf_loss(self, z, lf_res, C_target, beta_lcb=0.0, E_weight=1.0, rot_penalty_w=0.0):
        """Predict full HF combined error L_HF(z) = hypot(E_w * E_hat, ||C_hat - C*||_2)
        minus beta_lcb * sigma_L for LCB acquisition."""
        mus, sds = self.predict_discrepancy(z)
        E_hat = max(float(lf_res["E_worst"]) + mus[0], 0.0)
        C_hat = np.asarray(lf_res["C_matrix"], dtype=float) + np.array([[mus[1], mus[2]], [mus[3], mus[4]]])
        J_hat = float(np.linalg.norm(C_hat - C_target, ord=2))
        L_hat = float(np.hypot(E_weight * E_hat, J_hat))
        if rot_penalty_w > 0.0:
            R_c, _ = sla.polar(C_hat)
            rot_rad = abs(float(np.arctan2(R_c[1, 0], R_c[0, 0])))
            L_hat += rot_penalty_w * rot_rad
        sig_L = float(np.sqrt(sds[0] ** 2 + np.sum(sds[1:] ** 2)))
        return L_hat - beta_lcb * sig_L, L_hat, sig_L, E_hat, J_hat, C_hat


# ==============================================================================
# 3. Full-C Darcy Evaluator & Pairwise-Clearance-Aware SPD Repair Matcher
# ==============================================================================
def _target_C_matrix(device_key):
    if "cloak" in device_key:
        return float(np.exp(-1.0)) * np.eye(2)
    if device_key == "circ_conc":
        return 1.5 * np.eye(2)
    if device_key == "comp_conc":
        return float(np.exp(0.5)) * np.eye(2)
    t0 = CIRC_ROT_ANGLE if "circ" in device_key else COMP_ROT_ANGLE
    return np.array([[np.cos(t0), -np.sin(t0)], [np.sin(t0), np.cos(t0)]], dtype=float)


def eval_darcy_two_basis_full(K_grid, device_key, setup_data):
    """Exact 150x150 2-basis Darcy evaluator returning full 2x2 core transfer matrix C_matrix."""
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
    C_t = _target_C_matrix(device_key)
    J_spec = float(np.linalg.norm(C - C_t, ord=2))
    R_C, S_C = sla.polar(C)
    rot_deg = float(np.degrees(np.arctan2(R_C[1, 0], R_C[0, 0])))
    gain = float(np.sqrt(max(np.linalg.det(S_C), 0.0)))
    return {
        "E_worst": E_worst, "J_core_spectral": J_spec,
        "combined_L": float(np.hypot(E_worst, J_spec)),
        "polar_rot_deg": rot_deg, "polar_iso_gain": gain,
        "C_matrix": C.tolist(),
    }


def _pair_clearance_um(i1, j1, bars1, nb1, i2, j2, bars2, nb2):
    dmin = 1e9
    for b1 in range(nb1):
        p1 = bars1[b1]
        c1 = [(i1 + p1[0]) * PITCH_UM, (j1 + p1[1]) * PITCH_UM]
        for b2 in range(nb2):
            p2 = bars2[b2]
            c2 = [(i2 + p2[0]) * PITCH_UM, (j2 + p2[1]) * PITCH_UM]
            d = _rect_poly_distance(c1, p1[2] * PITCH_UM, p1[3] * PITCH_UM, p1[4],
                                    c2, p2[2] * PITCH_UM, p2[3] * PITCH_UM, p2[4])
            if d < dmin:
                dmin = d
    return float(dmin)


def design_multitopo_clearance_safe(device_key, K_func, db_sub, enforce_gmin_um=8.0):
    """Match a 50x50 device to db_sub via exact d_SPD and, if any adjacent cell pair has
    exact polygon clearance < enforce_gmin_um, locally swap ONLY those violating shell cells
    to their next-nearest SPD neighbor in db_sub that satisfies clearance >= enforce_gmin_um
    against all 8 neighbors! Guarantees h_min >= 8.0 um, g_min >= 8.0 um, n_overlaps == 0
    consistently in BOTH LF Darcy and HF Stokes EM without throwing away global maps."""
    X, Y = unit_centroids_mm(N_UNITS)
    _, sh, _ = device_region_masks(X, Y, device_key)
    Kxx_t, Kxy_t, Kyy_t = K_func(X, Y)

    des = design_multitopo_device_spd(device_key, K_func, db_sub)
    if enforce_gmin_um <= 0.0:
        des["n_clearance_repaired_cells"] = 0
        return des

    ub = des["unit_bars"]
    nb = des["unit_nbars"]
    ut = des["unit_topo"]
    uh = des["unit_hmin"]
    um = des["unit_maxbox"]
    ubb = des["unit_bbox"]
    db_bb = db_sub["_bbox_bounds"]
    c_xx, c_xy, c_yy = db_sub["Kxx"], db_sub["Kxy"], db_sub["Kyy"]
    safe_box = 1.0 - enforce_gmin_um / PITCH_UM  # 0.90 for 8.0 um
    safe_mask = db_sub["max_box"] <= safe_box + 1e-6
    g_norm_sq = (enforce_gmin_um / PITCH_UM - 1e-6) ** 2

    def aabb_far_enough(i1, j1, bb1, i2, j2, bb2):
        dx = max(0.0, (i2 + bb2[0]) - (i1 + bb1[1]), (i1 + bb1[0]) - (i2 + bb2[1]))
        dy = max(0.0, (j2 + bb2[2]) - (j1 + bb1[3]), (j1 + bb1[2]) - (j2 + bb2[3]))
        return (dx * dx + dy * dy) >= g_norm_sq

    repaired = 0
    for _pass in range(3):
        bad_cells = set()
        big_i, big_j = np.where(sh & (um > safe_box + 1e-6))
        checked = set()
        for i, j in zip(big_i, big_j):
            ii, jj = int(i), int(j)
            bb1 = ubb[ii, jj]
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    ni, nj = ii + di, jj + dj
                    if 0 <= ni < N_UNITS and 0 <= nj < N_UNITS:
                        if aabb_far_enough(ii, jj, bb1, ni, nj, ubb[ni, nj]):
                            continue
                        pair = ((ii, jj), (ni, nj)) if (ii, jj) < (ni, nj) else ((ni, nj), (ii, jj))
                        if pair in checked:
                            continue
                        checked.add(pair)
                        d = _pair_clearance_um(ii, jj, ub[ii, jj], nb[ii, jj], ni, nj, ub[ni, nj], nb[ni, nj])
                        if d < enforce_gmin_um - 1e-6:
                            if sh[ii, jj]:
                                bad_cells.add((ii, jj))
                            if sh[ni, nj]:
                                bad_cells.add((ni, nj))
        if not bad_cells:
            break
        tree = db_sub["_kdtree_le"]
        k_rep = min(200, len(c_xx))
        safe_idxs_all = np.where(safe_mask)[0]
        for (i, j) in sorted(bad_cells):
            q = _spd_log_embed_3d(Kxx_t[i, j], Kxy_t[i, j], Kyy_t[i, j])
            _, cand_pool = tree.query(q, k=k_rep)
            d_pool = spd_distance_2x2(Kxx_t[i, j], Kxy_t[i, j], Kyy_t[i, j],
                                      c_xx[cand_pool], c_xy[cand_pool], c_yy[cand_pool])
            order = cand_pool[np.argsort(d_pool)]
            chosen_idx = None
            for cand_idx in order:
                cb = db_sub["bars"][cand_idx]
                cnb = int(db_sub["n_bars"][cand_idx])
                cbb = db_bb[cand_idx]
                ok = True
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if di == 0 and dj == 0:
                            continue
                        ni, nj = i + di, j + dj
                        if 0 <= ni < N_UNITS and 0 <= nj < N_UNITS:
                            if aabb_far_enough(i, j, cbb, ni, nj, ubb[ni, nj]):
                                continue
                            if _pair_clearance_um(i, j, cb, cnb, ni, nj, ub[ni, nj], nb[ni, nj]) < enforce_gmin_um - 1e-6:
                                ok = False
                                break
                    if not ok:
                        break
                if ok:
                    chosen_idx = int(cand_idx)
                    break
            if chosen_idx is None:
                d_safe = spd_distance_2x2(Kxx_t[i, j], Kxy_t[i, j], Kyy_t[i, j],
                                          c_xx[safe_idxs_all], c_xy[safe_idxs_all], c_yy[safe_idxs_all])
                chosen_idx = int(safe_idxs_all[int(np.argmin(d_safe))])
            ub[i, j] = db_sub["bars"][chosen_idx]
            nb[i, j] = int(db_sub["n_bars"][chosen_idx])
            ut[i, j] = int(db_sub["topo_id"][chosen_idx])
            uh[i, j] = float(db_sub["h_min_um"][chosen_idx])
            um[i, j] = float(db_sub["max_box"][chosen_idx])
            ubb[i, j] = db_bb[chosen_idx]
            des["unit_db_idx"][i, j] = chosen_idx
            des["Kxx_matched"][i, j] = c_xx[chosen_idx]
            des["Kxy_matched"][i, j] = c_xy[chosen_idx]
            des["Kyy_matched"][i, j] = c_yy[chosen_idx]
            repaired += 1

    des["h_min_used_um"] = float(np.min(uh[sh]))
    des["n_clearance_repaired_cells"] = int(repaired)
    des["topo_counts"] = {
        "T1": int(np.sum(ut[sh] == 0)),
        "T2": int(np.sum(ut[sh] == 1)),
        "T3": int(np.sum(ut[sh] == 2)),
        "n_shell": int(np.sum(sh)),
    }
    return des


def eval_multitopo_lf_darcy(device_key, K_func, db_sub, setup_data, enforce_gmin_um=8.0):
    des = design_multitopo_clearance_safe(device_key, K_func, db_sub, enforce_gmin_um=enforce_gmin_um)
    m = eval_darcy_two_basis_full(
        [des["Kxx_matched"], des["Kxy_matched"], des["Kyy_matched"]], device_key, setup_data
    )
    m["avg_unit_d_spd"] = des["avg_spd"]
    m["h_min_used_um"] = des["h_min_used_um"]
    m["topo_counts"] = des["topo_counts"]
    m["n_clearance_repaired_cells"] = des["n_clearance_repaired_cells"]
    return m, des


def eval_multitopo_full_em(device_key, K_func, db_sub, bg_res, M_cell, enforce_gmin_um=8.0):
    des = design_multitopo_clearance_safe(device_key, K_func, db_sub, enforce_gmin_um=enforce_gmin_um)
    clr = check_multitopo_device_clearance_um(des)
    if clr["n_overlaps"] > 0:
        raise RuntimeError(f"Clearance overlap gate failed on {device_key}: n_overlaps={clr['n_overlaps']}")
    if enforce_gmin_um > 0.0 and clr["min_clearance_um"] < enforce_gmin_um - 1e-4:
        raise RuntimeError(f"g_min gate failed on {device_key}: g_min={clr['min_clearance_um']:.3f} < {enforce_gmin_um}")
    dx, sp_, su_, sv_ = build_assembled_multitopo_sdf(des["unit_bars"], des["unit_nbars"], M_cell=M_cell)
    res = solve_stokes_mac_two_basis(dx, sp_, su_, sv_)
    m = evaluate_continuous_omnidirectional(res, bg_res, device_key)
    m.update({
        "M_cell": int(M_cell),
        "avg_unit_d_spd": des["avg_spd"],
        "max_unit_d_spd": des["max_spd"],
        "rel_res": float(res["rel_res"]),
        "ndof": int(res["ndof"]),
        "t_solve_s": float(res["t_total"]),
        "clearance": clr,
        "h_min_used_um": float(des["h_min_used_um"]),
        "topo_counts": des["topo_counts"],
        "n_clearance_repaired_cells": int(des["n_clearance_repaired_cells"]),
        "combined_L": float(np.hypot(m["E_worst"], m["J_core_spectral"])),
    })
    return m, des


# ==============================================================================
# 4. Generic Multi-Fidelity TuRBO (MF-TuRBO) Loop
# ==============================================================================
def run_mf_turbo_loop(device_key, bounds, param_names, fn_builder, db_sub, setup_darcy, bg_m20,
                      x_lf_best, lf_archive_X, lf_archive_res, feasible_fn,
                      n_hf_init=3, n_hf_seq=4, enforce_gmin_um=8.0, E_weight=1.0,
                      rot_penalty_w=0.0, seed=42):
    """Multi-Output Co-Kriging MF-TuRBO:
      1. Evaluates n_hf_init space-filling HF M20 EM solves anchored at x_lf_best and diverse
         low-loss LF archive basins.
      2. Fits MultiFidelityDiscrepancyGP over (delta_E, delta_C_xx, delta_C_xy, delta_C_yx, delta_C_yy).
      3. Runs n_hf_seq sequential HF iterations: in each iteration, optimizes the discrepancy-corrected
         LF+GP LCB acquisition inside a shrinking EM trust region via fast LF Darcy evaluations,
         selects the highest-value next HF design, runs full 1000x1000 M20 Stokes EM, and updates
         the multi-output discrepancy GP!
    """
    bounds = np.asarray(bounds, dtype=float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    span = hi - lo
    d = len(param_names)
    C_t = _target_C_matrix(device_key)
    rng = np.random.default_rng(seed)

    mf_gp = MultiFidelityDiscrepancyGP(bounds, seed=seed)
    hf_history = []
    best_hf = None
    best_hf_x = None
    best_hf_L = 1e18

    def eval_hf_point(x, tag):
        nonlocal best_hf, best_hf_x, best_hf_L
        fn = fn_builder(x)
        lf_m, _ = eval_multitopo_lf_darcy(device_key, fn, db_sub, setup_darcy, enforce_gmin_um=enforce_gmin_um)
        hf_m, _ = eval_multitopo_full_em(device_key, fn, db_sub, bg_m20, M_cell=20, enforce_gmin_um=enforce_gmin_um)
        mf_gp.add_observation(x, lf_m, hf_m)
        rec = {
            "iter": len(hf_history), "tag": tag,
            "params": {k: float(v) for k, v in zip(param_names, x)},
            "lf_darcy": lf_m, "hf_em_m20": hf_m,
            "delta_E": float(hf_m["E_worst"] - lf_m["E_worst"]),
            "delta_gain": float(hf_m["polar_iso_gain"] - lf_m["polar_iso_gain"]),
            "delta_rot_deg": float(hf_m["polar_rot_deg"] - lf_m["polar_rot_deg"]),
        }
        hf_history.append(rec)
        score_hf = float(np.hypot(E_weight * hf_m["E_worst"], hf_m["J_core_spectral"]))
        if rot_penalty_w > 0.0:
            score_hf += rot_penalty_w * abs(np.radians(hf_m["polar_rot_deg"]))
        if score_hf < best_hf_L:
            best_hf_L = score_hf
            best_hf = hf_m
            best_hf_x = np.asarray(x, dtype=float).copy()
        print(f"    [MF-TuRBO {device_key:10s} HF #{rec['iter']} ({tag:8s})] "
              f"M20: E={hf_m['E_worst']:.4f}, J={hf_m['J_core_spectral']:.4f}, L={hf_m['combined_L']:.4f}, "
              f"gain={hf_m['polar_iso_gain']:.4f}, rot={hf_m['polar_rot_deg']:+6.2f} deg, "
              f"g_min={hf_m['clearance']['min_clearance_um']:.1f}, h={hf_m['h_min_used_um']:.1f}, "
              f"res={hf_m['rel_res']:.1e} | dE={rec['delta_E']:+.4f}, dGain={rec['delta_gain']:+.4f}, dRot={rec['delta_rot_deg']:+.2f}",
              flush=True)
        return rec

    # Step 1: Evaluate LF best first
    init_pts = [np.asarray(x_lf_best, dtype=float)]
    # Pick n_hf_init - 1 diverse low-loss points from LF archive separated in normalized parameter space
    if len(lf_archive_X) > 0 and n_hf_init > 1:
        order = np.argsort([r["combined_L"] for r in lf_archive_res])
        top_pool = [np.asarray(lf_archive_X[i], dtype=float) for i in order[:min(60, len(order))]]
        while len(init_pts) < n_hf_init and len(top_pool) > 0:
            # Farthest-point selection among top LF candidates
            best_p, best_dist = None, -1.0
            for cand in top_pool:
                d_min = min(float(np.linalg.norm((cand - p) / span)) for p in init_pts)
                if d_min > best_dist:
                    best_dist = d_min
                    best_p = cand
            if best_p is not None and best_dist > 0.05:
                init_pts.append(best_p)
            else:
                break

    for k, xp in enumerate(init_pts):
        eval_hf_point(xp, f"init_{k}")

    # Step 2: Sequential MF-TuRBO iterations inside shrinking trust region around best_hf_x
    tr_radius = 0.28
    for seq_i in range(n_hf_seq):
        mf_gp.fit()
        # Local trust-region bounds around current best HF design
        x_center = best_hf_x.copy()
        sub_lo = np.maximum(lo, x_center - tr_radius * span)
        sub_hi = np.minimum(hi, x_center + tr_radius * span)
        sub_bounds = np.stack([sub_lo, sub_hi], axis=1)

        # Also gently decrease exploration weight beta_lcb toward exploitation on final iterations
        beta_lcb = 0.35 if seq_i < n_hf_seq - 2 else (0.15 if seq_i == n_hf_seq - 2 else 0.0)

        # Optimize MF-corrected acquisition over 28 fast LF Darcy evaluations using TuRBO-1!
        mf_sub_opt = TuRBOOptimizer(
            sub_bounds, n_trust_regions=1, n_init=10, L_init=0.7, L_min=0.1, L_max=1.2,
            feasible_fn=feasible_fn, seed=seed + 100 + seq_i, n_candidates=128,
        )
        # Seed evaluation at best_hf_x and best predicted archive point!
        best_cand_x = None
        best_cand_acq = 1e18

        # Check all existing LF archive points cheaply first (0 extra Darcy calls!)
        evaluated_hf_u = [mf_gp._to_unit(np.array([h["params"][k] for k in param_names])) for h in hf_history]
        for xa, ra in zip(lf_archive_X, lf_archive_res):
            ua = mf_gp._to_unit(xa)
            if min(float(np.linalg.norm(ua - eh)) for eh in evaluated_hf_u) < 0.02:
                continue
            acq, _, _, _, _, _ = mf_gp.predict_hf_loss(xa, ra, C_t, beta_lcb=beta_lcb,
                                                       E_weight=E_weight, rot_penalty_w=rot_penalty_w)
            if acq < best_cand_acq:
                best_cand_acq = acq
                best_cand_x = np.asarray(xa, dtype=float).copy()

        # Run 28 targeted LF Darcy evaluations in local trust region with discrepancy GP correction
        for _ in range(28):
            xc = mf_sub_opt.ask()
            if not feasible_fn(xc):
                mf_sub_opt.tell(xc, 5.0)
                continue
            try:
                lf_m, _ = eval_multitopo_lf_darcy(device_key, fn_builder(xc), db_sub, setup_darcy,
                                                  enforce_gmin_um=enforce_gmin_um)
                lf_archive_X.append(xc.copy())
                lf_archive_res.append(lf_m)
                acq, _, _, _, _, _ = mf_gp.predict_hf_loss(xc, lf_m, C_t, beta_lcb=beta_lcb,
                                                           E_weight=E_weight, rot_penalty_w=rot_penalty_w)
            except Exception:
                acq = 5.0
            mf_sub_opt.tell(xc, acq)
            uc = mf_gp._to_unit(xc)
            if min(float(np.linalg.norm(uc - eh)) for eh in evaluated_hf_u) >= 0.015 and acq < best_cand_acq:
                best_cand_acq = acq
                best_cand_x = xc.copy()

        prev_best_L = best_hf_L
        eval_hf_point(best_cand_x, f"mf_seq{seq_i + 1}")
        if best_hf_L < prev_best_L - 1e-4:
            tr_radius = min(0.35, tr_radius * 1.15)
        else:
            tr_radius = max(0.08, tr_radius * 0.65)

    return {
        "best_params": {k: float(v) for k, v in zip(param_names, best_hf_x)},
        "best_x": [float(v) for v in best_hf_x],
        "best_em_m20": best_hf,
        "hf_history": hf_history,
        "n_hf_evals": len(hf_history),
    }


# ==============================================================================
# 5. V6.2: 8D High-Dimensional Macro Optimizer Ablation (NM vs TuRBO-1 vs TuRBO-3)
# ==============================================================================
def run_v6_2_8d_optimizer_ablation(db_v6):
    """Head-to-head fair comparison in an 8D continuous coordinate-map design space:
        (A, B, C, eta_pre, beta4c, d_in, d_out, s_split)
    at IDENTICAL 100-evaluation Darcy budget (h_min >= 8.0 um, g_min >= 8.0 um) across 3 random seeds:
        Nelder-Mead vs. TuRBO-1 vs. TuRBO-3
    Also exports normalized ARD-GP feature-relevance spectrum (1 / lambda_i)!"""
    print("\n=== [V6.2] 8D Macro Optimizer Ablation: Nelder-Mead vs TuRBO-1 vs TuRBO-3 ===", flush=True)
    setup = _setup_darcy_two_basis(N=150)
    db_8 = filter_multitopo_db(db_v6, h_min_um=8.0, max_box_ceil=0.95, topo_ids=[0])
    param_names = ["A", "B", "C", "eta_pre", "beta4c", "d_in", "d_out", "s_split"]
    budget = 100
    seeds = [11, 23, 37]
    out = {}

    for dev in ("circ_cloak", "circ_conc"):
        eta_lo, eta_hi = (0.20, 0.42) if "cloak" in dev else (1.42, 1.80)
        bounds = np.array([
            [-0.75, 0.75],    # A
            [-1.05, 0.25],    # B
            [-1.10, 1.10],    # C
            [eta_lo, eta_hi], # eta_pre
            [-0.22, 0.22],    # beta4c
            [-0.55, 0.55],    # d_in
            [-0.55, 0.55],    # d_out
            [0.12, 0.34],     # s_split
        ], dtype=float)

        def feas(x):
            A, B, C, eta_p, b4c = x[0], x[1], x[2], x[3], x[4]
            if np.any(x < bounds[:, 0]) or np.any(x > bounds[:, 1]):
                return False
            return continuous_min_fr_extended_8d(dev, A, B, C, eta_p, b4c) > 0.08

        def eval_8d(x):
            if not feas(x):
                return 5.0
            A, B, C, eta_p, b4c, din, dout, s_sp = [float(v) for v in x]
            try:
                fn = lambda X, Y: extended_8d_radial_field(X, Y, dev, A, B, C, eta_p, b4c, din, dout, s_sp)
                m, _ = eval_multitopo_lf_darcy(dev, fn, db_8, setup, enforce_gmin_um=8.0)
                return float(m["combined_L"])
            except Exception:
                return 5.0

        dev_res = {"NelderMead": [], "TuRBO_1": [], "TuRBO_3": [], "ard_spectra": []}
        for sd in seeds:
            rng = np.random.default_rng(sd)

            # 1. Nelder-Mead with random feasible start + exact 100-eval budget
            for _ in range(100):
                x0 = bounds[:, 0] + rng.random(8) * (bounds[:, 1] - bounds[:, 0])
                if feas(x0):
                    break
            nm_hist = []
            nm_best = [1e9]
            def nm_obj(x):
                if len(nm_hist) >= budget:
                    return nm_best[0]
                v = eval_8d(x)
                if v < nm_best[0]:
                    nm_best[0] = v
                nm_hist.append(float(nm_best[0]))
                return v
            simplex = [x0]
            for i in range(8):
                pt = x0.copy()
                step = 0.14 * (bounds[i, 1] - bounds[i, 0])
                pt[i] = np.clip(pt[i] + (step if pt[i] + step <= bounds[i, 1] else -step), bounds[i, 0], bounds[i, 1])
                simplex.append(pt)
            minimize(nm_obj, x0, method="Nelder-Mead",
                     options={"maxfev": budget, "xatol": 1e-3, "fatol": 1e-6, "initial_simplex": np.vstack(simplex)})
            while len(nm_hist) < budget:
                nm_hist.append(float(nm_best[0]))
            dev_res["NelderMead"].append({"seed": sd, "best_L": float(nm_best[0]), "curve": nm_hist[:budget]})

            # 2. TuRBO-1 (exact 100-eval budget)
            t1 = TuRBOOptimizer(bounds, n_trust_regions=1, n_init=16, L_init=0.8, L_min=0.04, L_max=1.6,
                                feasible_fn=feas, seed=sd)
            c1 = []
            for _ in range(budget):
                xc = t1.ask()
                yv = eval_8d(xc)
                t1.tell(xc, yv)
                c1.append(float(t1.best_y))
            dev_res["TuRBO_1"].append({"seed": sd, "best_L": float(t1.best_y), "curve": c1})
            dev_res["ard_spectra"].append(t1.get_ard_summary(param_names))

            # 3. TuRBO-3 (3 parallel trust regions, exact 100-eval budget)
            t3 = TuRBOOptimizer(bounds, n_trust_regions=3, n_init=10, L_init=0.8, L_min=0.04, L_max=1.6,
                                feasible_fn=feas, seed=sd + 500)
            c3 = []
            for _ in range(budget):
                xc = t3.ask()
                yv = eval_8d(xc)
                t3.tell(xc, yv)
                c3.append(float(t3.best_y))
            dev_res["TuRBO_3"].append({"seed": sd, "best_L": float(t3.best_y), "curve": c3})
            print(f"    [V6.2 {dev} seed={sd}] NM={nm_best[0]:.4f} | TuRBO-1={t1.best_y:.4f} | TuRBO-3={t3.best_y:.4f}", flush=True)

        # Summarize mean +- std
        summary = {}
        for mname in ("NelderMead", "TuRBO_1", "TuRBO_3"):
            finals = [r["best_L"] for r in dev_res[mname]]
            curves = np.array([r["curve"] for r in dev_res[mname]], dtype=float)
            summary[mname] = {
                "mean_best_L": float(np.mean(finals)),
                "std_best_L": float(np.std(finals)),
                "min_best_L": float(np.min(finals)),
                "mean_curve": curves.mean(axis=0).tolist(),
                "std_curve": curves.std(axis=0).tolist(),
            }
        # Average ARD relevance across 3 seeds
        ard_rel_mat = np.array([s["normalized_relevance"] for s in dev_res["ard_spectra"]], dtype=float)
        summary["ard_mean_relevance"] = {
            "param_names": param_names,
            "mean_relevance": ard_rel_mat.mean(axis=0).tolist(),
            "std_relevance": ard_rel_mat.std(axis=0).tolist(),
        }
        print(f"  [V6.2 {dev:10s} 8D @ 100 evals] NM={summary['NelderMead']['mean_best_L']:.4f}+/-{summary['NelderMead']['std_best_L']:.4f} | "
              f"TuRBO-1={summary['TuRBO_1']['mean_best_L']:.4f}+/-{summary['TuRBO_1']['std_best_L']:.4f} | "
              f"TuRBO-3={summary['TuRBO_3']['mean_best_L']:.4f}+/-{summary['TuRBO_3']['std_best_L']:.4f}", flush=True)
        out[dev] = {"runs": dev_res, "summary": summary}
    return out


# ==============================================================================
# 6. V6.3: Breaking the 60-deg Circular Rotator Ceiling (7D Helical + MF-TuRBO)
# ==============================================================================
def run_v6_3_rotator_breakthrough(db_v6, bg_m20, bg_m25):
    """Optimize the 7D Helical Concentrator-Rotator Pre-Compensation Map:
        (A_th, B_th, C_th, theta0_pre_deg, eta_pre, B_r, beta4)
    via ARD-GP TuRBO + Multi-Output MF-TuRBO on BOTH:
      - V3 Single-Rect DB (T1, h_min >= 8.0 um, g_min >= 8.0 um)
      - V6 Multi-Topology DB (T1+T2+T3, h_min >= 8.0 um, g_min >= 8.0 um)
    and validate winners at FULL 1000x1000 (M20) and 1250x1250 (M25) Stokes EM!"""
    print("\n=== [V6.3] 60-deg Circular Rotator Breakthrough (7D Helical Map + MF-TuRBO) ===", flush=True)
    setup = _setup_darcy_two_basis(N=150)
    param_names = ["A_th", "B_th", "C_th", "theta0_pre_deg", "eta_pre", "B_r", "beta4"]
    bounds = np.array([
        [-0.70, 0.70],    # A_th
        [-0.85, 0.35],    # B_th
        [-1.00, 1.00],    # C_th
        [68.0, 110.0],    # theta0_pre_deg
        [1.10, 2.05],     # eta_pre (simultaneous concentrator pre-comp!)
        [-0.85, 0.25],    # B_r
        [-0.45, 0.45],    # beta4
    ], dtype=float)

    def feas(x):
        if np.any(x < bounds[:, 0]) or np.any(x > bounds[:, 1]):
            return False
        return continuous_min_jac_helical_rotator(x[4], x[5], x[6]) > 0.10

    def fn_builder(x):
        A_t, B_t, C_t, th_deg, eta_p, Br, b4 = [float(v) for v in x]
        return lambda X, Y: helical_rotator_field(X, Y, A_t, B_t, C_t, np.radians(th_deg), eta_p, Br, b4)

    out = {}
    for db_tag, tids, n_mf_seq in [("V3_T1_h8_g8", [0], 4), ("V6_MultiTopo_T123_h8_g8", [0, 1, 2], 4)]:
        print(f"\n  --- [V6.3 {db_tag}] LF TuRBO-3 (90 evals) -> MF-TuRBO ({3 + n_mf_seq} M20 EM) -> M25 EM ---", flush=True)
        db_sub = filter_multitopo_db(db_v6, h_min_um=8.0, max_box_ceil=0.95, topo_ids=tids)
        opt = TuRBOOptimizer(bounds, n_trust_regions=3, n_init=10, L_init=0.8, L_min=0.05, L_max=1.6,
                             feasible_fn=feas, seed=101 if tids == [0] else 202)
        arch_X, arch_res = [], []
        lf_curve = []
        # Warm-start first evaluation at our physically informed helical seed
        warm_seeds = [
            np.array([0.0, -0.25, 0.0, 88.0, 1.65, -0.40, -0.22]),
            np.array([-0.15, -0.30, 0.10, 92.0, 1.75, -0.45, -0.15]),
        ]
        for it in range(90):
            xc = warm_seeds[it] if (it < len(warm_seeds) and feas(warm_seeds[it])) else opt.ask()
            try:
                m, _ = eval_multitopo_lf_darcy("circ_rot", fn_builder(xc), db_sub, setup, enforce_gmin_um=8.0)
                loss = float(m["combined_L"])
                arch_X.append(xc.copy())
                arch_res.append(m)
            except Exception:
                loss = 5.0
            opt.tell(xc, loss)
            lf_curve.append(float(opt.best_y))

        best_lf_idx = int(np.argmin([r["combined_L"] for r in arch_res]))
        best_lf_x = arch_X[best_lf_idx]
        best_lf_m = arch_res[best_lf_idx]
        print(f"  [LF Best {db_tag}] L={best_lf_m['combined_L']:.4f} (E={best_lf_m['E_worst']:.4f}, "
              f"J={best_lf_m['J_core_spectral']:.4f}, rot={best_lf_m['polar_rot_deg']:+.2f} deg, "
              f"gain={best_lf_m['polar_iso_gain']:.4f}) | params={[round(v,3) for v in best_lf_x]}", flush=True)

        mf_res = run_mf_turbo_loop(
            "circ_rot", bounds, param_names, fn_builder, db_sub, setup, bg_m20,
            best_lf_x, arch_X, arch_res, feas,
            n_hf_init=3, n_hf_seq=n_mf_seq, enforce_gmin_um=8.0, E_weight=1.0, seed=303,
        )
        # Independent high-res M25 (1250x1250) Stokes EM validation!
        best_x = np.asarray(mf_res["best_x"], dtype=float)
        m25, _ = eval_multitopo_full_em("circ_rot", fn_builder(best_x), db_sub, bg_m25, M_cell=25, enforce_gmin_um=8.0)
        print(f"  [V6.3 M25 VALIDATED {db_tag}] rot={m25['polar_rot_deg']:+.2f} deg | gain={m25['polar_iso_gain']:.4f} | "
              f"E={m25['E_worst']:.4f} | J={m25['J_core_spectral']:.4f} | L={m25['combined_L']:.4f} | "
              f"g_min={m25['clearance']['min_clearance_um']:.1f} um | h={m25['h_min_used_um']:.1f} um | "
              f"topos={m25['topo_counts']} | res={m25['rel_res']:.1e}", flush=True)

        out[db_tag] = {
            "lf_best_params": {k: float(v) for k, v in zip(param_names, best_lf_x)},
            "lf_best_darcy": best_lf_m,
            "lf_convergence_curve": lf_curve,
            "ard_sensitivity": opt.get_ard_summary(param_names),
            "mf_turbo": mf_res,
            "final_em_m25": m25,
        }
    return out


# ==============================================================================
# 7. V6.4: Complex-Shape 10D Azimuthal-Harmonic MF-TuRBO (comp_cloak & comp_conc)
# ==============================================================================
def run_v6_4_complex_10d_mfturbo(db_v6, bg_m20, bg_m25):
    """10D Azimuthal-Harmonic MF-TuRBO on comp_cloak & comp_conc under STRICT dual
    manufacturing constraints (h_min >= 8.0 um AND g_min >= 8.0 um):
        (A, B, C, eta_pre, a1, b1, a2, b2, a3, b3)
    Directly fixes V5.5 comp_cloak's g_min = 5.0 um and +1.96 deg parasitic rotation,
    verified in BOTH 1000x1000 (M20) and 1250x1250 (M25) Stokes EM!"""
    print("\n=== [V6.4] Complex-Shape 10D Azimuthal-Harmonic MF-TuRBO (h>=8um & g>=8um) ===", flush=True)
    setup = _setup_darcy_two_basis(N=150)
    db_sub = filter_multitopo_db(db_v6, h_min_um=8.0, max_box_ceil=0.95, topo_ids=[0, 1, 2])
    param_names = ["A", "B", "C", "eta_pre", "a1", "b1", "a2", "b2", "a3", "b3"]
    out = {}

    for dev in ("comp_cloak", "comp_conc"):
        if dev == "comp_cloak":
            eta_lo, eta_hi = 0.22, 0.42
            warm_x0 = np.array([-0.24, -0.74, -0.05, 0.295, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            rot_pw = 0.15  # explicitly discourage parasitic rotation in comp_cloak!
        else:
            eta_lo, eta_hi = 1.56, 2.00
            warm_x0 = np.array([-0.23, -0.49, -0.10, 1.720, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            rot_pw = 0.05

        bounds = np.array([
            [-0.75, 0.75],    # A
            [-1.05, 0.25],    # B
            [-1.10, 1.10],    # C
            [eta_lo, eta_hi], # eta_pre
            [-0.18, 0.18],    # a1
            [-0.18, 0.18],    # b1
            [-0.18, 0.18],    # a2
            [-0.18, 0.18],    # b2
            [-0.22, 0.22],    # a3 (3-lobe primary harmonic!)
            [-0.22, 0.22],    # b3
        ], dtype=float)

        def feas(x, d_k=dev, bnd=bounds):
            if np.any(x < bnd[:, 0]) or np.any(x > bnd[:, 1]):
                return False
            return continuous_min_fr_azimuthal_harmonic(
                d_k, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9]
            ) > 0.09

        def fn_builder(x, d_k=dev):
            p = [float(v) for v in x]
            return lambda X, Y: azimuthal_harmonic_radial_field(X, Y, d_k, *p)

        print(f"\n  --- [V6.4 {dev}] 10D LF TuRBO-3 (110 evals) -> MF-TuRBO (7 M20 EM) -> M25 EM ---", flush=True)
        opt = TuRBOOptimizer(bounds, n_trust_regions=3, n_init=12, L_init=0.8, L_min=0.05, L_max=1.6,
                             feasible_fn=feas, seed=404 if dev == "comp_cloak" else 505)
        arch_X, arch_res = [], []
        lf_curve = []
        for it in range(110):
            xc = warm_x0 if (it == 0 and feas(warm_x0)) else opt.ask()
            try:
                m, _ = eval_multitopo_lf_darcy(dev, fn_builder(xc), db_sub, setup, enforce_gmin_um=8.0)
                loss = float(m["combined_L"]) + rot_pw * abs(np.radians(m["polar_rot_deg"]))
                arch_X.append(xc.copy())
                arch_res.append(m)
            except Exception:
                loss = 5.0
            opt.tell(xc, loss)
            lf_curve.append(float(opt.best_y))

        best_lf_idx = int(np.argmin([r["combined_L"] + rot_pw * abs(np.radians(r["polar_rot_deg"])) for r in arch_res]))
        best_lf_x = arch_X[best_lf_idx]
        best_lf_m = arch_res[best_lf_idx]
        print(f"  [LF Best {dev}] L={best_lf_m['combined_L']:.4f} (E={best_lf_m['E_worst']:.4f}, "
              f"J={best_lf_m['J_core_spectral']:.4f}, gain={best_lf_m['polar_iso_gain']:.4f}, "
              f"rot={best_lf_m['polar_rot_deg']:+.2f} deg)", flush=True)

        mf_res = run_mf_turbo_loop(
            dev, bounds, param_names, fn_builder, db_sub, setup, bg_m20,
            best_lf_x, arch_X, arch_res, feas,
            n_hf_init=3, n_hf_seq=4, enforce_gmin_um=8.0, E_weight=1.05,
            rot_penalty_w=rot_pw, seed=606 if dev == "comp_cloak" else 707,
        )
        best_x = np.asarray(mf_res["best_x"], dtype=float)
        m25, _ = eval_multitopo_full_em(dev, fn_builder(best_x), db_sub, bg_m25, M_cell=25, enforce_gmin_um=8.0)
        print(f"  [V6.4 M25 VALIDATED {dev}] E={m25['E_worst']:.4f} | J={m25['J_core_spectral']:.4f} | "
              f"L={m25['combined_L']:.4f} | gain={m25['polar_iso_gain']:.4f} | rot={m25['polar_rot_deg']:+.2f} deg | "
              f"g_min={m25['clearance']['min_clearance_um']:.1f} um | h={m25['h_min_used_um']:.1f} um | "
              f"topos={m25['topo_counts']} | res={m25['rel_res']:.1e}", flush=True)

        out[dev] = {
            "lf_best_params": {k: float(v) for k, v in zip(param_names, best_lf_x)},
            "lf_best_darcy": best_lf_m,
            "lf_convergence_curve": lf_curve,
            "ard_sensitivity": opt.get_ard_summary(param_names),
            "mf_turbo": mf_res,
            "final_em_m25": m25,
        }
    return out


# ==============================================================================
# 8. V6.5: Multi-Output Co-Kriging MF-TuRBO vs V5.3 Scalar-Bias MF-DCO (M25 EM)
# ==============================================================================
def run_v6_5_circular_mfturbo_vs_v53(db_v6, bg_m20, bg_m25):
    """Direct head-to-head comparison of Multi-Output Co-Kriging MF-TuRBO (modeling BOTH
    delta_E and delta_C in 5D: A, B, C, eta_pre, beta4c) vs V5.3 Scalar-Bias MF-DCO
    (circ_cloak M25 L=0.0289, circ_conc M25 L=0.0260) under strict h_min >= 8.0 um & g_min >= 8.0 um,
    validated at 1250x1250 (M25) Stokes EM!"""
    print("\n=== [V6.5] Multi-Output Co-Kriging MF-TuRBO vs V5.3 MF-DCO (circ_cloak & circ_conc, M25 EM) ===", flush=True)
    setup = _setup_darcy_two_basis(N=150)
    db_sub = filter_multitopo_db(db_v6, h_min_um=8.0, max_box_ceil=0.95, topo_ids=[0, 1, 2])
    param_names = ["A", "B", "C", "eta_pre", "beta4c"]
    out = {}

    for dev in ("circ_cloak", "circ_conc"):
        if dev == "circ_cloak":
            eta_lo, eta_hi = 0.22, 0.38
            warm_x0 = np.array([-0.14, -0.82, -0.05, 0.285, 0.0])
        else:
            eta_lo, eta_hi = 1.46, 1.76
            warm_x0 = np.array([-0.17, -0.52, -0.05, 1.565, 0.0])

        bounds = np.array([
            [-0.75, 0.75],    # A
            [-1.05, 0.20],    # B
            [-1.10, 1.10],    # C
            [eta_lo, eta_hi], # eta_pre
            [-0.20, 0.20],    # beta4c (4th-harmonic lattice alignment!)
        ], dtype=float)

        def feas(x, d_k=dev, bnd=bounds):
            if np.any(x < bnd[:, 0]) or np.any(x > bnd[:, 1]):
                return False
            return continuous_min_fr_extended_8d(d_k, x[0], x[1], x[2], x[3], x[4]) > 0.09

        def fn_builder(x, d_k=dev):
            A, B, C, eta_p, b4c = [float(v) for v in x]
            return lambda X, Y: extended_8d_radial_field(X, Y, d_k, A, B, C, eta_p, b4c, 0.0, 0.0, 0.22)

        print(f"\n  --- [V6.5 {dev}] 5D LF TuRBO-1 (80 evals) -> MF-TuRBO (6 M20 EM) -> M25 EM ---", flush=True)
        opt = TuRBOOptimizer(bounds, n_trust_regions=1, n_init=14, L_init=0.8, L_min=0.04, L_max=1.6,
                             feasible_fn=feas, seed=808 if dev == "circ_cloak" else 909)
        arch_X, arch_res = [], []
        for it in range(80):
            xc = warm_x0 if (it == 0 and feas(warm_x0)) else opt.ask()
            try:
                m, _ = eval_multitopo_lf_darcy(dev, fn_builder(xc), db_sub, setup, enforce_gmin_um=8.0)
                loss = float(m["combined_L"])
                arch_X.append(xc.copy())
                arch_res.append(m)
            except Exception:
                loss = 5.0
            opt.tell(xc, loss)

        best_lf_idx = int(np.argmin([r["combined_L"] for r in arch_res]))
        best_lf_x = arch_X[best_lf_idx]
        best_lf_m = arch_res[best_lf_idx]
        print(f"  [LF Best {dev}] L={best_lf_m['combined_L']:.4f} (E={best_lf_m['E_worst']:.4f}, "
              f"J={best_lf_m['J_core_spectral']:.4f}, gain={best_lf_m['polar_iso_gain']:.4f})", flush=True)

        mf_res = run_mf_turbo_loop(
            dev, bounds, param_names, fn_builder, db_sub, setup, bg_m20,
            best_lf_x, arch_X, arch_res, feas,
            n_hf_init=3, n_hf_seq=3, enforce_gmin_um=8.0, E_weight=1.10,
            seed=818 if dev == "circ_cloak" else 919,
        )
        best_x = np.asarray(mf_res["best_x"], dtype=float)
        m25, _ = eval_multitopo_full_em(dev, fn_builder(best_x), db_sub, bg_m25, M_cell=25, enforce_gmin_um=8.0)
        print(f"  [V6.5 M25 VALIDATED {dev}] E={m25['E_worst']:.4f} | J={m25['J_core_spectral']:.4f} | "
              f"L={m25['combined_L']:.4f} | gain={m25['polar_iso_gain']:.4f} | rot={m25['polar_rot_deg']:+.2f} deg | "
              f"g_min={m25['clearance']['min_clearance_um']:.1f} um | h={m25['h_min_used_um']:.1f} um | res={m25['rel_res']:.1e}", flush=True)

        out[dev] = {
            "lf_best_params": {k: float(v) for k, v in zip(param_names, best_lf_x)},
            "lf_best_darcy": best_lf_m,
            "ard_sensitivity": opt.get_ard_summary(param_names),
            "mf_turbo": mf_res,
            "final_em_m25": m25,
        }
    return out
