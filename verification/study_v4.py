"""V4 Discretization-Aware Coordinate Transformation & Interface Co-Design Suite:
  - V4.0 (P0): Cartesian finite-difference inverse-Jacobian verification across ALL V3/V4 maps,
               plus repaired 4th-harmonic circular rotator Darcy sweep & M20/M25 Stokes EM verification.
  - V4.1 (P1): Three-parameter boundary-aware radial coordinate map family P(s; A, B, C)
               (smooth inner/outer interface transitions on both circular AND complex geometries),
               zero-DB vs real-V3-DB sweeps, and full 1000x1000 (M20) & 1250x1250 (M25) Stokes EM!
  - V4.2 (P1): Manufacturability vs performance trade-off under minimum solid pillar width h_min
               (4.8 to 16.0 um) verified in Darcy, 1000x1000 (M20) EM, and 1250x1250 (M25) EM!
  - V4.3 (P2): Full realizability error map D(xi, psi), 4-way DB ablation (A/B/C/D), formal
               zero-DB 50x50 baseline & fixed-300x300 tensor-sampling convergence, and active
               macro-feedback rim-compensated tensor design verified in M20 & M25 Stokes EM!

References:
  k0_physical_ref = 0.00863  (converged 2D periodic Stokes background ~5.52e-11 m^2 / (80 um)^2)
  k0_db_ref_N40   = 0.008931117141  (N=40 cut-cell background used to normalize V2 & V3 DBs consistently)
"""

import os
import time
import json
import hashlib
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize

from reproduction.geometry import (
    DOMAIN_SIZE_MM, N_UNITS, BG_PILLAR_N, CIRC_R1, CIRC_R2,
    CIRC_ROT_ANGLE, COMP_ROT_ANGLE,
    unit_centroids_mm, get_device_boundaries, device_region_masks,
)
from reproduction.transforms import (
    permeability_tensor_field, rotate_polar_tensor,
)
from reproduction.em_solver import build_assembled_device_sdf

from .study_theory import minimum_distortion_tensor_field
from .study_microscale import spd_distance_2x2
from .study_v2 import (
    design_device_custom_field_spd,
    solve_stokes_mac_two_basis,
    evaluate_continuous_omnidirectional,
)
from .study_v3 import (
    interpolated_radial_field,
    interpolated_rotator_field,
    harmonic4_circular_radial_field,
    harmonic4_circular_rotator_field,
    compute_centered_directional_envelope,
    check_device_min_clearance_um,
    _setup_darcy_two_basis,
    _eval_darcy_two_basis,
    _match_and_eval_darcy,
)

# Explicit distinction between converged physical background and N=40 DB normalization reference
K0_PHYSICAL_REF_DIMLESS = 5.521e-11 / (80.0e-6 ** 2)   # ~0.0086266 (converged mtype=11)
K0_DB_REF_N40_DIMLESS = 0.008931117141088556            # exact N=40 cut-cell reference

_D_BOUNDS_CACHE = {}


def compute_cache_fingerprint(paths):
    """Compute a fast SHA-256 fingerprint across code and database inputs to prevent
    stale JSON checkpoints from being mixed with modified source files or databases."""
    h = hashlib.sha256()
    for p in sorted(paths):
        ap = os.path.abspath(p)
        h.update(os.path.basename(ap).encode("utf-8"))
        if os.path.exists(ap):
            st = os.stat(ap)
            h.update(str(st.st_size).encode("utf-8"))
            with open(ap, "rb") as f:
                if st.st_size <= 2 * 1024 * 1024:
                    h.update(f.read())
                else:
                    h.update(f.read(131072))
                    f.seek(-131072, os.SEEK_END)
                    h.update(f.read(131072))
        else:
            h.update(b"MISSING")
    return h.hexdigest()[:16]


def _device_D_bounds(device_key):
    """Exact global min/max of D(th') = ln(R2(th')/R1(th')) over [0, 2*pi)."""
    if device_key not in _D_BOUNDS_CACHE:
        r1_fn, r2_fn, _, _ = get_device_boundaries(device_key)
        ths = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
        D_vals = np.log(r2_fn(ths) / r1_fn(ths))
        _D_BOUNDS_CACHE[device_key] = (float(np.min(D_vals)), float(np.max(D_vals)))
    return _D_BOUNDS_CACHE[device_key]


def continuous_min_fr_boundary_aware(device_key, A=0.0, B=0.0, C=0.0, eta=None):
    """Analytical global minimum of f_r(s, th') = 1 - (ln(eta)/D(th')) * P(s) over
    the entire continuous shell (s in [0, 1], th' in [0, 2*pi)).
    Since P(s) is cubic in s, its exact global extrema on [0, 1] occur at s in {0, 1}
    or at real roots of P'(s) = (-6C)s^2 + (12B+6C)s + (2A-6B-C) = 0 in (0, 1).
    """
    if eta is None:
        eta = _radial_eta_default(device_key)
    alpha = float(np.log(eta))
    D_min, D_max = _device_D_bounds(device_key)
    cand_s = [0.0, 1.0]
    a_q = -6.0 * C
    b_q = 12.0 * B + 6.0 * C
    c_q = 2.0 * A - 6.0 * B - C
    if abs(a_q) < 1e-14:
        if abs(b_q) > 1e-14:
            r = -c_q / b_q
            if 0.0 < r < 1.0:
                cand_s.append(float(r))
    else:
        disc = b_q * b_q - 4.0 * a_q * c_q
        if disc >= 0.0:
            sq = float(np.sqrt(disc))
            for r in ((-b_q - sq) / (2.0 * a_q), (-b_q + sq) / (2.0 * a_q)):
                if 0.0 < r < 1.0:
                    cand_s.append(float(r))
    P_vals = [1.0 + A * (2.0 * s - 1.0) + B * (6.0 * s * s - 6.0 * s + 1.0) + C * s * (1.0 - s) * (2.0 * s - 1.0)
              for s in cand_s]
    P_min, P_max = min(P_vals), max(P_vals)
    fr_corners = [1.0 - (alpha / D) * P for D in (D_min, D_max) for P in (P_min, P_max)]
    return float(min(fr_corners))


# ==============================================================================
# V4.1: Boundary-Aware 3-Parameter Radial Coordinate Map Family (A, B, C)
# ==============================================================================
def _radial_eta_default(device_key):
    if "cloak" in device_key:
        return float(np.exp(-1.0))
    if device_key == "circ_conc":
        return 1.5
    if device_key == "comp_conc":
        return float(np.exp(0.5))
    raise ValueError(f"Not a radial device: {device_key}")


def boundary_aware_radial_field(X, Y, device_key, A=0.0, B=0.0, C=0.0, eta=None, f_r_min_gate=0.08):
    """Three-parameter boundary-aware radial coordinate map for circular & complex shells:
        D(th') = ln(R2(th') / R1(th')),   s = ln(r' / R1(th')) / D(th') in [0, 1]
        P(s)   = 1 + A*(2s - 1) + B*(6s^2 - 6s + 1) + C*s*(1 - s)*(2s - 1)
        int_0^1 P(s) ds = 1 identically for all (A, B, C).
        Inverse map:
            ln r(r', th') = ln r' + ln(eta) * (1 - int_0^s P(u) du),   theta = th'
        Exact boundary conditions:
            r(R1(th'), th') = eta * R1(th'),   r(R2(th'), th') = R2(th')
        Interface anisotropy levels:
            p_in  = P(0) = 1 - A + B
            p_out = P(1) = 1 + A + B
        When A = 0, B = -1 (any C): P(0) = P(1) = 0 => f_r = 1 and g_th = 0 on BOTH
        inner and outer boundaries (even for complex shapes!), so K*(R1) = K*(R2) = K0*I.
        Normalized permeability tensor satisfies det(K*/K0) = 1 identically.

        Enforces an ANALYTICAL GLOBAL continuous invertibility check over all
        (s in [0,1], th' in [0,2*pi)) via continuous_min_fr_boundary_aware() so
        local folding between discrete unit centroids cannot pass undetected.
    """
    if eta is None:
        eta = _radial_eta_default(device_key)
    fr_global_min = continuous_min_fr_boundary_aware(device_key, A, B, C, eta=eta)
    if fr_global_min <= f_r_min_gate:
        raise ValueError(
            f"Continuous radial map invertibility gate failed: global min f_r={fr_global_min:.4f} "
            f"<= {f_r_min_gate} for {device_key} (A={A}, B={B}, C={C}, eta={eta:.4f})"
        )
    alpha = float(np.log(eta))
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
        f_r = 1.0 - (alpha / D) * P
        if np.any(f_r <= f_r_min_gate):
            raise ValueError(f"Discrete radial Jacobian min(f_r)={f_r.min():.4f} <= {f_r_min_gate}")
        g_th = (alpha / D) * P * (dR1s / R1s + s * dD)
        k11 = (1.0 + g_th * g_th) / f_r
        k12 = -g_th
        k22 = f_r
        Kxx[shell], Kxy[shell], Kyy[shell] = rotate_polar_tensor(k11, k12, k22, ths)
    return Kxx, Kxy, Kyy


def _design_with_hmin(device_key, K_func, db, h_min_um=0.0):
    """Design a 50x50 device with optional minimum physical pillar width h_min (um) filter."""
    if h_min_um > 0.0:
        min_side_um = np.minimum(db["w"], db["h"]) * 80.0
        keep = min_side_um >= h_min_um - 1e-6
        sub_db = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == len(keep) else v) for k, v in db.items()}
    else:
        sub_db = db
    des = design_device_custom_field_spd(device_key, K_func, sub_db)
    sh = des["shell_mask"]
    sides_um = np.minimum(des["unit_w"][sh], des["unit_h"][sh]) * 80.0
    des["h_min_used_um"] = float(sides_um.min())
    des["n_pillars_h_le_8um"] = int(np.sum(sides_um <= 8.001))
    des["n_long_pillars_w_gt_0p94"] = int(np.sum(np.maximum(des["unit_w"][sh], des["unit_h"][sh]) > 0.941))
    return des


# ==============================================================================
# V4.0: Cartesian Finite-Difference Inverse-Jacobian Self-Test (ALL V3 & V4 Maps)
# ==============================================================================
def _fd_tensor_from_inverse_map(inv_map_xy, x0, y0, h=1e-6):
    """Compute exact transformation permeability tensor K*/K0 = (det F) * F^{-1} F^{-T}
    via central Cartesian finite differences of the inverse map (x', y') -> (x, y).
    """
    xm, ym = inv_map_xy(x0 - h, y0)
    xp, yp = inv_map_xy(x0 + h, y0)
    xym, yym = inv_map_xy(x0, y0 - h)
    xyp, yyp = inv_map_xy(x0, y0 + h)
    F = np.array([
        [(xp - xm) / (2.0 * h), (xyp - xym) / (2.0 * h)],
        [(yp - ym) / (2.0 * h), (yyp - yym) / (2.0 * h)],
    ], dtype=float)
    detF = float(np.linalg.det(F))
    Finv = np.linalg.inv(F)
    return detF * (Finv @ Finv.T)


def verify_all_coordinate_maps_fd():
    """Verify every analytical coordinate-map tensor implementation in V3 and V4 against
    direct Cartesian finite-difference inverse Jacobians. Raises AssertionError on mismatch.
    """
    results = []

    def check_case(name, inv_map_xy, tensor_fn, test_pts):
        max_rel_frob = 0.0
        max_spd = 0.0
        sample_detail = None
        for (x0, y0) in test_pts:
            K_fd = _fd_tensor_from_inverse_map(inv_map_xy, x0, y0)
            kxx, kxy, kyy = tensor_fn(np.array([x0]), np.array([y0]))
            K_an = np.array([[kxx[0], kxy[0]], [kxy[0], kyy[0]]], dtype=float)
            rel_frob = float(np.linalg.norm(K_an - K_fd, "fro") / np.linalg.norm(K_fd, "fro"))
            d_s = float(spd_distance_2x2(K_an[0, 0], K_an[0, 1], K_an[1, 1], K_fd[0, 0], K_fd[0, 1], K_fd[1, 1]))
            if rel_frob >= max_rel_frob:
                max_rel_frob = rel_frob
                sample_detail = {"x": x0, "y": y0, "K_fd": K_fd.tolist(), "K_an": K_an.tolist()}
            max_spd = max(max_spd, d_s)
        if max_rel_frob > 1e-6 or max_spd > 1e-6:
            raise AssertionError(f"FD Jacobian check FAILED for {name}: rel_frob={max_rel_frob:.3e}, spd={max_spd:.3e}")
        rec = {"map": name, "max_rel_frob": max_rel_frob, "max_spd_err": max_spd, "passed": True}
        results.append(rec)
        return rec

    # Reviewer's exact circular test point: s=0.25, th=22.5 deg (r'=0.84693 mm) + additional angles/radii
    D_circ = np.log(CIRC_R2 / CIRC_R1)
    r_s25 = CIRC_R1 * np.exp(0.25 * D_circ)
    pts_circ = [
        (r_s25 * np.cos(np.radians(22.5)), r_s25 * np.sin(np.radians(22.5))),
        (1.05 * np.cos(np.radians(63.0)),  1.05 * np.sin(np.radians(63.0))),
        (1.25 * np.cos(np.radians(141.0)), 1.25 * np.sin(np.radians(141.0))),
    ]
    pts_comp = []
    r1c, r2c, _, _ = get_device_boundaries("comp_cloak")
    for ang_deg, frac in [(20.0, 0.3), (110.0, 0.55), (235.0, 0.75)]:
        th = np.radians(ang_deg)
        rr = float(r1c(th) * (1.0 - frac) + r2c(th) * frac)
        pts_comp.append((rr * np.cos(th), rr * np.sin(th)))

    # 1. Repaired harmonic4_circular_rotator_field (beta=+0.1 and beta=-0.4)
    for beta in (0.1, -0.4):
        def inv_h4_rot(x, y, b=beta):
            r = np.hypot(x, y); th = np.arctan2(y, x)
            s = np.log(r / CIRC_R1) / D_circ
            th_v = th - CIRC_ROT_ANGLE * np.log(CIRC_R2 / r) / D_circ + b * s * (1.0 - s) * np.sin(4.0 * th)
            return r * np.cos(th_v), r * np.sin(th_v)
        check_case(f"harmonic4_circular_rotator(beta={beta:+.1f})", inv_h4_rot,
                   lambda X, Y, b=beta: harmonic4_circular_rotator_field(X, Y, b), pts_circ)

    # 2. harmonic4_circular_radial_field (cloak & conc)
    for dev, beta in [("circ_cloak", 0.1), ("circ_conc", -0.1)]:
        eta = _radial_eta_default(dev); alpha = np.log(eta)
        def inv_h4_rad(x, y, a=alpha, b=beta):
            r = np.hypot(x, y); th = np.arctan2(y, x)
            s = np.log(r / CIRC_R1) / D_circ
            ln_rv = np.log(r) + a * (1.0 - s) + b * s * (1.0 - s) * np.cos(4.0 * th)
            rv = np.exp(ln_rv)
            return rv * np.cos(th), rv * np.sin(th)
        check_case(f"harmonic4_circular_radial({dev}, beta={beta:+.1f})", inv_h4_rad,
                   lambda X, Y, d=dev, b=beta: harmonic4_circular_radial_field(X, Y, d, b, base="power_law"), pts_circ)

    # 3. V3.4 interpolated_radial_field & interpolated_rotator_field (circular & complex)
    for dev, pts in [("circ_cloak", pts_circ), ("comp_conc", pts_comp)]:
        r1f, r2f, _, _ = get_device_boundaries(dev)
        eta = _radial_eta_default(dev); alpha = np.log(eta)
        tau = 0.375
        def inv_irad(x, y, r1=r1f, r2=r2f, a=alpha, t=tau):
            r = np.hypot(x, y); th = np.arctan2(y, x)
            R1, R2 = float(r1(th)), float(r2(th))
            ln_exp = np.log(r) + a * (R1 * R2 / (R2 - R1)) * (1.0 / r - 1.0 / R2)
            ln_pow = np.log(r) + a * np.log(R2 / r) / np.log(R2 / R1)
            rv = np.exp((1.0 - t) * ln_exp + t * ln_pow)
            return rv * np.cos(th), rv * np.sin(th)
        check_case(f"interpolated_radial({dev}, tau={tau})", inv_irad,
                   lambda X, Y, d=dev, t=tau: interpolated_radial_field(X, Y, d, t), pts)

    for dev, pts, t0 in [("circ_rot", pts_circ, CIRC_ROT_ANGLE), ("comp_rot", pts_comp, COMP_ROT_ANGLE)]:
        r1f, r2f, _, _ = get_device_boundaries(dev)
        tau = 0.5
        def inv_irot(x, y, r1=r1f, r2=r2f, th0=t0, t=tau):
            r = np.hypot(x, y); th = np.arctan2(y, x)
            R1, R2 = float(r1(th)), float(r2(th))
            phi = th0 * ((1.0 - t) * (R2 - r) / (R2 - R1) + t * np.log(R2 / r) / np.log(R2 / R1))
            th_v = th - phi
            return r * np.cos(th_v), r * np.sin(th_v)
        check_case(f"interpolated_rotator({dev}, tau={tau})", inv_irot,
                   lambda X, Y, d=dev, t=tau: interpolated_rotator_field(X, Y, d, t), pts)

    # 4. V4.1 boundary_aware_radial_field (A, B, C) on BOTH circular & complex!
    for dev, pts, (A, B, C) in [
        ("circ_cloak", pts_circ, (0.0, -0.4, 0.3)),
        ("circ_conc",  pts_circ, (-0.2, -0.6, -0.4)),
        ("comp_cloak", pts_comp, (0.0, -1.0, 0.25)),
        ("comp_conc",  pts_comp, (-0.15, -0.5, -0.3)),
    ]:
        r1f, r2f, _, _ = get_device_boundaries(dev)
        eta = _radial_eta_default(dev); alpha = np.log(eta)
        def inv_ba(x, y, r1=r1f, r2=r2f, a=alpha, A_=A, B_=B, C_=C):
            r = np.hypot(x, y); th = np.arctan2(y, x)
            R1, R2 = float(r1(th)), float(r2(th))
            D = np.log(R2 / R1)
            s = np.log(r / R1) / D
            Pint = s + A_ * (s * s - s) + B_ * (2.0 * s**3 - 3.0 * s * s + s) - 0.5 * C_ * (s * (1.0 - s))**2
            rv = np.exp(np.log(r) + a * (1.0 - Pint))
            return rv * np.cos(th), rv * np.sin(th)
        check_case(f"boundary_aware_radial({dev}, A={A}, B={B}, C={C})", inv_ba,
                   lambda X, Y, d=dev, A_=A, B_=B, C_=C: boundary_aware_radial_field(X, Y, d, A_, B_, C_), pts)

    return results


# ==============================================================================
# V4.0b: Repaired V3.5 4th-Harmonic Circular Rotator Sweep + M20 & M25 EM
# ==============================================================================
def run_v4_0_repaired_harmonic4_rotator(db_v3, bg_m20, bg_m25):
    setup = _setup_darcy_two_basis(N=150)
    betas = np.linspace(-0.50, 0.50, 11)
    darcy_rows = []
    for b in betas:
        m = _match_and_eval_darcy("circ_rot", lambda X, Y, bb=float(b): harmonic4_circular_rotator_field(X, Y, bb), db_v3, setup)
        m["beta"] = float(b)
        darcy_rows.append(m)
    best_row = min(darcy_rows, key=lambda r: r["E_worst"]**2 + r["J_core_spectral"]**2)
    print(f"  [V4.0 Repaired Rotator Darcy] beta=0 (E={darcy_rows[5]['E_worst']:.5f}, J={darcy_rows[5]['J_core_spectral']:.5f}, rot={darcy_rows[5]['polar_rot_deg']:+.2f}) "
          f"-> best beta*={best_row['beta']:+.2f} (E={best_row['E_worst']:.5f}, J={best_row['J_core_spectral']:.5f}, rot={best_row['polar_rot_deg']:+.2f})", flush=True)

    em_m20 = {}
    em_m25 = {}
    for b in (0.0, -0.3, -0.4):
        tag = f"beta_{b:+.1f}"
        des = _design_with_hmin("circ_rot", lambda X, Y, bb=b: harmonic4_circular_rotator_field(X, Y, bb), db_v3)
        clr = check_device_min_clearance_um(des)
        # M20 (1000x1000)
        dx20, sp20, su20, sv20 = build_assembled_device_sdf(des["unit_w"], des["unit_h"], des["unit_th"], M_cell=20)
        r20 = solve_stokes_mac_two_basis(dx20, sp20, su20, sv20)
        m20 = evaluate_continuous_omnidirectional(r20, bg_m20, "circ_rot")
        m20.update({"beta": b, "avg_unit_d_spd": des["avg_spd"], "rel_res": r20["rel_res"],
                    "t_solve_s": r20["t_total"], "clearance": clr, "h_min_used_um": des["h_min_used_um"]})
        em_m20[tag] = m20
        # M25 (1250x1250)
        dx25, sp25, su25, sv25 = build_assembled_device_sdf(des["unit_w"], des["unit_h"], des["unit_th"], M_cell=25)
        r25 = solve_stokes_mac_two_basis(dx25, sp25, su25, sv25)
        m25 = evaluate_continuous_omnidirectional(r25, bg_m25, "circ_rot")
        m25.update({"beta": b, "avg_unit_d_spd": des["avg_spd"], "rel_res": r25["rel_res"],
                    "ndof": r25["ndof"], "t_solve_s": r25["t_total"], "clearance": clr, "h_min_used_um": des["h_min_used_um"]})
        em_m25[tag] = m25
        print(f"    [V4.0 EM] circ_rot {tag}: M20(E={m20['E_worst']:.4f}, J={m20['J_core_spectral']:.4f}, rot={m20['polar_rot_deg']:+.2f}, res={m20['rel_res']:.1e}) | "
              f"M25(E={m25['E_worst']:.4f}, J={m25['J_core_spectral']:.4f}, rot={m25['polar_rot_deg']:+.2f}, res={m25['rel_res']:.1e})", flush=True)

    return {"darcy_sweep": darcy_rows, "best_beta_darcy": best_row["beta"], "em_m20": em_m20, "em_m25": em_m25}


# ==============================================================================
# V4.1: Boundary-Aware Radial Maps (A, B, C) — Darcy + Full M20 & M25 EM!
# ==============================================================================
def run_v4_1_boundary_aware_radial(db_v3, bg_m20, bg_m25):
    setup = _setup_darcy_two_basis(N=150)
    X, Y = unit_centroids_mm(N_UNITS)
    devices = ["circ_cloak", "circ_conc", "comp_cloak", "comp_conc"]

    # 1. Formal Zero-DB Exact 50x50 Discretization Baseline (Exp vs Pow vs Double-Smooth (0,-1,0))
    zero_db_baseline = {}
    for dev in devices:
        zero_db_baseline[dev] = {}
        for tag, fn in [
            ("exponential", lambda x, y, d=dev: interpolated_radial_field(x, y, d, 0.0)),
            ("power_law",   lambda x, y, d=dev: interpolated_radial_field(x, y, d, 1.0)),
            ("double_smooth_A0_Bm1", lambda x, y, d=dev: boundary_aware_radial_field(x, y, d, 0.0, -1.0, 0.0)),
        ]:
            Kxx, Kxy, Kyy = fn(X, Y)
            m_ex = _eval_darcy_two_basis([Kxx, Kxy, Kyy], dev, setup)
            m_db = _match_and_eval_darcy(dev, fn, db_v3, setup)
            # Peak principal permeability / K0 on 50x50 centroids
            _, sh, _ = device_region_masks(X, Y, dev)
            tr = 0.5 * (Kxx[sh] + Kyy[sh]); df = np.hypot(0.5 * (Kxx[sh] - Kyy[sh]), Kxy[sh])
            peak_l1 = float(np.max(tr + df))
            zero_db_baseline[dev][tag] = {
                "exact_50x50": m_ex,
                "v3_db_darcy": m_db,
                "peak_lambda1_over_k0": peak_l1,
            }
        print(f"  [V4.1 Zero-DB 50x50] {dev:10s} | Exp E={zero_db_baseline[dev]['exponential']['exact_50x50']['E_worst']:.5f}, J={zero_db_baseline[dev]['exponential']['exact_50x50']['J_core_spectral']:.5f} "
              f"| Pow E={zero_db_baseline[dev]['power_law']['exact_50x50']['E_worst']:.5f}, J={zero_db_baseline[dev]['power_law']['exact_50x50']['J_core_spectral']:.5f} "
              f"| Smooth(0,-1) E={zero_db_baseline[dev]['double_smooth_A0_Bm1']['exact_50x50']['E_worst']:.5f}, J={zero_db_baseline[dev]['double_smooth_A0_Bm1']['exact_50x50']['J_core_spectral']:.5f}", flush=True)

    # 2. 2-Parameter (A, B) Sweep on V3 Real DB across ALL 4 radial devices
    A_grid = np.round(np.linspace(-0.6, 0.6, 7), 4)
    B_grid = np.round(np.linspace(-1.0, 0.2, 7), 4)
    ab_sweeps = {}
    best_ab = {}
    for dev in devices:
        rows = []
        for A in A_grid:
            for B in B_grid:
                try:
                    m = _match_and_eval_darcy(dev, lambda x, y, d=dev, a_=float(A), b_=float(B): boundary_aware_radial_field(x, y, d, a_, b_, 0.0), db_v3, setup)
                except ValueError:
                    continue
                m["A"] = float(A); m["B"] = float(B); m["C"] = 0.0
                m["p_in"] = float(1.0 - A + B); m["p_out"] = float(1.0 + A + B)
                m["combined"] = float(np.hypot(m["E_worst"], m["J_core_spectral"]))
                rows.append(m)
        # Non-dominated Pareto subset (min E_worst, min J_core_spectral)
        nd = []
        for r in rows:
            if not any((o["E_worst"] <= r["E_worst"] and o["J_core_spectral"] <= r["J_core_spectral"]
                        and (o["E_worst"] < r["E_worst"] or o["J_core_spectral"] < r["J_core_spectral"])) for o in rows):
                nd.append(r)
        nd.sort(key=lambda r: r["E_worst"])
        b_row = min(rows, key=lambda r: r["combined"])
        ab_sweeps[dev] = {"n_valid": len(rows), "all_points": rows, "nondominated": nd, "best_combined": b_row}
        best_ab[dev] = (b_row["A"], b_row["B"])
        print(f"  [V4.1 (A,B) Sweep] {dev:10s} ({len(rows)} valid): best (A={b_row['A']:+.1f}, B={b_row['B']:+.1f}) -> "
              f"E={b_row['E_worst']:.5f}, J={b_row['J_core_spectral']:.5f}, d_spd={b_row['mean_spd']:.4f} (n_pareto={len(nd)})", flush=True)

    # 3. 3rd-Parameter C Sweep around best (A*, B*) on circ_cloak & circ_conc
    c_sweeps = {}
    C_grid = np.round(np.linspace(-1.0, 1.0, 9), 4)
    for dev in ("circ_cloak", "circ_conc"):
        A0, B0 = best_ab[dev]
        rows = []
        for C in C_grid:
            try:
                m = _match_and_eval_darcy(dev, lambda x, y, d=dev, a_=A0, b_=B0, c_=float(C): boundary_aware_radial_field(x, y, d, a_, b_, c_), db_v3, setup)
            except ValueError:
                continue
            m["A"] = A0; m["B"] = B0; m["C"] = float(C)
            m["combined"] = float(np.hypot(m["E_worst"], m["J_core_spectral"]))
            rows.append(m)
        best_c = min(rows, key=lambda r: r["combined"])
        c_sweeps[dev] = {"A": A0, "B": B0, "rows": rows, "best": best_c}
        print(f"  [V4.1 C-Sweep] {dev:10s} at ({A0:+.1f},{B0:+.1f}): best C={best_c['C']:+.2f} -> E={best_c['E_worst']:.5f}, J={best_c['J_core_spectral']:.5f}", flush=True)

    # 4. Full 1000x1000 (M20) & 1250x1250 (M25) Pore-Resolved Stokes EM Verification!
    def eval_em(dev, label, fn, bg_res, M_cell):
        des = _design_with_hmin(dev, fn, db_v3)
        clr = check_device_min_clearance_um(des)
        dx, sp_, su_, sv_ = build_assembled_device_sdf(des["unit_w"], des["unit_h"], des["unit_th"], M_cell=M_cell)
        res = solve_stokes_mac_two_basis(dx, sp_, su_, sv_)
        m = evaluate_continuous_omnidirectional(res, bg_res, dev)
        m.update({
            "label": label, "M_cell": M_cell, "avg_unit_d_spd": des["avg_spd"], "max_unit_d_spd": des["max_spd"],
            "rel_res": res["rel_res"], "t_solve_s": res["t_total"], "clearance": clr,
            "h_min_used_um": des["h_min_used_um"], "n_pillars_h_le_8um": des["n_pillars_h_le_8um"],
        })
        print(f"    [V4.1 EM M{M_cell}] {dev:10s} {label:24s}: E={m['E_worst']:.4f}, J={m['J_core_spectral']:.4f}, "
              f"gain={m['polar_iso_gain']:.4f}, d_spd={m['avg_unit_d_spd']:.4f}, g_min={clr['min_clearance_um']:.1f}, h_min={des['h_min_used_um']:.1f}, res={res['rel_res']:.1e}", flush=True)
        return m

    em_m20 = {dev: {} for dev in devices}
    em_m25 = {"circ_cloak": {}, "circ_conc": {}}

    # Circular cloak M20 candidates (explicitly testing reviewer's 3 candidates + tau=0.375 + best C if new)
    cc_cands = [
        ("tau_0p375",       lambda x, y: interpolated_radial_field(x, y, "circ_cloak", 0.375)),
        ("BA_A0p0_Bm0p4",   lambda x, y: boundary_aware_radial_field(x, y, "circ_cloak", 0.0, -0.4, 0.0)),
        ("BA_Am0p2_Bm0p6",  lambda x, y: boundary_aware_radial_field(x, y, "circ_cloak", -0.2, -0.6, 0.0)),
        ("BA_A0p0_Bm1p0",   lambda x, y: boundary_aware_radial_field(x, y, "circ_cloak", 0.0, -1.0, 0.0)),
    ]
    A_cc, B_cc = best_ab["circ_cloak"]
    C_cc = c_sweeps["circ_cloak"]["best"]["C"]
    if (abs(A_cc - 0.0) > 1e-6 or abs(B_cc + 0.4) > 1e-6 or abs(C_cc) > 1e-6):
        cc_cands.append((f"BA_best_A{A_cc:+.1f}_B{B_cc:+.1f}_C{C_cc:+.2f}",
                         lambda x, y, a=A_cc, b=B_cc, c=C_cc: boundary_aware_radial_field(x, y, "circ_cloak", a, b, c)))
    for lbl, fn in cc_cands:
        em_m20["circ_cloak"][lbl] = eval_em("circ_cloak", lbl, fn, bg_m20, 20)

    # Circular cloak M25 head-to-head (Exp vs Pow vs BA(0,-0.4) vs BA(-0.2,-0.6) vs BA(0,-1.0))
    for lbl, fn in [
        ("V3_Exp",          lambda x, y: interpolated_radial_field(x, y, "circ_cloak", 0.0)),
        ("V3_Pow",          lambda x, y: interpolated_radial_field(x, y, "circ_cloak", 1.0)),
        ("BA_A0p0_Bm0p4",   lambda x, y: boundary_aware_radial_field(x, y, "circ_cloak", 0.0, -0.4, 0.0)),
        ("BA_Am0p2_Bm0p6",  lambda x, y: boundary_aware_radial_field(x, y, "circ_cloak", -0.2, -0.6, 0.0)),
        ("BA_A0p0_Bm1p0",   lambda x, y: boundary_aware_radial_field(x, y, "circ_cloak", 0.0, -1.0, 0.0)),
    ]:
        em_m25["circ_cloak"][lbl] = eval_em("circ_cloak", lbl, fn, bg_m25, 25)

    # Circular concentrator M20 & M25
    A_cn, B_cn = best_ab["circ_conc"]
    C_cn = c_sweeps["circ_conc"]["best"]["C"]
    cn_best_lbl = f"BA_best_A{A_cn:+.1f}_B{B_cn:+.1f}"
    em_m20["circ_conc"][cn_best_lbl] = eval_em(
        "circ_conc", cn_best_lbl, lambda x, y, a=A_cn, b=B_cn: boundary_aware_radial_field(x, y, "circ_conc", a, b, 0.0), bg_m20, 20)
    if abs(C_cn) > 1e-6:
        lbl_c = f"BA_bestC_A{A_cn:+.1f}_B{B_cn:+.1f}_C{C_cn:+.2f}"
        em_m20["circ_conc"][lbl_c] = eval_em(
            "circ_conc", lbl_c, lambda x, y, a=A_cn, b=B_cn, c=C_cn: boundary_aware_radial_field(x, y, "circ_conc", a, b, c), bg_m20, 20)
    em_m20["circ_conc"]["BA_A0p0_Bm1p0"] = eval_em(
        "circ_conc", "BA_A0p0_Bm1p0", lambda x, y: boundary_aware_radial_field(x, y, "circ_conc", 0.0, -1.0, 0.0), bg_m20, 20)

    for lbl, fn in [
        ("V3_Exp",     lambda x, y: interpolated_radial_field(x, y, "circ_conc", 0.0)),
        ("V3_Pow",     lambda x, y: interpolated_radial_field(x, y, "circ_conc", 1.0)),
        (cn_best_lbl,  lambda x, y, a=A_cn, b=B_cn: boundary_aware_radial_field(x, y, "circ_conc", a, b, 0.0)),
    ]:
        em_m25["circ_conc"][lbl] = eval_em("circ_conc", lbl, fn, bg_m25, 25)

    # Complex cloak & complex concentrator M20 (best (A*, B*) + double-smooth (0, -1))
    for dev in ("comp_cloak", "comp_conc"):
        A_, B_ = best_ab[dev]
        lbl_b = f"BA_best_A{A_:+.1f}_B{B_:+.1f}"
        em_m20[dev][lbl_b] = eval_em(dev, lbl_b, lambda x, y, d=dev, a=A_, b=B_: boundary_aware_radial_field(x, y, d, a, b, 0.0), bg_m20, 20)
        em_m20[dev]["BA_A0p0_Bm1p0"] = eval_em(dev, "BA_A0p0_Bm1p0", lambda x, y, d=dev: boundary_aware_radial_field(x, y, d, 0.0, -1.0, 0.0), bg_m20, 20)

    return {
        "zero_db_50x50_baseline": zero_db_baseline,
        "ab_sweeps": ab_sweeps,
        "c_sweeps": c_sweeps,
        "em_m20": em_m20,
        "em_m25": em_m25,
    }


# ==============================================================================
# V4.2: Manufacturability Trade-off (Minimum Pillar Width h_min) in Darcy + M20/M25 EM
# ==============================================================================
def run_v4_2_hmin_manufacturability(db_v3, bg_m20, bg_m25):
    setup = _setup_darcy_two_basis(N=150)
    hmin_list_darcy = [4.8, 6.4, 8.0, 9.6, 11.2, 12.8, 16.0]
    hmin_list_m20 = [4.8, 6.4, 8.0, 9.6, 11.2, 12.8]
    hmin_list_m25 = [8.0, 11.2]   # 4.8 um already solved in V4.0 beta=0.0 M25!

    darcy_rows = []
    em_m20_rows = []
    em_m25_rows = []

    K_rot = lambda X, Y: minimum_distortion_tensor_field(X, Y, "circ_rot")
    min_side_um = np.minimum(db_v3["w"], db_v3["h"]) * 80.0

    for hmin in hmin_list_darcy:
        keep = min_side_um >= hmin - 1e-6
        sub_db = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == len(keep) else v) for k, v in db_v3.items()}
        m_d = _match_and_eval_darcy("circ_rot", K_rot, sub_db, setup)
        m_d["h_min_constraint_um"] = hmin
        m_d["n_db_entries"] = int(np.sum(keep))
        darcy_rows.append(m_d)
        print(f"  [V4.2 Darcy h_min={hmin:4.1f} um] n_db={m_d['n_db_entries']:5d} | rot={m_d['polar_rot_deg']:+.2f}, E={m_d['E_worst']:.4f}, J={m_d['J_core_spectral']:.4f}, d_spd={m_d['mean_spd']:.4f}", flush=True)

        if hmin in hmin_list_m20:
            des = _design_with_hmin("circ_rot", K_rot, db_v3, h_min_um=hmin)
            clr = check_device_min_clearance_um(des)
            dx20, sp20, su20, sv20 = build_assembled_device_sdf(des["unit_w"], des["unit_h"], des["unit_th"], M_cell=20)
            r20 = solve_stokes_mac_two_basis(dx20, sp20, su20, sv20)
            m20 = evaluate_continuous_omnidirectional(r20, bg_m20, "circ_rot")
            m20.update({
                "h_min_constraint_um": hmin, "h_min_used_um": des["h_min_used_um"],
                "n_pillars_h_le_8um": des["n_pillars_h_le_8um"], "n_long_pillars": des["n_long_pillars_w_gt_0p94"],
                "avg_unit_d_spd": des["avg_spd"], "rel_res": r20["rel_res"], "clearance": clr,
            })
            em_m20_rows.append(m20)
            print(f"    [V4.2 EM M20 h_min={hmin:4.1f} um] rot={m20['polar_rot_deg']:+.2f}, E={m20['E_worst']:.4f}, J={m20['J_core_spectral']:.4f}, "
                  f"g_min={clr['min_clearance_um']:.1f}, h_used={des['h_min_used_um']:.1f}, res={r20['rel_res']:.1e}", flush=True)

        if hmin in hmin_list_m25:
            des = _design_with_hmin("circ_rot", K_rot, db_v3, h_min_um=hmin)
            clr = check_device_min_clearance_um(des)
            dx25, sp25, su25, sv25 = build_assembled_device_sdf(des["unit_w"], des["unit_h"], des["unit_th"], M_cell=25)
            r25 = solve_stokes_mac_two_basis(dx25, sp25, su25, sv25)
            m25 = evaluate_continuous_omnidirectional(r25, bg_m25, "circ_rot")
            m25.update({
                "h_min_constraint_um": hmin, "h_min_used_um": des["h_min_used_um"],
                "avg_unit_d_spd": des["avg_spd"], "rel_res": r25["rel_res"], "ndof": r25["ndof"], "clearance": clr,
            })
            em_m25_rows.append(m25)
            print(f"    [V4.2 EM M25 h_min={hmin:4.1f} um] rot={m25['polar_rot_deg']:+.2f}, E={m25['E_worst']:.4f}, J={m25['J_core_spectral']:.4f}, res={r25['rel_res']:.1e}", flush=True)

    return {"circ_rot_darcy": darcy_rows, "circ_rot_em_m20": em_m20_rows, "circ_rot_em_m25": em_m25_rows}


# ==============================================================================
# V4.3: Realizability Map D(xi, psi), 4-Way DB Ablation, Fixed-300x300 Discretization
#       Convergence, and Active Macro-Feedback Rim Compensation (Darcy + M20/M25 EM)
# ==============================================================================
def compute_exact_target_line_realizability(db, xi_target, psi_step_deg=0.25):
    """Directly evaluate minimum SPD distance D(xi*, psi) at an exact theoretical
    log-anisotropy level xi* (without snapping to a coarse 2D heatmap grid row)."""
    c_xx, c_xy, c_yy = db["Kxx"], db["Kxy"], db["Kyy"]
    n_psi = int(round(180.0 / psi_step_deg))
    psi_deg = np.linspace(-90.0, 90.0, n_psi, endpoint=False)
    psi_rad = np.radians(psi_deg)
    c_p, s_p = np.cos(psi_rad), np.sin(psi_rad)
    l1, l2 = float(np.exp(xi_target)), float(np.exp(-xi_target))
    txx = l1 * c_p * c_p + l2 * s_p * s_p
    txy = (l1 - l2) * s_p * c_p
    tyy = l1 * s_p * s_p + l2 * c_p * c_p
    D_line = np.empty(len(psi_deg), dtype=float)
    for i0 in range(0, len(psi_deg), 90):
        i1 = min(i0 + 90, len(psi_deg))
        Dmat = spd_distance_2x2(c_xx[None, :], c_xy[None, :], c_yy[None, :],
                                txx[i0:i1, None], txy[i0:i1, None], tyy[i0:i1, None])
        D_line[i0:i1] = np.min(Dmat, axis=1)
    iw = int(np.argmax(D_line))
    return {
        "xi_target": float(xi_target),
        "psi_step_deg": float(psi_step_deg),
        "max_D": float(D_line[iw]),
        "mean_D": float(np.mean(D_line)),
        "worst_psi_deg": float(psi_deg[iw]),
    }


def compute_realizability_error_map(db, xi_grid=None, psi_grid_deg=None):
    """Exact minimum SPD distance D(xi, psi) from unit-det target R(psi) diag(e^xi, e^-xi) R^T(psi)
    to the entire discrete database D, plus exact target-line evaluations at exact theoretical xi*."""
    if xi_grid is None:
        xi_grid = np.linspace(0.0, 2.0, 41)
    if psi_grid_deg is None:
        psi_grid_deg = np.linspace(-90.0, 90.0, 73)
    c_xx, c_xy, c_yy = db["Kxx"], db["Kxy"], db["Kyy"]
    D_map = np.empty((len(xi_grid), len(psi_grid_deg)), dtype=float)
    psi_rad = np.radians(psi_grid_deg)
    c_p, s_p = np.cos(psi_rad), np.sin(psi_rad)
    for i, xi in enumerate(xi_grid):
        l1 = np.exp(xi); l2 = np.exp(-xi)
        txx = l1 * c_p * c_p + l2 * s_p * s_p
        txy = (l1 - l2) * s_p * c_p
        tyy = l1 * s_p * s_p + l2 * c_p * c_p
        Dmat = spd_distance_2x2(c_xx[None, :], c_xy[None, :], c_yy[None, :],
                                txx[:, None], txy[:, None], tyy[:, None])
        D_map[i, :] = np.min(Dmat, axis=1)
    # Exact theoretical demand lines (not snapped to 0.05 grid!)
    q_rot60 = 1.0 + 0.5 * (CIRC_ROT_ANGLE / np.log(CIRC_R2 / CIRC_R1))**2
    q_rot60 = q_rot60 + np.sqrt(q_rot60**2 - 1.0)
    xi_rot60 = float(np.log(q_rot60))
    xi_cloak_pow = float(np.log(1.0 + 1.0 / np.log(CIRC_R2 / CIRC_R1)))
    rot_exact = compute_exact_target_line_realizability(db, xi_rot60, psi_step_deg=0.25)
    clk_exact = compute_exact_target_line_realizability(db, xi_cloak_pow, psi_step_deg=0.25)
    return {
        "xi_grid": xi_grid.tolist(),
        "psi_grid_deg": psi_grid_deg.tolist(),
        "D_map": D_map.tolist(),
        "exact_rot60_line": rot_exact,
        "exact_cloak_pow_line": clk_exact,
        "max_D_along_rot60_xi1p284": rot_exact["max_D"],
        "mean_D_along_rot60_xi1p284": rot_exact["mean_D"],
        "max_D_along_cloak_xi0p838": clk_exact["max_D"],
        "mean_D_along_cloak_xi0p838": clk_exact["mean_D"],
    }


def run_4way_db_ablation(db_v3):
    """Formal 4-way DB ablation separating long-rectangle geometry expansion (w > 0.94a)
    from local 2.5-deg angular refinement inside w <= 0.94a."""
    n_v2 = int(db_v3["n_v2_entries"])
    n_tot = len(db_v3["Kxx"])
    idx = np.arange(n_tot)
    is_v2 = idx < n_v2
    max_side = np.maximum(db_v3["w"], db_v3["h"])
    is_long = (~is_v2) & (max_side > 0.941)
    is_ang = (~is_v2) & (~is_long)

    subsets = {
        "A_V2_original":       is_v2,
        "B_long_rect_only":    is_v2 | is_long,
        "C_angle_refine_only": is_v2 | is_ang,
        "D_V3_full":           np.ones(n_tot, dtype=bool),
    }
    setup = _setup_darcy_two_basis(N=150)
    K_rot = lambda X, Y: minimum_distortion_tensor_field(X, Y, "circ_rot")
    out = {}
    for name, mask in subsets.items():
        sub = {k: (v[mask] if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == n_tot else v) for k, v in db_v3.items()}
        env = compute_centered_directional_envelope(sub, eps_m=0.15, half_win_deg=2.5)
        rot_d = _match_and_eval_darcy("circ_rot", K_rot, sub, setup)
        out[name] = {
            "n_entries": int(np.sum(mask)),
            "n_within_eps_m": env["n_within_eps_m"],
            "xi_at_0deg": env["xi_at_0deg"],
            "xi_at_45deg": env["xi_at_45deg"],
            "xi_min_all_angles": float(np.min(env["xi_max_strict"])),
            "aniso_at_45deg": env["aniso_at_45deg"],
            "ratio_0_to_45": env["ratio_0_to_45"],
            "circ_rot_darcy": rot_d,
        }
        print(f"  [V4.3 DB Ablation] {name:20s}: n={int(np.sum(mask)):5d}, n_det={env['n_within_eps_m']:4d}, "
              f"xi(45)={env['xi_at_45deg']:.4f} ({env['aniso_at_45deg']:5.2f}x), "
              f"circ_rot={rot_d['polar_rot_deg']:+.2f} deg (E={rot_d['E_worst']:.4f}, J={rot_d['J_core_spectral']:.4f})", flush=True)
    return out


def run_fixed300_spatial_sampling_convergence():
    """Fixed 300x300 Q1 Darcy mesh varying ONLY the spatial sampling resolution N_cell in {50,100,150,300}
    of the exact continuum target tensor (zero DB error), using a fixed evaluation margin (80 um from R1/R2)."""
    N = 300
    setup = _setup_darcy_two_basis(N=N)
    _, h, M, g, I, J, bc, free, P0 = setup
    xc = (np.arange(N) + 0.5) * (DOMAIN_SIZE_MM / N) - 0.5 * DOMAIN_SIZE_MM
    XC, YC = np.meshgrid(xc, xc, indexing="ij")
    RC = np.hypot(XC, YC)
    margin = 0.08  # 80 um fixed margin from R1 and R2
    ext_mask = (RC > CIRC_R2 + margin) & (np.abs(XC) < 1.84) & (np.abs(YC) < 1.84)
    core_mask = RC < CIRC_R1 - margin

    out = {"N_mesh": N, "margin_mm": margin, "N_cells": [50, 100, 150, 300], "devices": {}}
    for dev in ("circ_cloak", "circ_conc"):
        out["devices"][dev] = {"exponential": [], "power_law": []}
        C_t = (float(np.exp(-1.0)) if "cloak" in dev else 1.5) * np.eye(2)
        for map_lbl, tau in (("exponential", 0.0), ("power_law", 1.0)):
            for nc in (50, 100, 150, 300):
                rep = N // nc
                xs_c = (np.arange(nc) + 0.5) * (DOMAIN_SIZE_MM / nc) - 0.5 * DOMAIN_SIZE_MM
                X_c, Y_c = np.meshgrid(xs_c, xs_c, indexing="ij")
                Kxx, Kxy, Kyy = interpolated_radial_field(X_c, Y_c, dev, tau)
                k = [np.repeat(np.repeat(v, rep, axis=0), rep, axis=1) for v in (Kxx, Kxy, Kyy)]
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
                du = u[ext_mask] - np.eye(2)[None, :, :]
                A_m = np.einsum("nki,nkj->ij", du, du) / ext_mask.sum()
                E_w = float(np.sqrt(max(sla.eigvalsh(A_m)[-1], 0.0)))
                C_mat = u[core_mask].mean(axis=0)
                J_c = float(np.linalg.norm(C_mat - C_t, ord=2))
                out["devices"][dev][map_lbl].append({"N_cell": nc, "E_worst_fixed_roi": E_w, "J_core_fixed_roi": J_c})
        e50_e = out["devices"][dev]["exponential"][0]["E_worst_fixed_roi"]
        e300_e = out["devices"][dev]["exponential"][-1]["E_worst_fixed_roi"]
        e50_p = out["devices"][dev]["power_law"][0]["E_worst_fixed_roi"]
        e300_p = out["devices"][dev]["power_law"][-1]["E_worst_fixed_roi"]
        print(f"  [V4.3 Fixed-300 Sampling] {dev:10s} | Exp: {e50_e:.5f} -> {e300_e:.5f} | Pow: {e50_p:.5f} -> {e300_p:.5f}", flush=True)
    return out


def _compensated_radial_field(X, Y, device_key, A, B, C, d_in, d_out, m_shift):
    """Active discretization-aware tensor field:
        Start from boundary-aware map (A, B, C), then intentionally apply local rim compensation:
        - Multiply log-anisotropy on inner staircase cells (s < 0.20) by (1 + d_in)
        - Multiply log-anisotropy on outer staircase cells (s > 0.80) by (1 + d_out)
        - Apply uniform log-determinant shift m_shift to compensate discrete boundary flux bias
        Intentionally deviates from continuous Pi_h(K*) to cancel 50x50 finite-unit discretization error!
    """
    Kxx, Kxy, Kyy = boundary_aware_radial_field(X, Y, device_key, A, B, C)
    R = np.hypot(X, Y); TH = np.arctan2(Y, X)
    r1_fn, r2_fn, _, _ = get_device_boundaries(device_key)
    R1, R2 = r1_fn(TH), r2_fn(TH)
    sh = (R > R1) & (R < R2)
    if np.any(sh):
        s = np.log(R[sh] / R1[sh]) / np.log(R2[sh] / R1[sh])
        # Compute polar eigendecomposition and adjust xi & log-det on boundary rings
        kxx_s, kxy_s, kyy_s = Kxx[sh], Kxy[sh], Kyy[sh]
        tr = 0.5 * (kxx_s + kyy_s)
        df = np.hypot(0.5 * (kxx_s - kyy_s), kxy_s)
        l1 = np.maximum(tr + df, 1e-9); l2 = np.maximum(tr - df, 1e-9)
        psi = 0.5 * np.arctan2(2.0 * kxy_s, kxx_s - kyy_s)
        xi = 0.5 * np.log(l1 / l2)
        scale = np.ones_like(s)
        scale[s < 0.22] += d_in
        scale[s > 0.78] += d_out
        xi_new = np.maximum(xi * scale, 0.0)
        det_fac = np.exp(m_shift)
        l1n = det_fac * np.exp(xi_new); l2n = det_fac * np.exp(-xi_new)
        c2, s2 = np.cos(psi), np.sin(psi)
        Kxx[sh] = l1n * c2 * c2 + l2n * s2 * s2
        Kxy[sh] = (l1n - l2n) * s2 * c2
        Kyy[sh] = l1n * s2 * s2 + l2n * c2 * c2
    return Kxx, Kxy, Kyy


def run_v4_3_macro_feedback_compensation(db_v3, bg_m20, bg_m25, best_ab_map):
    """Direct macro-feedback optimization of K_h^opt = H_D[Pi_h(K*(A,B,C)) + Delta K_h]
    minimizing E_worst^2 + ||C - C*||_2^2 through the real V3 DB and 150x150 Darcy solver,
    then verified in FULL 1000x1000 (M20) and 1250x1250 (M25) Stokes EM!
    """
    setup = _setup_darcy_two_basis(N=150)
    out = {}
    for dev in ("circ_cloak", "circ_conc"):
        A0, B0 = best_ab_map[dev]
        best_state = {"loss": 1e9, "params": (A0, B0, 0.0, 0.0, 0.0, 0.0), "darcy": None}

        def obj(p):
            A, B, C, din, dout, ms = [float(v) for v in p]
            if abs(A) > 0.8 or B < -1.1 or B > 0.3 or abs(C) > 1.2 or abs(din) > 0.5 or abs(dout) > 0.5 or abs(ms) > 0.25:
                return 10.0
            try:
                m = _match_and_eval_darcy(dev, lambda x, y: _compensated_radial_field(x, y, dev, A, B, C, din, dout, ms), db_v3, setup)
            except ValueError:
                return 10.0
            loss = m["E_worst"]**2 + m["J_core_spectral"]**2
            if loss < best_state["loss"]:
                best_state["loss"] = loss
                best_state["params"] = (A, B, C, din, dout, ms)
                best_state["darcy"] = m
            return loss

        # Structured coordinate + Nelder-Mead search (fast, deterministic, ~70 Darcy evals = ~10s)
        x0 = np.array([A0, B0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        minimize(obj, x0, method="Nelder-Mead",
                 options={"maxfev": 90, "xatol": 1e-2, "fatol": 1e-6, "initial_simplex": np.vstack([
                     x0,
                     x0 + np.array([0.15, 0, 0, 0, 0, 0]),
                     x0 + np.array([0, -0.20, 0, 0, 0, 0]),
                     x0 + np.array([0, 0, 0.25, 0, 0, 0]),
                     x0 + np.array([0, 0, 0, 0.15, 0, 0]),
                     x0 + np.array([0, 0, 0, 0, -0.15, 0]),
                     x0 + np.array([0, 0, 0, 0, 0, 0.06]),
                 ])})

        A, B, C, din, dout, ms = best_state["params"]
        fn_opt = lambda x, y, d=dev, a=A, b=B, c=C, di=din, do=dout, m_=ms: _compensated_radial_field(x, y, d, a, b, c, di, do, m_)
        des = _design_with_hmin(dev, fn_opt, db_v3)
        clr = check_device_min_clearance_um(des)

        # Full M20 EM verification
        dx20, sp20, su20, sv20 = build_assembled_device_sdf(des["unit_w"], des["unit_h"], des["unit_th"], M_cell=20)
        r20 = solve_stokes_mac_two_basis(dx20, sp20, su20, sv20)
        m20 = evaluate_continuous_omnidirectional(r20, bg_m20, dev)
        m20.update({"avg_unit_d_spd": des["avg_spd"], "rel_res": r20["rel_res"], "clearance": clr, "h_min_used_um": des["h_min_used_um"]})

        # Full M25 EM verification
        dx25, sp25, su25, sv25 = build_assembled_device_sdf(des["unit_w"], des["unit_h"], des["unit_th"], M_cell=25)
        r25 = solve_stokes_mac_two_basis(dx25, sp25, su25, sv25)
        m25 = evaluate_continuous_omnidirectional(r25, bg_m25, dev)
        m25.update({"avg_unit_d_spd": des["avg_spd"], "rel_res": r25["rel_res"], "ndof": r25["ndof"], "clearance": clr, "h_min_used_um": des["h_min_used_um"]})

        out[dev] = {
            "params": {"A": A, "B": B, "C": C, "d_in": din, "d_out": dout, "m_shift": ms},
            "darcy_opt": best_state["darcy"],
            "em_m20": m20,
            "em_m25": m25,
        }
        print(f"  [V4.3 Active Comp] {dev:10s} (A={A:+.2f},B={B:+.2f},C={C:+.2f},din={din:+.2f},dout={dout:+.2f},m={ms:+.3f}): "
              f"Darcy(E={best_state['darcy']['E_worst']:.4f}, J={best_state['darcy']['J_core_spectral']:.4f}) | "
              f"M20(E={m20['E_worst']:.4f}, J={m20['J_core_spectral']:.4f}, g={m20['polar_iso_gain']:.4f}) | "
              f"M25(E={m25['E_worst']:.4f}, J={m25['J_core_spectral']:.4f}, g={m25['polar_iso_gain']:.4f})", flush=True)
    return out
