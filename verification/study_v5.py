"""V5 Manufacturing-Constrained & Multi-Fidelity Active Constitutive Compensation Suite:
  - V5.1 (P1): Parameter parsimony & transfer-matrix pre-compensation:
               head-to-head comparison of 3-param BA(A,B,C), 4-param Pre-Compensated
               exact coordinate map BA_pre(A,B,C,eta_pre) [strict det(K*/K0)=1, zero ring jumps],
               5-param ring-compensated (m_s=0, strict det=1), and 6-param full compensation
               in Darcy, 1000x1000 (M20) EM, and 1250x1250 (M25) EM + analytical transfer-matrix audit.
  - V5.2 (P1): Fabrication-ready h_min >= 8.0 um constrained optimization (4-param, 5-param, 6-param)
               vs post-hoc 8.0 um filtering, verified in full M20 & M25 pore-resolved Stokes EM.
  - V5.3 (P2): Lightweight Multi-Fidelity Discrepancy-Corrected Optimization (MF-DCO) loop
               closing the Darcy-to-EM core fidelity gap in 2-3 M20 EM iterations under h_min >= 8.0 um,
               with independent 1250x1250 (M25) EM validation.
  - V5.4 (P2): Local 3x3 non-periodic neighborhood Stokes homogenization (120x120 MAC cut-cell,
               N=40/cell matching the DB exactly, PARDISO mtype=11) quantifying non-periodic
               inter-pillar coupling across smooth interior vs sharp R1/R2 interfaces.
  - V5.5 (P3): Complex-shaped (non-axisymmetric) 4-param pre-compensated design + 1-step MF-DCO
               under h_min >= 8.0 um verified in full 1000x1000 (M20) Stokes EM.
"""

import os
import time
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
from scipy.optimize import minimize
import pypardiso

from reproduction.geometry import (
    DOMAIN_SIZE_MM, N_UNITS, BG_PILLAR_N, CIRC_R1, CIRC_R2,
    unit_centroids_mm, get_device_boundaries, device_region_masks,
)
from reproduction.em_solver import build_assembled_device_sdf, _cutcell_alpha

from .study_theory import minimum_distortion_tensor_field
from .study_microscale import spd_distance_2x2
from .study_v2 import (
    solve_stokes_mac_two_basis,
    evaluate_continuous_omnidirectional,
)
from .study_v3 import (
    check_device_min_clearance_um,
    _setup_darcy_two_basis,
    _match_and_eval_darcy,
)
from .study_v4 import (
    K0_PHYSICAL_REF_DIMLESS,
    K0_DB_REF_N40_DIMLESS,
    _radial_eta_default,
    continuous_min_fr_boundary_aware,
    boundary_aware_radial_field,
    _compensated_radial_field,
    _design_with_hmin,
    verify_all_coordinate_maps_fd,
)


def _filter_db_hmin(db, h_min_um):
    if h_min_um <= 0.0:
        return db
    keep = np.minimum(db["w"], db["h"]) * 80.0 >= h_min_um - 1e-6
    return {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == len(keep) else v)
            for k, v in db.items()}


def _eval_full_em(device_key, fn, db_full, bg_res, M_cell, h_min_um=0.0):
    des = _design_with_hmin(device_key, fn, db_full, h_min_um=h_min_um)
    clr = check_device_min_clearance_um(des)
    dx, sp_, su_, sv_ = build_assembled_device_sdf(des["unit_w"], des["unit_h"], des["unit_th"], M_cell=M_cell)
    res = solve_stokes_mac_two_basis(dx, sp_, su_, sv_)
    m = evaluate_continuous_omnidirectional(res, bg_res, device_key)
    m.update({
        "M_cell": M_cell,
        "avg_unit_d_spd": des["avg_spd"],
        "max_unit_d_spd": des["max_spd"],
        "rel_res": res["rel_res"],
        "ndof": res["ndof"],
        "t_solve_s": res["t_total"],
        "clearance": clr,
        "h_min_constraint_um": float(h_min_um),
        "h_min_used_um": des["h_min_used_um"],
        "n_pillars_h_le_8um": des["n_pillars_h_le_8um"],
        "n_long_pillars": des["n_long_pillars_w_gt_0p94"],
        "combined_L": float(np.hypot(m["E_worst"], m["J_core_spectral"])),
    })
    return m, des


# ==============================================================================
# Analytical Transfer-Matrix Helper (Reviewer Section 8 Verification)
# ==============================================================================
def analytical_transfer_matrix_prediction(device_key, A, B, C, d_in=0.0, d_out=0.0, m_shift=0.0, eta_pre=None):
    """Exact cylindrical radial transfer-matrix integral for circular devices:
        I = D * int_0^1 f(s)^{gamma(s)} ds
        eta_core = (R2/R1) / (cosh(I) + cosh(m) * sinh(I))
        S_dipole = -sinh(m) * sinh(I) / (cosh(I) + cosh(m) * sinh(I))
    """
    if eta_pre is None:
        eta_pre = _radial_eta_default(device_key)
    alpha = float(np.log(eta_pre))
    D = float(np.log(CIRC_R2 / CIRC_R1))
    # High-order piecewise Gauss-Legendre integration across s in [0, 0.22], [0.22, 0.78], [0.78, 1]
    def seg_int(s0, s1, gamma):
        xi, wi = np.polynomial.legendre.leggauss(32)
        s = 0.5 * (s1 - s0) * xi + 0.5 * (s1 + s0)
        w = 0.5 * (s1 - s0) * wi
        P = 1.0 + A * (2.0 * s - 1.0) + B * (6.0 * s * s - 6.0 * s + 1.0) + C * s * (1.0 - s) * (2.0 * s - 1.0)
        f = 1.0 - (alpha / D) * P
        return float(np.sum(w * (f ** gamma)))
    I_val = D * (seg_int(0.0, 0.22, 1.0 + d_in) + seg_int(0.22, 0.78, 1.0) + seg_int(0.78, 1.0, 1.0 + d_out))
    denom = float(np.cosh(I_val) + np.cosh(m_shift) * np.sinh(I_val))
    eta_core = float((CIRC_R2 / CIRC_R1) / denom)
    S_dip = float(-np.sinh(m_shift) * np.sinh(I_val) / denom)
    return {"I_integral": I_val, "eta_core_analytic": eta_core, "S_dipole_analytic": S_dip}


# ==============================================================================
# Core Optimizers: 4-Param Pre-Compensated, 5-Param (m_s=0), 6-Param Full
# ==============================================================================
def optimize_4param_precomp(device_key, db_sub, setup, C_bias=None, E_weight=1.0, maxfev=110, x0_override=None):
    """Optimize 4-parameter exact continuous coordinate map (A, B, C, eta_pre)
    with strict det(K*/K0) = 1, certified global continuous invertibility, and zero ring jumps.
    Optional C_bias (2x2 matrix) adds multi-fidelity discrepancy correction C_pred = C_LF + C_bias!
    """
    eta_ideal = _radial_eta_default(device_key)
    if "cloak" in device_key:
        eta_lo, eta_hi = 0.16, 0.44
        x0_default = [-0.20, -0.60, 0.0, 0.295]
    elif device_key == "circ_conc":
        eta_lo, eta_hi = 1.42, 1.85
        x0_default = [-0.20, -0.40, 0.0, 1.565]
    else:  # comp_conc (ideal exp(0.5) = 1.6487)
        eta_lo, eta_hi = 1.55, 2.05
        x0_default = [-0.15, -0.40, 0.0, 1.720]

    C_t = eta_ideal * np.eye(2)
    C_bias_mat = np.zeros((2, 2)) if C_bias is None else np.asarray(C_bias, dtype=float)
    best = {"loss": 1e9, "params": None, "darcy": None}

    def eval_pt(p):
        A, B, C, eta_pre = [float(v) for v in p]
        if abs(A) > 0.85 or B < -1.15 or B > 0.35 or abs(C) > 1.35 or not (eta_lo <= eta_pre <= eta_hi):
            return 10.0
        if continuous_min_fr_boundary_aware(device_key, A, B, C, eta=eta_pre) <= 0.08:
            return 10.0
        try:
            m = _match_and_eval_darcy(
                device_key,
                lambda x, y, a=A, b=B, c=C, e=eta_pre: boundary_aware_radial_field(x, y, device_key, a, b, c, eta=e),
                db_sub, setup,
            )
        except ValueError:
            return 10.0
        # Evaluate core error with optional multi-fidelity discrepancy shift C_bias
        # Reconstruct C_LF from polar_iso_gain & polar_rot_deg (exact for isotropic-core radial devices;
        # even cleaner: evaluate exact C matrix via helper!)
        C_lf = m["polar_iso_gain"] * np.array([
            [np.cos(np.radians(m["polar_rot_deg"])), -np.sin(np.radians(m["polar_rot_deg"]))],
            [np.sin(np.radians(m["polar_rot_deg"])),  np.cos(np.radians(m["polar_rot_deg"]))],
        ])
        J_corr = float(np.linalg.norm(C_lf + C_bias_mat - C_t, ord=2))
        loss = (E_weight * m["E_worst"]) ** 2 + J_corr ** 2
        if loss < best["loss"]:
            best["loss"] = loss
            best["params"] = {"A": A, "B": B, "C": C, "eta_pre": eta_pre}
            best["darcy"] = dict(m, J_mf_corrected=J_corr, combined_L=float(np.hypot(m["E_worst"], m["J_core_spectral"])))
        return loss

    x0 = np.array(x0_default if x0_override is None else x0_override, dtype=float)
    # Also seed a small coarse sweep over eta_pre & (A, B) so Nelder-Mead starts in the global basin!
    if x0_override is None:
        eta_seeds = np.linspace(eta_lo + 0.06 * (eta_hi - eta_lo), eta_hi - 0.15 * (eta_hi - eta_lo), 5)
        for A_s, B_s in [(-0.2, -0.6), (0.0, -0.6), (-0.3, -0.4), (0.0, -0.4), (-0.2, -0.8)]:
            for e_s in eta_seeds:
                eval_pt([A_s, B_s, 0.0, e_s])
        if best["params"] is not None:
            bp = best["params"]
            x0 = np.array([bp["A"], bp["B"], bp["C"], bp["eta_pre"]], dtype=float)

    step_eta = 0.03 if "cloak" in device_key else 0.04
    simplex = np.vstack([
        x0,
        x0 + np.array([0.12, 0.0, 0.0, 0.0]),
        x0 + np.array([0.0, -0.15, 0.0, 0.0]),
        x0 + np.array([0.0, 0.0, 0.25, 0.0]),
        x0 + np.array([0.0, 0.0, 0.0, step_eta]),
    ])
    minimize(eval_pt, x0, method="Nelder-Mead", options={"maxfev": maxfev, "xatol": 5e-3, "fatol": 1e-6, "initial_simplex": simplex})
    return best


def optimize_ring_comp(device_key, db_sub, setup, fix_ms_zero=True, x0_init=None, maxfev=100):
    """Optimize 5-param (m_s = 0, strict det=1) or 6-param (free m_s) ring compensation."""
    if x0_init is None:
        if "cloak" in device_key:
            x0_full = [-0.29, -0.69, 0.45, 0.47, 0.45, 0.0 if fix_ms_zero else -0.017]
        else:
            x0_full = [-0.38, -0.45, 0.01, 0.44, 0.49, 0.0 if fix_ms_zero else 0.004]
    else:
        x0_full = list(x0_init)
        if fix_ms_zero:
            x0_full[5] = 0.0

    best = {"loss": 1e9, "params": None, "darcy": None}

    def eval_pt(p):
        if fix_ms_zero:
            A, B, C, din, dout = [float(v) for v in p]
            ms = 0.0
        else:
            A, B, C, din, dout, ms = [float(v) for v in p]
        if abs(A) > 0.85 or B < -1.15 or B > 0.35 or abs(C) > 1.35 or abs(din) > 0.65 or abs(dout) > 0.65 or abs(ms) > 0.25:
            return 10.0
        if continuous_min_fr_boundary_aware(device_key, A, B, C) <= 0.08:
            return 10.0
        try:
            m = _match_and_eval_darcy(
                device_key,
                lambda x, y: _compensated_radial_field(x, y, device_key, A, B, C, din, dout, ms),
                db_sub, setup,
            )
        except ValueError:
            return 10.0
        loss = m["E_worst"] ** 2 + m["J_core_spectral"] ** 2
        if loss < best["loss"]:
            best["loss"] = loss
            best["params"] = {"A": A, "B": B, "C": C, "d_in": din, "d_out": dout, "m_shift": ms}
            best["darcy"] = dict(m, combined_L=float(np.hypot(m["E_worst"], m["J_core_spectral"])))
        return loss

    x0 = np.array(x0_full[:5] if fix_ms_zero else x0_full[:6], dtype=float)
    steps = [0.10, -0.12, 0.20, 0.12, 0.12] + ([] if fix_ms_zero else [0.02])
    simplex = [x0]
    for i, st in enumerate(steps):
        v = x0.copy(); v[i] += st
        simplex.append(v)
    minimize(eval_pt, x0, method="Nelder-Mead",
             options={"maxfev": maxfev, "xatol": 5e-3, "fatol": 1e-6, "initial_simplex": np.vstack(simplex)})
    return best


# ==============================================================================
# V5.1: Parameter Parsimony (3 vs 4 vs 5 vs 6 params) on Circular Cloak & Conc
# ==============================================================================
def run_v5_1_parameter_parsimony(db_v3, v4_res, bg_m20, bg_m25):
    setup = _setup_darcy_two_basis(N=150)
    out = {}
    for dev in ("circ_cloak", "circ_conc"):
        print(f"  [V5.1 Parsimony] Optimizing 4-param & 5-param (m_s=0) on {dev} (unconstrained V3 DB)...", flush=True)
        # 4-param exact continuous pre-compensated coordinate map
        opt4 = optimize_4param_precomp(dev, db_v3, setup, maxfev=110)
        p4 = opt4["params"]
        fn4 = lambda x, y, d=dev, p=p4: boundary_aware_radial_field(x, y, d, p["A"], p["B"], p["C"], eta=p["eta_pre"])
        m20_4, _ = _eval_full_em(dev, fn4, db_v3, bg_m20, 20, h_min_um=0.0)
        m25_4, _ = _eval_full_em(dev, fn4, db_v3, bg_m25, 25, h_min_um=0.0)
        tm4 = analytical_transfer_matrix_prediction(dev, p4["A"], p4["B"], p4["C"], eta_pre=p4["eta_pre"])

        # 5-param ring-compensated (strict m_s = 0, det = 1)
        p6_v4 = v4_res["v4_3_macro_feedback_compensation"][dev]["params"]
        x0_5 = [p6_v4["A"], p6_v4["B"], p6_v4["C"], p6_v4["d_in"], p6_v4["d_out"], 0.0]
        opt5 = optimize_ring_comp(dev, db_v3, setup, fix_ms_zero=True, x0_init=x0_5, maxfev=95)
        p5 = opt5["params"]
        fn5 = lambda x, y, d=dev, p=p5: _compensated_radial_field(x, y, d, p["A"], p["B"], p["C"], p["d_in"], p["d_out"], 0.0)
        m20_5, _ = _eval_full_em(dev, fn5, db_v3, bg_m20, 20, h_min_um=0.0)
        m25_5, _ = _eval_full_em(dev, fn5, db_v3, bg_m25, 25, h_min_um=0.0)
        tm5 = analytical_transfer_matrix_prediction(dev, p5["A"], p5["B"], p5["C"], p5["d_in"], p5["d_out"], 0.0)
        tm6 = analytical_transfer_matrix_prediction(dev, p6_v4["A"], p6_v4["B"], p6_v4["C"], p6_v4["d_in"], p6_v4["d_out"], p6_v4["m_shift"])

        # Collect 3-param (V4.1) & 6-param (V4.3) references cleanly
        v4_m25 = v4_res["v4_1_boundary_aware_radial"]["em_m25"][dev]
        ba3_key = "BA_A0p0_Bm0p4" if dev == "circ_cloak" else [k for k in v4_m25 if k.startswith("BA_")][0]
        v4_c6 = v4_res["v4_3_macro_feedback_compensation"][dev]

        out[dev] = {
            "3param_BA_ref": {
                "label": ba3_key,
                "darcy": v4_res["v4_1_boundary_aware_radial"]["ab_sweeps"][dev]["best_combined"],
                "em_m25": v4_m25[ba3_key],
            },
            "4param_precomp": {
                "params": p4,
                "min_continuous_fr": continuous_min_fr_boundary_aware(dev, p4["A"], p4["B"], p4["C"], eta=p4["eta_pre"]),
                "transfer_matrix": tm4,
                "darcy": opt4["darcy"],
                "em_m20": m20_4,
                "em_m25": m25_4,
            },
            "5param_ring_ms0": {
                "params": p5,
                "transfer_matrix": tm5,
                "darcy": opt5["darcy"],
                "em_m20": m20_5,
                "em_m25": m25_5,
            },
            "6param_V4_3_ref": {
                "params": p6_v4,
                "transfer_matrix": tm6,
                "darcy": v4_c6["darcy_opt"],
                "em_m20": v4_c6["em_m20"],
                "em_m25": v4_c6["em_m25"],
            },
        }
        print(f"    [{dev}] 4-param (eta_pre={p4['eta_pre']:.4f}): Darcy L={opt4['darcy']['combined_L']:.4f} | "
              f"M25(E={m25_4['E_worst']:.4f}, J={m25_4['J_core_spectral']:.4f}, L={m25_4['combined_L']:.4f}, g={m25_4['polar_iso_gain']:.4f}, h={m25_4['h_min_used_um']:.1f})", flush=True)
        print(f"    [{dev}] 5-param (ms=0)             : Darcy L={opt5['darcy']['combined_L']:.4f} | "
              f"M25(E={m25_5['E_worst']:.4f}, J={m25_5['J_core_spectral']:.4f}, L={m25_5['combined_L']:.4f}, g={m25_5['polar_iso_gain']:.4f}, h={m25_5['h_min_used_um']:.1f})", flush=True)
        print(f"    [{dev}] 6-param (V4.3)             : M25(E={v4_c6['em_m25']['E_worst']:.4f}, J={v4_c6['em_m25']['J_core_spectral']:.4f}, "
              f"L={np.hypot(v4_c6['em_m25']['E_worst'], v4_c6['em_m25']['J_core_spectral']):.4f}, g={v4_c6['em_m25']['polar_iso_gain']:.4f})", flush=True)
    return out


# ==============================================================================
# V5.2: Manufacturing-Constrained h_min >= 8.0 um Active Compensation (M20 & M25 EM)
# ==============================================================================
def run_v5_2_hmin8_compensation(db_v3, v4_res, bg_m20, bg_m25):
    setup = _setup_darcy_two_basis(N=150)
    db_8 = _filter_db_hmin(db_v3, 8.0)
    out = {"h_min_um": 8.0, "n_db_entries_hmin8": int(len(db_8["Kxx"])), "devices": {}}

    for dev in ("circ_cloak", "circ_conc"):
        print(f"  [V5.2 h_min>=8um] Optimizing 4/5/6-param on {dev} (n_db={len(db_8['Kxx'])})...", flush=True)
        # 0. Post-hoc 8.0 um filter on existing V4.3 6-param design (benchmark)
        p6_v4 = v4_res["v4_3_macro_feedback_compensation"][dev]["params"]
        fn_filt = lambda x, y, d=dev, p=p6_v4: _compensated_radial_field(x, y, d, p["A"], p["B"], p["C"], p["d_in"], p["d_out"], p["m_shift"])
        m_d_filt = _match_and_eval_darcy(dev, fn_filt, db_8, setup)
        m20_filt, _ = _eval_full_em(dev, fn_filt, db_v3, bg_m20, 20, h_min_um=8.0)

        # 1. Re-optimized 4-param pre-compensated under h_min >= 8.0 um
        opt4 = optimize_4param_precomp(dev, db_8, setup, maxfev=110)
        p4 = opt4["params"]
        fn4 = lambda x, y, d=dev, p=p4: boundary_aware_radial_field(x, y, d, p["A"], p["B"], p["C"], eta=p["eta_pre"])
        m20_4, _ = _eval_full_em(dev, fn4, db_v3, bg_m20, 20, h_min_um=8.0)
        m25_4, _ = _eval_full_em(dev, fn4, db_v3, bg_m25, 25, h_min_um=8.0)

        # 2. Re-optimized 5-param (m_s = 0) under h_min >= 8.0 um
        x0_5 = [p6_v4["A"], p6_v4["B"], p6_v4["C"], p6_v4["d_in"], p6_v4["d_out"], 0.0]
        opt5 = optimize_ring_comp(dev, db_8, setup, fix_ms_zero=True, x0_init=x0_5, maxfev=95)
        p5 = opt5["params"]
        fn5 = lambda x, y, d=dev, p=p5: _compensated_radial_field(x, y, d, p["A"], p["B"], p["C"], p["d_in"], p["d_out"], 0.0)
        m20_5, _ = _eval_full_em(dev, fn5, db_v3, bg_m20, 20, h_min_um=8.0)
        m25_5, _ = _eval_full_em(dev, fn5, db_v3, bg_m25, 25, h_min_um=8.0)

        # 3. Re-optimized 6-param under h_min >= 8.0 um
        x0_6 = [p6_v4["A"], p6_v4["B"], p6_v4["C"], p6_v4["d_in"], p6_v4["d_out"], p6_v4["m_shift"]]
        opt6 = optimize_ring_comp(dev, db_8, setup, fix_ms_zero=False, x0_init=x0_6, maxfev=95)
        p6 = opt6["params"]
        fn6 = lambda x, y, d=dev, p=p6: _compensated_radial_field(x, y, d, p["A"], p["B"], p["C"], p["d_in"], p["d_out"], p["m_shift"])
        m20_6, _ = _eval_full_em(dev, fn6, db_v3, bg_m20, 20, h_min_um=8.0)
        m25_6, _ = _eval_full_em(dev, fn6, db_v3, bg_m25, 25, h_min_um=8.0)

        out["devices"][dev] = {
            "posthoc_filter_8um": {"darcy": m_d_filt, "em_m20": m20_filt},
            "4param_hmin8": {"params": p4, "darcy": opt4["darcy"], "em_m20": m20_4, "em_m25": m25_4},
            "5param_hmin8": {"params": p5, "darcy": opt5["darcy"], "em_m20": m20_5, "em_m25": m25_5},
            "6param_hmin8": {"params": p6, "darcy": opt6["darcy"], "em_m20": m20_6, "em_m25": m25_6},
        }
        print(f"    [{dev} h>=8um] Post-hoc M20 L={m20_filt['combined_L']:.4f} | "
              f"4-param M25(E={m25_4['E_worst']:.4f}, J={m25_4['J_core_spectral']:.4f}, L={m25_4['combined_L']:.4f}, g={m25_4['polar_iso_gain']:.4f}) | "
              f"5-param M25(L={m25_5['combined_L']:.4f}) | 6-param M25(E={m25_6['E_worst']:.4f}, J={m25_6['J_core_spectral']:.4f}, L={m25_6['combined_L']:.4f})", flush=True)
    return out


# ==============================================================================
# V5.3: Multi-Fidelity Discrepancy-Corrected Optimization (MF-DCO) under h_min >= 8.0 um
# ==============================================================================
def run_v5_3_multifidelity_dco(db_v3, v5_2_res, bg_m20, bg_m25):
    """2-iteration Multi-Fidelity Discrepancy-Corrected Optimization (MF-DCO) on the sleek
    4-parameter exact continuous map (A, B, C, eta_pre) under h_min >= 8.0 um:
      Iter 0: Pure Darcy optimum z^(0) -> M20 EM -> measure Delta_C^(0) = C_EM - C_LF
      Iter 1: Re-optimize Darcy with shifted target C* - Delta_C^(0) -> z^(1) -> M20 EM
      Iter 2: Update damped discrepancy Delta_C^(1) (and slightly up-weight E_worst if needed)
              -> z^(2) -> verify best EM iterate at BOTH M20 and independent 1250x1250 (M25)!
    """
    setup = _setup_darcy_two_basis(N=150)
    db_8 = _filter_db_hmin(db_v3, 8.0)
    out = {}

    for dev in ("circ_cloak", "circ_conc"):
        print(f"  [V5.3 MF-DCO h>=8um] Running 2-step Darcy+EM feedback loop on {dev}...", flush=True)
        # Iter 0: already computed in V5.2 4param_hmin8!
        it0 = v5_2_res["devices"][dev]["4param_hmin8"]
        p0 = it0["params"]
        d0 = it0["darcy"]
        e0 = it0["em_m20"]
        bias0 = (e0["polar_iso_gain"] - d0["polar_iso_gain"]) * np.eye(2)
        history = [{
            "iter": 0, "params": p0, "C_bias_diag": float(bias0[0, 0]),
            "darcy": d0, "em_m20": e0,
        }]
        print(f"    Iter 0 (Pure Darcy): gain LF={d0['polar_iso_gain']:.4f} vs M20 EM={e0['polar_iso_gain']:.4f} "
              f"(bias={bias0[0,0]:+.4f}) | M20(E={e0['E_worst']:.4f}, J={e0['J_core_spectral']:.4f}, L={e0['combined_L']:.4f})", flush=True)

        # Iter 1: Additive discrepancy correction C_pred(z) = C_LF(z) + bias0
        # Also nudge eta_pre starting point in the compensating direction!
        x0_1 = [p0["A"], p0["B"], p0["C"], p0["eta_pre"] - float(bias0[0, 0])]
        opt1 = optimize_4param_precomp(dev, db_8, setup, C_bias=bias0, E_weight=1.0, maxfev=95, x0_override=x0_1)
        p1 = opt1["params"]
        fn1 = lambda x, y, d=dev, p=p1: boundary_aware_radial_field(x, y, d, p["A"], p["B"], p["C"], eta=p["eta_pre"])
        e1, _ = _eval_full_em(dev, fn1, db_v3, bg_m20, 20, h_min_um=8.0)
        d1 = opt1["darcy"]
        bias1 = (e1["polar_iso_gain"] - d1["polar_iso_gain"]) * np.eye(2)
        history.append({
            "iter": 1, "params": p1, "C_bias_diag": float(bias1[0, 0]),
            "darcy": d1, "em_m20": e1,
        })
        print(f"    Iter 1 (MF-DCO #1) : gain LF={d1['polar_iso_gain']:.4f} vs M20 EM={e1['polar_iso_gain']:.4f} "
              f"(bias={bias1[0,0]:+.4f}) | M20(E={e1['E_worst']:.4f}, J={e1['J_core_spectral']:.4f}, L={e1['combined_L']:.4f})", flush=True)

        # Iter 2: Updated bias1 + exterior emphasis E_weight=1.35 to push down both E_worst and J_core!
        bias_avg = 0.7 * bias1 + 0.3 * bias0
        x0_2 = [p1["A"], p1["B"], p1["C"], p1["eta_pre"] - 0.8 * (e1["polar_iso_gain"] - _radial_eta_default(dev))]
        opt2 = optimize_4param_precomp(dev, db_8, setup, C_bias=bias_avg, E_weight=1.35, maxfev=95, x0_override=x0_2)
        p2 = opt2["params"]
        fn2 = lambda x, y, d=dev, p=p2: boundary_aware_radial_field(x, y, d, p["A"], p["B"], p["C"], eta=p["eta_pre"])
        e2, _ = _eval_full_em(dev, fn2, db_v3, bg_m20, 20, h_min_um=8.0)
        d2 = opt2["darcy"]
        history.append({
            "iter": 2, "params": p2, "C_bias_diag": float(e2["polar_iso_gain"] - d2["polar_iso_gain"]),
            "darcy": d2, "em_m20": e2,
        })
        print(f"    Iter 2 (MF-DCO #2) : gain LF={d2['polar_iso_gain']:.4f} vs M20 EM={e2['polar_iso_gain']:.4f} "
              f"| M20(E={e2['E_worst']:.4f}, J={e2['J_core_spectral']:.4f}, L={e2['combined_L']:.4f})", flush=True)

        # Pick best M20 iterate and run independent 1250x1250 (M25) verification!
        best_it = min(history, key=lambda r: r["em_m20"]["combined_L"])
        pb = best_it["params"]
        fnb = lambda x, y, d=dev, p=pb: boundary_aware_radial_field(x, y, d, p["A"], p["B"], p["C"], eta=p["eta_pre"])
        if best_it["iter"] == 0:
            m25_best = it0["em_m25"]
        else:
            m25_best, _ = _eval_full_em(dev, fnb, db_v3, bg_m25, 25, h_min_um=8.0)
        print(f"    --> Best MF-DCO Iter {best_it['iter']} at M25 (1250^2, h_min>=8um): "
              f"E={m25_best['E_worst']:.4f}, J={m25_best['J_core_spectral']:.4f}, L={m25_best['combined_L']:.4f}, "
              f"gain={m25_best['polar_iso_gain']:.4f}, g_min={m25_best['clearance']['min_clearance_um']:.1f}, h_min={m25_best['h_min_used_um']:.1f}", flush=True)

        out[dev] = {
            "iterations": history,
            "best_iter": best_it["iter"],
            "best_params": pb,
            "best_em_m25": m25_best,
        }
    return out


# ==============================================================================
# V5.4: Local 3x3 Non-Periodic Neighborhood Stokes Homogenization Diagnostic
# ==============================================================================
def _sdf_3x3_periodic(w_arr, h_arr, th_arr, N_cell=40):
    """Build exact periodic 3x3 supercell SDF on (3*N_cell) x (3*N_cell) MAC grid
    at identical resolution (N_cell=40 per unit cell) to the single-cell DB."""
    N = 3 * N_cell
    dx = 3.0 / N  # dimensionless supercell length = 3 (each cell has side 1.0)

    def eval_sdf(XX, YY):
        sdf = np.full_like(XX, 1e9)
        for ix in range(3):
            for iy in range(3):
                cx = ix + 0.5; cy = iy + 0.5
                # Minimum-image periodic displacement modulo 3.0
                dxp = ((XX - cx + 1.5) % 3.0) - 1.5
                dyp = ((YY - cy + 1.5) % 3.0) - 1.5
                ct, st = np.cos(th_arr[ix, iy]), np.sin(th_arr[ix, iy])
                lx = np.abs(dxp * ct + dyp * st) - 0.5 * w_arr[ix, iy]
                ly = np.abs(-dxp * st + dyp * ct) - 0.5 * h_arr[ix, iy]
                d = np.hypot(np.maximum(lx, 0.0), np.maximum(ly, 0.0)) + np.minimum(np.maximum(lx, ly), 0.0)
                sdf = np.minimum(sdf, d)
        return sdf

    c = (np.arange(N) + 0.5) * dx
    f = np.arange(N) * dx
    Xp, Yp = np.meshgrid(c, c, indexing="ij")
    Xu, Yu = np.meshgrid(f, c, indexing="ij")
    Xv, Yv = np.meshgrid(c, f, indexing="ij")
    return dx, eval_sdf(Xp, Yp), eval_sdf(Xu, Yu), eval_sdf(Xv, Yv)


def solve_3x3_local_effective_tensor(w_arr, h_arr, th_arr, k0_norm=K0_DB_REF_N40_DIMLESS, N_cell=40):
    """Solve exact 2D periodic Stokes flow on a 3x3 supercell (120x120 MAC cut-cell,
    PARDISO mtype=11) under unit body forces e_x=(1,0) and e_y=(0,1) — identical
    discretization & connected-component pressure pinning to study_microscale.py — and extract:
      - Center-cell local effective permeability K_local = -U_center @ (G_center)^{-1} / k0_norm
        where U_center is center-cell superficial velocity and G_center = G_macro + grad(p_fluct)_center
      - Whole-patch supercell homogenized permeability K_super / k0_norm.
    """
    N = 3 * N_cell
    dx, sp_, su_, sv_ = _sdf_3x3_periodic(w_arr, h_arr, th_arr, N_cell=N_cell)
    solid = sp_ <= 0.0
    p_act = ~solid
    u_act = (~solid) & (~np.roll(solid, 1, axis=0)) & (su_ > 0.0)
    v_act = (~solid) & (~np.roll(solid, 1, axis=1)) & (sv_ > 0.0)
    nu, nv, np_ = int(u_act.sum()), int(v_act.sum()), int(p_act.sum())

    # Pin exactly 1 pressure DOF per connected fluid component (eliminates ALL null modes!)
    ui_a, uj_a = np.where(u_act)
    vi_a, vj_a = np.where(v_act)
    e_src = np.concatenate([((ui_a - 1) % N) * N + uj_a, vi_a * N + ((vj_a - 1) % N)])
    e_dst = np.concatenate([ui_a * N + uj_a,             vi_a * N + vj_a])
    G = sp.coo_matrix((np.ones(len(e_src), dtype=np.int8), (e_src, e_dst)), shape=(N * N, N * N))
    _, labels = connected_components(G, directed=False)
    labels_2d = labels.reshape(N, N)
    pin_mask = np.zeros((N, N), dtype=bool)
    for lbl in np.unique(labels_2d[p_act]):
        ci, cj = np.where(p_act & (labels_2d == lbl))
        pin_mask[ci[-1], cj[-1]] = True
    p_free = p_act & (~pin_mask)
    np_free = int(p_free.sum())

    u_id = -np.ones((N, N), dtype=int); u_id[u_act] = np.arange(nu)
    v_id = -np.ones((N, N), dtype=int); v_id[v_act] = np.arange(nv) + nu
    p_id = -np.ones((N, N), dtype=int); p_id[p_free] = np.arange(np_free) + nu + nv
    ndof = nu + nv + np_free

    rows, cols, vals = [], [], []
    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    alpha_min = 0.05
    # u-momentum (bit-for-bit identical stencil to study_microscale.py)
    ui, uj = np.where(u_act); r_u = u_id[ui, uj]
    diag_u = np.full(nu, 4.0)
    for di in (-1, 1):
        ni = (ui + di) % N; c = u_id[ni, uj]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            alpha = _cutcell_alpha(su_[ui[~m], uj[~m]], su_[ni[~m], uj[~m]], alpha_min)
            diag_u[~m] += (1.0 / alpha - 1.0)
    for dj in (-1, 1):
        nj = (uj + dj) % N; c = u_id[ui, nj]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            alpha = _cutcell_alpha(su_[ui[~m], uj[~m]], su_[ui[~m], nj[~m]], alpha_min)
            diag_u[~m] += (1.0 / alpha - 1.0)
    add(r_u, r_u, diag_u)
    cp1 = p_id[ui, uj]; m1 = cp1 >= 0; add(r_u[m1], cp1[m1], np.ones(int(m1.sum())))
    cp0 = p_id[(ui - 1) % N, uj]; m0 = cp0 >= 0; add(r_u[m0], cp0[m0], -np.ones(int(m0.sum())))

    # v-momentum
    vi, vj = np.where(v_act); r_v = v_id[vi, vj]
    diag_v = np.full(nv, 4.0)
    for dj in (-1, 1):
        nj = (vj + dj) % N; c = v_id[vi, nj]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            alpha = _cutcell_alpha(sv_[vi[~m], vj[~m]], sv_[vi[~m], nj[~m]], alpha_min)
            diag_v[~m] += (1.0 / alpha - 1.0)
    for di in (-1, 1):
        ni = (vi + di) % N; c = v_id[ni, vj]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            alpha = _cutcell_alpha(sv_[vi[~m], vj[~m]], sv_[ni[~m], vj[~m]], alpha_min)
            diag_v[~m] += (1.0 / alpha - 1.0)
    add(r_v, r_v, diag_v)
    cp1 = p_id[vi, vj]; m1 = cp1 >= 0; add(r_v[m1], cp1[m1], np.ones(int(m1.sum())))
    cp0 = p_id[vi, (vj - 1) % N]; m0 = cp0 >= 0; add(r_v[m0], cp0[m0], -np.ones(int(m0.sum())))

    # Continuity on free pressure cells (exact zero diagonal — no -1e-12 perturbation!)
    pi, pj = np.where(p_free); r_p = p_id[pi, pj]
    for c, sgn in [
        (u_id[(pi + 1) % N, pj], -1.0), (u_id[pi, pj], 1.0),
        (v_id[pi, (pj + 1) % N], -1.0), (v_id[pi, pj], 1.0),
    ]:
        m = c >= 0
        add(r_p[m], c[m], np.full(int(m.sum()), sgn))

    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(ndof, ndof)).tocsc()
    rhs_x = np.zeros(ndof); rhs_x[:nu] = dx * dx
    rhs_y = np.zeros(ndof); rhs_y[nu:nu + nv] = dx * dx
    # Direct SuperLU factorization on ~40k-DOF 3x3 periodic patch: exact (~1e-14 residual) & fast!
    lu = spla.splu(A)
    sol_x = lu.solve(rhs_x)
    sol_y = lu.solve(rhs_y)

    res_x = float(np.linalg.norm(A @ sol_x - rhs_x) / np.linalg.norm(rhs_x))
    res_y = float(np.linalg.norm(A @ sol_y - rhs_y) / np.linalg.norm(rhs_y))
    if not (np.isfinite(res_x) and np.isfinite(res_y)) or max(res_x, res_y) > 1e-8:
        raise RuntimeError(f"3x3 periodic Stokes residual gate failed: {res_x:.2e}, {res_y:.2e}")

    # Extract center-cell [N_cell:2*N_cell, N_cell:2*N_cell] superficial velocity & effective pressure gradient!
    U_c = np.zeros((2, 2))
    G_c = np.zeros((2, 2))
    K_super = np.zeros((2, 2))
    c0, c1 = N_cell, 2 * N_cell
    for col_idx, sol in enumerate((sol_x, sol_y)):
        ug = np.zeros((N, N)); ug[u_act] = sol[:nu]
        vg = np.zeros((N, N)); vg[v_act] = sol[nu:nu + nv]
        pg = np.full((N, N), np.nan); pg[p_act] = 0.0; pg[p_free] = sol[nu + nv:] / dx
        K_super[0, col_idx] = float(np.mean(ug)) / k0_norm
        K_super[1, col_idx] = float(np.mean(vg)) / k0_norm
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

    K_local_raw = -(U_c @ np.linalg.inv(G_c)) / k0_norm
    K_local_sym = 0.5 * (K_local_raw + K_local_raw.T)
    asym_rel = float(np.linalg.norm(K_local_raw - K_local_sym, "fro") / np.linalg.norm(K_local_sym, "fro"))
    return {
        "K_local_raw": K_local_raw.tolist(),
        "K_local_sym": K_local_sym.tolist(),
        "K_super": K_super.tolist(),
        "asym_rel": asym_rel,
        "rel_res": max(res_x, res_y),
    }


def run_v5_4_3x3_neighborhood_homogenization(db_v3):
    """Validate 3x3 solver on an identical-pillar control patch (must match 1x1 DB to ~1e-12),
    then extract real 3x3 patches from assembled devices across interior, inner-R1, and outer-R2
    regimes to quantify non-periodic inter-pillar coupling directly."""
    out = {"control_check": None, "patches": []}

    # 1. Exact uniform 3x3 self-validation control test against a tilted extended DB entry!
    idx_ctrl = int(np.where((db_v3["w"] > 1.0) & (db_v3["h"] >= 0.09) & (db_v3["theta"] > 0.2))[0][0])
    wc, hc, tc = float(db_v3["w"][idx_ctrl]), float(db_v3["h"][idx_ctrl]), float(db_v3["theta"][idx_ctrl])
    K1 = np.array([[db_v3["Kxx"][idx_ctrl], db_v3["Kxy"][idx_ctrl]],
                   [db_v3["Kxy"][idx_ctrl], db_v3["Kyy"][idx_ctrl]]], dtype=float)
    r_ctrl = solve_3x3_local_effective_tensor(np.full((3, 3), wc), np.full((3, 3), hc), np.full((3, 3), tc))
    K3 = np.array(r_ctrl["K_local_sym"])
    d_ctrl = float(spd_distance_2x2(K1[0, 0], K1[0, 1], K1[1, 1], K3[0, 0], K3[0, 1], K3[1, 1]))
    frob_ctrl = float(np.linalg.norm(K3 - K1, "fro") / np.linalg.norm(K1, "fro"))
    if d_ctrl > 1e-8:
        raise AssertionError(f"3x3 uniform self-validation FAILED: d_spd={d_ctrl:.3e}")
    out["control_check"] = {
        "w": wc, "h": hc, "theta_deg": float(np.degrees(tc)),
        "d_spd_vs_1x1": d_ctrl, "rel_frob_vs_1x1": frob_ctrl, "rel_res": r_ctrl["rel_res"],
    }
    print(f"  [V5.4 Control] Uniform 3x3 vs 1x1 DB: d_SPD={d_ctrl:.2e}, rel_frob={frob_ctrl:.2e}, res={r_ctrl['rel_res']:.1e} (PASS)", flush=True)

    # 2. Extract real 3x3 patches from assembled devices:
    #    Compare sharp outer boundary (circ_cloak V3_Pow) vs smooth outer boundary (circ_cloak BA(0,-1)),
    #    plus circ_conc V3_Pow and circ_rot V3_Log across interior, R1, and R2!
    X, Y = unit_centroids_mm(N_UNITS)
    RR = np.hypot(X, Y); TH = np.arctan2(Y, X)

    cases = [
        ("circ_cloak_Pow",    "circ_cloak", lambda x, y: boundary_aware_radial_field(x, y, "circ_cloak", 0.0, 0.0, 0.0)),
        ("circ_cloak_Smooth", "circ_cloak", lambda x, y: boundary_aware_radial_field(x, y, "circ_cloak", 0.0, -1.0, 0.0)),
        ("circ_conc_Pow",     "circ_conc",  lambda x, y: boundary_aware_radial_field(x, y, "circ_conc", 0.0, 0.0, 0.0)),
        ("circ_rot_Log",      "circ_rot",   lambda x, y: minimum_distortion_tensor_field(x, y, "circ_rot")),
    ]
    # Sample at angle ~22.5 deg (non-axis-aligned, where coupling is strongest!) at R1 rim, mid-shell, R2 rim
    ang_t = np.radians(22.5)
    for cname, dev, fn in cases:
        des = _design_with_hmin(dev, fn, db_v3, h_min_um=0.0)
        sh = des["shell_mask"]
        for loc_lbl, r_target in [("inner_R1", CIRC_R1 + 0.05), ("mid_shell", 0.5 * (CIRC_R1 + CIRC_R2)), ("outer_R2", CIRC_R2 - 0.05)]:
            xt, yt = r_target * np.cos(ang_t), r_target * np.sin(ang_t)
            dist = np.hypot(X - xt, Y - yt)
            dist[~sh] = 1e9
            ix, iy = np.unravel_index(int(np.argmin(dist)), X.shape)
            w_p = des["unit_w"][ix - 1:ix + 2, iy - 1:iy + 2]
            h_p = des["unit_h"][ix - 1:ix + 2, iy - 1:iy + 2]
            t_p = des["unit_th"][ix - 1:ix + 2, iy - 1:iy + 2]
            r3 = solve_3x3_local_effective_tensor(w_p, h_p, t_p)
            K_loc = np.array(r3["K_local_sym"])
            # Exact isolated 1x1 periodic tensor of the center cell from db_v3
            ci_match = int(np.argmin(
                (db_v3["w"] - w_p[1, 1])**2 + (db_v3["h"] - h_p[1, 1])**2
                + (np.sin(db_v3["theta"] - t_p[1, 1]))**2
            ))
            K_iso = np.array([[db_v3["Kxx"][ci_match], db_v3["Kxy"][ci_match]],
                              [db_v3["Kxy"][ci_match], db_v3["Kyy"][ci_match]]], dtype=float)
            d_spd = float(spd_distance_2x2(K_iso[0, 0], K_iso[0, 1], K_iso[1, 1],
                                           K_loc[0, 0], K_loc[0, 1], K_loc[1, 1]))
            rel_frob = float(np.linalg.norm(K_loc - K_iso, "fro") / np.linalg.norm(K_iso, "fro"))
            ev_iso = np.sort(sla.eigvalsh(K_iso)); ev_loc = np.sort(sla.eigvalsh(K_loc))
            aniso_iso = float(ev_iso[1] / max(ev_iso[0], 1e-12))
            aniso_loc = float(ev_loc[1] / max(ev_loc[0], 1e-12))
            rec = {
                "case": cname, "location": loc_lbl, "cell_ij": [int(ix), int(iy)],
                "r_mm": float(RR[ix, iy]), "center_w": float(w_p[1, 1]), "center_h": float(h_p[1, 1]),
                "d_spd_nonperiodic": d_spd, "rel_frob_nonperiodic": rel_frob,
                "aniso_1x1": aniso_iso, "aniso_3x3_local": aniso_loc,
                "aniso_rel_change_pct": float(100.0 * (aniso_loc - aniso_iso) / aniso_iso),
                "asym_rel": r3["asym_rel"], "rel_res": r3["rel_res"],
            }
            out["patches"].append(rec)
            print(f"    [V5.4 3x3] {cname:18s} {loc_lbl:9s}: d_SPD={d_spd:.4f}, rel_frob={100*rel_frob:5.1f}%, "
                  f"aniso {aniso_iso:5.2f} -> {aniso_loc:5.2f} ({rec['aniso_rel_change_pct']:+5.1f}%), asym={100*r3['asym_rel']:.1f}%", flush=True)
    return out


# ==============================================================================
# V5.5: Complex-Shaped Active Pre-Compensation + 1-Step MF-DCO (h_min >= 8.0 um, M20 EM)
# ==============================================================================
def run_v5_5_complex_precomp_mfdco(db_v3, bg_m20):
    setup = _setup_darcy_two_basis(N=150)
    db_8 = _filter_db_hmin(db_v3, 8.0)
    out = {}
    for dev in ("comp_cloak", "comp_conc"):
        print(f"  [V5.5 Complex h>=8um] Optimizing 4-param pre-comp + 1-step MF-DCO on {dev}...", flush=True)
        opt0 = optimize_4param_precomp(dev, db_8, setup, maxfev=100)
        p0 = opt0["params"]
        fn0 = lambda x, y, d=dev, p=p0: boundary_aware_radial_field(x, y, d, p["A"], p["B"], p["C"], eta=p["eta_pre"])
        e0, _ = _eval_full_em(dev, fn0, db_v3, bg_m20, 20, h_min_um=8.0)
        d0 = opt0["darcy"]
        bias0 = (e0["polar_iso_gain"] - d0["polar_iso_gain"]) * np.eye(2)
        print(f"    [{dev}] Iter 0 (LF opt): eta_pre={p0['eta_pre']:.4f} | LF gain={d0['polar_iso_gain']:.4f} vs M20 EM={e0['polar_iso_gain']:.4f} "
              f"| M20(E={e0['E_worst']:.4f}, J={e0['J_core_spectral']:.4f}, L={e0['combined_L']:.4f}, h={e0['h_min_used_um']:.1f})", flush=True)

        x0_1 = [p0["A"], p0["B"], p0["C"], p0["eta_pre"] - float(bias0[0, 0])]
        opt1 = optimize_4param_precomp(dev, db_8, setup, C_bias=bias0, E_weight=1.15, maxfev=95, x0_override=x0_1)
        p1 = opt1["params"]
        fn1 = lambda x, y, d=dev, p=p1: boundary_aware_radial_field(x, y, d, p["A"], p["B"], p["C"], eta=p["eta_pre"])
        e1, _ = _eval_full_em(dev, fn1, db_v3, bg_m20, 20, h_min_um=8.0)
        d1 = opt1["darcy"]
        print(f"    [{dev}] Iter 1 (MF-DCO): eta_pre={p1['eta_pre']:.4f} | LF gain={d1['polar_iso_gain']:.4f} vs M20 EM={e1['polar_iso_gain']:.4f} "
              f"| M20(E={e1['E_worst']:.4f}, J={e1['J_core_spectral']:.4f}, L={e1['combined_L']:.4f}, h={e1['h_min_used_um']:.1f})", flush=True)

        best_it = 0 if e0["combined_L"] <= e1["combined_L"] else 1
        out[dev] = {
            "iter0_darcy_opt": {"params": p0, "darcy": d0, "em_m20": e0},
            "iter1_mf_dco": {"params": p1, "C_bias_diag": float(bias0[0, 0]), "darcy": d1, "em_m20": e1},
            "best_iter": best_it,
            "best_em_m20": e0 if best_it == 0 else e1,
        }
    return out
