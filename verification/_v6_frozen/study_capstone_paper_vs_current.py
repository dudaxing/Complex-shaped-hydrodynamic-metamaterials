"""Capstone All-6-Devices Benchmark: Original Paper (Zhu et al.) vs. Current Final Version
(Unified Multi-Family Super-Shape + Active-Gielis-9D Strict 8 um Library + Full-Matrix MF-DCO).

Evaluates EVERY SINGLE ONE of the 6 original-paper hydrodynamic metamaterial devices:
  1. circ_cloak  (Circular Cloak,          target gain = e^-1 = 0.3679, rot =   0.0 deg)
  2. circ_conc   (Circular Concentrator,   target gain = 1.5000,        rot =   0.0 deg)
  3. circ_rot    (Circular 60-deg Rotator, target gain = 1.0000,        rot = +60.0 deg)
  4. comp_cloak  (Complex Cloak,           target gain = e^-1 = 0.3679, rot =   0.0 deg)
  5. comp_conc   (Complex Concentrator,    target gain = e^0.5 = 1.6487,rot =   0.0 deg)
  6. comp_rot    (Complex 22.5-deg Rot.,   target gain = 1.0000,        rot = +22.5 deg)

on the IDENTICAL 1000x1000 (M_cell=20) 2-basis continuous omnidirectional cut-cell Stokes
EM solver (PARDISO, rel_res ~ 1e-10) across THREE apples-to-apples milestones:
  - Paper_Original         : Exact Zhu et al. 50x50 rectangular matching (reproduction/homogenization.py)
  - Current_Micro_Strict8  : Pure microstructure + physical modeling upgrade (Unified S0-S5 +
                             Active-Gielis-9D strict h_eff >= 8 um, g_min >= 8 um + Min-Distortion map)
  - Current_Full_CoDesign  : Complete current system (Unified S0-S5 + Active-Gielis-9D strict 8 um +
                             2-Pass Full-Matrix Darcy -> M20 EM Feedback Co-Design)

Records complete 50x50 coarse-grained flow & pressure fields for side-by-side visualization of
all 6 devices, 360-deg omnidirectional polar scattering curves, extended core quality metrics
(core velocity CV, parasitic core anisotropy, parasitic core rotation, 2D pressure-gradient
fidelity, external pressure distortion Ep_worst in mPa), exact 50x50 polygon clearance g_min,
strict minimum solid feature thickness h_eff, shape-family breakdown, and zoomed 12x12 shell
microstructure patches.
"""

import os
import time
import numpy as np
import scipy.linalg as sla
from scipy.optimize import minimize

from reproduction.geometry import (
    DOMAIN_SIZE_MM, N_UNITS, BG_PILLAR_N, CIRC_R1, CIRC_R2,
    CIRC_ROT_ANGLE, COMP_ROT_ANGLE,
    unit_centroids_mm, device_region_masks,
)
from reproduction.homogenization import build_or_load_database, design_device_units

from .study_theory import minimum_distortion_tensor_field
from .study_v2 import solve_stokes_mac_two_basis, evaluate_continuous_omnidirectional
from .study_v3 import _setup_darcy_two_basis
from .study_v4 import boundary_aware_radial_field, _radial_eta_default
from .study_v6_tomas_micro import PITCH_UM, BG_PILLAR_W, SHAPE_NAMES
from .study_v6_tomas_macro import (
    helical_rotator_field,
    complex_angle_precomp_radial_field,
    design_tomas_clearance_safe,
    check_tomas_device_clearance_um,
    build_assembled_tomas_sdf,
    eval_darcy_full_tomas,
)
from .study_ellipse_reachability import (
    ALL_SIX_DEVICES,
    rect_exact_maxbox,
    filter_unified_db,
)

UNIFIED_KEYS = ("Kxx", "Kxy", "Kyy", "shape_id", "params", "bbox4", "h_eff_um", "g_per_um", "max_box")


def build_unified_current_strict8_db(data_dir):
    """Merge ALL current-version Stokes full-tensor databases (V6-TOMAS S0-S5 enriched +
    Dense S1 Ellipse + Dense S4 Fish + Active-Gielis-9D Surrogate/AL/CMA-ES) under uniform
    strict dual 8.0 um manufacturability (h_eff >= 8.0 um, g_per >= 8.0 um, max_box <= 0.95)."""
    db_files = [
        ("v6_tomas_enriched", os.path.join(data_dir, "stokes_full_tensor_v6_tomas_enriched_N40.npz")),
        ("ellipse_dense",     os.path.join(data_dir, "stokes_full_tensor_ellipse_dense_N40.npz")),
        ("s4_fish_dense",     os.path.join(data_dir, "stokes_full_tensor_s4_fish_dense_N40.npz")),
        ("gielis_active9d",   os.path.join(data_dir, "stokes_full_tensor_gielis_active9d_N40.npz")),
    ]
    parts = {k: [] for k in UNIFIED_KEYS}
    per_source = {}
    for label, path in db_files:
        raw = {k: v for k, v in np.load(path).items()}
        sub = filter_unified_db(raw, h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
        per_source[label] = int(len(sub["Kxx"]))
        for k in UNIFIED_KEYS:
            parts[k].append(sub[k])
    merged = {k: np.concatenate(parts[k], axis=0) for k in UNIFIED_KEYS}
    merged["per_source_counts"] = per_source
    return merged


def _target_specs(device_key):
    if "cloak" in device_key:
        return float(np.exp(-1.0)), 0.0
    if device_key == "circ_conc":
        return 1.5, 0.0
    if device_key == "comp_conc":
        return float(np.exp(0.5)), 0.0
    if device_key == "circ_rot":
        return 1.0, float(CIRC_ROT_ANGLE)
    return 1.0, float(COMP_ROT_ANGLE)


def _make_codesign_kfunc(device_key, theta_vec):
    """Build exact det(K*/K0)=1 globally invertible coordinate map for each of the 6 devices."""
    if device_key in ("circ_cloak", "circ_conc"):
        A, B, C, eta_p = [float(x) for x in theta_vec]
        if not (-1.4 <= A <= 1.4 and -1.2 <= B <= 1.2 and -2.5 <= C <= 2.5 and 0.14 <= eta_p <= 2.6):
            raise ValueError("bounds")
        return lambda X, Y: boundary_aware_radial_field(X, Y, device_key, A=A, B=B, C=C, eta=eta_p)
    if device_key == "circ_rot":
        A_t, B_t, C_t, th_p, eta_p, B_r, b4 = [float(x) for x in theta_vec]
        if not (-1.4 <= A_t <= 1.4 and -1.2 <= B_t <= 1.2 and -2.5 <= C_t <= 2.5
                and 0.85 <= th_p <= 2.15 and 0.85 <= eta_p <= 2.05
                and -1.0 <= B_r <= 1.0 and -0.58 <= b4 <= 0.45):
            raise ValueError("bounds")
        return lambda X, Y: helical_rotator_field(X, Y, A_th=A_t, B_th=B_t, C_th=C_t,
                                                  theta0_pre=th_p, eta_pre=eta_p, B_r=B_r, beta4=b4)
    # Complex devices: comp_cloak, comp_conc, comp_rot -> exact 5D angle-precomp map
    A, B, C, eta_p, th_p = [float(x) for x in theta_vec]
    if not (-1.4 <= A <= 1.4 and -1.2 <= B <= 1.2 and -2.5 <= C <= 2.5
            and 0.14 <= eta_p <= 2.6 and -0.8 <= th_p <= 1.15):
        raise ValueError("bounds")
    return lambda X, Y: complex_angle_precomp_radial_field(X, Y, device_key, A=A, B=B, C=C,
                                                           eta_pre=eta_p, theta_pre_rad=th_p)


def _initial_codesign_vec(device_key):
    if device_key == "circ_cloak":
        return np.array([-0.15, -0.45, 0.0, 0.285], dtype=float)
    if device_key == "circ_conc":
        return np.array([0.0, -0.30, 0.0, 1.57], dtype=float)
    if device_key == "circ_rot":
        return np.array([-0.30, -0.15, 0.40, float(np.radians(79.5)), 1.57, -0.55, -0.41], dtype=float)
    if device_key == "comp_cloak":
        return np.array([-0.45, -0.55, 0.05, 0.255, float(np.radians(-2.5))], dtype=float)
    if device_key == "comp_conc":
        return np.array([0.0, -0.50, 0.0, 1.78, 0.0], dtype=float)
    # comp_rot
    return np.array([0.0, -0.30, 0.0, 1.02, float(COMP_ROT_ANGLE) * 1.06], dtype=float)


def _optimize_darcy_codesign(device_key, db_sub, darcy_setup, x0, C_star, delta_C=None, maxfev=160):
    """Fast 50x50 Full-Matrix Darcy Nelder-Mead co-design with additive EM discrepancy delta_C."""
    if delta_C is None:
        delta_C = np.zeros((2, 2), dtype=float)
    best = {"L": 1e9, "x": np.array(x0, dtype=float)}

    def obj(x):
        try:
            kfn = _make_codesign_kfunc(device_key, x)
            des = design_tomas_clearance_safe(device_key, kfn, db_sub, enforce_gmin_um=8.15)
        except Exception:
            return 10.0
        ev = eval_darcy_full_tomas(des, device_key, darcy_setup)
        C_pred = np.asarray(ev["C_matrix"], dtype=float) + delta_C
        J_corr = float(np.linalg.norm(C_pred - C_star, ord=2))
        loss = float(np.hypot(1.02 * ev["E_worst"], J_corr))
        if loss < best["L"]:
            best["L"] = loss
            best["x"] = np.array(x, dtype=float)
        return loss

    minimize(obj, np.array(x0, dtype=float), method="Nelder-Mead",
             options={"maxfev": maxfev, "xatol": 2e-3, "fatol": 5e-4})
    return best["x"], best["L"]


def _pack_paper_design_as_tomas(device_key, paper_des):
    """Convert reproduction.homogenization.design_device_units() dict to unified TOMAS schema."""
    sh = paper_des["shell_mask"]
    u_sid = np.zeros((N_UNITS, N_UNITS), dtype=np.int32)
    u_prm = np.zeros((N_UNITS, N_UNITS, 9), dtype=float)
    u_prm[:, :, 0] = paper_des["unit_w"]
    u_prm[:, :, 1] = paper_des["unit_h"]
    u_prm[:, :, 2] = paper_des["unit_th"]
    _, bx, by = rect_exact_maxbox(paper_des["unit_w"], paper_des["unit_h"], paper_des["unit_th"])
    u_bb4 = np.stack([0.5 - 0.5 * bx, 0.5 + 0.5 * bx, 0.5 - 0.5 * by, 0.5 + 0.5 * by], axis=-1)
    h_eff_min = float(np.min(np.minimum(paper_des["unit_w"][sh], paper_des["unit_h"][sh]) * PITCH_UM))
    return {
        "device_key": device_key, "shell_mask": sh,
        "unit_shape_id": u_sid, "unit_params": u_prm, "unit_bbox4": u_bb4,
        "h_eff_min_um": h_eff_min,
        "avg_spd": None, "max_spd": None,
        "avg_sigma_apparent": float(paper_des["avg_sigma"]),
        "shape_counts": {"Rectangle": int(sh.sum()), "Ellipse": 0, "Capsule": 0, "Superellipse": 0, "Fish": 0, "Gielis": 0},
    }


def _eval_full_m20_em(device_key, des, bg_res, XC, YC, M_cell=20, save_fields=False):
    """Solve exact 1000x1000 (M20) 2-basis Stokes EM and compute all extended physics,
    core-quality, hydraulic, shape-composition, and manufacturability metrics."""
    t0 = time.time()
    clr = check_tomas_device_clearance_um(des)
    dx, sdf_p, sdf_u, sdf_v = build_assembled_tomas_sdf(des["unit_shape_id"], des["unit_params"], M_cell=M_cell)
    res = solve_stokes_mac_two_basis(dx, sdf_p, sdf_u, sdf_v)
    ev = evaluate_continuous_omnidirectional(res, bg_res, device_key)

    core_m, sh, _ = device_region_masks(XC, YC, device_key)
    vmx = np.hypot(res["ux_x"][core_m], res["uy_x"][core_m])
    vmy = np.hypot(res["ux_y"][core_m], res["uy_y"][core_m])
    ev["core_vel_cv"] = 0.5 * (float(np.std(vmx) / max(np.mean(vmx), 1e-30)) +
                               float(np.std(vmy) / max(np.mean(vmy), 1e-30)))
    ev["L_comb"] = float(np.hypot(ev["E_worst"], ev["J_core_spectral"]))
    ev["E_iso_ratio"] = float(ev["E_worst"] / max(ev["E_best"], 1e-12))

    gain_t, rot_t_rad = _target_specs(device_key)
    rot_t_deg = float(np.degrees(rot_t_rad))
    ev["target_gain"] = gain_t
    ev["target_rot_deg"] = rot_t_deg
    ev["gain_rel_err_pct"] = float(abs(ev["polar_iso_gain"] - gain_t) / gain_t * 100.0)
    ev["rot_abs_err_deg"] = float(abs(ev["polar_rot_deg"] - rot_t_deg))
    ev["parasitic_aniso_pct"] = float((ev["polar_parasitic_aniso"] - 1.0) * 100.0)
    ev["grad_p_rel_err_pct"] = float(abs(ev["core_2d_grad_ratio"] - gain_t) / gain_t * 100.0)
    ev["grad_p_rot_err_deg"] = float(abs(ev["core_2d_grad_rot_deg"] - rot_t_deg))

    ev["min_clearance_um"] = float(clr["min_clearance_um"])
    ev["n_overlaps"] = int(clr["n_overlaps"])
    ev["h_eff_min_um"] = float(des["h_eff_min_um"])
    si, sj = np.where(sh)
    p_sh = des["unit_params"][si, sj]
    ev["max_aspect_ratio"] = float(np.max(np.maximum(p_sh[:, 0], p_sh[:, 1]) /
                                          np.maximum(np.minimum(p_sh[:, 0], p_sh[:, 1]), 1e-6)))
    ev["dual_8um_pass"] = bool((ev["h_eff_min_um"] >= 8.0 - 1e-4) and
                               (ev["min_clearance_um"] >= 8.0 - 1e-4) and
                               (ev["n_overlaps"] == 0))
    ev["avg_spd"] = float(des["avg_spd"]) if des.get("avg_spd") is not None else None
    ev["max_spd"] = float(des["max_spd"]) if des.get("max_spd") is not None else None
    ev["shape_counts"] = des.get("shape_counts", {SHAPE_NAMES[k]: int(np.sum(des["unit_shape_id"][sh] == k)) for k in range(6)})
    ev["frac_nonrect_cells"] = float(np.mean(des["unit_shape_id"][si, sj] > 0))
    is_9d = (des["unit_shape_id"][si, sj] == 5) & ((np.abs(p_sh[:, 4] - 1.0) > 1e-3) | (np.abs(p_sh[:, 7] - p_sh[:, 8]) > 1e-3))
    ev["frac_unlocked_9d_cells"] = float(np.mean(is_9d))
    ev["rel_res"] = float(res["rel_res"])
    ev["solve_time_s"] = float(time.time() - t0)

    fields = None
    if save_fields:
        u0_ref = float(np.mean(np.hypot(bg_res["ux_x"], bg_res["uy_x"])))
        fields = {
            "p_x_mPa":   np.round(res["p_x"] * 1000.0, 3).tolist(),
            "dp_x_mPa":  np.round((res["p_x"] - bg_res["p_x"]) * 1000.0, 3).tolist(),
            "ux_x_norm": np.round(res["ux_x"] / max(u0_ref, 1e-30), 4).tolist(),
            "uy_x_norm": np.round(res["uy_x"] / max(u0_ref, 1e-30), 4).tolist(),
            "du_x_norm": np.round(np.hypot(res["ux_x"] - bg_res["ux_x"], res["uy_x"] - bg_res["uy_x"]) / max(u0_ref, 1e-30), 4).tolist(),
        }
    return ev, fields


def run_all6_capstone_benchmark(paper50_path, data_dir, M_cell=20):
    """Run unified head-to-head M20 2-basis Stokes EM across ALL 6 original-paper devices:
      1) Paper_Original        (Gen 0 exact Zhu et al. reproduction)
      2) Current_Micro_Strict8 (Unified S0-S5 + Active-Gielis-9D strict 8 um + Min-Distortion map)
      3) Current_Full_CoDesign (Unified S0-S5 + Active-Gielis-9D strict 8 um + 2-Pass Full-Matrix MF-DCO)
    """
    XC, YC = unit_centroids_mm()
    paper50_db = build_or_load_database(paper50_path, N=50)
    db_unified = build_unified_current_strict8_db(data_dir)
    print(f"  [Capstone] Unified Strict 8 um DB: {len(db_unified['Kxx'])} entries "
          f"({db_unified['per_source_counts']})", flush=True)

    # Setup 50x50 Darcy FEM & solve exact M20 square background reference once
    darcy_setup = _setup_darcy_two_basis(N=50)
    print(f"  [Capstone] Solving M={M_cell} ({N_UNITS*M_cell}x{N_UNITS*M_cell}) reference background...", flush=True)
    bg_sid = np.zeros((N_UNITS, N_UNITS), dtype=np.int32)
    bg_prm = np.zeros((N_UNITS, N_UNITS, 9), dtype=float)
    bg_prm[:, :, 0] = BG_PILLAR_W; bg_prm[:, :, 1] = BG_PILLAR_W
    dx_bg, sp_bg, su_bg, sv_bg = build_assembled_tomas_sdf(bg_sid, bg_prm, M_cell=M_cell)
    bg_res = solve_stokes_mac_two_basis(dx_bg, sp_bg, su_bg, sv_bg)
    print(f"    Background done in {bg_res['t_total']:.1f}s (res={bg_res['rel_res']:.1e})", flush=True)

    devices_out = {}
    fields_out = {}
    patches_out = {}

    for dk in ALL_SIX_DEVICES:
        print(f"\n  === Device: {dk} ===", flush=True)
        gain_t, rot_t_rad = _target_specs(dk)
        C_star = gain_t * np.array([[np.cos(rot_t_rad), -np.sin(rot_t_rad)],
                                    [np.sin(rot_t_rad),  np.cos(rot_t_rad)]])

        # --- 1) Paper Original (Gen 0) ---
        p_des_raw = design_device_units(dk, paper50_db, mode="paper", match_metric="euclidean")
        p_des = _pack_paper_design_as_tomas(dk, p_des_raw)
        ev_paper, fld_paper = _eval_full_m20_em(dk, p_des, bg_res, XC, YC, M_cell=M_cell, save_fields=True)
        print(f"    [Paper Gen0 ] E={ev_paper['E_worst']:.4f}, J={ev_paper['J_core_spectral']:.4f}, L={ev_paper['L_comb']:.4f}, "
              f"gain={ev_paper['polar_iso_gain']:.4f}, rot={ev_paper['polar_rot_deg']:+.2f}°, CV={ev_paper['core_vel_cv']:.3f}, "
              f"h_eff={ev_paper['h_eff_min_um']:.1f}, g={ev_paper['min_clearance_um']:.1f}um", flush=True)

        # --- 2) Current Pure Microstructure (Unified Strict 8 um + Min-Distortion) ---
        kfn_md = lambda X, Y, _dk=dk: minimum_distortion_tensor_field(X, Y, _dk)
        des_micro = design_tomas_clearance_safe(dk, kfn_md, db_unified, enforce_gmin_um=8.15)
        ev_micro, fld_micro = _eval_full_m20_em(dk, des_micro, bg_res, XC, YC, M_cell=M_cell, save_fields=True)
        print(f"    [Curr Micro ] E={ev_micro['E_worst']:.4f}, J={ev_micro['J_core_spectral']:.4f}, L={ev_micro['L_comb']:.4f}, "
              f"gain={ev_micro['polar_iso_gain']:.4f}, rot={ev_micro['polar_rot_deg']:+.2f}°, CV={ev_micro['core_vel_cv']:.3f}, "
              f"h_eff={ev_micro['h_eff_min_um']:.1f}, g={ev_micro['min_clearance_um']:.1f}um (nonRect={ev_micro['frac_nonrect_cells']*100:.1f}%)", flush=True)

        # --- 3) Current Full Co-Design (Pass 1 Darcy -> M20 EM -> Pass 2 Exact Full-Matrix MF-DCO) ---
        x0 = _initial_codesign_vec(dk)
        x1, _ = _optimize_darcy_codesign(dk, db_unified, darcy_setup, x0, C_star, delta_C=None, maxfev=150)
        des_cd1 = design_tomas_clearance_safe(dk, _make_codesign_kfunc(dk, x1), db_unified, enforce_gmin_um=8.15)
        ev_cd1, fld_cd1 = _eval_full_m20_em(dk, des_cd1, bg_res, XC, YC, M_cell=M_cell, save_fields=True)
        print(f"    [CoDes Pass1] E={ev_cd1['E_worst']:.4f}, J={ev_cd1['J_core_spectral']:.4f}, L={ev_cd1['L_comb']:.4f}, "
              f"gain={ev_cd1['polar_iso_gain']:.4f}, rot={ev_cd1['polar_rot_deg']:+.2f}°, CV={ev_cd1['core_vel_cv']:.3f}, "
              f"g={ev_cd1['min_clearance_um']:.1f}um", flush=True)

        # Exact 2x2 Full-Matrix EM -> Darcy discrepancy correction for Pass 2
        ev_d1 = eval_darcy_full_tomas(des_cd1, dk, darcy_setup)
        delta_C = np.asarray(ev_cd1["C_matrix"], dtype=float) - np.asarray(ev_d1["C_matrix"], dtype=float)
        x2, _ = _optimize_darcy_codesign(dk, db_unified, darcy_setup, x1, C_star, delta_C=delta_C, maxfev=150)
        des_cd2 = design_tomas_clearance_safe(dk, _make_codesign_kfunc(dk, x2), db_unified, enforce_gmin_um=8.15)
        ev_cd2, fld_cd2 = _eval_full_m20_em(dk, des_cd2, bg_res, XC, YC, M_cell=M_cell, save_fields=True)
        print(f"    [CoDes Pass2] E={ev_cd2['E_worst']:.4f}, J={ev_cd2['J_core_spectral']:.4f}, L={ev_cd2['L_comb']:.4f}, "
              f"gain={ev_cd2['polar_iso_gain']:.4f}, rot={ev_cd2['polar_rot_deg']:+.2f}°, CV={ev_cd2['core_vel_cv']:.3f}, "
              f"g={ev_cd2['min_clearance_um']:.1f}um", flush=True)

        candidates = [
            (ev_cd2["L_comb"], ev_cd2, fld_cd2, des_cd2, x2.tolist(), "pass2"),
            (ev_cd1["L_comb"], ev_cd1, fld_cd1, des_cd1, x1.tolist(), "pass1"),
            (ev_micro["L_comb"], ev_micro, fld_micro, des_micro, [], "micro_baseline"),
        ]
        candidates.sort(key=lambda t: t[0])
        _, ev_best, fld_best, des_best, x_best, which_pass = candidates[0]
        ev_best["codesign_params"] = [round(float(v), 5) for v in x_best]
        ev_best["selected_pass"] = which_pass
        print(f"    --> SELECTED ({which_pass}): L {ev_paper['L_comb']:.4f} -> {ev_best['L_comb']:.4f} "
              f"({(1.0 - ev_best['L_comb']/ev_paper['L_comb'])*100:+.1f}%), "
              f"E {ev_paper['E_worst']:.4f} -> {ev_best['E_worst']:.4f} ({(1.0 - ev_best['E_worst']/ev_paper['E_worst'])*100:+.1f}%), "
              f"pass8um={ev_best['dual_8um_pass']}", flush=True)

        devices_out[dk] = {
            "Paper_Original": ev_paper,
            "Current_Micro_Strict8": ev_micro,
            "Current_Full_CoDesign": ev_best,
            "improvement_pct": {
                "L_comb_reduction_pct": float((1.0 - ev_best["L_comb"] / ev_paper["L_comb"]) * 100.0),
                "E_worst_reduction_pct": float((1.0 - ev_best["E_worst"] / ev_paper["E_worst"]) * 100.0),
                "J_core_reduction_pct": float((1.0 - ev_best["J_core_spectral"] / max(ev_paper["J_core_spectral"], 1e-12)) * 100.0),
                "Ep_worst_reduction_pct": float((1.0 - ev_best["Ep_worst_mPa"] / max(ev_paper["Ep_worst_mPa"], 1e-12)) * 100.0),
                "micro_only_L_reduction_pct": float((1.0 - ev_micro["L_comb"] / ev_paper["L_comb"]) * 100.0),
                "cv_change_pct": float((1.0 - ev_best["core_vel_cv"] / max(ev_paper["core_vel_cv"], 1e-12)) * 100.0),
            },
        }
        fields_out[dk] = {"Paper_Original": fld_paper, "Current_Full_CoDesign": fld_best}

        if dk in ("comp_cloak", "circ_rot"):
            i0, i1, j0, j1 = 27, 39, 27, 39
            patches_out[dk] = {}
            for pname, d_obj in (("Paper_Original", p_des), ("Current_Full_CoDesign", des_best)):
                patches_out[dk][pname] = {
                    "i0": i0, "i1": i1, "j0": j0, "j1": j1,
                    "shape_id": d_obj["unit_shape_id"][i0:i1, j0:j1].tolist(),
                    "params": np.round(d_obj["unit_params"][i0:i1, j0:j1, :], 4).tolist(),
                    "shell": d_obj["shell_mask"][i0:i1, j0:j1].tolist(),
                }

    return {
        "M_cell": M_cell,
        "unified_strict8_entries": int(len(db_unified["Kxx"])),
        "unified_per_source": db_unified["per_source_counts"],
        "bg_rel_res": float(bg_res["rel_res"]),
        "devices": devices_out,
        "fields_50x50": fields_out,
        "patches_12x12": patches_out,
    }
