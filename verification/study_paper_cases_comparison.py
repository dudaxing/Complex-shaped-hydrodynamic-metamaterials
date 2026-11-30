"""1-to-1 Complete Comparison Against EVERY Numerical Case in the Original Paper
(Zhu et al., Int. J. Heat Mass Transfer 269, 2026, 129131):

  - Paper Fig. 3 : Microstructure database & pixel-wise TRUE fixed-lattice matching error maps
                   for ALL 6 devices (Paper Apparent sigma vs Paper True d_SPD vs Current Strict 8 um).
  - Paper Fig. 4 : Functional unit block validation for ALL 3 benchmark tensors (kappa_1, kappa_2, kappa_3)
                   on exact 1.0 Pa 50x50 plate (Continuum Ideal vs Paper Rotated-Lattice vs
                   Paper Fixed-Lattice vs Current Strict 8 um Fixed-Lattice).
  - Paper Fig. 5 : ALL 3 circular metadevices (circ_cloak, circ_conc, circ_rot — L->R) under
                   EXACT paper 1.0 Pa no-slip-wall BCs, exact observation lines (5m-o), and
                   exact paper metrics (core_grad_ratio, core_vel_ratio, core_rot_deg, ext_p_rms,
                   paper_perf_error_pct, relative_perf_diff_pct, obs_line_p_rms).
  - Paper Fig. 7 : ALL 6 complex-shaped omnidirectional flow cases (comp_cloak, comp_conc, comp_rot
                   under BOTH L->R AND T->B!) under EXACT paper 1.0 Pa no-slip-wall BCs and
                   exact observation lines (7d-f, 7j-l).
"""

import os
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter

from reproduction.geometry import (
    DOMAIN_SIZE_MM, N_UNITS, DP_APPLIED,
    unit_centroids_mm, device_region_masks,
)
from reproduction.transforms import FIG4_TARGET_TENSORS, permeability_tensor_field
from reproduction.homogenization import build_or_load_database, match_single_tensor, design_device_units
from reproduction.continuum_solver import (
    solve_device_continuum,
    solve_homogeneous_plate_continuum,
    extract_observation_line,
)
from reproduction.em_solver import (
    build_assembled_device_sdf,
    solve_stokes_mac,
    solve_device_em,
    solve_periodic_plate_em,
    extract_em_observation_line,
    extract_diagonal_profile,
)
from reproduction.plotting import _smooth_inpaint, _compute_streamfunction

from .study_microscale import spd_distance_2x2, solve_periodic_stokes_full_tensor
from .study_theory import minimum_distortion_tensor_field
from .study_v4 import K0_DB_REF_N40_DIMLESS
from .study_v6_tomas_micro import PITCH_UM, SHAPE_NAMES
from .study_v6_tomas_macro import (
    design_tomas_clearance_safe,
    build_assembled_tomas_sdf,
)
from .study_ellipse_reachability import ALL_SIX_DEVICES
from .study_capstone_paper_vs_current import (
    build_unified_current_strict8_db,
    _make_codesign_kfunc,
)


# ==============================================================================
# Top-level worker for Windows multiprocessing (exact N=40 fixed-lattice lookup)
# ==============================================================================
def _solve_canonical_rect_n40(args):
    w, h, deg_fold = args
    th = float(np.radians(deg_fold))
    r = solve_periodic_stokes_full_tensor(float(w), float(h), th, N=40, use_cutcell=True)
    inv_k0 = 1.0 / K0_DB_REF_N40_DIMLESS
    return (w, h, deg_fold), (float(r["Kxx"]) * inv_k0, float(r["Kxy"]) * inv_k0, float(r["Kyy"]) * inv_k0)


def _fold_angle_d4(th_rad):
    """Map angle in radians into canonical [0, 45] deg plus exact D4 reconstruction flag."""
    deg = float(np.degrees(th_rad)) % 180.0
    mirror_x = False
    swap_xy = False
    if deg > 90.0:
        deg = 180.0 - deg
        mirror_x = True
    if deg > 45.0:
        deg = 90.0 - deg
        swap_xy = True
    return round(deg, 2), swap_xy, mirror_x


def _unfold_tensor_d4(kxx, kxy, kyy, swap_xy, mirror_x):
    if swap_xy:
        kxx, kyy = kyy, kxx
    if mirror_x:
        kxy = -kxy
    return kxx, kxy, kyy


def _principal_sigma(kxx_m, kxy_m, kyy_m, kxx_t, kxy_t, kyy_t):
    """Paper-style relative principal permeability error sigma = 0.5*(|dk1|/k1 + |dk2|/k2)."""
    def eigs(a, b, c):
        tr = a + c
        d = np.sqrt(np.maximum((a - c) ** 2 + 4.0 * b * b, 0.0))
        return 0.5 * (tr + d), 0.5 * (tr - d)
    m1, m2 = eigs(kxx_m, kxy_m, kyy_m)
    t1, t2 = eigs(kxx_t, kxy_t, kyy_t)
    return 0.5 * (np.abs(t1 - m1) / np.maximum(t1, 1e-12) + np.abs(t2 - m2) / np.maximum(t2, 1e-12))


def solve_tomas_device_em_paper_bc(des, direction="LR", M_cell=20):
    """Exact equivalent of reproduction.em_solver.solve_device_em() for our unified
    S0-S5 + Active-Gielis-9D assembled devices under EXACT original-paper 1.0 Pa no-slip-wall BCs."""
    dx, sp_, su_, sv_ = build_assembled_tomas_sdf(
        des["unit_shape_id"], des["unit_params"], M_cell=M_cell
    )
    res = solve_stokes_mac(dx, sp_, su_, sv_, direction=direction, use_cutcell=True)
    device_key = des["device_key"]
    res["device_key"] = device_key

    XC, YC = np.meshgrid(res["xc"], res["yc"], indexing="ij")
    core, shell, bg = device_region_masks(XC, YC, device_key)
    if direction == "LR":
        bg_in = bg & (np.abs(YC) < 1.80)
        v_b_darcy = abs(float(np.mean(res["uc"][bg_in])))
        v_b_pore = float(np.mean(res["vmag"][bg_in & res["fluid"]]))
    else:
        bg_in = bg & (np.abs(XC) < 1.80)
        v_b_darcy = abs(float(np.mean(res["vc"][bg_in])))
        v_b_pore = float(np.mean(res["vmag"][bg_in & res["fluid"]]))

    res["v_b_darcy"] = v_b_darcy
    res["v_b_pore"] = v_b_pore
    res["vmag_n"] = res["vmag"] / max(v_b_pore, 1e-30)

    grad_bg_ideal = DP_APPLIED / DOMAIN_SIZE_MM
    core_f = core & res["fluid"]
    bg_f = bg & res["fluid"]

    if direction == "LR":
        slope_core = -float(np.polyfit(XC[core_f], res["P"][core_f], 1)[0])
        vel_ratio = abs(float(np.mean(res["uc"][core]))) / max(v_b_darcy, 1e-30)
        core_rot_deg = float(np.degrees(np.arctan2(np.mean(res["vc"][core]), np.mean(res["uc"][core]))))
        P_bg = 0.5 * DP_APPLIED - grad_bg_ideal * XC
    else:
        slope_core = float(np.polyfit(YC[core_f], res["P"][core_f], 1)[0])
        vel_ratio = abs(float(np.mean(res["vc"][core]))) / max(v_b_darcy, 1e-30)
        core_rot_deg = float(np.degrees(np.arctan2(np.mean(res["uc"][core]), -np.mean(res["vc"][core]))))
        P_bg = 0.5 * DP_APPLIED + grad_bg_ideal * YC

    core_grad_ratio = slope_core / grad_bg_ideal
    ext_p_rms = float(np.sqrt(np.mean((res["P"][bg_f] - P_bg[bg_f]) ** 2)))

    res["metrics"] = {
        "core_grad_ratio": core_grad_ratio,
        "core_vel_ratio": vel_ratio,
        "core_rot_deg": core_rot_deg,
        "ext_p_rms": ext_p_rms,
    }
    return res


def _downsample_field_200(arr):
    """Exact 5x5 block-mean downsample from 1000x1000 to compact 200x200 for crisp plotting."""
    n = arr.shape[0]
    step = n // 200
    if step <= 1:
        return arr.astype(np.float32)
    return np.nanmean(arr.reshape(200, step, 200, step), axis=(1, 3)).astype(np.float32)


def _pack_em_visuals(em_res, direction):
    """Pack compact 200x200 smooth pressure, quadrant velocity, and quadrant streamfunction."""
    N = em_res["N"]
    Nh = N // 2
    P_sm = _smooth_inpaint(em_res["P"], em_res["fluid"], sigma=0.65 * (N / N_UNITS))
    psi_full = _compute_streamfunction(em_res["uc"], em_res["vc"], em_res["dx"], direction=direction)
    # Downsample full 1000x1000 P_sm -> 200x200, and bottom-left 500x500 quadrant -> 250x250
    P_200 = _downsample_field_200(P_sm)
    sol_200 = (em_res["solid"].reshape(200, 5, 200, 5).mean(axis=(1, 3)) > 0.5)
    vm_q = em_res["vmag_n"][:Nh, :Nh]
    sol_q = em_res["solid"][:Nh, :Nh]
    vm_q_nan = np.where(sol_q, np.nan, vm_q)
    vm_250 = np.nanmean(vm_q_nan.reshape(250, 2, 250, 2), axis=(1, 3)).astype(np.float32)
    psi_250 = psi_full[:Nh, :Nh].reshape(250, 2, 250, 2).mean(axis=(1, 3)).astype(np.float32)
    return P_200, sol_200, vm_250, psi_250


def run_complete_paper_cases_comparison(paper50_path, data_dir, M_cell=20, n_workers=16):
    """Execute 1-to-1 comparison across ALL numerical cases in Zhu et al. (2026):
      - Fig. 3 (6 devices database + pixel-wise true fixed-lattice error maps)
      - Fig. 4 (kappa_1, kappa_2, kappa_3 uniform 50x50 plate validation)
      - Fig. 5 (3 circular devices L->R under exact 1.0 Pa no-slip-wall BCs)
      - Fig. 7 (6 complex devices L->R & T->B under exact 1.0 Pa no-slip-wall BCs)
    """
    t0_all = time.time()
    paper50_db = build_or_load_database(paper50_path, N=50)
    db_unified = build_unified_current_strict8_db(data_dir)
    cap_json = json.load(open(os.path.join(data_dir, "capstone_paper_vs_current_results.json"), encoding="utf-8"))
    XC, YC = unit_centroids_mm(N_UNITS)

    npz_store = {}

    # ------------------------------------------------------------------
    # PART A: Paper Fig. 3 — All 6 Devices Pixel-Wise True Error Maps
    # ------------------------------------------------------------------
    print("\n=== PART A: Paper Fig. 3 (Database & All-6 Pixel-Wise TRUE d_SPD Error Maps) ===", flush=True)
    designs_paper = {}
    designs_curr_micro = {}
    designs_curr_final = {}

    unique_paper_cells = set()
    for dk in ALL_SIX_DEVICES:
        dp = design_device_units(dk, paper50_db, mode="paper", match_metric="euclidean")
        designs_paper[dk] = dp
        sh = dp["shell_mask"]
        for w, h, th in zip(dp["unit_w"][sh], dp["unit_h"][sh], dp["unit_th"][sh]):
            df, _, _ = _fold_angle_d4(th)
            unique_paper_cells.add((round(float(w), 4), round(float(h), 4), df))

        # Reconstruct exact Current_Micro_Strict8 and Current_Full_CoDesign from cached params
        kfn_md = lambda X, Y, _dk=dk: minimum_distortion_tensor_field(X, Y, _dk)
        designs_curr_micro[dk] = design_tomas_clearance_safe(dk, kfn_md, db_unified, enforce_gmin_um=8.15)

        cd_params = cap_json["devices"][dk]["Current_Full_CoDesign"]["codesign_params"]
        kfn_cd = _make_codesign_kfunc(dk, cd_params) if cd_params else kfn_md
        designs_curr_final[dk] = design_tomas_clearance_safe(dk, kfn_cd, db_unified, enforce_gmin_um=8.15)

    # Solve all unique paper cells at exact N=40 fixed-lattice cut-cell Stokes
    t_f3 = time.time()
    tasks = sorted(unique_paper_cells)
    print(f"  Solving {len(tasks)} unique Paper Fig. 3 cells on exact fixed N=40 lattice ({n_workers} workers)...", flush=True)
    k_cache = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for key, val in ex.map(_solve_canonical_rect_n40, tasks):
            k_cache[key] = val
    print(f"  Done in {time.time() - t_f3:.1f}s", flush=True)

    fig3_summary = {}
    paper_pub_sigma = {
        "circ_cloak": 3.56, "circ_conc": 3.71, "circ_rot": 6.43,
        "comp_cloak": 3.63, "comp_conc": 3.50, "comp_rot": 3.35,
    }
    for dk in ALL_SIX_DEVICES:
        dp = designs_paper[dk]
        sh = dp["shell_mask"]
        Kxx_t, Kxy_t, Kyy_t = dp["Kxx"], dp["Kxy"], dp["Kyy"]
        d_paper_map = np.zeros((N_UNITS, N_UNITS), dtype=float)
        sig_true_paper = []
        si, sj = np.where(sh)
        for i, j in zip(si, sj):
            df, sw, mx = _fold_angle_d4(dp["unit_th"][i, j])
            kxx0, kxy0, kyy0 = k_cache[(round(float(dp["unit_w"][i, j]), 4), round(float(dp["unit_h"][i, j]), 4), df)]
            kxx_tr, kxy_tr, kyy_tr = _unfold_tensor_d4(kxx0, kxy0, kyy0, sw, mx)
            d_paper_map[i, j] = float(spd_distance_2x2(kxx_tr, kxy_tr, kyy_tr, Kxx_t[i, j], Kxy_t[i, j], Kyy_t[i, j]))
            sig_true_paper.append(float(_principal_sigma(kxx_tr, kxy_tr, kyy_tr, Kxx_t[i, j], Kxy_t[i, j], Kyy_t[i, j])))

        # Current Strict 8 um matched onto Paper's exact target field AND onto Min-Distortion field
        des_curr_on_paper = design_tomas_clearance_safe(
            dk, lambda X, Y, _dk=dk: permeability_tensor_field(X, Y, _dk, mode="paper"),
            db_unified, enforce_gmin_um=8.15
        )
        d_curr_map = np.zeros((N_UNITS, N_UNITS), dtype=float)
        d_curr_map[sh] = spd_distance_2x2(
            des_curr_on_paper["Kxx_matched"][sh], des_curr_on_paper["Kxy_matched"][sh], des_curr_on_paper["Kyy_matched"][sh],
            Kxx_t[sh], Kxy_t[sh], Kyy_t[sh]
        )
        sig_curr_on_paper = _principal_sigma(
            des_curr_on_paper["Kxx_matched"][sh], des_curr_on_paper["Kxy_matched"][sh], des_curr_on_paper["Kyy_matched"][sh],
            Kxx_t[sh], Kxy_t[sh], Kyy_t[sh]
        )

        # Also pixel-wise map for Current_Micro (Min-Distortion target)
        Kxx_md, Kxy_md, Kyy_md = minimum_distortion_tensor_field(XC, YC, dk)
        dm = designs_curr_micro[dk]
        d_curr_md_map = np.zeros((N_UNITS, N_UNITS), dtype=float)
        d_curr_md_map[sh] = spd_distance_2x2(
            dm["Kxx_matched"][sh], dm["Kxy_matched"][sh], dm["Kyy_matched"][sh],
            Kxx_md[sh], Kxy_md[sh], Kyy_md[sh]
        )

        npz_store[f"fig3_paper_app_sigma_{dk}"] = dp["sigma_map"].astype(np.float32)
        npz_store[f"fig3_paper_true_dspd_{dk}"] = d_paper_map.astype(np.float32)
        npz_store[f"fig3_curr_paperfld_dspd_{dk}"] = d_curr_map.astype(np.float32)
        npz_store[f"fig3_curr_mindist_dspd_{dk}"] = d_curr_md_map.astype(np.float32)

        fig3_summary[dk] = {
            "paper_published_apparent_sigma_pct": paper_pub_sigma[dk],
            "paper_repro_apparent_sigma_pct": float(dp["avg_sigma"] * 100.0),
            "paper_true_fixed_lattice_mean_dspd": float(np.mean(d_paper_map[sh])),
            "paper_true_fixed_lattice_max_dspd": float(np.max(d_paper_map[sh])),
            "paper_true_fixed_lattice_mean_sigma_pct": float(np.mean(sig_true_paper) * 100.0),
            "curr_on_paper_field_mean_dspd": float(np.mean(d_curr_map[sh])),
            "curr_on_paper_field_max_dspd": float(np.max(d_curr_map[sh])),
            "curr_on_paper_field_mean_sigma_pct": float(np.mean(sig_curr_on_paper) * 100.0),
            "curr_mindist_mean_dspd": float(np.mean(d_curr_md_map[sh])),
            "curr_mindist_max_dspd": float(np.max(d_curr_md_map[sh])),
            "dspd_reduction_on_paper_field_pct": float((1.0 - np.mean(d_curr_map[sh]) / np.mean(d_paper_map[sh])) * 100.0),
        }
        print(f"  Fig3 {dk:10s}: Paper App σ={dp['avg_sigma']*100:.2f}% -> TRUE d_SPD={fig3_summary[dk]['paper_true_fixed_lattice_mean_dspd']:.3f} "
              f"(σ_true={fig3_summary[dk]['paper_true_fixed_lattice_mean_sigma_pct']:.1f}%) | "
              f"Curr Strict8 on same field: d_SPD={fig3_summary[dk]['curr_on_paper_field_mean_dspd']:.3f} "
              f"(σ={fig3_summary[dk]['curr_on_paper_field_mean_sigma_pct']:.2f}%, -{fig3_summary[dk]['dspd_reduction_on_paper_field_pct']:.1f}%)",
              flush=True)

    # ------------------------------------------------------------------
    # PART B: Paper Fig. 4 — Functional Unit Validation (k1, k2, k3)
    # ------------------------------------------------------------------
    print("\n=== PART B: Paper Fig. 4 (Functional Unit Validation: kappa_1, kappa_2, kappa_3) ===", flush=True)
    fig4_summary = {}
    c_xx, c_xy, c_yy = db_unified["Kxx"], db_unified["Kxy"], db_unified["Kyy"]

    for key, K in FIG4_TARGET_TENSORS.items():
        kxx_t, kxy_t, kyy_t = float(K[0, 0]), float(K[0, 1]), float(K[1, 1])
        c_res = solve_homogeneous_plate_continuum(K, N=240, direction="LR")
        Lc_fine, Pc_fine = extract_diagonal_profile(c_res["xs"], c_res["ys"], c_res["P"], n_samples=120)
        Lc_26, Pc_26 = extract_diagonal_profile(c_res["xs"], c_res["ys"], c_res["P"], n_samples=26)

        # 1) Paper Rotated-Lattice (Fig. 4d-i idealized uniform rotated slab)
        m_p = match_single_tensor(K, paper50_db, match_metric="euclidean")
        em_rot = solve_periodic_plate_em(m_p, M_cell=M_cell, direction="LR", use_cutcell=True)
        Le_rot, Pe_rot = extract_diagonal_profile(em_rot["xc"], em_rot["yc"], em_rot["P"], n_samples=26)

        # 2) Paper Fixed-Lattice (how Paper's matched unit ACTUALLY sits in Figs. 5 & 7!)
        uw_f = np.full((N_UNITS, N_UNITS), m_p["w"], dtype=float)
        uh_f = np.full((N_UNITS, N_UNITS), m_p["h"], dtype=float)
        ut_f = np.full((N_UNITS, N_UNITS), m_p["theta"], dtype=float)
        dx_pf, sp_pf, su_pf, sv_pf = build_assembled_device_sdf(uw_f, uh_f, ut_f, M_cell=M_cell)
        em_pf = solve_stokes_mac(dx_pf, sp_pf, su_pf, sv_pf, direction="LR", use_cutcell=True)
        Le_pf, Pe_pf = extract_diagonal_profile(em_pf["xc"], em_pf["yc"], em_pf["P"], n_samples=26)

        # True fixed-lattice d_SPD of Paper's matched rectangle for k1/k2/k3 (normalized by K0!)
        r_p_true = solve_periodic_stokes_full_tensor(m_p["w"], m_p["h"], m_p["theta"], N=40, use_cutcell=True)
        inv_k0 = 1.0 / K0_DB_REF_N40_DIMLESS
        d_spd_paper_fixed = float(spd_distance_2x2(
            r_p_true["Kxx"] * inv_k0, r_p_true["Kxy"] * inv_k0, r_p_true["Kyy"] * inv_k0,
            kxx_t, kxy_t, kyy_t
        ))

        # 3) Current Strict 8 um Fixed-Lattice Super-Shape Match!
        dists = spd_distance_2x2(c_xx, c_xy, c_yy, kxx_t, kxy_t, kyy_t)
        bi = int(np.argmin(dists))
        c_sid = int(db_unified["shape_id"][bi])
        c_prm = db_unified["params"][bi]
        d_spd_curr = float(dists[bi])
        u_sid = np.full((N_UNITS, N_UNITS), c_sid, dtype=np.int32)
        u_prm = np.broadcast_to(c_prm[None, None, :], (N_UNITS, N_UNITS, 9)).copy()
        dx_cf, sp_cf, su_cf, sv_cf = build_assembled_tomas_sdf(u_sid, u_prm, M_cell=M_cell)
        em_cf = solve_stokes_mac(dx_cf, sp_cf, su_cf, sv_cf, direction="LR", use_cutcell=True)
        Le_cf, Pe_cf = extract_diagonal_profile(em_cf["xc"], em_cf["yc"], em_cf["P"], n_samples=26)

        # Center-slab bulk flow deflection angle (exclude boundary layers |x|,|y| < 1.2 mm)
        def bulk_flow_angle(res, is_cont=False):
            if is_cont:
                X2, Y2 = np.meshgrid(res["xc"], res["yc"], indexing="ij")
                m = (np.abs(X2) < 1.2) & (np.abs(Y2) < 1.2)
                return float(np.degrees(np.arctan2(np.mean(res["uy_n"][m]), np.mean(res["ux_n"][m]))))
            X2, Y2 = np.meshgrid(res["xc"], res["yc"], indexing="ij")
            m = (np.abs(X2) < 1.2) & (np.abs(Y2) < 1.2)
            return float(np.degrees(np.arctan2(np.mean(res["vc"][m]), np.mean(res["uc"][m]))))

        ang_cont = bulk_flow_angle(c_res, is_cont=True)
        ang_rot = bulk_flow_angle(em_rot)
        ang_pf = bulk_flow_angle(em_pf)
        ang_cf = bulk_flow_angle(em_cf)

        rms_rot = float(np.sqrt(np.mean((Pc_26 - Pe_rot) ** 2)) * 1000.0)
        rms_pf  = float(np.sqrt(np.mean((Pc_26 - Pe_pf) ** 2)) * 1000.0)
        rms_cf  = float(np.sqrt(np.mean((Pc_26 - Pe_cf) ** 2)) * 1000.0)
        max_rot = float(np.max(np.abs(Pc_26 - Pe_rot)) * 1000.0)
        max_pf  = float(np.max(np.abs(Pc_26 - Pe_pf)) * 1000.0)
        max_cf  = float(np.max(np.abs(Pc_26 - Pe_cf)) * 1000.0)

        # Save smooth 200x200 fields for Fig. 4 visual comparison
        npz_store[f"fig4_cont_P_{key}"] = c_res["P"].astype(np.float32)
        npz_store[f"fig4_pf_P_{key}"] = _downsample_field_200(_smooth_inpaint(em_pf["P"], em_pf["fluid"], sigma=0.65 * M_cell))
        npz_store[f"fig4_cf_P_{key}"] = _downsample_field_200(_smooth_inpaint(em_cf["P"], em_cf["fluid"], sigma=0.65 * M_cell))

        fig4_summary[key] = {
            "target_K": K.tolist(),
            "paper_match": {
                "nx": m_p["nx"], "ny": m_p["ny"], "w": m_p["w"], "h": m_p["h"],
                "theta_deg": float(np.degrees(m_p["theta"])),
                "apparent_sigma_pct": float(m_p["sigma"] * 100.0),
                "true_fixed_lattice_d_spd": d_spd_paper_fixed,
            },
            "curr_match": {
                "shape_id": c_sid, "shape_name": SHAPE_NAMES[c_sid],
                "params": [float(v) for v in c_prm],
                "h_eff_um": float(db_unified["h_eff_um"][bi]),
                "g_per_um": float(db_unified["g_per_um"][bi]),
                "true_fixed_lattice_d_spd": d_spd_curr,
            },
            "continuum_flow_angle_deg": ang_cont,
            "paper_rotated_slab": {
                "diag_rms_mPa": rms_rot, "diag_max_mPa": max_rot,
                "flow_angle_deg": ang_rot, "angle_err_deg": float(abs(ang_rot - ang_cont)),
                "rel_res": float(em_rot["rel_res"]),
            },
            "paper_fixed_lattice": {
                "diag_rms_mPa": rms_pf, "diag_max_mPa": max_pf,
                "flow_angle_deg": ang_pf, "angle_err_deg": float(abs(ang_pf - ang_cont)),
                "rel_res": float(em_pf["rel_res"]),
            },
            "curr_fixed_lattice": {
                "diag_rms_mPa": rms_cf, "diag_max_mPa": max_cf,
                "flow_angle_deg": ang_cf, "angle_err_deg": float(abs(ang_cf - ang_cont)),
                "rel_res": float(em_cf["rel_res"]),
                "rms_reduction_vs_paper_fixed_pct": float((1.0 - rms_cf / max(rms_pf, 1e-9)) * 100.0),
            },
            "profiles": {
                "Lc_fine": np.round(Lc_fine, 4).tolist(), "Pc_fine": np.round(Pc_fine, 5).tolist(),
                "Le": np.round(Le_pf, 4).tolist(),
                "Pe_paper_rot": np.round(Pe_rot, 5).tolist(),
                "Pe_paper_fixed": np.round(Pe_pf, 5).tolist(),
                "Pe_curr_fixed": np.round(Pe_cf, 5).tolist(),
            },
        }
        print(f"  Fig4 {key}: Paper Fixed-Lat d_SPD={d_spd_paper_fixed:.3f}, RMS={rms_pf:5.2f} mPa, ang_err={abs(ang_pf-ang_cont):4.2f}° | "
              f"Paper Rot-Slab RMS={rms_rot:4.2f} mPa | "
              f"Curr Fixed-Lat ({SHAPE_NAMES[c_sid]}, ≥8μm) d_SPD={d_spd_curr:.4f}, RMS={rms_cf:4.2f} mPa "
              f"(-{(1-rms_cf/rms_pf)*100:.1f}%), ang_err={abs(ang_cf-ang_cont):4.2f}°", flush=True)

    # ------------------------------------------------------------------
    # PART C: Paper Figs. 5 & 7 — ALL 9 Full-Device Flow Cases (Exact 1.0 Pa BCs)
    # ------------------------------------------------------------------
    print("\n=== PART C: Paper Figs. 5 & 7 (All 9 Flow Cases under Exact Paper 1.0 Pa No-Slip BCs) ===", flush=True)
    flow_cases = [
        ("circ_cloak", "LR"), ("circ_conc", "LR"), ("circ_rot", "LR"),
        ("comp_cloak", "LR"), ("comp_conc", "LR"), ("comp_rot", "LR"),
        ("comp_cloak", "TB"), ("comp_conc", "TB"), ("comp_rot", "TB"),
    ]
    cases_summary = {}

    for dk, direction in flow_cases:
        ckey = f"{dk}_{direction}"
        c_res = solve_device_continuum(dk, direction=direction, N=240, mode="paper")
        ep_res = solve_device_em(designs_paper[dk], direction=direction, M_cell=M_cell, use_cutcell=True)
        ec_res = solve_tomas_device_em_paper_bc(designs_curr_final[dk], direction=direction, M_cell=M_cell)

        cm, mp, mc = c_res["metrics"], ep_res["metrics"], ec_res["metrics"]

        def compute_paper_errors(em_m):
            if "cloak" in dk or "conc" in dk:
                p_err = 100.0 * abs(em_m["core_grad_ratio"] - cm["core_grad_ratio"])
                r_err = 100.0 * abs(em_m["core_grad_ratio"] - cm["core_grad_ratio"]) / max(cm["core_grad_ratio"], 1e-9)
            else:
                p_err = 100.0 * abs(em_m["core_rot_deg"] - cm["core_rot_deg"]) / max(abs(cm["core_rot_deg"]), 1e-9)
                r_err = p_err
            return float(p_err), float(r_err)

        perr_p, rerr_p = compute_paper_errors(mp)
        perr_c, rerr_c = compute_paper_errors(mc)

        # Exact paper observation line (Figs. 5m-o, 7d-f, 7j-l)
        Lc, Pc, Pbg = extract_observation_line(c_res, dk)
        _, _, Le_p, Pe_p = extract_em_observation_line(ep_res, dk, n_samples=25)
        _, _, Le_c, Pe_c = extract_em_observation_line(ec_res, dk, n_samples=25)
        Pc_at_Le = np.interp(Le_p, Lc, Pc)
        obs_rms_p = float(np.sqrt(np.mean((Pe_p - Pc_at_Le) ** 2)) * 1000.0)
        obs_rms_c = float(np.sqrt(np.mean((Pe_c - Pc_at_Le) ** 2)) * 1000.0)
        obs_max_p = float(np.max(np.abs(Pe_p - Pc_at_Le)) * 1000.0)
        obs_max_c = float(np.max(np.abs(Pe_c - Pc_at_Le)) * 1000.0)

        # Pack compact 200x200 / 250x250 visual fields for Fig. 5 & Fig. 7 comparison plots
        Pp200, Sp200, Vp250, Psip250 = _pack_em_visuals(ep_res, direction)
        Pc200, Sc200, Vc250, Psic250 = _pack_em_visuals(ec_res, direction)
        npz_store[f"{ckey}_paper_P200"] = Pp200
        npz_store[f"{ckey}_paper_sol200"] = Sp200
        npz_store[f"{ckey}_paper_V250"] = Vp250
        npz_store[f"{ckey}_paper_psi250"] = Psip250
        npz_store[f"{ckey}_curr_P200"] = Pc200
        npz_store[f"{ckey}_curr_sol200"] = Sc200
        npz_store[f"{ckey}_curr_V250"] = Vc250
        npz_store[f"{ckey}_curr_psi250"] = Psic250

        cases_summary[ckey] = {
            "device_key": dk, "direction": direction,
            "continuum": {
                "core_grad_ratio": float(cm["core_grad_ratio"]),
                "core_speed_ratio": float(cm["core_speed_ratio"]),
                "core_rot_deg": float(cm["core_rot_deg"]),
                "ext_p_rms_mPa": float(cm["ext_p_rms"] * 1000.0),
            },
            "paper_em": {
                "core_grad_ratio": float(mp["core_grad_ratio"]),
                "core_vel_ratio": float(mp["core_vel_ratio"]),
                "core_rot_deg": float(mp["core_rot_deg"]),
                "ext_p_rms_mPa": float(mp["ext_p_rms"] * 1000.0),
                "paper_perf_error_pct": perr_p,
                "relative_perf_diff_pct": rerr_p,
                "obs_line_rms_mPa": obs_rms_p,
                "obs_line_max_mPa": obs_max_p,
                "rel_res": float(ep_res["rel_res"]),
            },
            "curr_em": {
                "core_grad_ratio": float(mc["core_grad_ratio"]),
                "core_vel_ratio": float(mc["core_vel_ratio"]),
                "core_rot_deg": float(mc["core_rot_deg"]),
                "ext_p_rms_mPa": float(mc["ext_p_rms"] * 1000.0),
                "paper_perf_error_pct": perr_c,
                "relative_perf_diff_pct": rerr_c,
                "obs_line_rms_mPa": obs_rms_c,
                "obs_line_max_mPa": obs_max_c,
                "rel_res": float(ec_res["rel_res"]),
            },
            "improvement_pct": {
                "paper_perf_err_reduction_pct": float((1.0 - perr_c / max(perr_p, 1e-9)) * 100.0),
                "ext_p_rms_reduction_pct": float((1.0 - mc["ext_p_rms"] / max(mp["ext_p_rms"], 1e-12)) * 100.0),
                "obs_line_rms_reduction_pct": float((1.0 - obs_rms_c / max(obs_rms_p, 1e-9)) * 100.0),
            },
            "obs_line": {
                "Lc": np.round(Lc[::2], 4).tolist(),
                "Pc": np.round(Pc[::2], 5).tolist(),
                "Pbg": np.round(Pbg[::2], 5).tolist(),
                "Le": np.round(Le_p, 4).tolist(),
                "Pe_paper": np.round(Pe_p, 5).tolist(),
                "Pe_curr": np.round(Pe_c, 5).tolist(),
            },
        }
        print(f"  {ckey:14s} | Cont(g={cm['core_grad_ratio']:.3f}, r={cm['core_rot_deg']:+5.1f}°) | "
              f"Paper EM(g={mp['core_grad_ratio']:.3f}, r={mp['core_rot_deg']:+5.1f}°, err={perr_p:5.2f}%, ext={mp['ext_p_rms']*1e3:5.2f}mPa, obs={obs_rms_p:5.2f}mPa) -> "
              f"Curr EM(g={mc['core_grad_ratio']:.3f}, r={mc['core_rot_deg']:+5.1f}°, err={perr_c:5.2f}%, ext={mc['ext_p_rms']*1e3:5.2f}mPa, obs={obs_rms_c:5.2f}mPa)",
              flush=True)

    return {
        "M_cell": M_cell,
        "elapsed_s": float(time.time() - t0_all),
        "fig3_unit_errors": fig3_summary,
        "fig4_unit_validation": fig4_summary,
        "figs5_7_all9_cases": cases_summary,
    }, npz_store
