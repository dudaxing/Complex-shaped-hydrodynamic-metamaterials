"""Reviewer-Defense Verification Suite for Nature Communications Submission:

  - Experiment R1 (M25 High-Resolution Mesh Convergence):
      Evaluates ALL 6 final unified strict >=8.0 um designs (circ_cloak, circ_conc,
      circ_rot, comp_cloak, comp_conc, comp_rot) at M_cell = 25 (1250x1250 grid,
      ~3.1M-3.4M DOFs, PARDISO mtype=-2, rel_res <= 1e-8) under exact 2-basis
      continuous omnidirectional cut-cell Stokes EM, quantifying M20 -> M25 drift.

  - Experiment R2 (Isotropic Photolithography / DRIE Etching Tolerance Audit):
      Perturbs every solid pillar wall across ALL 6 final designs via exact analytical
      Euclidean SDF wall offset:
          sdf_perturbed = sdf + delta_mm
      where delta > 0 models isotropic over-etch (pillar wall recedes by delta, pillar
      width shrinks by 2*delta, fluid channel widens by 2*delta) and delta < 0 models
      isotropic under-etch (pillar wall grows by |delta|, channel narrows by 2*|delta|).
      Applies uniform wafer-level bias to both shell and background pillars:
        - delta in {-0.5, +0.5} um across ALL 6 final devices
        - delta in {-1.0, +1.0} um stress test on the 2 tightest devices (comp_cloak, circ_rot).
"""

import os
import json
import time
import numpy as np

from reproduction.geometry import N_UNITS, unit_centroids_mm, device_region_masks
from .study_theory import minimum_distortion_tensor_field
from .study_v2 import solve_stokes_mac_two_basis, evaluate_continuous_omnidirectional
from .study_v6_tomas_micro import BG_PILLAR_W
from .study_v6_tomas_macro import (
    design_tomas_clearance_safe,
    build_assembled_tomas_sdf,
)
from .study_ellipse_reachability import ALL_SIX_DEVICES
from .study_capstone_paper_vs_current import (
    build_unified_current_strict8_db,
    _make_codesign_kfunc,
    _target_specs,
)


def reconstruct_all6_final_designs(data_dir):
    """Deterministically reconstruct ALL 6 final unified strict >=8.0 um designs
    from cached capstone_paper_vs_current_results.json (exact geometry parity)."""
    cap_path = os.path.join(data_dir, "capstone_paper_vs_current_results.json")
    cap = json.load(open(cap_path, encoding="utf-8"))
    db_unified = build_unified_current_strict8_db(data_dir)

    designs = {}
    for dk in ALL_SIX_DEVICES:
        cd_params = cap["devices"][dk]["Current_Full_CoDesign"].get("codesign_params", [])
        if cd_params:
            kfn = _make_codesign_kfunc(dk, cd_params)
        else:
            kfn = lambda X, Y, _dk=dk: minimum_distortion_tensor_field(X, Y, _dk)
        designs[dk] = design_tomas_clearance_safe(dk, kfn, db_unified, enforce_gmin_um=8.15)
    return designs, cap


def _extract_metrics(res, bg_res, device_key, XC, YC, solve_s):
    ev = evaluate_continuous_omnidirectional(res, bg_res, device_key)
    core_m, _, _ = device_region_masks(XC, YC, device_key)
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
    ev["ndof"] = int(res["ndof"])
    ev["rel_res"] = float(res["rel_res"])
    ev["solve_time_s"] = float(solve_s)
    # Trim verbose 72-angle curves to keep JSON compact (already archived in capstone JSON)
    ev.pop("angles_deg", None)
    ev.pop("E_out_curve", None)
    return ev


def run_r1_m25_grid_convergence(designs, cap_json):
    """Experiment R1: Solve ALL 6 final devices at M_cell=25 (1250x1250, ~3.1M-3.4M DOFs)."""
    print("\n=== EXPERIMENT R1: M25 (1250x1250) Grid-Convergence Verification (All 6 Final Devices) ===", flush=True)
    XC, YC = unit_centroids_mm()

    bg_sid = np.zeros((N_UNITS, N_UNITS), dtype=np.int32)
    bg_prm = np.zeros((N_UNITS, N_UNITS, 9), dtype=float)
    bg_prm[:, :, 0] = BG_PILLAR_W; bg_prm[:, :, 1] = BG_PILLAR_W
    t0 = time.time()
    dx_bg, sp_bg, su_bg, sv_bg = build_assembled_tomas_sdf(bg_sid, bg_prm, M_cell=25)
    bg_res = solve_stokes_mac_two_basis(dx_bg, sp_bg, su_bg, sv_bg)
    print(f"  [R1] M25 Background done in {time.time()-t0:.1f}s (ndof={bg_res['ndof']}, res={bg_res['rel_res']:.2e})", flush=True)

    out = {
        "M_cell": 25,
        "grid_size": int(N_UNITS * 25),
        "bg_ndof": int(bg_res["ndof"]),
        "bg_rel_res": float(bg_res["rel_res"]),
        "devices": {},
    }

    for dk in ALL_SIX_DEVICES:
        des = designs[dk]
        t_s = time.time()
        dx, sp_, su_, sv_ = build_assembled_tomas_sdf(des["unit_shape_id"], des["unit_params"], M_cell=25)
        res = solve_stokes_mac_two_basis(dx, sp_, su_, sv_)
        ev25 = _extract_metrics(res, bg_res, dk, XC, YC, time.time() - t_s)
        ev20 = cap_json["devices"][dk]["Current_Full_CoDesign"]

        drift = {
            "dL_abs": float(ev25["L_comb"] - ev20["L_comb"]),
            "dE_abs": float(ev25["E_worst"] - ev20["E_worst"]),
            "dJ_abs": float(ev25["J_core_spectral"] - ev20["J_core_spectral"]),
            "dgain_abs": float(ev25["polar_iso_gain"] - ev20["polar_iso_gain"]),
            "drot_deg": float(ev25["polar_rot_deg"] - ev20["polar_rot_deg"]),
            "dEp_mPa": float(ev25["Ep_worst_mPa"] - ev20["Ep_worst_mPa"]),
            "dCV_abs": float(ev25["core_vel_cv"] - ev20["core_vel_cv"]),
        }
        out["devices"][dk] = {
            "M20_ref": {
                "E_worst": ev20["E_worst"], "J_core_spectral": ev20["J_core_spectral"],
                "L_comb": ev20["L_comb"], "Ep_worst_mPa": ev20["Ep_worst_mPa"],
                "polar_iso_gain": ev20["polar_iso_gain"], "polar_rot_deg": ev20["polar_rot_deg"],
                "core_vel_cv": ev20["core_vel_cv"], "gain_rel_err_pct": ev20["gain_rel_err_pct"],
                "rot_abs_err_deg": ev20["rot_abs_err_deg"], "h_eff_min_um": ev20["h_eff_min_um"],
                "min_clearance_um": ev20["min_clearance_um"],
            },
            "M25": ev25,
            "drift_M20_to_M25": drift,
        }
        print(f"  [R1] {dk:10s} ({ev25['solve_time_s']:5.1f}s, ndof={ev25['ndof']}, res={ev25['rel_res']:.1e}): "
              f"L {ev20['L_comb']:.4f}->{ev25['L_comb']:.4f} ({drift['dL_abs']:+.4f}) | "
              f"E {ev20['E_worst']:.4f}->{ev25['E_worst']:.4f} | "
              f"gain {ev20['polar_iso_gain']:.4f}->{ev25['polar_iso_gain']:.4f} | "
              f"rot {ev20['polar_rot_deg']:+.2f}°->{ev25['polar_rot_deg']:+.2f}°", flush=True)
    return out


def run_r2_fabrication_tolerance(designs, cap_json):
    """Experiment R2: Exact analytical Euclidean SDF isotropic etching/deposition tolerance sweep
    at delta in {-0.5, +0.5} um across ALL 6 final devices + {-1.0, +1.0} um stress test on
    comp_cloak and circ_rot (wafer-wide uniform bias applied to both shell & background)."""
    print("\n=== EXPERIMENT R2: Exact SDF Isotropic Fabrication Tolerance Audit (±0.5 um all 6; ±1.0 um stress) ===", flush=True)
    XC, YC = unit_centroids_mm()

    # Pre-solve M20 uniform background at delta = 0, -0.5, +0.5, -1.0, +1.0 um
    bg_sid = np.zeros((N_UNITS, N_UNITS), dtype=np.int32)
    bg_prm = np.zeros((N_UNITS, N_UNITS, 9), dtype=float)
    bg_prm[:, :, 0] = BG_PILLAR_W; bg_prm[:, :, 1] = BG_PILLAR_W
    dx_bg, sp_bg0, su_bg0, sv_bg0 = build_assembled_tomas_sdf(bg_sid, bg_prm, M_cell=20)

    deltas_all = [-1.0, -0.5, 0.0, 0.5, 1.0]
    bg_by_delta = {}
    bg_k0_ratio = {}
    u0_nom = None
    for d_um in deltas_all:
        d_mm = d_um * 1e-3
        r_bg = solve_stokes_mac_two_basis(dx_bg, sp_bg0 + d_mm, su_bg0 + d_mm, sv_bg0 + d_mm)
        bg_by_delta[d_um] = r_bg
        u_mean = float(np.mean(np.hypot(r_bg["ux_x"], r_bg["uy_x"])))
        if d_um == 0.0:
            u0_nom = u_mean
        bg_k0_ratio[str(d_um)] = u_mean
    for d_um in deltas_all:
        bg_k0_ratio[str(d_um)] = float(bg_k0_ratio[str(d_um)] / u0_nom)
    print(f"  [R2] Wafer-level background K0(delta)/K0(0): { {k: round(v, 3) for k, v in bg_k0_ratio.items()} }", flush=True)

    devices_out = {}
    for dk in ALL_SIX_DEVICES:
        des = designs[dk]
        ev0 = cap_json["devices"][dk]["Current_Full_CoDesign"]
        dx, sp0, su0, sv0 = build_assembled_tomas_sdf(des["unit_shape_id"], des["unit_params"], M_cell=20)

        dev_deltas = [-1.0, -0.5, 0.5, 1.0] if dk in ("comp_cloak", "circ_rot") else [-0.5, 0.5]
        rows = {
            "0.0": {
                "delta_um": 0.0,
                "E_worst": ev0["E_worst"], "J_core_spectral": ev0["J_core_spectral"],
                "L_comb": ev0["L_comb"], "Ep_worst_mPa": ev0["Ep_worst_mPa"],
                "polar_iso_gain": ev0["polar_iso_gain"], "polar_rot_deg": ev0["polar_rot_deg"],
                "core_vel_cv": ev0["core_vel_cv"], "gain_rel_err_pct": ev0["gain_rel_err_pct"],
                "rot_abs_err_deg": ev0["rot_abs_err_deg"], "parasitic_aniso_pct": ev0["parasitic_aniso_pct"],
                "eff_h_min_um": float(ev0["h_eff_min_um"]),
                "eff_g_min_um": float(ev0["min_clearance_um"]),
                "rel_res": ev0["rel_res"],
            }
        }
        for d_um in dev_deltas:
            d_mm = d_um * 1e-3
            t_s = time.time()
            res = solve_stokes_mac_two_basis(dx, sp0 + d_mm, su0 + d_mm, sv0 + d_mm)
            ev = _extract_metrics(res, bg_by_delta[d_um], dk, XC, YC, time.time() - t_s)
            # Physical pillar width shifts by -2*delta_um; fluid channel shifts by +2*delta_um
            ev["delta_um"] = float(d_um)
            ev["eff_h_min_um"] = float(ev0["h_eff_min_um"] - 2.0 * d_um)
            ev["eff_g_min_um"] = float(ev0["min_clearance_um"] + 2.0 * d_um)
            ev["dL_vs_nom"] = float(ev["L_comb"] - ev0["L_comb"])
            ev["dgain_vs_nom"] = float(ev["polar_iso_gain"] - ev0["polar_iso_gain"])
            ev["drot_vs_nom_deg"] = float(ev["polar_rot_deg"] - ev0["polar_rot_deg"])
            ev["still_beats_paper_L_pct"] = float((1.0 - ev["L_comb"] / cap_json["devices"][dk]["Paper_Original"]["L_comb"]) * 100.0)
            rows[f"{d_um:+.1f}"] = ev
            print(f"  [R2] {dk:10s} delta={d_um:+4.1f} um (h={ev['eff_h_min_um']:.1f}, g={ev['eff_g_min_um']:.1f} um): "
                  f"E={ev['E_worst']:.4f}, J={ev['J_core_spectral']:.4f}, L={ev['L_comb']:.4f} "
                  f"(ΔL={ev['dL_vs_nom']:+.4f}, vs Paper -{ev['still_beats_paper_L_pct']:.1f}%), "
                  f"gain={ev['polar_iso_gain']:.4f}, rot={ev['polar_rot_deg']:+.2f}°", flush=True)

        # Compact +-0.5 um stability summary
        L_m05 = rows["-0.5"]["L_comb"]; L_p05 = rows["+0.5"]["L_comb"]
        devices_out[dk] = {
            "paper_L_ref": float(cap_json["devices"][dk]["Paper_Original"]["L_comb"]),
            "worst_L_within_pm0p5": float(max(ev0["L_comb"], L_m05, L_p05)),
            "max_dL_within_pm0p5": float(max(abs(L_m05 - ev0["L_comb"]), abs(L_p05 - ev0["L_comb"]))),
            "worst_beats_paper_pct_pm0p5": float((1.0 - max(L_m05, L_p05) / cap_json["devices"][dk]["Paper_Original"]["L_comb"]) * 100.0),
            "perturbations": rows,
        }

    return {
        "M_cell": 20,
        "wafer_bg_K0_ratio": bg_k0_ratio,
        "devices": devices_out,
    }


def run_all_reviewer_defense(data_dir):
    t0 = time.time()
    designs, cap_json = reconstruct_all6_final_designs(data_dir)
    r1 = run_r1_m25_grid_convergence(designs, cap_json)
    r2 = run_r2_fabrication_tolerance(designs, cap_json)
    return {
        "elapsed_total_s": float(time.time() - t0),
        "r1_m25_grid_convergence": r1,
        "r2_fabrication_tolerance": r2,
    }
