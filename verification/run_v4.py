"""End-to-end V4 driver: P0 FD Jacobian verification + V3.5 harmonic rotator repair
+ V4.1 Boundary-Aware Radial Maps (M20/M25 EM) + V4.2 h_min Manufacturability (M20/M25 EM)
+ V4.3 Realizability Map, 4-Way DB Ablation, Fixed-300 Sampling Convergence, & Active Compensation.

Run from repository root:
    python -m verification.run_v4
"""

import os
import json
import time
import numpy as np

from reproduction.geometry import N_UNITS, BG_PILLAR_N
from reproduction.em_solver import build_assembled_device_sdf
from .study_v2 import solve_stokes_mac_two_basis
from .study_v3 import build_or_load_v3_extended_db
from .study_v4 import (
    K0_PHYSICAL_REF_DIMLESS,
    K0_DB_REF_N40_DIMLESS,
    compute_cache_fingerprint,
    verify_all_coordinate_maps_fd,
    run_v4_0_repaired_harmonic4_rotator,
    run_v4_1_boundary_aware_radial,
    run_v4_2_hmin_manufacturability,
    compute_realizability_error_map,
    run_4way_db_ablation,
    run_fixed300_spatial_sampling_convergence,
    run_v4_3_macro_feedback_compensation,
)
from .plot_v3 import plot_figV12_tau_and_harmonic4
from .plot_v4 import (
    plot_figV13_realizability_ablation_hmin,
    plot_figV14_boundary_aware_and_em,
    plot_figV15_repaired_harmonic4_complex_comp,
)


def main():
    t0 = time.time()
    base = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base, "data")
    fig_dir = os.path.join(base, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    v2_db_path = os.path.join(data_dir, "stokes_full_tensor_3d_N40.npz")
    v3_db_path = os.path.join(data_dir, "stokes_full_tensor_v3_extended_N40.npz")
    v3_json_path = os.path.join(data_dir, "verification_v3_results.json")
    v4_json_path = os.path.join(data_dir, "verification_v4_results.json")

    db_v2 = dict(np.load(v2_db_path))
    db_v3 = build_or_load_v3_extended_db(v2_db_path, v3_db_path)
    with open(v3_json_path, "r", encoding="utf-8") as f:
        v3_res = json.load(f)

    fp = compute_cache_fingerprint([
        os.path.join(base, "study_v4.py"),
        os.path.join(base, "study_v3.py"),
        os.path.join(base, "study_v2.py"),
        v3_db_path,
    ])
    v4_results = {}
    if os.path.exists(v4_json_path):
        with open(v4_json_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("cache_fingerprint") == fp:
            v4_results = cached
        else:
            print(f"  [Cache] Fingerprint mismatch (cached={cached.get('cache_fingerprint')} vs current={fp}); recomputing fresh.", flush=True)
    v4_results["cache_fingerprint"] = fp

    def save_ckpt():
        with open(v4_json_path, "w", encoding="utf-8") as f:
            json.dump(v4_results, f, indent=2)

    # ------------------------------------------------------------------
    # V4.0a: Cartesian Finite-Difference Inverse-Jacobian Self-Test
    # ------------------------------------------------------------------
    print("=" * 78, flush=True)
    print("V4.0a: Cartesian Finite-Difference Inverse-Jacobian Verification (All Maps)", flush=True)
    print("=" * 78, flush=True)
    fd_checks = verify_all_coordinate_maps_fd()
    for r in fd_checks:
        print(f"  PASS {r['map']:54s} | rel_frob={r['max_rel_frob']:.2e}, spd={r['max_spd_err']:.2e}", flush=True)
    v4_results["v4_0_fd_jacobian_checks"] = fd_checks

    # Solve shared M20 (1000x1000) & M25 (1250x1250) uniform background references ONCE!
    print("\nSolving shared 1000x1000 (M20) & 1250x1250 (M25) uniform background references...", flush=True)
    uw_bg = np.full((N_UNITS, N_UNITS), BG_PILLAR_N / 50.0)
    dx20, sp20, su20, sv20 = build_assembled_device_sdf(uw_bg, uw_bg, np.zeros((N_UNITS, N_UNITS)), M_cell=20)
    bg_m20 = solve_stokes_mac_two_basis(dx20, sp20, su20, sv20)
    dx25, sp25, su25, sv25 = build_assembled_device_sdf(uw_bg, uw_bg, np.zeros((N_UNITS, N_UNITS)), M_cell=25)
    bg_m25 = solve_stokes_mac_two_basis(dx25, sp25, su25, sv25)
    print(f"  Background refs ready: M20 res={bg_m20['rel_res']:.1e} ({bg_m20['t_total']:.1f}s), "
          f"M25 res={bg_m25['rel_res']:.1e} ({bg_m25['t_total']:.1f}s)", flush=True)
    v4_results["references"] = {
        "k0_physical_ref_dimless": K0_PHYSICAL_REF_DIMLESS,
        "k0_db_ref_N40_dimless": K0_DB_REF_N40_DIMLESS,
        "bg_m20_rel_res": bg_m20["rel_res"],
        "bg_m25_rel_res": bg_m25["rel_res"],
    }
    save_ckpt()

    # ------------------------------------------------------------------
    # V4.0b: Repaired V3.5 4th-Harmonic Circular Rotator (Darcy + M20/M25 EM)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print("V4.0b: Repaired 4th-Harmonic Circular Rotator (Darcy + M20/M25 EM)", flush=True)
    print("=" * 78, flush=True)
    if "v4_0_repaired_harmonic4_rotator" not in v4_results:
        res_v4_0 = run_v4_0_repaired_harmonic4_rotator(db_v3, bg_m20, bg_m25)
        v4_results["v4_0_repaired_harmonic4_rotator"] = res_v4_0
        save_ckpt()
    else:
        res_v4_0 = v4_results["v4_0_repaired_harmonic4_rotator"]
        print("  Loaded cached V4.0b repaired harmonic4 rotator.", flush=True)

    # Patch V3.5 JSON circ_rot cleanly (preserving pre-fix record as archive!) and re-render Fig. V12
    h4_v3 = v3_res["v3_5_harmonic4_codesign"]
    if "circ_rot_pre_fix_sign_bug_archive" not in h4_v3:
        h4_v3["circ_rot_pre_fix_sign_bug_archive"] = {
            "note": "Original V3.5 run had radial derivative sign bug (-beta instead of +beta) in harmonic4_circular_rotator_field; archived for audit transparency and replaced by repaired run.",
            "darcy_sweep": h4_v3["darcy_sweeps"]["circ_rot"],
            "em_1000x1000_check": h4_v3["em_1000x1000_check"]["circ_rot"],
        }
    h4_v3["darcy_sweeps"]["circ_rot"] = res_v4_0["darcy_sweep"]
    b_best_tag = f"beta_{res_v4_0['best_beta_darcy']:+.1f}"
    best_em20 = dict(res_v4_0["em_m20"][b_best_tag])
    best_em20["beta_tested"] = res_v4_0["best_beta_darcy"]
    best_em20["beta_darcy_best"] = res_v4_0["best_beta_darcy"]
    h4_v3["em_1000x1000_check"]["circ_rot"] = best_em20
    with open(v3_json_path, "w", encoding="utf-8") as f:
        json.dump(v3_res, f, indent=2)
    plot_figV12_tau_and_harmonic4(
        v3_res["v3_4_tau_pareto"],
        h4_v3,
        os.path.join(fig_dir, "figV12_v3_tau_and_harmonic4.png"),
    )
    print("  Updated V3.5 repaired circ_rot archive & re-rendered figV12_v3_tau_and_harmonic4.png.", flush=True)

    # ------------------------------------------------------------------
    # V4.1: Boundary-Aware 3-Parameter Radial Maps (A, B, C) + M20/M25 EM
    # ------------------------------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print("V4.1: Boundary-Aware Radial Maps (A, B, C) + Full M20 & M25 EM", flush=True)
    print("=" * 78, flush=True)
    if "v4_1_boundary_aware_radial" not in v4_results:
        res_v4_1 = run_v4_1_boundary_aware_radial(db_v3, bg_m20, bg_m25)
        v4_results["v4_1_boundary_aware_radial"] = res_v4_1
        save_ckpt()
    else:
        res_v4_1 = v4_results["v4_1_boundary_aware_radial"]
        print("  Loaded cached V4.1 boundary-aware radial results.", flush=True)

    # ------------------------------------------------------------------
    # V4.2: Manufacturability Trade-off (Minimum Pillar Width h_min)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print("V4.2: Manufacturability Trade-off (Minimum Pillar Width h_min in M20/M25 EM)", flush=True)
    print("=" * 78, flush=True)
    if "v4_2_hmin_manufacturability" not in v4_results:
        res_v4_2 = run_v4_2_hmin_manufacturability(db_v3, bg_m20, bg_m25)
        v4_results["v4_2_hmin_manufacturability"] = res_v4_2
        save_ckpt()
    else:
        res_v4_2 = v4_results["v4_2_hmin_manufacturability"]
        print("  Loaded cached V4.2 h_min manufacturability results.", flush=True)

    # ------------------------------------------------------------------
    # V4.3: Realizability Map D(xi,psi), 4-Way DB Ablation, Fixed-300 Conv & Active Comp
    # ------------------------------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print("V4.3: Realizability Map D(xi,psi), 4-Way DB Ablation, Sampling Conv & Active Comp", flush=True)
    print("=" * 78, flush=True)
    if "v4_3_realizability_maps" not in v4_results:
        rmap_v2 = compute_realizability_error_map(db_v2)
        rmap_v3 = compute_realizability_error_map(db_v3)
        print(f"  [V4.3 Realizability Map] 60-deg rotator (xi=1.284) max D(xi,psi): V2={rmap_v2['max_D_along_rot60_xi1p284']:.4f} -> V3={rmap_v3['max_D_along_rot60_xi1p284']:.4f} "
              f"(mean {rmap_v2['mean_D_along_rot60_xi1p284']:.4f} -> {rmap_v3['mean_D_along_rot60_xi1p284']:.4f})", flush=True)
        v4_results["v4_3_realizability_maps"] = {"V2": rmap_v2, "V3": rmap_v3}
        save_ckpt()
    if "v4_3_db_ablation_4way" not in v4_results:
        v4_results["v4_3_db_ablation_4way"] = run_4way_db_ablation(db_v3)
        save_ckpt()
    if "v4_3_fixed300_sampling_convergence" not in v4_results:
        v4_results["v4_3_fixed300_sampling_convergence"] = run_fixed300_spatial_sampling_convergence()
        save_ckpt()
    if "v4_3_macro_feedback_compensation" not in v4_results:
        best_ab_map = {d: (res_v4_1["ab_sweeps"][d]["best_combined"]["A"],
                           res_v4_1["ab_sweeps"][d]["best_combined"]["B"]) for d in ("circ_cloak", "circ_conc")}
        v4_results["v4_3_macro_feedback_compensation"] = run_v4_3_macro_feedback_compensation(db_v3, bg_m20, bg_m25, best_ab_map)
        save_ckpt()

    print(f"\nSaved V4 dataset -> {v4_json_path}", flush=True)

    print("\nGenerating V4 Figures (Fig. V13 – Fig. V15)...", flush=True)
    plot_figV13_realizability_ablation_hmin(
        v4_results, v3_res, os.path.join(fig_dir, "figV13_v4_realizability_and_hmin.png"))
    plot_figV14_boundary_aware_and_em(
        v4_results, v3_res, os.path.join(fig_dir, "figV14_v4_boundary_aware_maps.png"))
    plot_figV15_repaired_harmonic4_complex_comp(
        v4_results, v3_res, os.path.join(fig_dir, "figV15_v4_repaired_harmonic4_and_comp.png"))

    print(f"ALL V4 STUDIES COMPLETED SUCCESSFULLY in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
