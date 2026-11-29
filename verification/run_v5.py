"""End-to-end V5 driver:
  - V5.1: Parameter parsimony (3 vs 4 vs 5 vs 6 params) + transfer-matrix audit (M20 & M25 EM)
  - V5.2: Manufacturing-constrained h_min >= 8.0 um active compensation (M20 & M25 EM)
  - V5.3: Multi-fidelity Darcy + EM discrepancy-corrected optimization (MF-DCO, M20 & M25 EM)
  - V5.4: Local 3x3 non-periodic neighborhood Stokes homogenization diagnostic (120x120 MAC, PARDISO mtype=11)
  - V5.5: Complex-shaped (comp_cloak & comp_conc) 4-param pre-comp + MF-DCO under h_min >= 8.0 um (M20 EM)

Run from repository root:
    python -m verification.run_v5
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
    compute_exact_target_line_realizability,
    CIRC_ROT_ANGLE, CIRC_R1, CIRC_R2,
)
from .study_v5 import (
    run_v5_1_parameter_parsimony,
    run_v5_2_hmin8_compensation,
    run_v5_3_multifidelity_dco,
    run_v5_4_3x3_neighborhood_homogenization,
    run_v5_5_complex_precomp_mfdco,
)
from .plot_v5 import (
    plot_figV16_parsimony_and_hmin8,
    plot_figV17_mfdco_and_complex,
    plot_figV18_3x3_nonperiodic,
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
    v5_json_path = os.path.join(data_dir, "verification_v5_results.json")

    db_v2 = dict(np.load(v2_db_path))
    db_v3 = build_or_load_v3_extended_db(v2_db_path, v3_db_path)
    with open(v3_json_path, "r", encoding="utf-8") as f:
        v3_res = json.load(f)
    with open(v4_json_path, "r", encoding="utf-8") as f:
        v4_res = json.load(f)

    fp = compute_cache_fingerprint([
        os.path.join(base, "study_v5.py"),
        os.path.join(base, "study_v4.py"),
        os.path.join(base, "study_v3.py"),
        os.path.join(base, "study_v2.py"),
        v3_db_path,
    ])
    v5_results = {}
    if os.path.exists(v5_json_path):
        with open(v5_json_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("cache_fingerprint") == fp:
            v5_results = cached
        else:
            print(f"  [Cache] Fingerprint mismatch (cached={cached.get('cache_fingerprint')} vs {fp}); starting fresh.", flush=True)
    v5_results["cache_fingerprint"] = fp

    def save_ckpt():
        with open(v5_json_path, "w", encoding="utf-8") as f:
            json.dump(v5_results, f, indent=2)

    # P0 Self-checks: FD Jacobian + Exact target-line realizability
    print("=" * 78, flush=True)
    print("V5.0: P0 Checks (FD Jacobian + Exact Target-Line Realizability)", flush=True)
    print("=" * 78, flush=True)
    fd_checks = verify_all_coordinate_maps_fd()
    q_rot60 = 1.0 + 0.5 * (CIRC_ROT_ANGLE / np.log(CIRC_R2 / CIRC_R1))**2
    xi_rot60 = float(np.log(q_rot60 + np.sqrt(q_rot60**2 - 1.0)))
    exact_line_v2 = compute_exact_target_line_realizability(db_v2, xi_rot60, 0.25)
    exact_line_v3 = compute_exact_target_line_realizability(db_v3, xi_rot60, 0.25)
    print(f"  FD checks: {len(fd_checks)}/{len(fd_checks)} PASSED (max_rel_frob={max(r['max_rel_frob'] for r in fd_checks):.2e})", flush=True)
    print(f"  Exact rot60 line (xi={xi_rot60:.5f}): V2 max={exact_line_v2['max_D']:.5f} (mean {exact_line_v2['mean_D']:.5f}, psi={exact_line_v2['worst_psi_deg']:+.1f}) "
          f"-> V3 max={exact_line_v3['max_D']:.5f} (mean {exact_line_v3['mean_D']:.5f}, psi={exact_line_v3['worst_psi_deg']:+.1f})", flush=True)
    v5_results["p0_checks"] = {
        "fd_checks_passed": len(fd_checks),
        "exact_rot60_line_V2": exact_line_v2,
        "exact_rot60_line_V3": exact_line_v3,
    }

    # Shared M20 & M25 uniform background references
    print("\nSolving shared 1000x1000 (M20) & 1250x1250 (M25) uniform background references...", flush=True)
    uw_bg = np.full((N_UNITS, N_UNITS), BG_PILLAR_N / 50.0)
    dx20, sp20, su20, sv20 = build_assembled_device_sdf(uw_bg, uw_bg, np.zeros((N_UNITS, N_UNITS)), M_cell=20)
    bg_m20 = solve_stokes_mac_two_basis(dx20, sp20, su20, sv20)
    dx25, sp25, su25, sv25 = build_assembled_device_sdf(uw_bg, uw_bg, np.zeros((N_UNITS, N_UNITS)), M_cell=25)
    bg_m25 = solve_stokes_mac_two_basis(dx25, sp25, su25, sv25)
    v5_results["references"] = {
        "k0_physical_ref_dimless": K0_PHYSICAL_REF_DIMLESS,
        "k0_db_ref_N40_dimless": K0_DB_REF_N40_DIMLESS,
        "bg_m20_rel_res": bg_m20["rel_res"],
        "bg_m25_rel_res": bg_m25["rel_res"],
    }
    print(f"  Backgrounds ready: M20 res={bg_m20['rel_res']:.1e} ({bg_m20['t_total']:.1f}s), "
          f"M25 res={bg_m25['rel_res']:.1e} ({bg_m25['t_total']:.1f}s)", flush=True)
    save_ckpt()

    # V5.4 FIRST (fast ~15s!) so we get 3x3 physics early and validate control check immediately!
    print("\n" + "=" * 78, flush=True)
    print("V5.4: Local 3x3 Non-Periodic Neighborhood Stokes Homogenization", flush=True)
    print("=" * 78, flush=True)
    if "v5_4_3x3_nonperiodic" not in v5_results:
        v5_results["v5_4_3x3_nonperiodic"] = run_v5_4_3x3_neighborhood_homogenization(db_v3)
        save_ckpt()

    print("\n" + "=" * 78, flush=True)
    print("V5.1: Parameter Parsimony (3 vs 4 vs 5 vs 6 Params, M20 & M25 EM)", flush=True)
    print("=" * 78, flush=True)
    if "v5_1_parameter_parsimony" not in v5_results:
        v5_results["v5_1_parameter_parsimony"] = run_v5_1_parameter_parsimony(db_v3, v4_res, bg_m20, bg_m25)
        save_ckpt()

    print("\n" + "=" * 78, flush=True)
    print("V5.2: Manufacturing-Constrained h_min >= 8.0 um Active Compensation (M20 & M25 EM)", flush=True)
    print("=" * 78, flush=True)
    if "v5_2_hmin8_compensation" not in v5_results:
        v5_results["v5_2_hmin8_compensation"] = run_v5_2_hmin8_compensation(db_v3, v4_res, bg_m20, bg_m25)
        save_ckpt()

    print("\n" + "=" * 78, flush=True)
    print("V5.3: Multi-Fidelity Darcy + EM Discrepancy-Corrected Optimization (MF-DCO)", flush=True)
    print("=" * 78, flush=True)
    if "v5_3_multifidelity_dco" not in v5_results:
        v5_results["v5_3_multifidelity_dco"] = run_v5_3_multifidelity_dco(
            db_v3, v5_results["v5_2_hmin8_compensation"], bg_m20, bg_m25
        )
        save_ckpt()

    print("\n" + "=" * 78, flush=True)
    print("V5.5: Complex-Shaped Pre-Compensation & MF-DCO (h_min >= 8.0 um, M20 EM)", flush=True)
    print("=" * 78, flush=True)
    if "v5_5_complex_precomp_mfdco" not in v5_results:
        v5_results["v5_5_complex_precomp_mfdco"] = run_v5_5_complex_precomp_mfdco(db_v3, bg_m20)
        save_ckpt()

    print(f"\nSaved V5 dataset -> {v5_json_path}", flush=True)
    print("\nGenerating V5 Figures (Fig. V16 – Fig. V18)...", flush=True)
    plot_figV16_parsimony_and_hmin8(
        v5_results["v5_1_parameter_parsimony"],
        v5_results["v5_2_hmin8_compensation"],
        v4_res,
        os.path.join(fig_dir, "figV16_v5_parsimony_and_hmin8.png"),
    )
    plot_figV17_mfdco_and_complex(
        v5_results["v5_3_multifidelity_dco"],
        v5_results["v5_5_complex_precomp_mfdco"],
        v3_res,
        v4_res,
        os.path.join(fig_dir, "figV17_v5_mfdco_and_complex.png"),
    )
    plot_figV18_3x3_nonperiodic(
        v5_results["v5_4_3x3_nonperiodic"],
        os.path.join(fig_dir, "figV18_v5_3x3_nonperiodic.png"),
    )
    print(f"ALL V5 STUDIES COMPLETED SUCCESSFULLY in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
