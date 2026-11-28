"""Master V2 verification driver executing P0-2, P1-1, P1-2, P2-1, P2-2, and P2-3
without overwriting V1 baseline archives.

Usage:
    python -m verification.run_v2
"""

import json
import os
import time
import numpy as np

from reproduction.homogenization import build_or_load_database
from .study_theory import verify_8_2_and_8_3_cloak_singularity_and_db_audit
from .study_microscale import build_or_load_3d_full_tensor_db
from .study_v2 import (
    run_v2_1_solver_and_spd_audit,
    run_v2_2_four_way_ablation,
    run_v2_3_multifidelity_candidates,
    run_v2_4_directional_envelope,
    run_v2_5_and_v2_6_full_1000x1000_em_benchmark,
)
from .plot_v2 import (
    plot_figV7_ablation_and_envelope,
    plot_figV8_three_gen_1000x1000_em,
    plot_figV9_convergence_and_pareto,
)


def main():
    t0 = time.time()
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(pkg_dir)
    data_dir = os.path.join(pkg_dir, "data")
    fig_dir = os.path.join(pkg_dir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    db_2d = build_or_load_database(os.path.join(root_dir, "reproduction", "data", "stokes_database_50x50.npz"))
    db_3p = build_or_load_3d_full_tensor_db(os.path.join(data_dir, "stokes_full_tensor_3d_N40.npz"), N_cell=40)

    print("=" * 78, flush=True)
    print("V2-1 (P0-2): Cross-Backend PARDISO(mtype=11) vs SciPy + Empirical Order + SPD", flush=True)
    print("=" * 78, flush=True)
    res_v2_1 = run_v2_1_solver_and_spd_audit()
    pv = res_v2_1["pillar_convergence_v2"]
    cb = res_v2_1["same_matrix_N100_cross_backend"]
    print(f"  Same-matrix N=100: PARDISO(mtype=11)={cb['pardiso_mtype11_m2']:.6e} vs SciPy={cb['scipy_spsolve_m2']:.6e} "
          f"(rel_diff={cb['rel_diff']:.2e}, res={cb['pardiso_rel_res']:.2e})", flush=True)
    print(f"  Empirical orders: cutcell p={pv['observed_order_cutcell']:.2f} (extrap={pv['extrapolated_cutcell_m2']:.5e} m^2), "
          f"staircase p={pv['observed_order_staircase']:.2f} (extrap={pv['extrapolated_staircase_m2']:.5e} m^2)", flush=True)
    print(f"  SPD cancellation-free max error vs eigvalsh (500 tests up to 1e6 aniso): {res_v2_1['spd_stability_vs_eigvalsh']['max_abs_err']:.2e}", flush=True)

    print("\n" + "=" * 78, flush=True)
    print("V2-1b (8.2): Apples-to-Apples 3-Family Cloak Pareto (Linear / Exp / Power-Law)", flush=True)
    print("=" * 78, flush=True)
    res_8_2_v2 = verify_8_2_and_8_3_cloak_singularity_and_db_audit(db_2d)
    for dev in ("circ_cloak", "comp_cloak"):
        for eta_t in (0.367879, 0.135335, 0.10):
            row_s = [r for r in res_8_2_v2["sweep_8_2"][dev] if abs(r["target_core_ratio"] - eta_t) < 1e-3]
            vals = {r["type"]: r["lam1_max"] for r in row_s}
            print(f"  {dev:10s} eta={eta_t:.4f}: RegLin={vals['regularized_linear']:6.3f}, Exp={vals['exponential']:5.3f}, PowerLaw={vals['power_law']:5.3f}", flush=True)

    print("\n" + "=" * 78, flush=True)
    print("V2-2 (P1-1): Strictly Controlled 4-Way Ablation (A/B/C/D on Identical 8860 Pool)", flush=True)
    print("=" * 78, flush=True)
    res_v2_2 = run_v2_2_four_way_ablation(db_3p)
    for dev, d in res_v2_2.items():
        print(f"  {dev:10s} | local_SPD [A={d['A_approx_frob']['avg_true_d_spd']:.3f}, B={d['B_approx_spd']['avg_true_d_spd']:.3f}, "
              f"C={d['C_true_frob']['avg_true_d_spd']:.3f}, D={d['D_true_spd']['avg_true_d_spd']:.3f}] | "
              f"ext_mPa [A={d['A_approx_frob']['macro_ext_p_rms_mPa']:.2f}, B={d['B_approx_spd']['macro_ext_p_rms_mPa']:.2f}, "
              f"C={d['C_true_frob']['macro_ext_p_rms_mPa']:.2f}, D={d['D_true_spd']['macro_ext_p_rms_mPa']:.2f}]", flush=True)

    print("\n" + "=" * 78, flush=True)
    print("V2-4 (P2-1): Direction-Dependent Realizable Anisotropy Envelope xi_max(psi)", flush=True)
    print("=" * 78, flush=True)
    res_v2_4 = run_v2_4_directional_envelope(db_3p, eps_m=0.15)
    print(f"  Strict envelope (|m|<=0.15): xi_max(0 deg)={res_v2_4['xi_max_at_0deg']:.3f} (aniso={np.exp(2*res_v2_4['xi_max_at_0deg']):.1f}) "
          f"vs xi_max(45 deg)={res_v2_4['xi_max_at_45deg']:.3f} (aniso={np.exp(2*res_v2_4['xi_max_at_45deg']):.1f})", flush=True)
    for k, dm in res_v2_4["demands"].items():
        print(f"  {k:20s}: xi_max={dm['xi_max']:.3f} (lam_max={dm['lam_max']:.2f}), frac_exceed_strict_env={100*dm['frac_exceed_strict_env']:5.1f}%", flush=True)

    print("\n" + "=" * 78, flush=True)
    print("V2-5 & V2-6 (P2-2 & P2-3): 3-Generation 1000x1000 Continuous Omnidirectional EM", flush=True)
    print("=" * 78, flush=True)
    res_v2_5_6, gen3_designs = run_v2_5_and_v2_6_full_1000x1000_em_benchmark(db_2d, db_3p, M_cell=20)

    print("\n" + "=" * 78, flush=True)
    print("V2-3 (P1-2): Multi-Fidelity Re-Evaluation (N=40 -> 100 -> 150) of Top Used Units", flush=True)
    print("=" * 78, flush=True)
    res_v2_3 = run_v2_3_multifidelity_candidates(db_3p, gen3_designs)
    for r in res_v2_3:
        r40, r100, r150 = r["resolutions"]["40"], r["resolutions"]["100"], r["resolutions"]["150"]
        print(f"  ({r['w']:.2f},{r['h']:.2f}) {r['theta_deg']:4.1f} deg (used {r['usage_count']:3d}x): "
              f"aniso [40={r40['aniso']:.2f}, 100={r100['aniso']:.2f}, 150={r150['aniso']:.2f}], "
              f"d_SPD(40,150)={r['d_spd_40_vs_150']:.4f}, d_psi={r['psi_err_40_vs_150_deg']:+.2f} deg", flush=True)

    v2_out = {
        "v2_1_solver_and_spd_audit": res_v2_1,
        "v2_1b_cloak_three_family_pareto": res_8_2_v2,
        "v2_2_four_way_ablation": res_v2_2,
        "v2_3_multifidelity_top_units": res_v2_3,
        "v2_4_directional_envelope": res_v2_4,
        "v2_5_6_three_gen_1000x1000_omni_em": res_v2_5_6,
    }
    out_json = os.path.join(data_dir, "verification_v2_results.json")
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(v2_out, f, indent=2)
    print(f"\nSaved V2 dataset -> {out_json}", flush=True)

    print("\nGenerating V2 Figures (Fig. V7 – Fig. V9)...", flush=True)
    plot_figV7_ablation_and_envelope(res_v2_2, res_v2_4, os.path.join(fig_dir, "figV7_v2_ablation_and_envelope.png"))
    plot_figV8_three_gen_1000x1000_em(res_v2_5_6, os.path.join(fig_dir, "figV8_v2_three_gen_1000x1000_em.png"))
    plot_figV9_convergence_and_pareto(res_v2_1, res_v2_3, res_8_2_v2, os.path.join(fig_dir, "figV9_v2_convergence_and_pareto.png"))
    print(f"ALL V2 STUDIES COMPLETED SUCCESSFULLY in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
