"""Master driver for the 10-point critical verification & research suite (Sections 8.1-8.10).

Usage:
    python -m verification.run_verification
"""

import json
import os
import time
import numpy as np

from reproduction.homogenization import build_or_load_database
from .study_theory import (
    verify_8_1_concentrator_eq5,
    verify_8_2_and_8_3_cloak_singularity_and_db_audit,
    verify_8_7_complex_rotator_geometry,
)
from .study_microscale import (
    verify_8_4_and_8_5_dimensional_and_pillar,
    verify_8_6_rotation_coupling,
    build_or_load_3d_full_tensor_db,
    verify_8_8_retrieval_metrics,
)
from .study_macro import (
    verify_8_9_multimetric_and_brinkman,
    verify_8_6_end_to_end_em_upgrade,
    verify_8_10_omnidirectional,
)
from .plot_verification import (
    plot_figV1_theory,
    plot_figV2_scale_and_pillar,
    plot_figV3_lattice_and_metrics,
    plot_figV4_rotator_geometry,
    plot_figV5_multimetric_and_upgrade,
    plot_figV6_omnidirectional,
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

    print("=" * 76, flush=True)
    print("PART 1 (8.1): Concentrator Eq. (5) Typo & Boundary Verification", flush=True)
    print("=" * 76, flush=True)
    res_8_1 = verify_8_1_concentrator_eq5()
    for k, v in res_8_1.items():
        print(f"  {k:8s}: paper Eq.(5) err at R3={v['paper_eq5_at_R3_max_err_mm']:.4f} mm, R2={v['paper_eq5_at_R2_max_err_mm']:.4f} mm | "
              f"corrected err={v['corrected_eq5_at_R3_max_err_mm']:.1e} | linear G_core={v['continuum_linear_core_ratio']:.4f} vs exp={v['continuum_exp_core_ratio']:.4f}",
              flush=True)

    print("\n" + "=" * 76, flush=True)
    print("PART 2 (8.2 & 8.3): Cloak Singularity, Regularization Sweep & DB Coverage", flush=True)
    print("=" * 76, flush=True)
    res_8_2_3 = verify_8_2_and_8_3_cloak_singularity_and_db_audit(db_2d)
    for dev, info in res_8_2_3["audit_8_3"]["devices"].items():
        sl = info["singular_linear"]
        ex = info["exponential_alpha_m1"]
        rl = info["regularized_linear_eta_exp_m1"]
        print(f"  {dev:10s}: units={info['n_shell_units']}, min_dist={info['min_radial_dist_to_R1_um']:.2f} um | "
              f"Singular Eq.(3): med={sl['lam1_median']:.2f}, p95={sl['lam1_p95']:.2f}, max={sl['lam1_max']:.2f}, >28.4: {sl['n_exceed_paper_28_4']} | "
              f"RegLinear(eta=e^-1) max={rl['lam1_max']:.2f} | Exp(alpha=-1) max={ex['lam1_max']:.2f}",
              flush=True)

    print("\n" + "=" * 76, flush=True)
    print("PART 3 (8.4 & 8.5): Dimensional Consistency & 80um/44.8um Pillar Homogenization", flush=True)
    print("=" * 76, flush=True)
    res_8_4_5 = verify_8_4_and_8_5_dimensional_and_pillar()
    print(f"  Poiseuille upper bound g^3/(12w) = {res_8_4_5['poiseuille_upper_bound_m2']:.3e} m^2", flush=True)
    print(f"  Converged 2D Stokes (80 um cell) = {res_8_4_5['converged_80um_k0_m2']:.3e} m^2 "
          f"({100*res_8_4_5['converged_to_upper_bound_ratio']:.1f}% of upper bound)", flush=True)
    print(f"  Paper K0 = {res_8_4_5['paper_K0_m2']:.2e} m^2 ({res_8_4_5['paper_K0_over_upper_bound']:.1f}x bound, "
          f"{res_8_4_5['paper_K0_over_converged_80um']:.1f}x converged; implies pitch = {res_8_4_5['implied_unit_pitch_for_paper_K0_mm']:.3f} mm)", flush=True)
    vs = res_8_4_5["velocities_m_s"]
    print(f"  Velocities: U0(paper K0)={vs['U0_darcy_from_paper_K0']:.3e} m/s vs Fig.2 vb={vs['vb_paper_fig2_caption']:.3e} m/s "
          f"(ratio={vs['ratio_U0_to_vb']:.1f}x) vs true 80um U_sup={vs['U_superficial_true_80um_pillar']:.3e} m/s", flush=True)

    print("\n" + "=" * 76, flush=True)
    print("PART 4 (8.6): Lattice-Rotation Coupling & Direct 3D K_true(w, h, theta) DB", flush=True)
    print("=" * 76, flush=True)
    res_8_6 = verify_8_6_rotation_coupling(k0_dimless=res_8_4_5["converged_dimless_k0"], N_sweep=64)
    for name, info in res_8_6.items():
        s0, s45 = info["sweep"][0], info["sweep"][-1]
        print(f"  {name:16s}: aniso(0 deg)={s0['aniso_true']:.2f} -> aniso(45 deg)={s45['aniso_true']:.2f} "
              f"(ideal={s45['aniso_ideal']:.2f}), d_SPD(45 deg)={s45['d_spd']:.3f}, K(45)/K(0)={s45['lam1_true']/s0['lam1_true']:.3f}", flush=True)

    db3d_path = os.path.join(data_dir, "stokes_full_tensor_3d_N40.npz")
    db_3d = build_or_load_3d_full_tensor_db(db3d_path, N_cell=40, n_workers=16)
    print(f"  3D Full-Tensor DB loaded: {len(db_3d['w'])} expanded entries ({int(db_3d['n_base_solves'])} base solves, k0_ref={float(db_3d['k0_ref']):.6f})", flush=True)

    print("\n" + "=" * 76, flush=True)
    print("PART 5 (8.7): Complex Rotator Boundary Mismatch & 4 Inverse Models", flush=True)
    print("=" * 76, flush=True)
    res_8_7 = verify_8_7_complex_rotator_geometry()
    print(f"  Max inner-boundary radial mismatch |R1(th'-22.5 deg) - R1(th')| = {res_8_7['delta_R1_max_um']:.2f} um (> 80 um unit!)", flush=True)
    for mod, d in res_8_7["models"].items():
        print(f"  {mod:24s} | LR: rot={d['LR']['core_rot_deg']:+6.2f} deg, ext_p={d['LR']['ext_p_rms_Pa']:.5f} Pa | "
              f"TB: rot={d['TB']['core_rot_deg']:+6.2f} deg, ext_p={d['TB']['ext_p_rms_Pa']:.5f} Pa", flush=True)

    print("\n" + "=" * 76, flush=True)
    print("PART 6 (8.8): Retrieval Metrics Comparison (Euclidean / Relative / Log / 3D-SPD)", flush=True)
    print("=" * 76, flush=True)
    res_8_8 = verify_8_8_retrieval_metrics(db_2d, db_3d)
    for dev, d in res_8_8["devices"].items():
        print(f"  {dev:10s}: max_low_eig_err [euc={d['euclidean']['max_low_eig_err_pct']:5.1f}%, "
              f"rel={d['relative']['max_low_eig_err_pct']:4.1f}%, log={d['log']['max_low_eig_err_pct']:4.1f}%] | "
              f"3D-SPD avg={d['direct_3d_spd']['avg_d_spd_true_lattice']:.4f}, max={d['direct_3d_spd']['max_d_spd_true_lattice']:.4f}", flush=True)

    print("\n" + "=" * 76, flush=True)
    print("PART 7 (8.9): Six-Metric Fig. 4 Audit & Darcy vs Brinkman", flush=True)
    print("=" * 76, flush=True)
    res_8_9 = verify_8_9_multimetric_and_brinkman(db_2d, res_8_4_5["converged_80um_k0_m2"], M_cell=16)
    print(f"  Scale invariance K->10K: max|dP|={res_8_9['scale_invariance_proof']['pressure_max_diff_Pa']:.2e} Pa, Q_ratio={res_8_9['scale_invariance_proof']['flux_ratio']:.3f}", flush=True)
    for k, u in res_8_9["units"].items():
        rl, rc = u["rotated_lattice_em"], u["cartesian_grid_em"]
        print(f"  {k}: RotLat [p_rms={rl['diag_p_rms_Pa']:.4f}, dQ={rl['Q_rel_err_pct']:+5.1f}%, d_SPD={rl['rehomog_d_spd']:.3f}, E_bal={rl['energy_bal_rel']:.1e}] | "
              f"CartGrid [p_rms={rc['diag_p_rms_Pa']:.4f}, dQ={rc['Q_rel_err_pct']:+5.1f}%, d_SPD={rc['rehomog_d_spd']:.3f}, E_bal={rc['energy_bal_rel']:.1e}]", flush=True)

    print("\n" + "=" * 76, flush=True)
    print("PART 8 (8.6+8.8): End-to-End 1000x1000 Stokes EM Upgrade Benchmark", flush=True)
    print("=" * 76, flush=True)
    res_upgrade = verify_8_6_end_to_end_em_upgrade(db_2d, db_3d, M_cell=20)

    print("\n" + "=" * 76, flush=True)
    print("PART 9 (8.10): True Omnidirectional Sweep (Continuum 24-ang + EM 16-ang)", flush=True)
    print("=" * 76, flush=True)
    res_8_10 = verify_8_10_omnidirectional(db_2d, db_3d, M_cell_em=12)

    all_results = {
        "study_8_1_concentrator_eq5": res_8_1,
        "study_8_2_and_8_3_cloak_singularity_and_db": res_8_2_3,
        "study_8_4_and_8_5_dimensional_and_pillar": res_8_4_5,
        "study_8_6_lattice_rotation_coupling": res_8_6,
        "study_8_6_end_to_end_em_upgrade": res_upgrade,
        "study_8_7_complex_rotator_geometry": res_8_7,
        "study_8_8_retrieval_metrics": res_8_8,
        "study_8_9_multimetric_and_brinkman": res_8_9,
        "study_8_10_omnidirectional": res_8_10,
    }
    out_json = os.path.join(data_dir, "verification_results.json")
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved complete verification dataset -> {out_json}", flush=True)

    print("\n" + "=" * 76, flush=True)
    print("PART 10: Generating 6 Verification Figures (Fig. V1 – Fig. V6)", flush=True)
    print("=" * 76, flush=True)
    figs = [
        ("figV1_theory_8_1_to_8_3.png",          lambda p: plot_figV1_theory(res_8_1, res_8_2_3, db_2d, p)),
        ("figV2_scale_and_pillar_8_4_8_5.png",   lambda p: plot_figV2_scale_and_pillar(res_8_4_5, res_8_9, p)),
        ("figV3_lattice_coupling_8_6_8_8.png",   lambda p: plot_figV3_lattice_and_metrics(res_8_6, res_8_8, p)),
        ("figV4_rotator_geometry_8_7.png",       lambda p: plot_figV4_rotator_geometry(res_8_7, p)),
        ("figV5_multimetric_and_upgrade_8_9.png",lambda p: plot_figV5_multimetric_and_upgrade(res_8_9, res_upgrade, p)),
        ("figV6_omnidirectional_8_10.png",       lambda p: plot_figV6_omnidirectional(res_8_10, p)),
    ]
    for fname, fn in figs:
        tf = time.time()
        fn(os.path.join(fig_dir, fname))
        print(f"  Generated {fname:40s} ({time.time() - tf:.2f}s)", flush=True)

    print(f"\nALL 10 VERIFICATION STUDIES COMPLETED in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
