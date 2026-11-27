"""Master reproduction script for Xinyu Zhu et al. (2026),
'Design of complex-shaped hydrodynamic metamaterials based on functional unit assembly',
International Journal of Heat and Mass Transfer 269 (2026) 129131.

Runs every numerical example in the paper:
  1. 2500-microstructure 2D periodic Stokes homogenization database (50 x 50 grid)
  2. Continuum anisotropic Darcy FEM verification for all 6 devices (9 inflow cases)
  3. Functional unit matching & permeability error analysis for all 6 devices
  4. Validation of 3 anisotropic functional units (kappa_1, kappa_2, kappa_3) — Continuum vs EM
  5. Full-domain 2D Stokes EM simulations for all 3 circular devices (L->R)
  6. Full-domain 2D Stokes EM simulations for all 3 complex-shaped devices (L->R and T->B)
  7. Generation of all publication-quality figures (Figs. 1g, 2, 3, 4, 5, 6, 7) and JSON summary.

Usage:
    python -m reproduction.run_all
"""

import json
import os
import time
import numpy as np

from .transforms import FIG4_TARGET_TENSORS
from .homogenization import build_or_load_database, match_single_tensor, design_device_units
from .continuum_solver import solve_device_continuum, solve_homogeneous_plate_continuum
from .em_solver import solve_device_em, solve_periodic_plate_em, extract_diagonal_profile
from .plotting import (
    plot_fig1g, plot_fig2, plot_fig3, plot_fig4, plot_fig5, plot_fig6, plot_fig7,
)


def main():
    t0 = time.time()
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(pkg_dir, "data")
    fig_dir = os.path.join(pkg_dir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # 1. Build or load the 2500-entry Stokes homogenization database
    print("=" * 72)
    print("STEP 1: 2D Periodic Stokes Homogenization Database (50 x 50 = 2500 units)")
    print("=" * 72)
    db_path = os.path.join(data_dir, "stokes_database_50x50.npz")
    db = build_or_load_database(db_path, N=50, n_workers=16)
    print(f"  Background (28x28) dimless k0 = {db['k0_dimless']:.6f} -> scaled to {db['kx_phys'][27, 27]:.3e} m^2")
    print(f"  Database max permeability     = {db['kx_phys'].max():.4e} m^2 (1x1 solid)")
    print(f"  Slit limit (50x1) permeability = {db['kx_phys'][49, 0]:.4e} m^2")

    # 2. Design all 6 hydrodynamic meta-devices (50 x 50 functional units each)
    print("\n" + "=" * 72)
    print("STEP 2: Functional Unit Matching & Assembly for All 6 Meta-Devices")
    print("=" * 72)
    device_keys = ["circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot"]
    paper_avg_err = {
        "circ_cloak": 3.56, "circ_conc": 3.71, "circ_rot": 6.43,
        "comp_cloak": 3.63, "comp_conc": 3.50, "comp_rot": 3.35,
    }
    designs = {}
    designs_rel = {}
    for key in device_keys:
        des = design_device_units(key, db, mode="paper", match_metric="euclidean")
        des_rel = design_device_units(key, db, mode="paper", match_metric="relative")
        designs[key] = des
        designs_rel[key] = des_rel
        print(f"  {key:11s}: shell_units={des['n_shell_units']:4d}, "
              f"avg_sigma={100*des['avg_sigma']:5.2f}% (paper: {paper_avg_err[key]:5.2f}%, "
              f"rel_opt: {100*des_rel['avg_sigma']:5.2f}%), "
              f"max_sigma={100*des['max_sigma']:5.2f}%")

    # 3. Fig. 4: Functional unit validation (kappa_1, kappa_2, kappa_3)
    print("\n" + "=" * 72)
    print("STEP 3: Functional Unit Validation (Fig. 4: kappa_1, kappa_2, kappa_3)")
    print("=" * 72)
    fig4_data = {}
    fig4_summary = {}
    for key, K in FIG4_TARGET_TENSORS.items():
        m = match_single_tensor(K, db)
        c_res = solve_homogeneous_plate_continuum(K, N=240, direction="LR")
        e_res = solve_periodic_plate_em(m, M_cell=20, direction="LR", use_cutcell=True)
        Lc, Pc = extract_diagonal_profile(c_res["xs"], c_res["ys"], c_res["P"], n_samples=26)
        Le, Pe = extract_diagonal_profile(e_res["xc"], e_res["yc"], e_res["P"], n_samples=26)
        diag_rms = float(np.sqrt(np.mean((Pc - Pe) ** 2)))
        diag_max = float(np.max(np.abs(Pc - Pe)))
        fig4_data[key] = {"match": m, "cont": c_res, "em": e_res}
        fig4_summary[key] = {
            "matched_nx": m["nx"], "matched_ny": m["ny"],
            "rotation_deg": float(np.degrees(m["theta"])),
            "permeability_error_pct": 100.0 * m["sigma"],
            "diagonal_pressure_rms_Pa": diag_rms,
            "diagonal_pressure_max_err_Pa": diag_max,
            "em_ndof": e_res["ndof"], "em_rel_res": e_res["rel_res"],
        }
        print(f"  {key}: ({m['nx']}x{m['ny']}), theta={np.degrees(m['theta']):+6.2f} deg, "
              f"sigma={100*m['sigma']:.2f}% | diag RMS={diag_rms:.4f} Pa, max={diag_max:.4f} Pa "
              f"(EM {e_res['t_sol']:.2f}s, res={e_res['rel_res']:.1e})")

    # 4. Continuum (Fig. 2) & Full-Domain EM Stokes (Figs. 5, 7) for all 9 flow configurations
    print("\n" + "=" * 72)
    print("STEP 4: Continuum Darcy (N=240) & Full-Domain EM Stokes (1000x1000) — All 9 Cases")
    print("=" * 72)
    flow_cases = [
        ("circ_cloak", "LR"), ("circ_conc", "LR"), ("circ_rot", "LR"),
        ("comp_cloak", "LR"), ("comp_conc", "LR"), ("comp_rot", "LR"),
        ("comp_cloak", "TB"), ("comp_conc", "TB"), ("comp_rot", "TB"),
    ]
    cont_results = {}
    em_results = {}
    device_summary = {}

    for key, direction in flow_cases:
        c_res = solve_device_continuum(key, direction=direction, N=240, mode="paper")
        e_res = solve_device_em(designs[key], direction=direction, M_cell=20, use_cutcell=True)
        cont_results[(key, direction)] = c_res
        em_results[(key, direction)] = e_res
        cm, em = c_res["metrics"], e_res["metrics"]

        # Performance error: paper Section 3.2.1 reports |ratio_EM - ratio_cont| * 100% for
        # cloak/concentrator (20.98%, 12.43%); also retain relative difference for completeness.
        if "cloak" in key or "conc" in key:
            paper_perf_err_pct = 100.0 * abs(em["core_grad_ratio"] - cm["core_grad_ratio"])
            rel_perf_err_pct = 100.0 * abs(em["core_grad_ratio"] - cm["core_grad_ratio"]) / max(cm["core_grad_ratio"], 1e-9)
        else:
            paper_perf_err_pct = 100.0 * abs(em["core_rot_deg"] - cm["core_rot_deg"]) / max(abs(cm["core_rot_deg"]), 1e-9)
            rel_perf_err_pct = paper_perf_err_pct

        device_summary[f"{key}_{direction}"] = {
            "avg_unit_error_pct": 100.0 * designs[key]["avg_sigma"],
            "avg_unit_error_rel_opt_pct": 100.0 * designs_rel[key]["avg_sigma"],
            "paper_avg_unit_error_pct": paper_avg_err[key],
            "continuum": cm,
            "em": em,
            "em_ndof": e_res["ndof"],
            "em_solve_s": e_res["t_sol"],
            "em_rel_res": e_res["rel_res"],
            "paper_perf_error_pct": paper_perf_err_pct,
            "relative_perf_diff_pct": rel_perf_err_pct,
        }
        print(f"  {key:10s} ({direction}) | "
              f"Cont: grad={cm['core_grad_ratio']:.3f}, rot={cm['core_rot_deg']:+5.1f} deg, ext={cm['ext_p_rms']:.4f} | "
              f"EM ({e_res['t_sol']:.2f}s, res={e_res['rel_res']:.1e}): "
              f"grad={em['core_grad_ratio']:.3f}, vel={em['core_vel_ratio']:.3f}, "
              f"rot={em['core_rot_deg']:+5.1f} deg, ext={em['ext_p_rms']:.4f}")

    # 5. Save quantitative summary JSON
    summary = {
        "database": {
            "N_grid": db["N"],
            "n_microstructures": db["N"] ** 2,
            "bg_pillar_ratio": 28.0 / 50.0,
            "k0_dimless": db["k0_dimless"],
            "k_max_m2": float(db["kx_phys"].max()),
            "k_bg_m2": float(db["kx_phys"][27, 27]),
            "k_slit_max_m2": float(db["kx_phys"][49, 0]),
        },
        "fig4_functional_unit_validation": fig4_summary,
        "meta_devices": device_summary,
    }
    summary_path = os.path.join(data_dir, "summary_metrics.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved quantitative metrics summary -> {summary_path}")

    # 6. Generate all 7 reproduced figures
    print("\n" + "=" * 72)
    print("STEP 5: Generating All Reproduced Figures (Figs. 1g, 2, 3, 4, 5, 6, 7)")
    print("=" * 72)
    figs = [
        ("fig1g_cloak_schematic.png",       lambda p: plot_fig1g(designs["comp_cloak"], p)),
        ("fig2_continuum_simulations.png",  lambda p: plot_fig2(cont_results, p)),
        ("fig3_database_and_errors.png",    lambda p: plot_fig3(db, designs, p)),
        ("fig4_functional_unit_validation.png", lambda p: plot_fig4(fig4_data, p)),
        ("fig5_circular_metadevices.png",   lambda p: plot_fig5(designs, cont_results, em_results, p)),
        ("fig6_complex_structures.png",     lambda p: plot_fig6(designs, p)),
        ("fig7_complex_omnidirectional.png", lambda p: plot_fig7(cont_results, em_results, p)),
    ]
    for fname, fn in figs:
        t_f = time.time()
        fpath = os.path.join(fig_dir, fname)
        fn(fpath)
        print(f"  Generated {fname:38s} ({time.time() - t_f:.2f}s)")

    print(f"\nALL REPRODUCTION TASKS COMPLETED SUCCESSFULLY in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
