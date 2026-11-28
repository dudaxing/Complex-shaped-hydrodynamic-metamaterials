"""Master V3 driver: Angle-aware extended rectangle feasible space, centered directional
envelope, full 1000x1000 2-basis continuous omnidirectional Stokes EM verification,
continuous tau-interpolation Pareto frontiers, and 4th-harmonic lattice-aware co-design.

Usage:
    python -m verification.run_v3
"""

import json
import os
import time
import numpy as np

from .study_v3 import (
    build_or_load_v3_extended_db,
    compute_centered_directional_envelope,
    run_v3_3_full_1000x1000_em,
    run_v3_4_tau_pareto,
    run_v3_5_harmonic4_codesign,
)
from .plot_v3 import (
    plot_figV10_extended_envelope,
    plot_figV11_v3_1000x1000_em,
    plot_figV12_tau_and_harmonic4,
)


def main():
    t0 = time.time()
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(pkg_dir, "data")
    fig_dir = os.path.join(pkg_dir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    v2_db_path = os.path.join(data_dir, "stokes_full_tensor_3d_N40.npz")
    v3_db_path = os.path.join(data_dir, "stokes_full_tensor_v3_extended_N40.npz")
    with open(os.path.join(data_dir, "verification_v2_results.json"), "r", encoding="utf-8") as f:
        v2_json = json.load(f)
    v2_em_res = v2_json["v2_5_6_three_gen_1000x1000_omni_em"]

    print("=" * 78, flush=True)
    print("V3.1: Angle-Aware Extended Rectangle DB (max_box <= 0.95a, 2.5-deg refinement)", flush=True)
    print("=" * 78, flush=True)
    db_v2 = dict(np.load(v2_db_path))
    db_v3 = build_or_load_v3_extended_db(v2_db_path, v3_db_path, N_cell=40, n_workers=16)
    print(f"  V2 entries: {len(db_v2['w'])} -> V3 Extended entries: {len(db_v3['w'])} "
          f"(+{int(db_v3['n_added_base_solves'])} base solves, +{int(db_v3['n_added_entries'])} D4 rows)", flush=True)

    print("\n" + "=" * 78, flush=True)
    print("V3.2: Centered-Window Sampled Directional Envelope (V2 vs V3 Extended)", flush=True)
    print("=" * 78, flush=True)
    env_v2 = compute_centered_directional_envelope(db_v2, eps_m=0.15, half_win_deg=2.5)
    env_v3 = compute_centered_directional_envelope(db_v3, eps_m=0.15, half_win_deg=2.5)
    print(f"  V2 (w<=0.94a):  xi(0)={env_v2['xi_at_0deg']:.3f} (aniso={env_v2['aniso_at_0deg']:.1f}), "
          f"xi(45)={env_v2['xi_at_45deg']:.3f} (aniso={env_v2['aniso_at_45deg']:.2f}), ratio={env_v2['ratio_0_to_45']:.1f}x", flush=True)
    print(f"  V3 (extended):  xi(0)={env_v3['xi_at_0deg']:.3f} (aniso={env_v3['aniso_at_0deg']:.1f}), "
          f"xi(45)={env_v3['xi_at_45deg']:.3f} (aniso={env_v3['aniso_at_45deg']:.2f}), ratio={env_v3['ratio_0_to_45']:.1f}x", flush=True)

    print("\n" + "=" * 78, flush=True)
    print("V3.3: Full 1000x1000 Continuous Omnidirectional Stokes EM (+1250x1250 M25 Check)", flush=True)
    print("=" * 78, flush=True)
    res_v3_em, bg_em_res = run_v3_3_full_1000x1000_em(db_v3, v2_em_res, M_cell=20)

    print("\n" + "=" * 78, flush=True)
    print("V3.4: Continuous Coordinate-Map Interpolation (tau in [0, 1]) Pareto Frontiers", flush=True)
    print("=" * 78, flush=True)
    res_tau = run_v3_4_tau_pareto(db_v2, db_v3)
    for dev in ("circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot"):
        r3 = res_tau[dev]["V3_db"]
        best = min(r3, key=lambda r: r["E_worst"]**2 + r["J_core_spectral"]**2)
        print(f"  {dev:10s} V3 DB | tau=0 (E={r3[0]['E_worst']:.4f}, J={r3[0]['J_core_spectral']:.4f}) | "
              f"tau=1 (E={r3[-1]['E_worst']:.4f}, J={r3[-1]['J_core_spectral']:.4f}) | "
              f"best tau*={best['tau']:.3f} (E={best['E_worst']:.4f}, J={best['J_core_spectral']:.4f})", flush=True)

    print("\n" + "=" * 78, flush=True)
    print("V3.5: Lattice-Symmetry-Aware 4th-Harmonic Coordinate Map Co-Design", flush=True)
    print("=" * 78, flush=True)
    res_h4 = run_v3_5_harmonic4_codesign(db_v3, bg_em_res, M_cell=20)

    v3_out = {
        "v3_1_db_summary": {
            "n_v2_entries": int(len(db_v2["w"])),
            "n_v3_entries": int(len(db_v3["w"])),
            "n_added_base_solves": int(db_v3["n_added_base_solves"]),
            "n_added_entries": int(db_v3["n_added_entries"]),
            "k0_ref": float(db_v3["k0_ref"]),
        },
        "v3_2_centered_envelopes": {"V2": env_v2, "V3": env_v3},
        "v3_3_full_1000x1000_em": res_v3_em,
        "v3_4_tau_pareto": res_tau,
        "v3_5_harmonic4_codesign": res_h4,
    }
    out_json = os.path.join(data_dir, "verification_v3_results.json")
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(v3_out, f, indent=2)
    print(f"\nSaved V3 dataset -> {out_json}", flush=True)

    print("\nGenerating V3 Figures (Fig. V10 – Fig. V12)...", flush=True)
    plot_figV10_extended_envelope(env_v2, env_v3, res_v3_em, v2_em_res, os.path.join(fig_dir, "figV10_v3_extended_envelope.png"))
    plot_figV11_v3_1000x1000_em(v2_em_res, res_v3_em, os.path.join(fig_dir, "figV11_v3_1000x1000_em.png"))
    plot_figV12_tau_and_harmonic4(res_tau, res_h4, os.path.join(fig_dir, "figV12_v3_tau_and_harmonic4.png"))
    print(f"ALL V3 STUDIES COMPLETED SUCCESSFULLY in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
