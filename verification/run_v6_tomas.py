"""End-to-end checkpointed runner for Dual-Track V6-A (Upgraded Rectangle Mainline) &
V6-B (TOMAS Layer-1 Progressive Super-Shapes) Verification Suite:
  - V6.0:     Cartesian FD inverse-Jacobian self-test on new V6-A/B maps + SDF parity check
  - B1 & B2:  Progressive S0-S5 full-tensor Stokes DB, TOMAS Eq.(5) rotation-error audit,
              complete reachability envelopes xi_max(psi), exact xi*=1.284 target line & Delta_D,
              and N=40 -> N=100 -> N=150 PARDISO/SuperLU mesh convergence verification
  - B3:       Target-driven continuous search in 15-30 deg hard zone + N=150 champion verification
  - B4:       Hybrid retrieval (Rect + TOMAS) adoption & SPD reduction audit across 4 devices
  - B5:       Dual-track V6-A (Rect) vs V6-B (Hybrid TOMAS) full M20 (1000^2) & M25 (1250^2) EM
              on circ_rot (pure micro control + helical co-design) and comp_cloak (5D angle pre-comp)
  - B6:       3x3 non-periodic Stokes neighborhood coupling & Section 8 neighbor-compatibility study
  - Gate-5:   PyTorch CUDA Matrix-Log SPD surrogate K = K0 * exp(S) & 5-criterion Layer-2 gate

Run:
    python -u -m verification.run_v6_tomas
"""

import os
import json
import time
import numpy as np

from reproduction.geometry import N_UNITS, BG_PILLAR_N
from reproduction.em_solver import build_assembled_device_sdf

from .study_v2 import solve_stokes_mac_two_basis
from .study_v4 import compute_cache_fingerprint
from .study_v6_tomas_micro import (
    build_or_load_v6_tomas_db,
    append_tomas_entries_to_db,
    _d4_expand_shape_entry,
    run_b1_b2_reachability_and_convergence,
    run_b3_hardzone_targeted_opt,
    run_b6_neighborhood_compatibility,
    run_matrix_log_spd_surrogate_audit,
)
from .study_v6_tomas_macro import (
    verify_v6_tomas_maps_fd,
    design_tomas_clearance_safe,
    run_b4_hybrid_retrieval_audit,
    run_b5_v6a_vs_v6b_em_benchmarks,
    evaluate_layer2_entry_gate,
)
from .plot_v6_tomas import generate_all_v6_tomas_figures

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
FIG_DIR = os.path.join(ROOT, "figures")


def _json_default(obj):
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def _save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)


def _solve_bg_em(M_cell):
    print(f"  [BG EM] Solving uniform {N_UNITS * M_cell}x{N_UNITS * M_cell} (M_cell={M_cell}) 2-basis background...", flush=True)
    uw_bg = np.full((N_UNITS, N_UNITS), BG_PILLAR_N / 50.0, dtype=float)
    dx, sp_, su_, sv_ = build_assembled_device_sdf(uw_bg, uw_bg, np.zeros((N_UNITS, N_UNITS)), M_cell=M_cell)
    return solve_stokes_mac_two_basis(dx, sp_, su_, sv_)


def main():
    t_start = time.time()
    v3_db_path = os.path.join(DATA_DIR, "stokes_full_tensor_v3_extended_N40.npz")
    v6_tomas_db_path = os.path.join(DATA_DIR, "stokes_full_tensor_v6_tomas_N40.npz")
    v6_tomas_enr_path = os.path.join(DATA_DIR, "stokes_full_tensor_v6_tomas_enriched_N40.npz")
    v5_json_path = os.path.join(DATA_DIR, "verification_v5_results.json")
    v6_json_path = os.path.join(DATA_DIR, "verification_v6_tomas_results.json")

    with open(v5_json_path, "r", encoding="utf-8") as f:
        v5_res = json.load(f)

    # 1. Build or load unified S0-S5 TOMAS DB
    db_all = build_or_load_v6_tomas_db(v3_db_path, v6_tomas_db_path, n_workers=16)

    fp = compute_cache_fingerprint([
        os.path.join(ROOT, "study_v6_tomas_micro.py"),
        os.path.join(ROOT, "study_v6_tomas_macro.py"),
        os.path.join(ROOT, "run_v6_tomas.py"),
        v3_db_path,
        v6_tomas_db_path,
    ])
    print(f"[V6-TOMAS Runner] Cache fingerprint: {fp}", flush=True)

    res = {}
    if os.path.exists(v6_json_path):
        try:
            with open(v6_json_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("cache_fingerprint") == fp:
                res = cached
                print(f"[V6-TOMAS Runner] Loaded matching checkpoint stages: {[k for k in res if k.startswith('v6') or k.startswith('layer2')]}", flush=True)
            else:
                print(f"[V6-TOMAS Runner] Fingerprint changed ({cached.get('cache_fingerprint')} -> {fp}); starting clean run.", flush=True)
        except Exception:
            res = {}
    res["cache_fingerprint"] = fp

    # --- V6.0: Always verify FD inverse-Jacobian self-tests ---
    print("\n=== [V6.0] Cartesian FD Inverse-Jacobian Verification (V6-A/B Maps) ===", flush=True)
    res["v6_0_fd_jacobian_checks"] = verify_v6_tomas_maps_fd()
    _save_json(res, v6_json_path)

    # --- B1 & B2: Reachability envelopes, rotation error & N=100/150 convergence ---
    if "v6b_b1_b2_reachability" not in res:
        res["v6b_b1_b2_reachability"] = run_b1_b2_reachability_and_convergence(db_all)
        _save_json(res, v6_json_path)

    # --- B3: Target-driven 15-30 deg hard-zone search + enriched DB ---
    k0_refs = res["v6b_b1_b2_reachability"]["k0_refs"]
    if "v6b_b3_hardzone" not in res or not os.path.exists(v6_tomas_enr_path):
        db_enriched, b3_res = run_b3_hardzone_targeted_opt(db_all, k0_refs["N100"], k0_refs["N150"])
        np.savez(v6_tomas_enr_path, **{k: v for k, v in db_enriched.items() if not k.startswith("_")})
        res["v6b_b3_hardzone"] = b3_res
        _save_json(res, v6_json_path)
    else:
        d_enr = np.load(v6_tomas_enr_path)
        db_enriched = {k: d_enr[k] for k in d_enr.files}

    # --- B4: Hybrid retrieval usage audit across 4 devices ---
    if "v6b_b4_hybrid_retrieval" not in res:
        res["v6b_b4_hybrid_retrieval"] = run_b4_hybrid_retrieval_audit(db_enriched)
        _save_json(res, v6_json_path)

    # --- B6: 3x3 Non-Periodic Neighborhood Stokes Coupling & Neighbor Compatibility ---
    if "v6b_b6_neighborhood" not in res:
        res["v6b_b6_neighborhood"] = run_b6_neighborhood_compatibility(db_enriched, design_tomas_clearance_safe)
        _save_json(res, v6_json_path)

    # --- Layer-2 Gate-5 Check: PyTorch CUDA Matrix-Log SPD Surrogate K = K0*exp(S) ---
    if "layer2_matrix_log_surrogate" not in res:
        res["layer2_matrix_log_surrogate"] = run_matrix_log_spd_surrogate_audit(db_enriched, seed=42)
        _save_json(res, v6_json_path)

    # --- B5: Dual-Track V6-A (Rect) vs V6-B (Hybrid TOMAS) Full M20 & M25 EM ---
    if "v6_b5_dual_track_em" not in res:
        bg_m20 = _solve_bg_em(20)
        bg_m25 = _solve_bg_em(25)
        res["bg_em_refs"] = {
            "m20_rel_res": float(bg_m20["rel_res"]), "m20_ndof": int(bg_m20["ndof"]),
            "m25_rel_res": float(bg_m25["rel_res"]), "m25_ndof": int(bg_m25["ndof"]),
        }
        res["v6_b5_dual_track_em"] = run_b5_v6a_vs_v6b_em_benchmarks(db_enriched, bg_m20, bg_m25)
        _save_json(res, v6_json_path)

    # --- Explicit 5-Criterion Layer-2 Entry-Gate Evaluation ---
    res["layer2_entry_gate"] = evaluate_layer2_entry_gate(
        res["v6b_b1_b2_reachability"], res["v6b_b3_hardzone"],
        res["v6_b5_dual_track_em"], res["v6b_b6_neighborhood"],
        res["layer2_matrix_log_surrogate"],
    )
    res["total_wall_time_s"] = float(time.time() - t_start)
    _save_json(res, v6_json_path)

    # --- Generate Publication Figures figV19 - figV21 ---
    generate_all_v6_tomas_figures(res, v5_res, FIG_DIR)
    print(f"\n[V6-TOMAS Runner] ALL STAGES COMPLETE in {res['total_wall_time_s']:.1f}s -> {v6_json_path}", flush=True)


if __name__ == "__main__":
    main()
