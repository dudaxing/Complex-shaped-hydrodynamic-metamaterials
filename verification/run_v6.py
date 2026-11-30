"""End-to-end checkpointed runner for the V6 Multi-Topology Microstructure & Multi-Fidelity
Trust-Region Bayesian Optimization (MF-TuRBO) Suite:
  - V6.0:  Cartesian FD inverse-Jacobian self-test across ALL new V6 coordinate maps
           (7D Helical Rotator, 10D Azimuthal-Harmonic Complex Radial, 8D Extended Circular)
  - V6.1:  Multi-Topology Parametric SDF Library (T1 + T2 + T3, h_min >= 8.0 um, g_min >= 8.0 um),
           Poiseuille (p,q) lattice-scaling bound theorem, exact target-line realizability,
           and N=100 PARDISO mtype=11 multi-fidelity homogenization audit.
  - V6.1b: Lightweight PyTorch CUDA Conv-VAE + Cosine-Snap TuRBO vs. Direct Parametric SDF TuRBO
           controlled unit-cell inverse-design benchmark.
  - V6.2:  8D High-Dimensional Macro Optimizer Ablation (Nelder-Mead vs TuRBO-1 vs TuRBO-3,
           3 seeds, 100-eval Darcy budget) + ARD-GP feature-relevance spectrum.
  - V6.3:  Breaking the 60-deg Circular Rotator Ceiling (7D Helical Pre-Compensated Map +
           V3 Single-Rect vs V6 Multi-Topology DB + MF-TuRBO, validated at M20 & M25 EM).
  - V6.4:  Complex-Shape 10D Azimuthal-Harmonic MF-TuRBO (comp_cloak & comp_conc, strict
           h_min >= 8.0 um & g_min >= 8.0 um, validated at M20 & M25 EM).
  - V6.5:  Multi-Output Co-Kriging MF-TuRBO vs. V5.3 Scalar-Bias MF-DCO on circ_cloak &
           circ_conc (h_min >= 8.0 um & g_min >= 8.0 um, validated at M25 EM).

Run:
    python -u -m verification.run_v6
"""

import os
import json
import time
import numpy as np

from reproduction.geometry import N_UNITS, BG_PILLAR_N
from reproduction.em_solver import build_assembled_device_sdf

from .study_v2 import solve_stokes_mac_two_basis
from .study_v4 import compute_cache_fingerprint
from .study_v6_micro import (
    build_or_load_v6_multitopo_db,
    run_v6_1_multitopo_audit,
    run_v6_1b_vae_turbo_benchmark,
)
from .study_v6 import (
    TuRBOOptimizer,
    verify_v6_coordinate_maps_fd,
    run_v6_2_8d_optimizer_ablation,
    run_v6_3_rotator_breakthrough,
    run_v6_4_complex_10d_mfturbo,
    run_v6_5_circular_mfturbo_vs_v53,
)
from .plot_v6 import generate_all_v6_figures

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
    v6_db_path = os.path.join(DATA_DIR, "stokes_full_tensor_v6_multitopo_N40.npz")
    v3_json_path = os.path.join(DATA_DIR, "verification_v3_results.json")
    v5_json_path = os.path.join(DATA_DIR, "verification_v5_results.json")
    v6_json_path = os.path.join(DATA_DIR, "verification_v6_results.json")

    with open(v3_json_path, "r", encoding="utf-8") as f:
        v3_res = json.load(f)
    with open(v5_json_path, "r", encoding="utf-8") as f:
        v5_res = json.load(f)

    # Always build/load unified V6 Multi-Topology DB first
    db_v3 = dict(np.load(v3_db_path))
    db_v6 = build_or_load_v6_multitopo_db(v3_db_path, v6_db_path, n_workers=16)

    # SHA-256 fingerprint across V6 sources + DBs to prevent stale checkpoint mixing
    fp = compute_cache_fingerprint([
        os.path.join(ROOT, "study_v6_micro.py"),
        os.path.join(ROOT, "study_v6.py"),
        os.path.join(ROOT, "run_v6.py"),
        v3_db_path,
        v6_db_path,
    ])
    print(f"[V6 Runner] Cache fingerprint: {fp}", flush=True)

    res = {}
    if os.path.exists(v6_json_path):
        try:
            with open(v6_json_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("cache_fingerprint") == fp:
                res = cached
                print(f"[V6 Runner] Loaded matching checkpoint with stages: {[k for k in res.keys() if k.startswith('v6_')]}", flush=True)
            else:
                print(f"[V6 Runner] Fingerprint changed ({cached.get('cache_fingerprint')} -> {fp}); starting clean V6 run.", flush=True)
        except Exception:
            res = {}
    res["cache_fingerprint"] = fp

    # --- V6.0: Always verify Cartesian FD inverse-Jacobian gate first! ---
    print("\n=== [V6.0] Cartesian FD Inverse-Jacobian Verification (All New V6 Maps) ===", flush=True)
    res["v6_0_fd_jacobian_checks"] = verify_v6_coordinate_maps_fd()
    _save_json(res, v6_json_path)

    # --- V6.1: Multi-Topology Library Realizability, Poiseuille Bound & N=100 Audit ---
    if "v6_1_multitopo_audit" not in res:
        res["v6_1_multitopo_audit"] = run_v6_1_multitopo_audit(db_v3, db_v6)
        _save_json(res, v6_json_path)

    # --- V6.1b: Lightweight PyTorch CUDA Conv-VAE vs Direct Parametric SDF TuRBO ---
    if "v6_1b_vae_turbo_benchmark" not in res:
        res["v6_1b_vae_turbo_benchmark"] = run_v6_1b_vae_turbo_benchmark(db_v6, TuRBOOptimizer, seed=42)
        _save_json(res, v6_json_path)

    # --- V6.2: 8D Macro Optimizer Ablation (Nelder-Mead vs TuRBO-1 vs TuRBO-3) ---
    if "v6_2_8d_optimizer_ablation" not in res:
        res["v6_2_8d_optimizer_ablation"] = run_v6_2_8d_optimizer_ablation(db_v6)
        _save_json(res, v6_json_path)

    # Solve M20 & M25 uniform backgrounds once if any EM stage needs them
    need_em = any(k not in res for k in (
        "v6_3_rotator_breakthrough",
        "v6_4_complex_10d_mfturbo",
        "v6_5_circular_mfturbo_vs_v53",
    ))
    bg_m20, bg_m25 = None, None
    if need_em:
        bg_m20 = _solve_bg_em(20)
        bg_m25 = _solve_bg_em(25)
        res["bg_em_refs"] = {
            "m20_rel_res": float(bg_m20["rel_res"]), "m20_ndof": int(bg_m20["ndof"]),
            "m25_rel_res": float(bg_m25["rel_res"]), "m25_ndof": int(bg_m25["ndof"]),
        }

    # --- V6.3: 60-deg Circular Rotator Breakthrough (7D Helical + MF-TuRBO, M20 & M25 EM) ---
    if "v6_3_rotator_breakthrough" not in res:
        res["v6_3_rotator_breakthrough"] = run_v6_3_rotator_breakthrough(db_v6, bg_m20, bg_m25)
        _save_json(res, v6_json_path)

    # --- V6.4: Complex-Shape 10D Azimuthal-Harmonic MF-TuRBO (comp_cloak & comp_conc, M20 & M25 EM) ---
    if "v6_4_complex_10d_mfturbo" not in res:
        res["v6_4_complex_10d_mfturbo"] = run_v6_4_complex_10d_mfturbo(db_v6, bg_m20, bg_m25)
        _save_json(res, v6_json_path)

    # --- V6.5: Multi-Output MF-TuRBO vs V5.3 Scalar-Bias MF-DCO (circ_cloak & circ_conc, M25 EM) ---
    if "v6_5_circular_mfturbo_vs_v53" not in res:
        res["v6_5_circular_mfturbo_vs_v53"] = run_v6_5_circular_mfturbo_vs_v53(db_v6, bg_m20, bg_m25)
        _save_json(res, v6_json_path)

    res["total_wall_time_s"] = float(time.time() - t_start)
    _save_json(res, v6_json_path)

    # --- Generate Publication Figures figV19 - figV21 ---
    generate_all_v6_figures(res, v5_res, v3_res, FIG_DIR)
    print(f"\n[V6 Runner] ALL STAGES COMPLETE in {res['total_wall_time_s']:.1f}s -> {v6_json_path}", flush=True)


if __name__ == "__main__":
    main()
