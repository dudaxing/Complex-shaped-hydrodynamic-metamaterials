"""Master runner for the Comprehensive Ellipse-Only vs. Original Paper Reachable-Space Study.

Computes/caches the dense N=40 full-tensor Ellipse database, executes all six quantitative
comparison modules (E1-E6), archives JSON results with a SHA-256 source fingerprint, and
generates publication figures figV22-figV24.
"""

import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from verification.study_ellipse_reachability import (
    convert_rect_db_to_unified,
    build_or_load_dense_ellipse_db,
    run_e1_3d_space_comparison,
    run_e2_directional_and_2d_maps,
    run_e3_rotation_coupling_physics,
    run_e4_six_devices_audit,
    run_e5_mesh_convergence,
    run_e6_pore_scale_em_benchmark,
)
from verification.plot_ellipse_reachability import generate_all_ellipse_figures


def _compute_fingerprint():
    h = hashlib.sha256()
    for rel in (
        "verification/study_ellipse_reachability.py",
    ):
        p = os.path.join(ROOT, rel)
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def main(force_recompute=False, replot_only=False, n_workers=24):
    t_all = time.time()
    data_dir = os.path.join(ROOT, "verification", "data")
    fig_dir  = os.path.join(ROOT, "verification", "figures")
    paper50_path = os.path.join(ROOT, "reproduction", "data", "stokes_database_50x50.npz")
    v2_rect_path = os.path.join(data_dir, "stokes_full_tensor_3d_N40.npz")
    v3_rect_path = os.path.join(data_dir, "stokes_full_tensor_v3_extended_N40.npz")
    ell_db_path  = os.path.join(data_dir, "stokes_full_tensor_ellipse_dense_N40.npz")
    res_json_path = os.path.join(data_dir, "ellipse_reachability_results.json")

    fp = _compute_fingerprint()
    if (not force_recompute) and os.path.exists(res_json_path):
        with open(res_json_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if replot_only or cached.get("source_fingerprint") == fp:
            print(f"[Ellipse Study] Cache hit (fp={cached.get('source_fingerprint')}); re-rendering figures...", flush=True)
            generate_all_ellipse_figures(cached, fig_dir)
            print(f"[Ellipse Study] Done in {time.time() - t_all:.2f}s", flush=True)
            return cached

    print(f"=== Comprehensive Ellipse-Only vs. Original Paper Reachable-Space Study (fp={fp}) ===", flush=True)

    # 1. Load V2 & V3 Rectangle baselines and build/load Dense Ellipse DB
    print("\n[Stage 1/6] Loading V2/V3 Rectangle baselines & building Dense Full-Tensor Ellipse DB...", flush=True)
    v2_rect_db = convert_rect_db_to_unified(v2_rect_path)
    v3_rect_db = convert_rect_db_to_unified(v3_rect_path)
    ell_db = build_or_load_dense_ellipse_db(ell_db_path, n_workers=n_workers, force_rebuild=False)
    print(f"  DB sizes -> V2 Rect: {len(v2_rect_db['Kxx'])}, V3 Rect: {len(v3_rect_db['Kxx'])}, "
          f"Dense Ellipse: {len(ell_db['Kxx'])} ({int(ell_db['n_canonical_solves'])} canonical solves)", flush=True)

    # 2. Module E1: 0-deg principal plane, extremal bounds & 3D SPD manifold volume/IoU
    print("\n[Stage 2/6] E1: 0-deg Principal Plane, Extremes & Full 3D (m, xi, psi) SPD Volume/IoU...", flush=True)
    t0 = time.time()
    e1 = run_e1_3d_space_comparison(ell_db, v2_rect_db, v3_rect_db, paper50_path)
    print(f"  E1 finished in {time.time() - t0:.2f}s | K0-matched circle d_bg = {e1['bg_circle_equivalent']['d_bg_um']:.2f} um "
          f"(gap={e1['bg_circle_equivalent']['gap_um']:.2f} um)", flush=True)

    # 3. Module E2: Multi-m directional envelopes, 2D Delta_D maps & 60-deg rotator line
    print("\n[Stage 3/6] E2: Multi-m Directional Envelopes, 2D Gain/Loss Maps & 60-deg Demand Line...", flush=True)
    t0 = time.time()
    e2 = run_e2_directional_and_2d_maps(ell_db, v2_rect_db, v3_rect_db, paper50_path)
    print(f"  E2 finished in {time.time() - t0:.2f}s", flush=True)

    # 4. Module E3: Controlled N=64 fixed-lattice rotation coupling physics
    print("\n[Stage 4/6] E3: N=64 Fixed-Lattice Rotation Coupling & Principal-Axis Locking Audit...", flush=True)
    t0 = time.time()
    e3 = run_e3_rotation_coupling_physics(ell_db, e1["bg_circle_equivalent"], n_workers=n_workers)
    print(f"  E3 finished in {time.time() - t0:.2f}s", flush=True)

    # 5. Module E4: All 6 original-paper devices realizability & clearance audit
    print("\n[Stage 5/6] E4: All 6 Original-Paper Devices Realizability & Clearance Audit...", flush=True)
    t0 = time.time()
    e4 = run_e4_six_devices_audit(ell_db, v2_rect_db, v3_rect_db, paper50_path, n_workers=n_workers)
    print(f"  E4 finished in {time.time() - t0:.2f}s", flush=True)

    # 6. Module E5 & E6: N=40->100->150 convergence + M20 (1000x1000) full Stokes EM
    print("\n[Stage 6/6] E5 (N=100/150 PARDISO Convergence) & E6 (M20 Full Pore-Scale Stokes EM)...", flush=True)
    t0 = time.time()
    e5 = run_e5_mesh_convergence(ell_db, v3_rect_db, e1["bg_circle_equivalent"])
    print(f"  E5 N=150 audit finished in {time.time() - t0:.2f}s", flush=True)
    t0 = time.time()
    e6 = run_e6_pore_scale_em_benchmark(ell_db, v2_rect_db, v3_rect_db, e1["bg_circle_equivalent"], M_cell=20)
    print(f"  E6 M20 EM benchmark finished in {time.time() - t0:.2f}s", flush=True)

    results = {
        "source_fingerprint": fp,
        "elapsed_total_s": float(time.time() - t_all),
        "db_counts": {
            "Paper_V2_Rect": int(len(v2_rect_db["Kxx"])),
            "Ext_V3_Rect": int(len(v3_rect_db["Kxx"])),
            "Dense_Ellipse_total": int(len(ell_db["Kxx"])),
            "Dense_Ellipse_canonical": int(ell_db["n_canonical_solves"]),
        },
        "e1_3d_space": e1,
        "e2_directional": e2,
        "e3_rotation_coupling": e3,
        "e4_six_devices": e4,
        "e5_mesh_convergence": e5,
        "e6_pore_scale_em": e6,
    }
    with open(res_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Archive] Saved {res_json_path}", flush=True)

    generate_all_ellipse_figures(results, fig_dir)
    print(f"\n=== ALL DONE in {time.time() - t_all:.2f}s ===", flush=True)
    return results


if __name__ == "__main__":
    force = ("--force" in sys.argv)
    replot = ("--replot" in sys.argv)
    main(force_recompute=force, replot_only=replot)
