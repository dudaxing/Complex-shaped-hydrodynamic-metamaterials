"""Master runner for the 4-Family Comprehensive Reachable-Space Study
(Original Paper Rect vs. S1 Ellipse vs. S4 Fish vs. S5 Gielis)."""

import hashlib
import json
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from verification.study_ellipse_reachability import convert_rect_db_to_unified
from verification.study_four_family_reachability import (
    build_or_load_dense_s4_fish_db,
    build_or_load_dense_s5_gielis_db,
    run_f1_four_family_3d_space,
    run_f2_directional_and_winner_map,
    run_f3_rotation_coupling_quartet,
    run_f4_six_devices_four_family,
    run_f5_mesh_convergence_s4_s5,
    run_f6_pore_scale_em_s4_s5,
)
from verification.plot_four_family_reachability import generate_all_four_family_figures


def _compute_fingerprint():
    h = hashlib.sha256()
    with open(os.path.join(ROOT, "verification", "study_four_family_reachability.py"), "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:16]


def main(force_recompute=False, replot_only=False, n_workers=24):
    t_all = time.time()
    data_dir = os.path.join(ROOT, "verification", "data")
    fig_dir  = os.path.join(ROOT, "verification", "figures")
    paper50_path  = os.path.join(ROOT, "reproduction", "data", "stokes_database_50x50.npz")
    v2_rect_path  = os.path.join(data_dir, "stokes_full_tensor_3d_N40.npz")
    v3_rect_path  = os.path.join(data_dir, "stokes_full_tensor_v3_extended_N40.npz")
    ell_db_path   = os.path.join(data_dir, "stokes_full_tensor_ellipse_dense_N40.npz")
    fish_db_path  = os.path.join(data_dir, "stokes_full_tensor_s4_fish_dense_N40.npz")
    giel_db_path  = os.path.join(data_dir, "stokes_full_tensor_s5_gielis_dense_N40.npz")
    ell_json_path = os.path.join(data_dir, "ellipse_reachability_results.json")
    out_json_path = os.path.join(data_dir, "four_family_reachability_results.json")

    fp = _compute_fingerprint()
    if (not force_recompute) and os.path.exists(out_json_path):
        with open(out_json_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if replot_only or cached.get("source_fingerprint") == fp:
            print(f"[4-Family Study] Cache hit (fp={cached.get('source_fingerprint')}); re-rendering figures...", flush=True)
            generate_all_four_family_figures(cached, fig_dir)
            print(f"[4-Family Study] Done in {time.time() - t_all:.2f}s", flush=True)
            return cached

    print(f"=== 4-Family Reachable-Space Study: Rect vs. S1 Ellipse vs. S4 Fish vs. S5 Gielis (fp={fp}) ===", flush=True)
    with open(ell_json_path, "r", encoding="utf-8") as f:
        prev_ell_json = json.load(f)

    # Stage 1: Load V2/V3 Rect & Dense S1 Ellipse, build/load Dense S4 Fish & S5 Gielis
    print("\n[Stage 1/6] Loading Rect & S1 Ellipse DBs; building Dense S4 Fish & S5 Gielis DBs...", flush=True)
    v2_rect = convert_rect_db_to_unified(v2_rect_path)
    v3_rect = convert_rect_db_to_unified(v3_rect_path)
    ell_db  = {k: v for k, v in np.load(ell_db_path).items()}
    fish_db = build_or_load_dense_s4_fish_db(fish_db_path, n_workers=n_workers, force_rebuild=False)
    giel_db = build_or_load_dense_s5_gielis_db(giel_db_path, n_workers=n_workers, force_rebuild=False)
    print(f"  DB sizes -> V2 Rect: {len(v2_rect['Kxx'])}, V3 Rect: {len(v3_rect['Kxx'])}, "
          f"S1 Ell: {len(ell_db['Kxx'])}, S4 Fish: {len(fish_db['Kxx'])}, S5 Gielis: {len(giel_db['Kxx'])}", flush=True)

    # Stage 2: F1 3D SPD Volume / IoU / Exclusive Zones
    print("\n[Stage 2/6] F1: 4-Family 0-deg Plane, Extremes & Full 3D SPD Manifold Volume/IoU...", flush=True)
    t0 = time.time()
    f1 = run_f1_four_family_3d_space(v2_rect, v3_rect, ell_db, fish_db, giel_db, paper50_path)
    print(f"  F1 finished in {time.time() - t0:.2f}s", flush=True)

    # Stage 3: F2 Directional Envelopes, 4-Family Winner Map & 60-deg Demand Line
    print("\n[Stage 3/6] F2: Directional Envelopes, 4-Family Winner Map & 60-deg Demand Line...", flush=True)
    t0 = time.time()
    f2 = run_f2_directional_and_winner_map(v2_rect, v3_rect, ell_db, fish_db, giel_db, paper50_path)
    print(f"  F2 finished in {time.time() - t0:.2f}s", flush=True)

    # Stage 4: F3 N=64 Fixed-Lattice Rotation Coupling Quartet
    print("\n[Stage 4/6] F3: N=64 Fixed-Lattice Rotation Coupling Audit (4-Family Quartets)...", flush=True)
    t0 = time.time()
    f3 = run_f3_rotation_coupling_quartet(ell_db, fish_db, giel_db, n_workers=n_workers)
    print(f"  F3 finished in {time.time() - t0:.2f}s", flush=True)

    # Stage 5: F4 All 6 Original-Paper Devices Realizability & Clearance Audit
    print("\n[Stage 5/6] F4: All 6 Original-Paper Devices Realizability & Clearance Audit...", flush=True)
    t0 = time.time()
    f4 = run_f4_six_devices_four_family(v2_rect, v3_rect, ell_db, fish_db, giel_db, prev_ell_json)
    print(f"  F4 finished in {time.time() - t0:.2f}s", flush=True)

    # Stage 6: F5 N=100/150 PARDISO Convergence + F6 M20 Full Stokes EM
    print("\n[Stage 6/6] F5 (N=100/150 PARDISO) & F6 (M20 Full Pore-Scale Stokes EM for Fish & Gielis)...", flush=True)
    t0 = time.time()
    f5 = run_f5_mesh_convergence_s4_s5(fish_db, giel_db, prev_ell_json)
    print(f"  F5 finished in {time.time() - t0:.2f}s", flush=True)
    t0 = time.time()
    f6 = run_f6_pore_scale_em_s4_s5(fish_db, giel_db, prev_ell_json, M_cell=20)
    print(f"  F6 finished in {time.time() - t0:.2f}s", flush=True)

    # Flatten 6-device target cloud cleanly for figV25(a)
    tc_l1, tc_l2 = [], []
    for dk, tv in prev_ell_json["e4_six_devices"]["target_clouds"].items():
        tc_l1.extend(tv["log10_l1"]); tc_l2.extend(tv["log10_l2"])

    results = {
        "source_fingerprint": fp,
        "elapsed_total_s": float(time.time() - t_all),
        "db_counts": {
            "Paper_V2_Rect": int(len(v2_rect["Kxx"])),
            "Ext_V3_Rect":   int(len(v3_rect["Kxx"])),
            "S1_Ellipse":    int(len(ell_db["Kxx"])),
            "S4_Fish":       int(len(fish_db["Kxx"])),
            "S4_Fish_canonical": int(fish_db["n_canonical_solves"]),
            "S5_Gielis":     int(len(giel_db["Kxx"])),
            "S5_Gielis_canonical": int(giel_db["n_canonical_solves"]),
        },
        "target_cloud_summary": {"log10_l1": tc_l1, "log10_l2": tc_l2},
        "f1_3d_space": f1,
        "f2_directional": f2,
        "f3_rotation_coupling": f3,
        "f4_six_devices": f4,
        "f5_mesh_convergence": f5,
        "f6_pore_scale_em": f6,
    }
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Archive] Saved {out_json_path}", flush=True)

    generate_all_four_family_figures(results, fig_dir)
    print(f"\n=== ALL 4-FAMILY STUDY DONE in {time.time() - t_all:.2f}s ===", flush=True)
    return results


if __name__ == "__main__":
    force  = ("--force" in sys.argv)
    replot = ("--replot" in sys.argv)
    main(force_recompute=force, replot_only=replot)
