"""Master runner for the Full Continuous 9D Gielis Matrix-Log SPD Ensemble +
Closed-Loop Active Learning + Parallel CMA-ES Discovery Suite."""

import os
# Prevent OpenMP runtime clash when PyTorch CUDA (libiomp5md) and MKL pypardiso coexist on Windows
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import hashlib
import json
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from verification.study_gielis_active_explorer import (
    run_gielis9d_active_discovery,
    verify_active_gielis_champions_n150,
    verify_active_gielis_m20_em,
)
from verification.plot_gielis_active_explorer import generate_all_gielis9d_figures


def _compute_fingerprint():
    h = hashlib.sha256()
    with open(os.path.join(ROOT, "verification", "study_gielis_active_explorer.py"), "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:16]


def main(force_recompute=False, replot_only=False, n_workers=24):
    t_all = time.time()
    data_dir = os.path.join(ROOT, "verification", "data")
    fig_dir  = os.path.join(ROOT, "verification", "figures")
    s5_preset_path  = os.path.join(data_dir, "stokes_full_tensor_s5_gielis_dense_N40.npz")
    active_db_path  = os.path.join(data_dir, "stokes_full_tensor_gielis_active9d_N40.npz")
    four_fam_json_p = os.path.join(data_dir, "four_family_reachability_results.json")
    out_json_path   = os.path.join(data_dir, "gielis9d_active_discovery_results.json")

    fp = _compute_fingerprint()
    if (not force_recompute) and os.path.exists(out_json_path):
        with open(out_json_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if replot_only or cached.get("source_fingerprint") == fp:
            print(f"[Gielis-9D Active] Cache hit (fp={cached.get('source_fingerprint')}); re-rendering figures...", flush=True)
            generate_all_gielis9d_figures(cached, fig_dir)
            print(f"[Gielis-9D Active] Done in {time.time() - t_all:.2f}s", flush=True)
            return cached

    print(f"=== Full Continuous 9D Gielis Matrix-Log SPD Ensemble + Active Learning + CMA-ES (fp={fp}) ===", flush=True)
    with open(four_fam_json_p, "r", encoding="utf-8") as f:
        four_fam = json.load(f)

    # 1. Run 6-round Active Learning + 5 Parallel CMA-ES Campaigns
    print("\n[Stage 1/3] Closed-Loop Active Learning (6 Rounds) + Parallel 24-Core CMA-ES...", flush=True)
    active_db, act_res = run_gielis9d_active_discovery(
        s5_preset_path, active_db_path, n_rounds=6, n_lhs_seeds=1800, n_workers=n_workers, force_rebuild=force_recompute
    )

    # 2. High-Res N=40 -> N=100 -> N=150 PARDISO Verification
    print("\n[Stage 2/3] N=40 -> N=100 -> N=150 PARDISO Confirmation of Active-9D Champions...", flush=True)
    k0_by_N = {int(k[1:]): float(v) for k, v in four_fam["f5_mesh_convergence"]["k0_by_N"].items()}
    n150_recs = verify_active_gielis_champions_n150(active_db, k0_by_N)

    # 3. Full Pore-Scale M20 Stokes EM Confirmation
    print("\n[Stage 3/3] End-to-End 1000x1000 (M20) Stokes EM Verification...", flush=True)
    em_res = verify_active_gielis_m20_em(active_db, four_fam, M_cell=20)

    # Compact reference baselines from four_family_reachability_results.json for clean plotting
    v3d_ref = four_fam["f1_3d_space"]["volume_3d_tol012"]["per_db"]
    ref_pack = {
        "vol_3d": {
            k: {"frac": v3d_ref[k]["voxel_frac"] * 100.0, "vol": v3d_ref[k]["riemann_vol"]}
            for k in ("Paper_V2_Rect", "Ext_V3_Rect", "S1_Ellipse", "S4_Fish", "Rect_RegII")
        },
        "rot60_V3Rect_RegI": four_fam["f2_directional"]["rotator_60_line"]["curves"]["Ext_V3_Rect"]["d_spd"],
        "rot60_S1Ell_RegI":  four_fam["f2_directional"]["rotator_60_line"]["curves"]["S1_Ellipse"]["d_spd"],
        "all_angle_V3Rect":  four_fam["f1_3d_space"]["mx_all_angle"]["Ext_V3_Rect"],
        "m20_em_benchmarks": {
            k: four_fam["f6_pore_scale_em"]["benchmarks"][k]
            for k in (
                "circ_cloak_paper_V3Rect", "circ_cloak_paper_GielisRegI",
                "circ_rot_paper_V3Rect", "circ_rot_paper_GielisRegI",
                "circ_rot_log_RectRegII", "circ_rot_log_GielisRegII",
                "comp_cloak_paper_RectRegII", "comp_cloak_paper_GielisRegII",
            )
        },
    }

    results = {
        "source_fingerprint": fp,
        "elapsed_total_s": float(time.time() - t_all),
        "active_discovery": act_res,
        "n150_verification": n150_recs,
        "m20_em_verification": em_res,
        "reference_baselines": ref_pack,
    }
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Archive] Saved {out_json_path}", flush=True)

    generate_all_gielis9d_figures(results, fig_dir)
    print(f"\n=== ALL GIELIS-9D ACTIVE DISCOVERY DONE in {time.time() - t_all:.2f}s ===", flush=True)
    return results


if __name__ == "__main__":
    force  = ("--force" in sys.argv)
    replot = ("--replot" in sys.argv)
    main(force_recompute=force, replot_only=replot)
