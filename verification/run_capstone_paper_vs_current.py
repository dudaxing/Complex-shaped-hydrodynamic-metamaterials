"""Capstone Benchmark Runner: Original Paper (Zhu et al.) vs. Current Final Version
Across ALL 6 Original-Paper Hydrodynamic Metamaterial Devices.

Usage:
  C:\\ProgramData\\anaconda3\\python.exe -m verification.run_capstone_paper_vs_current
  C:\\ProgramData\\anaconda3\\python.exe -m verification.run_capstone_paper_vs_current --replot
  C:\\ProgramData\\anaconda3\\python.exe -m verification.run_capstone_paper_vs_current --force
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import json
import time
import hashlib
import argparse
import numpy as np

from .study_ellipse_reachability import ALL_SIX_DEVICES
from .study_capstone_paper_vs_current import run_all6_capstone_benchmark
from .plot_capstone_paper_vs_current import generate_all_capstone_figures


DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")
PAPER50_PATH = os.path.join(os.path.dirname(__file__), "..", "reproduction", "data", "stokes_database_50x50.npz")
CACHE_JSON = os.path.join(DATA_DIR, "capstone_paper_vs_current_results.json")


def _compute_fingerprint():
    h = hashlib.sha256()
    here = os.path.dirname(__file__)
    for fname in ("study_capstone_paper_vs_current.py", "run_capstone_paper_vs_current.py"):
        with open(os.path.join(here, fname), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def _load_generational_refs():
    """Extract verified generational reference metrics from cached V2, V3, V6-TOMAS, 4-Family & Active-9D JSONs."""
    v2 = json.load(open(os.path.join(DATA_DIR, "verification_v2_results.json"), encoding="utf-8"))
    v3 = json.load(open(os.path.join(DATA_DIR, "verification_v3_results.json"), encoding="utf-8"))
    v6 = json.load(open(os.path.join(DATA_DIR, "verification_v6_tomas_results.json"), encoding="utf-8"))
    f4 = json.load(open(os.path.join(DATA_DIR, "four_family_reachability_results.json"), encoding="utf-8"))

    v2_dev = v2["v2_5_6_three_gen_1000x1000_omni_em"]["devices"]
    v3_dev = v3["v3_3_full_1000x1000_em"]["devices"]

    v2_gen2_L = {}
    v3_best_L = {}
    paper_true_unit_dspd = {}
    for dk in ALL_SIX_DEVICES:
        d2 = v2_dev[dk]["Gen2_fixed_lattice_spd"]
        v2_gen2_L[dk] = float(np.hypot(d2["E_worst"], d2["J_core_spectral"]))
        cands_v3 = []
        for k, d3 in v3_dev[dk].items():
            if isinstance(d3, dict) and "E_worst" in d3:
                cands_v3.append(float(np.hypot(d3["E_worst"], d3["J_core_spectral"])))
        v3_best_L[dk] = float(min(cands_v3))
        # Exact true fixed-lattice unit-cell d_SPD of original paper's 50x50 design from F4
        f4_row = f4["f4_six_devices"]["paper_fields"][dk]
        paper_true_unit_dspd[dk] = float(f4_row["Paper50_TrueLattice"]["mean_d_spd"])

    v6_rot_iters = v6["v6_b5_dual_track_em"]["circ_rot_helical_codesign"]["V6B_Hybrid_TOMAS_Helical"]["iterations"]
    v6_circ_rot_deg = float(max(it["em_m20"]["polar_rot_deg"] for it in v6_rot_iters))

    return {
        "v2_gen2_L": v2_gen2_L,
        "v3_best_L": v3_best_L,
        "paper_true_unit_dspd": paper_true_unit_dspd,
        "v2_circ_rot_deg": float(v2_dev["circ_rot"]["Gen3_mindist_lattice_spd"]["polar_rot_deg"]),
        "v3_circ_rot_deg": float(v3_dev["circ_rot"]["V3_ext_mindist"]["polar_rot_deg"]),
        "v6_circ_rot_deg": v6_circ_rot_deg,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replot", action="store_true", help="Re-render figV30-figV33 from cached JSON only")
    parser.add_argument("--force", action="store_true", help="Force full re-run ignoring cache fingerprint")
    args = parser.parse_args()

    fp = _compute_fingerprint()
    data = None
    if os.path.exists(CACHE_JSON) and not args.force:
        cached = json.load(open(CACHE_JSON, encoding="utf-8"))
        if args.replot or cached.get("source_fingerprint") == fp:
            print(f"[Capstone] Loaded cached results (fp={cached.get('source_fingerprint')})", flush=True)
            data = cached

    if data is None:
        t0 = time.time()
        print(f"[Capstone] Running full All-6-Devices M20 Benchmark (fp={fp})...", flush=True)
        res = run_all6_capstone_benchmark(PAPER50_PATH, DATA_DIR, M_cell=20)
        res["source_fingerprint"] = fp
        res["elapsed_total_s"] = float(time.time() - t0)
        res["generational_refs"] = _load_generational_refs()
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(CACHE_JSON, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        data = res
        print(f"[Capstone] Saved {CACHE_JSON} in {res['elapsed_total_s']:.1f}s", flush=True)
    elif "generational_refs" not in data:
        data["generational_refs"] = _load_generational_refs()
        with open(CACHE_JSON, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)

    print("[Capstone] Rendering publication figures figV30 - figV33...", flush=True)
    paths = generate_all_capstone_figures(data, FIG_DIR)
    for k, p in paths.items():
        print(f"  Saved {k}: {p}", flush=True)

    # Print crisp 6-device executive summary table
    print("\n=== CAPSTONE ALL-6-DEVICES EXECUTIVE SUMMARY (1000x1000 M20 STOKES EM) ===", flush=True)
    hdr = f"{'Device':11s} | {'Paper L':>7s} -> {'Curr L':>7s} ({'ΔL':>6s}) | {'Paper E':>7s} -> {'Curr E':>7s} | {'Paper Core':>14s} -> {'Curr Core':>14s} | {'h/g (um)':>10s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for dk in ALL_SIX_DEVICES:
        p = data["devices"][dk]["Paper_Original"]
        c = data["devices"][dk]["Current_Full_CoDesign"]
        imp = data["devices"][dk]["improvement_pct"]
        if "rot" in dk:
            ps = f"{p['polar_rot_deg']:+6.2f}°/{p['polar_iso_gain']:.2f}"
            cs = f"{c['polar_rot_deg']:+6.2f}°/{c['polar_iso_gain']:.2f}"
        else:
            ps = f"g={p['polar_iso_gain']:.3f}/{p['polar_rot_deg']:+.1f}°"
            cs = f"g={c['polar_iso_gain']:.3f}/{c['polar_rot_deg']:+.1f}°"
        print(f"{dk:11s} | {p['L_comb']:7.4f} -> {c['L_comb']:7.4f} ({-imp['L_comb_reduction_pct']:+5.1f}%) | "
              f"{p['E_worst']:7.4f} -> {c['E_worst']:7.4f} | {ps:>14s} -> {cs:>14s} | "
              f"{c['h_eff_min_um']:4.1f}/{c['min_clearance_um']:4.1f} {'✓' if c['dual_8um_pass'] else '✗'}", flush=True)


if __name__ == "__main__":
    main()
