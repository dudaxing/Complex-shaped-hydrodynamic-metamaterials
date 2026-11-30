"""1-to-1 Paper Cases Comparison Runner (Figs. 3, 4, 5, 6 & 7 of Zhu et al., IJHMT 2026).

Usage:
  C:\\ProgramData\\anaconda3\\python.exe -m verification.run_paper_cases_comparison
  C:\\ProgramData\\anaconda3\\python.exe -m verification.run_paper_cases_comparison --replot
  C:\\ProgramData\\anaconda3\\python.exe -m verification.run_paper_cases_comparison --force
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import hashlib
import argparse
import numpy as np

from .study_paper_cases_comparison import run_complete_paper_cases_comparison
from .plot_paper_cases_comparison import generate_all_paper_aligned_figures


DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")
PAPER50_PATH = os.path.join(os.path.dirname(__file__), "..", "reproduction", "data", "stokes_database_50x50.npz")
CACHE_JSON = os.path.join(DATA_DIR, "paper_cases_comparison_results.json")
CACHE_NPZ  = os.path.join(DATA_DIR, "paper_cases_fields_cache.npz")


def _fingerprint():
    h = hashlib.sha256()
    here = os.path.dirname(__file__)
    for fn in ("study_paper_cases_comparison.py", "run_paper_cases_comparison.py"):
        with open(os.path.join(here, fn), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replot", action="store_true", help="Re-render figV34-figV37 from cached JSON/NPZ")
    parser.add_argument("--force", action="store_true", help="Force full recomputation")
    args = parser.parse_args()

    fp = _fingerprint()
    data, npz = None, None
    if os.path.exists(CACHE_JSON) and os.path.exists(CACHE_NPZ) and not args.force:
        cached = json.load(open(CACHE_JSON, encoding="utf-8"))
        if args.replot or cached.get("source_fingerprint") == fp:
            print(f"[PaperCases] Loaded cached JSON+NPZ (fp={cached.get('source_fingerprint')})", flush=True)
            data = cached
            npz = dict(np.load(CACHE_NPZ))

    if data is None:
        print(f"[PaperCases] Running 1-to-1 comparison across ALL paper cases (fp={fp})...", flush=True)
        res, npz_store = run_complete_paper_cases_comparison(PAPER50_PATH, DATA_DIR, M_cell=20, n_workers=16)
        res["source_fingerprint"] = fp
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(CACHE_JSON, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        np.savez_compressed(CACHE_NPZ, **npz_store)
        data = res
        npz = npz_store
        print(f"[PaperCases] Saved {CACHE_JSON} & {CACHE_NPZ} in {res['elapsed_s']:.1f}s", flush=True)

    print("[PaperCases] Generating paper-aligned figures figV34 - figV37...", flush=True)
    paths = generate_all_paper_aligned_figures(data, npz, FIG_DIR)
    for k, p in paths.items():
        print(f"  Saved {k}: {p}", flush=True)

    # Print crisp 1-to-1 summary across Fig. 4 (3 units) and Figs. 5 & 7 (all 9 flow cases)
    print("\n=== PAPER FIG. 4: FUNCTIONAL UNIT VALIDATION (kappa_1, kappa_2, kappa_3) ===", flush=True)
    for k, d in data["fig4_unit_validation"].items():
        print(f"  {k}: Paper Fixed-Lat RMS={d['paper_fixed_lattice']['diag_rms_mPa']:5.2f} mPa (d_SPD={d['paper_match']['true_fixed_lattice_d_spd']:.3f}) | "
              f"Paper Rot-Slab RMS={d['paper_rotated_slab']['diag_rms_mPa']:4.2f} mPa | "
              f"Curr Fixed-Lat ({d['curr_match']['shape_name']}, >=8um) RMS={d['curr_fixed_lattice']['diag_rms_mPa']:4.2f} mPa "
              f"(d_SPD={d['curr_match']['true_fixed_lattice_d_spd']:.4f}, -{d['curr_fixed_lattice']['rms_reduction_vs_paper_fixed_pct']:.1f}%)",
              flush=True)

    print("\n=== PAPER FIGS. 5 & 7: ALL 9 FLOW CASES (EXACT 1.0 Pa NO-SLIP BCs) ===", flush=True)
    hdr = f"{'Case':14s} | {'Cont (g / rot)':>15s} | {'Paper EM (g/rot, PerfErr, Ext, Obs)':>38s} | {'Curr EM (g/rot, PerfErr, Ext, Obs)':>38s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for ckey, c in data["figs5_7_all9_cases"].items():
        cm, mp, mc = c["continuum"], c["paper_em"], c["curr_em"]
        print(f"{ckey:14s} | {cm['core_grad_ratio']:5.3f} / {cm['core_rot_deg']:+5.1f}° | "
              f"{mp['core_grad_ratio']:5.3f}/{mp['core_rot_deg']:+5.1f}°, {mp['paper_perf_error_pct']:5.2f}%, {mp['ext_p_rms_mPa']:5.2f}, {mp['obs_line_rms_mPa']:5.2f} | "
              f"{mc['core_grad_ratio']:5.3f}/{mc['core_rot_deg']:+5.1f}°, {mc['paper_perf_error_pct']:5.2f}%, {mc['ext_p_rms_mPa']:5.2f}, {mc['obs_line_rms_mPa']:5.2f}",
              flush=True)


if __name__ == "__main__":
    main()
