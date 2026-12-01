"""End-to-End Cached Runner for the 5-Member Microscale Study:
  Independent Exploration (S1 Ellipse, S2 Capsule, S3 Superellipse, S4 Fish, S5 Gielis-9D)
  -> Head-to-Head Comparison vs. S0 Rectangle Baseline -> 5-Member Simultaneous Integration.

Usage:
  C:\\ProgramData\\anaconda3\\python.exe -m verification.run_five_member_integration
"""

import hashlib
import json
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .study_five_member_integration import run_all_five_member_study
from .plot_five_member_integration import generate_all_five_member_figures


def _code_fingerprint():
    here = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for fn in ("study_five_member_integration.py",):
        with open(os.path.join(here, fn), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def main():
    t0 = time.time()
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, "data")
    fig_dir = os.path.join(here, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    json_path = os.path.join(data_dir, "five_member_integration_results.json")
    showcase_path = os.path.join(data_dir, "five_member_showcase_designs.npz")
    fp = _code_fingerprint()

    data = None
    if os.path.exists(json_path) and os.path.exists(showcase_path):
        try:
            cached = json.load(open(json_path, encoding="utf-8"))
            if cached.get("_code_fingerprint") == fp:
                print(f"[CACHE HIT] Loading verified 5-member study (fp={fp}) from {json_path}", flush=True)
                data = cached
        except Exception:
            data = None

    if data is None:
        print(f"=== Running 5-Member Independent Exploration & Simultaneous Integration (fp={fp}) ===", flush=True)
        data = run_all_five_member_study(data_dir, n_workers=24)
        data["_code_fingerprint"] = fp
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"=== Saved results ({data['elapsed_total_s']:.1f}s) -> {json_path} ===", flush=True)

    p39, p40, p41 = generate_all_five_member_figures(data, showcase_path, fig_dir)
    print(f"=== Figures generated in {time.time() - t0:.1f}s total ===", flush=True)
    for p in (p39, p40, p41):
        print(f"  -> {p}", flush=True)


if __name__ == "__main__":
    main()
