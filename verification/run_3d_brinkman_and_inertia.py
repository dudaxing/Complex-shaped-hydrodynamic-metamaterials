"""Cached Runner for Track A (2.5D Hele-Shaw Brinkman & Finite-Reynolds Navier-Stokes).

Usage:
  C:\\ProgramData\\anaconda3\\python.exe -m verification.run_3d_brinkman_and_inertia
"""

import hashlib
import json
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .study_3d_brinkman_and_inertia import run_track_a_all
from .plot_3d_brinkman_and_inertia import plot_figV42_brinkman_and_reynolds


def _fp():
    here = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    with open(os.path.join(here, "study_3d_brinkman_and_inertia.py"), "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:16]


def main():
    t0 = time.time()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))
    data_dir = os.path.join(here, "data")
    fig_dir = os.path.join(here, "figures")
    paper50_path = os.path.join(root, "reproduction", "data", "stokes_database_50x50.npz")
    json_path = os.path.join(data_dir, "track_a_brinkman_reynolds_results.json")
    fp = _fp()

    data = None
    if os.path.exists(json_path):
        try:
            c = json.load(open(json_path, encoding="utf-8"))
            if c.get("_code_fingerprint") == fp:
                print(f"[CACHE HIT] Loading Track A (fp={fp})", flush=True)
                data = c
        except Exception:
            data = None

    if data is None:
        print(f"=== Running Track A: 2.5D Hele-Shaw Brinkman & Finite-Re Navier-Stokes (fp={fp}) ===", flush=True)
        data = run_track_a_all(data_dir, paper50_path)
        data["_code_fingerprint"] = fp
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"=== Saved Track A results ({data['elapsed_total_s']:.1f}s) -> {json_path} ===", flush=True)

    out_png = os.path.join(fig_dir, "figV42_hele_shaw_brinkman_and_reynolds.png")
    plot_figV42_brinkman_and_reynolds(data, out_png)
    print(f"=== Generated {out_png} ({time.time() - t0:.1f}s total) ===", flush=True)


if __name__ == "__main__":
    main()
