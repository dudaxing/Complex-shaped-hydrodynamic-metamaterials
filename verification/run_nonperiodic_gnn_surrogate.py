"""Cached Runner for Track C (3x3 Non-Periodic Equivariant Surrogate & Interfacial Tuning).

Usage:
  C:\\ProgramData\\anaconda3\\python.exe -m verification.run_nonperiodic_gnn_surrogate
"""

import hashlib
import json
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .study_nonperiodic_gnn_surrogate import run_track_c_all
from .plot_nonperiodic_gnn_surrogate import plot_figV44_nonperiodic_surrogate


def _fp():
    here = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    with open(os.path.join(here, "study_nonperiodic_gnn_surrogate.py"), "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:16]


def main():
    t0 = time.time()
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, "data")
    fig_dir = os.path.join(here, "figures")
    json_path = os.path.join(data_dir, "track_c_nonperiodic_surrogate_results.json")
    fp = _fp()

    data = None
    if os.path.exists(json_path):
        try:
            c = json.load(open(json_path, encoding="utf-8"))
            if c.get("_code_fingerprint") == fp:
                print(f"[CACHE HIT] Loading Track C (fp={fp})", flush=True)
                data = c
        except Exception:
            data = None

    if data is None:
        print(f"=== Running Track C: 3x3 Non-Periodic Equivariant Surrogate (fp={fp}) ===", flush=True)
        data = run_track_c_all(data_dir, n_workers=24)
        data["_code_fingerprint"] = fp
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"=== Saved Track C results ({data['elapsed_total_s']:.1f}s) -> {json_path} ===", flush=True)

    out_png = os.path.join(fig_dir, "figV44_nonperiodic_3x3_surrogate.png")
    plot_figV44_nonperiodic_surrogate(data, out_png)
    print(f"=== Generated {out_png} ({time.time() - t0:.1f}s total) ===", flush=True)


if __name__ == "__main__":
    main()
