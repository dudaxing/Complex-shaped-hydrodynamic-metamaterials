"""Cached Runner for Track B (B1 TOMAS Layer-3 Differentiable Opt + B2 2-Louver & Hexagonal D6).

Usage:
  C:\\ProgramData\\anaconda3\\python.exe -m verification.run_layer3_and_lattice
"""

import hashlib
import json
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .study_layer3_and_lattice_breakthrough import run_track_b_all
from .plot_layer3_and_lattice import plot_figV43_layer3_and_lattice


def _fp():
    here = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    with open(os.path.join(here, "study_layer3_and_lattice_breakthrough.py"), "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:16]


def main():
    t0 = time.time()
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, "data")
    fig_dir = os.path.join(here, "figures")
    json_path = os.path.join(data_dir, "track_b_layer3_lattice_results.json")
    hex_npz = os.path.join(data_dir, "track_b_hex_rotator_layout.npz")
    fp = _fp()

    data = None
    if os.path.exists(json_path) and os.path.exists(hex_npz):
        try:
            c = json.load(open(json_path, encoding="utf-8"))
            if c.get("_code_fingerprint") == fp:
                print(f"[CACHE HIT] Loading Track B (fp={fp})", flush=True)
                data = c
        except Exception:
            data = None

    if data is None:
        print(f"=== Running Track B (B1 Layer-3 + B2 2-Louver & Hexagonal D6, fp={fp}) ===", flush=True)
        data = run_track_b_all(data_dir, n_workers=24)
        data["_code_fingerprint"] = fp
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"=== Saved Track B results ({data['elapsed_total_s']:.1f}s) -> {json_path} ===", flush=True)

    out_png = os.path.join(fig_dir, "figV43_layer3_and_lattice_breakthrough.png")
    plot_figV43_layer3_and_lattice(data, hex_npz, out_png)
    print(f"=== Generated {out_png} ({time.time() - t0:.1f}s total) ===", flush=True)


if __name__ == "__main__":
    main()
