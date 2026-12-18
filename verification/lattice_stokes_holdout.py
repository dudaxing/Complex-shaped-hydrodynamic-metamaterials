"""Direct angular holdouts on a fixed square lattice of unit pitch.

Run from the repository root with python -m verification.lattice_stokes_holdout.
Each row comes from a separate two-force periodic Stokes solve. Angles in the
fundamental sector are split before fitting. The two out-of-sector solves at
each resolution only test lattice symmetries.
"""

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .study_microscale import solve_periodic_stokes_full_tensor


def _ellipse_axes(fraction, aspect):
    h = math.sqrt(4 * fraction / (math.pi * aspect))
    return aspect * h, h


# Full diameters / side lengths as fractions of the lattice pitch.
# The first two rows use the 2:1 ellipse solid fractions of Larson & Higdon
# (1987), Fig. 10, DOI 10.1017/S0022112087001149. The circle is area-matched
# to the square. No measured or digitized permeability enters the solver.
CASES = {
    "ellipse_ar2_f05": ("ellipse", *_ellipse_axes(0.05, 2)),
    "ellipse_ar2_f30": ("ellipse", *_ellipse_axes(0.30, 2)),
    "ellipse_slender": ("ellipse", 0.84, 0.16),
    "rectangle": ("rectangle", 0.70, 0.40),
    "square": ("square", 0.56, 0.56),
    "circle": ("circle", *_ellipse_axes(0.56**2, 1)),
}
TRAIN = (0.0, 22.5, 45.0)
TEST = tuple(5.625 * i for i in (1, 2, 3, 5, 6, 7))
CHECK_ANGLE = 11.25
CHECKS = {"reflection": -CHECK_ANGLE, "quarter_turn": CHECK_ANGLE + 90.0}
OUTPUT = Path(__file__).with_name("data") / "lattice_stokes_holdout_results.json"


def _ellipse_distance(x, y, a, b):
    """Signed Euclidean distance to a centered ellipse of semiaxes a >= b."""
    if a == b:
        return np.hypot(x, y) - a
    x, y = np.abs(x), np.abs(y)
    # For the closest boundary point q, q_i = a_i^2 x_i/(lambda+a_i^2).
    # Solve |q/(a,b)|=1 by bisection on t=lambda+b^2. On the major axis,
    # t=0 is allowed. Reconstruct q_y from the ellipse when t is tiny.
    diff = a*a - b*b
    ax, by = a*x, b*y
    lo = np.maximum(by, ax - diff)
    hi = np.hypot(ax, by)
    for _ in range(48):
        mid = (lo + hi) * 0.5
        outside = (ax / (mid + diff))**2 + (by / np.maximum(mid, 1e-30))**2 > 1
        lo, hi = np.where(outside, mid, lo), np.where(outside, hi, mid)
    qx_norm = np.minimum(ax / (hi + diff), 1.0)
    qy_norm = np.where(hi < 1e-7, np.sqrt(1 - qx_norm**2), by / np.maximum(hi, 1e-30))
    d = np.hypot(x - a*qx_norm, y - b*qy_norm)
    return np.where((x/a)**2 + (y/b)**2 <= 1, -d, d)


def periodic_ellipse_sdf(X, Y, w, h, theta):
    """Evaluate the nearest periodic ellipse, including across cell edges."""
    if not 0 < h <= w < 1:
        raise ValueError("This geometry requires 0 < h <= w < 1 pitch")
    c, s = math.cos(theta), math.sin(theta)
    a, b = w/2, h/2

    def distance(x, y):
        return _ellipse_distance(c*x + s*y, -s*x + c*y, a, b)

    x0, y0 = X - 0.5, Y - 0.5
    d = distance(x0, y0)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if i == 0 and j == 0:
                continue
            x, y = x0 - i, y0 - j
            # The circumscribed disk gives a lower bound for each image.
            mask = x*x + y*y < (d + a)**2
            if mask.any():
                d[mask] = np.minimum(d[mask], distance(x[mask], y[mask]))
    return d


def _solve(job):
    case, n, angle = job
    shape, w, h = CASES[case]
    curved = shape in ("ellipse", "circle")
    # Use the same SuperLU backend at every resolution. PARDISO mtype=11
    # failed the residual check for the slender ellipse at N=160, -11.25°.
    result = solve_periodic_stokes_full_tensor(
        w, h, math.radians(angle), N=n, use_cutcell=True, alpha_min=0.05,
        periodic_sdf=periodic_ellipse_sdf if curved else None, force_superlu=True,
    )
    if (not np.isfinite(list(result.values())).all() or result["rel_res"] > 1e-8
            or result["sym_err"] > 1e-10 or np.linalg.eigvalsh(_tensor(result))[0] <= 0):
        raise RuntimeError(f"Invalid periodic solution for {job}: {result}")
    return {
        "case": case, "shape": shape, "w": w, "h": h,
        "solid_fraction": (math.pi/4 if curved else 1.0) * w * h,
        "N": n, "angle_deg": angle,
        "split": "train" if angle in TRAIN else "test" if angle in TEST else "symmetry",
        **{k: result[k] for k in ("Kxx", "Kxy", "Kyy", "rel_res", "sym_err", "porosity")},
    }


def _tensor(r):
    return np.array([[r["Kxx"], r["Kxy"]], [r["Kxy"], r["Kyy"]]])


def _relative_error(value, reference):
    return float(np.linalg.norm(value - reference) / np.linalg.norm(reference))


def _audit(rows):
    covariance, mesh = [], []
    transforms = {"reflection": np.diag([1, -1]), "quarter_turn": np.array([[0, -1], [1, 0]])}
    for case in CASES:
        previous = None
        for n in sorted({r["N"] for r in rows if r["case"] == case}):
            K = {r["angle_deg"]: _tensor(r) for r in rows if r["case"] == case and r["N"] == n}
            errs = {name: _relative_error(K[CHECKS[name]], Q @ K[CHECK_ANGLE] @ Q.T)
                    for name, Q in transforms.items()}
            if max(errs.values()) > 1e-8:
                raise RuntimeError(f"D4 covariance failed for {case} at N={n}: {errs}")
            covariance.append({"case": case, "N": n, **errs})
            if previous is not None:
                n0, K0 = previous
                errors = [_relative_error(K0[t], K[t]) for t in TRAIN + TEST]
                mesh.append({"case": case, "N_coarse": n0, "N_fine": n,
                             "max_rel_frobenius": max(errors), "mean_rel_frobenius": float(np.mean(errors))})
            previous = n, K
    return covariance, mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 6))
    args = parser.parse_args()
    angles = sorted(TRAIN + TEST) + list(CHECKS.values())
    jobs = [(case, n, angle) for case, (shape, _, _) in CASES.items()
            for n in ((80, 160, 240) if shape == "ellipse" else (80, 160))
            for angle in angles]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_solve, jobs))
    covariance, mesh = _audit(rows)
    output = {
        "normalization": "K/a^2, square lattice pitch a=1. Widths and heights are full lengths divided by a.",
        "angle_convention": "CCW from +x. Only the inclusion rotates. The square lattice stays fixed.",
        "solver": "study_microscale.solve_periodic_stokes_full_tensor, periodic MAC, cut cells, alpha_min=0.05, SuperLU",
        "train_deg": TRAIN, "test_deg": TEST,
        "symmetry_reference_deg": CHECK_ANGLE, "symmetry_checks_deg": CHECKS,
        "covariance_rel_frobenius": covariance,
        "mesh_change_on_train_and_test": mesh,
        "rows": rows,
    }
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} independent Stokes tensors to {OUTPUT}")


if __name__ == "__main__":
    # Child processes import NumPy and MKL after these limits have been set.
    for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"
    main()
