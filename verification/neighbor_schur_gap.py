"""Periodic narrowing-gap check for opposite orientations of equal square pillars."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[k] = "1"

import numpy as np

from .neighbor_schur import direct, relative


OUTPUT = Path(__file__).with_name("data")/"neighbor_schur_gap.json"
THETA = np.pi/8


def equal_squares(w=.68):
    a, b = ((0, w, w, sign*THETA) for sign in (1, -1))
    return {"uniform": ((a, a), (a, a)), "stripe": ((a, a), (b, b)),
            "checker": ((a, b), (b, a))}


def _run(job):
    m, delta = job
    width = (1-delta)/(np.cos(THETA)+np.sin(THETA))
    cases = equal_squares(width)
    row = dict(m=m, gap=delta, width=width, gap_mesh_intervals=delta*m)
    for name, t in (("uniform", ((cases["uniform"][0][0],),)), ("checker", cases["checker"])):
        _, avg, diag = direct(t, m, True)
        k = avg.mean(axis=(0, 1))
        scalar = np.trace(k)/2
        iso = relative(k, scalar*np.eye(2))
        if (iso > 1.e-8 or scalar <= 0 or diag["direct_residual"] > 1.e-8
                or diag["energy_error"] > 1.e-8):
            raise ArithmeticError("periodic Stokes check failed")
        row[name] = dict(k=scalar, isotropy_error=iso, **diag)
    a, b = row["uniform"]["k"], row["checker"]["k"]
    row.update(checker_over_gap2=b/delta**2, ratio=b/a,
               minimax_relative_lower=abs(a-b)/(a+b),
               minimax_d_AI_lower=abs(np.log(a/b))/np.sqrt(2))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    args = ap.parse_args()
    gaps = (.24, .18, .12, .09, .06, .045, .03)
    jobs = [(m, d) for m in (80, 120, 160) for d in gaps]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(_run, jobs):
            if rows and r["m"] == rows[-1]["m"]:
                r["gap_slope"] = (np.log(r["checker"]["k"]/rows[-1]["checker"]["k"])
                                  / np.log(r["gap"]/rows[-1]["gap"]))
            rows.append(r)
            print(r["m"], r["gap"], r["ratio"], r["checker_over_gap2"], flush=True)
    out = dict(theta_rad=THETA, pitch=1., rows=rows)
    OUTPUT.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
