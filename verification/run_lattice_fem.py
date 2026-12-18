"""Generate all independent finite-element samples used in the lattice study."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import itertools
import json
import math
import os

from .lattice_fem import solve


def jobs():
    # Fixed-area perturbations. No mirrored angle is substituted for a solve.
    for n, phi, s, level, phase in itertools.product(
            (4, 6), (.15, .30), (.01, .02, .04, .08, .16), (8, 16, 24),
            (0., .35, .5, 1.)):
        yield n, phi, s, level, phase
    for n, phi, level, i in itertools.product((4, 6), (.05, .30), (8, 16, 24), range(9)):
        yield n, phi, math.log(2)/2, level, i/8
    for n, phi, level in itertools.product((4, 6), (.15, .30), (8, 16, 24)):
        yield n, phi, 0., level, 0.


def compute(args):
    n, phi, s, level, phase = args
    theta = phase*math.pi/n
    k, diag = solve(n, phi, s, theta, sides=level, layers=level*5//8)
    if diag["residual"] > 1e-8 or diag["reciprocity"] > 1e-8:
        raise ArithmeticError((args, diag))
    return dict(n=n, fraction=phi, s=s, level=level, phase=phase,
                Kxx=float(k[0, 0]), Kxy=float(k[0, 1]), Kyy=float(k[1, 1]), **diag)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = "1"
    tasks = list(jobs())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for i, row in enumerate(pool.map(compute, tasks), 1):
            rows.append(row)
            if i % 40 == 0:
                print(i, "/", len(tasks), flush=True)
    out = Path(__file__).parent / "data" / "lattice_fem_results.json"
    out.write_text(json.dumps(dict(units="cell area = viscosity = 1, theta = phase*pi/n",
                                   rows=rows), indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(len(rows), "samples saved to", out)


if __name__ == "__main__":
    main()
