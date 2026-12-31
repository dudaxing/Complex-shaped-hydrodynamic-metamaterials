"""Matched work plan and isolated whole-device rerun adapter for the gap study."""
from pathlib import Path
import json
import os
import subprocess
import sys
import numpy as np

from .conc_inputs import case, KEYS
from .conc_batch import label, CASES
from .gap_model import DEVICES, DEPTH, BUDGET
from .neighbor_fields import geometry_id

FIT = ((4, 1), (6, 0), (6, 1), (8, 0), (8, 1), (12, 0))


def beam(root, d):
    path = Path(root)/f"beam_{d}.npz"
    rows = {}
    with np.load(path, allow_pickle=False) as data:
        for row in json.loads(str(data["ledger"])):
            v = row["tag"]
            pair = data[v+"_sid"], data[v+"_params"]
            x = data[v+"_field"]
            if (d != row["device"] or row["mesh"] != 30 or row["order"] != 6 or
                    row["key"] != geometry_id(*pair) or x.shape != (50, 50, 2, 2) or
                    not np.isfinite(x).all() or
                    not 0 <= max(row[k] for k in ("residual", "flux", "symmetry")) < 1.e-7):
                raise ValueError("Wrong R6 source or solution")
            if v in ("cad", "fab", "bg"):
                if row["key"] != geometry_id(*case(d, v)):
                    raise ValueError("Changed control")
            if v != "bg" and (row["qa_states"] != 30 or min(row["h_min_um"], row["g_min_um"]) < 80.):
                raise ValueError("Geometry gate")
            if v in rows:
                raise ValueError("Duplicate R6 tag")
            rows[v] = (row, pair, x)
    if len({q[0]["key"] for q in rows.values()}) != BUDGET+3:
        raise ValueError("Distinct R6 layouts required")
    c = rows['cad'][0]
    if c['adj_columns'] != 14 or not 0 <= c['adj_residual'] < 1.e-7:
        raise ValueError('Adjoint residual or budget')
    for i in range(BUDGET):
        r = rows[f'c{i:02d}'][0]
        if (r['arm'] != i//4 or r['radius'] != (1, 4, 10, 20)[i%4] or
                r['fab_count']+r['angle_count']+r['size_count'] != r['radius']):
            raise ValueError('Unmatched generation budget')
    return rows


def shortlist(rows):
    # One full re-assembly with the lowest own-arm loss in each generation arm.
    return [min((r["reassembled_score"], v) for v, (r, _, _) in rows.items()
                if r.get("arm") == i)[1] for i in range(4)]


def inputs(root, d, v):
    if (d, v) in KEYS:
        return case(d, v)
    return beam(root, d)[v][1]


def job(d, v, m, s, z=1):
    return (d, v, m, *DEPTH[s], z)


def run_one(root, d, v, m, t, g, z, reverse=False):
    # Provide a read-only replacement input in a dedicated serial child. The
    # archived flow, wall, driver assertions, residuals and output are unchanged.
    from . import conc_solve as driver
    if (d, v) in KEYS:
        return driver.solve_one(root, d, v, m, t, g, z, reverse=reverse)
    arrays = inputs(root, d, v)
    old_case, old_keys = driver.case, driver.KEYS
    single = {(d, v): arrays}
    try:
        driver.case = lambda a, b: single[a, b]
        driver.KEYS = {(d, v): geometry_id(*arrays)}
        driver.solve_one(root, d, v, m, t, g, z, reverse=reverse)
    finally:
        driver.case, driver.KEYS = old_case, old_keys


def run(root, jobs, threads=3):
    root = Path(root).resolve()
    env = dict(os.environ, MKL_NUM_THREADS=str(threads), MKL_DYNAMIC="FALSE",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(threads))
    for j in jobs:
        k = label(*j)
        if (root/(k+".npz")).exists():
            continue
        print("start", k, flush=True)
        cmd = [sys.executable, "-B", "-u", "-m", "verification.gap_jobs", str(root), *map(str, j)]
        with (root/(k+".log")).open("a") as log:
            p = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            if p.returncode and j[-1]:
                print("reverse", k, flush=True)
                p = subprocess.run(cmd+["reverse"], env=env, stdout=log, stderr=subprocess.STDOUT)
            p.check_returncode()
        print("ok", k, flush=True)


def screens(root, d, m=10):
    rows = beam(root, d)
    return [job(d, v, m, s) for v in shortlist(rows) for s in ("N", "S")]


def fitted(root, cases, settings=FIT):
    from .gap_fitted import solve
    for m, z in settings:
        cache = {}
        for d, v in cases:
            file = Path(root)/f"fit_{d}_{v}_P{m}_Z{z}.npz"
            if file.exists():
                continue
            print("start", file, flush=True)
            x, meta = solve(d, *inputs(root, d, v), m, level=z, budget=3., cache=cache)
            tmp = file.with_suffix(".pending.npz")
            np.savez_compressed(tmp, fields=x, meta=json.dumps(meta))
            tmp.replace(file)
            print(file, meta["dof"], round(meta["seconds"], 1), meta["residuals"], flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    run_one(Path(a[0]), *a[1:3], *map(int, a[3:7]), reverse=a[7:] == ["reverse"])
