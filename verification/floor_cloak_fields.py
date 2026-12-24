"""Frozen regional substitutions between the guard and balance circular cloak layouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
from reproduction import geometry
from . import port_operator as op
from .fab_generate import load
from .joint_replay import Job, recover
from .neighbor_fields import DATA, geometry_id, persist
from .tol_flow import identity, layout_ids
from .tol_response import MESHES

DEVICES = ("circ_cloak",)
ROOT = Path("output/FloorCloak")
NAMES = ("inner", "middle", "outer", "rim")
SOURCES = ("nominal", "plus5")


def tiers(d):
    x, y = geometry.unit_centroids_mm()
    r1, r2, *_ = geometry.get_device_boundaries(d)
    t = np.arctan2(y, x)
    rho = (np.hypot(x, y)-r1(t))/(r2(t)-r1(t))
    shell = geometry.device_region_masks(x, y, d)[1]
    # Split the outer third at one lattice pitch from the nominal outer radius.
    edges = [0., 1/3, 2/3, .9, 1.]
    masks = [shell & (rho >= lo) & (rho < hi) for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    if not np.array_equal(sum(masks), shell):
        raise ArithmeticError("Partition does not cover the annulus")
    return masks


def layouts(d):
    a, b = [load(DATA/(prefix+"_winners.npz"))[d, "robust"] for prefix in ("guard", "balance")]
    masks = tiers(d)
    cases = {}
    for m in range(16):
        select = np.logical_or.reduce([t & bool(m & (1 << i)) for i, t in enumerate(masks)])
        k, p = (v.copy() for v in a)
        k[select], p[select] = b[0][select], b[1][select]
        cases[m] = k, p
    if len({geometry_id(*x) for x in cases.values()}) != 16 or geometry_id(*cases[15]) != geometry_id(*b):
        raise ArithmeticError("Incomplete layout cube")
    return cases


def fingerprint(d, mesh, profile, cases):
    h = hashlib.sha256(str((identity(), d, mesh, profile, 6)).encode())
    for m, pair in cases.items():
        h.update((str(m)+geometry_id(*pair)).encode())
    return h.hexdigest()


def run(job):
    root, d, mesh = job
    cases = layouts(d)
    keys, ids = layout_ids(cases)
    for s in SOURCES:
        start = perf_counter()
        task = Job(root.parent/"Joint1"/f"replay_{d}", root.parent/"Fab1", root.parent/"Tol_v1",
                   {(d, "robust"): cases[0]}, mesh, s, "")
        blocks, counts = recover(task, keys)
        if counts["reused_domain"] != len(keys) or any(b is None for b in blocks):
            raise ValueError("Missing catalogue entries")
        flags = np.stack([x[3] for x in blocks])
        if flags[:, :2].any():
            raise ValueError("Trace clipping")
        load_s = perf_counter()-start
        rows = []
        for m, code in ids.items():
            now = perf_counter()
            u, diag = op._global([blocks[i] for i in code], 50, 6)
            rows.append((u, diag["rel_res"], diag["flux_res"], diag["reciprocity"],
                         flags[code, 2].sum(), perf_counter()-now))
            print(d, mesh, s, m, round(rows[-1][-1], 2), flush=True)
        U = np.stack([row[0] for row in rows])
        persist(root/f"{d}_{mesh}_{s}.npz", **dict(zip(
            ("fields", "residual", "flux", "reciprocity", "sealed", "seconds"), zip(*rows), strict=True)),
            read_s=load_s, nblocks=len(keys), field_sha=hashlib.sha256(U.tobytes()).hexdigest(),
            signature=fingerprint(d, mesh, s, cases))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    a = p.parse_args()
    a.root.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(run, [(a.root.resolve(), d, m) for d in DEVICES for m in MESHES]))
