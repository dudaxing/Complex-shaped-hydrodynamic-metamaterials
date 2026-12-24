"""Swap the post-offset changes in three disjoint zones, using the archived designs.

Masks 0 and 7 use the already computed homogeneous-process endpoints. Each mesh
therefore needs 2 processes x 6 intermediate states x 3 layouts = 36 R6 solves.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from .bridge_gain_fields import (ROOT, MESHES, SAMPLES, NAMES, ORDER, CORE, SHELL, maps, process, op,
                                 archived_workflow, signature, persist)

PROFILES = (5, 7)
ZONES = CORE.ravel()+2*SHELL.ravel()+4*(~(CORE | SHELL)).ravel()


def code(m):
    h = hashlib.sha256(signature(m).encode())
    h.update(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    h.update(ZONES.astype("i1").tobytes())
    return h.hexdigest()


def output(root, m):
    return root/f"regions_M{m}.npz"


def run(job):
    from .tol_geometry import ProcessWall
    root, m = job
    version = code(m)
    micro = archived_workflow(root)[0]
    _, keys, ids, _ = maps()
    library = {}
    local, walltime = [], []
    for p in (1, *PROFILES):
        start = perf_counter()
        t, shrink, r, _ = process(p)
        wall = ProcessWall(micro, t, r, shrink, samples=SAMPLES)
        samples = [op.distances(wall, k, np.frombuffer(raw, dtype=np.float64), m) for k, raw in keys]
        if any(any(flags[:2]) for _, flags in samples):
            raise ValueError("Trace clipping")
        walltime.append(perf_counter()-start)
        start = perf_counter()
        library[p] = [op.condense_tile(s, flags, m, ORDER, 3.) for s, flags in samples]
        local.append(perf_counter()-start)
        print("M", m, "profile", p, "sampling + condense", round(walltime[-1]+local[-1], 2), flush=True)
    means = np.empty((len(PROFILES), 6, 3, 2, 2))
    times = np.empty((len(PROFILES), 6, 3, 4))
    for k, p in enumerate(PROFILES):
        blocks = library[1]+library[p]
        for i in range(1, 7):
            added = ((ZONES & i) != 0)*len(keys)
            for j, role in enumerate(NAMES):
                start = perf_counter()
                U, diag = op._global([blocks[t] for t in ids[role]+added], 50, ORDER)
                means[k, i-1, j] = U[CORE].mean(axis=0)
                times[k, i-1, j] = (diag["rel_res"], diag["flux_res"], diag["reciprocity"],
                                     perf_counter()-start)
        print("M", m, "profile", p, "residual", times[k, :, :, :3].max(), flush=True)
    if not (np.isfinite(means).all() and times[..., :3].max() < 1.e-7 and version == code(m)):
        raise ArithmeticError("Invalid zone controls")
    persist(output(root, m), key=version, mesh=m, means=means, times=times, local=local,
            walltime=walltime, checksum=hashlib.sha256(means.tobytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    archived_workflow(args.root.resolve())
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run, [(args.root.resolve(), m) for m in MESHES]))
