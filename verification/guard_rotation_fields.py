"""Independent circular-rotator nominal R6 interventions, not a design search."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
from . import port_operator as op
from .fab_generate import load
from .joint_cause import bands
from .joint_cause_fields import (DEVICE, DATA, MESHES, designs, changed, geometry_id,
                                 archived_workflow, layout_ids, SAMPLES, identity, persist)

ROOT = Path("output/GuardRot")
STAGES = ("project", "fab", "secondary", "primary")
BRIDGE = ("support", "angle", "profile", "remote")


def sources():
    a, p, f = designs()
    h, j = [load(DATA/f"joint_{name}.npz")[DEVICE, "robust"]
            for name in ("secondary", "winners")]
    return a, p, f, h, j


def experiments():
    """Return distinct geometry keys and an explicit map of all shared states."""
    a, p, f, h, j = sources()
    inner = bands()["inner"]
    controls, index = {}, {}

    def record(family, mask, pair):
        key = geometry_id(*pair)
        controls[key] = pair
        index[family, mask] = key

    restore = inner & (a[1][..., 0] > p[1][..., 0])
    if restore.sum() != 64 or np.any(restore & changed(p, h)) or np.any(restore & changed(p, f)):
        raise ValueError("Restoration should only change an unchanged projected support")
    for i, base in enumerate((p, f, h)):
        record("restore", 2*i, base)
        sid, par = (x.copy() for x in base)
        par[restore, 0] = a[1][restore, 0]
        record("restore", 2*i+1, (sid, par))

    # Stage 1. Inner length alone crossed with all other changes.
    for mask in range(4):
        sid, par = (x.copy() for x in (h if mask & 2 else f))
        par[inner, 0] = (h if mask & 1 else f)[1][inner, 0]
        record("first", mask, (sid, par))

    # Stage 2. Direct angle-only mixing at the old or new length can leave
    # the tile. Instead take two feasible levels of common support.
    cells = inner & changed(h, j)
    if cells.sum() != 24 or (changed(h, j) & ~inner).sum() != 28:
        raise ValueError("Incorrect frozen pair")
    low = np.minimum(h[1][cells, 0], j[1][cells, 0])
    for mask in range(16):
        sid, par = (x.copy() for x in (j if mask & 8 else h))
        profile, angle = j if mask & 4 else h, j if mask & 2 else h
        sid[cells], par[cells] = profile[0][cells], profile[1][cells]
        par[cells, 2] = angle[1][cells, 2]
        par[cells, 0] = low if mask & 1 else .98*low
        record("bridge", mask, (sid, par))

    for mask in range(4):
        sid, par = (x.copy() for x in (j if mask & 2 else h))
        profile = j if mask & 1 else h
        sid[cells], par[cells] = profile[0][cells], profile[1][cells]
        record("groups", mask, (sid, par))
    if len(controls) != 27:
        raise ValueError(f"Unexpected number of stages {len(controls)}")
    return controls, index


def run(job):
    from .tol_geometry import ProcessWall
    root, m = job
    layouts, _ = experiments()
    keys, ids = layout_ids(layouts)
    wall = ProcessWall(archived_workflow(root)[0], samples=SAMPLES)
    start = perf_counter()
    blocks = [op.condense_tile(*op.distances(wall, k, np.frombuffer(p), m), m, 6, 3.)
              for k, p in keys]
    flags = np.array([b[3] for b in blocks])
    if flags[:, :2].any():
        raise ValueError("Trace clipping")
    library_seconds = perf_counter()-start
    print(m, "blocks", len(blocks), round(library_seconds, 2), flush=True)
    rows = []
    for key, code in ids.items():
        now = perf_counter()
        u, diag = op._global([blocks[i] for i in code], 50, 6)
        seconds = perf_counter()-now
        rows.append((key, u, diag["rel_res"], diag["flux_res"], diag["reciprocity"],
                     flags[code, 2].sum(), seconds))
        print(m, key[:8], len(rows), round(seconds, 2), flush=True)
    persist(root/f"nominal{m}.npz", **dict(zip(
        ("keys", "fields", "residual", "flux", "reciprocity", "sealed", "seconds"),
        zip(*rows), strict=True)), blocks=len(blocks), library_seconds=library_seconds,
        mesh=m, samples=SAMPLES, drag=3., order=6, identity=identity())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=2, choices=(1, 2))
    args = p.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    archived_workflow(args.root.resolve())
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run, [(args.root.resolve(), m) for m in MESHES]))
