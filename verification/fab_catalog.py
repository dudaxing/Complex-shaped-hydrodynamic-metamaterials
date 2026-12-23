"""Feasible per-cell catalogue and shared R6 libraries for budgeted MF-DCO."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import hashlib
from time import perf_counter

if __name__ == "__main__":
    for n in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[n] = "1"

import numpy as np
from .fab_generate import ORDER, VARIANTS, Filter, load, tile, persist
from .neighbor_fields import archived_workflow
from .tol_response import ALL_STATES
from .tol_flow import identity, GEOMETRY, SAMPLES
from .port_operator import distances, condense_tile

TRAIN = ("nominal", "mix_minus_1640", "plus5")
MESHES = (30, 40)


def library(root, dev):
    return root/f"domain_{dev}.npz"


def build(task):
    root, dev = task
    start = perf_counter()
    layouts = load(root/"project.npz")
    gate = Filter(archived_workflow(root)[0])
    idx, keys, edits = [], {}, {}
    for v in VARIANTS:
        sid, params = layouts[dev, v]
        out = []
        for k, x in zip(sid.flat, params.reshape(-1, 9), strict=True):
            k = int(k)
            key = tile(k, x)
            if key not in edits:
                variants = []
                for a, b in ((1., 1.), (1.04, .925), (.958, 1.045)):
                    p = x.copy()
                    # The background is immutable.
                    if not (k == 0 and np.array_equal(x[:2], [.56, .56]) and not x[2]):
                        p[:2] *= [a, b]
                    z = gate.project(k, p)
                    if a == 1 and not np.array_equal(z, x):
                        raise ValueError("Invalid start")
                    item = tile(k, z)
                    variants.append(keys.setdefault(item, len(keys)))
                edits[key] = variants
            out.append(edits[key])
        idx.append(np.array(out, dtype=np.int32))
    catalog = np.array(idx).transpose(2, 0, 1).reshape(-1, 2500)
    bg = catalog[0, 0]
    if not (catalog[:, 0] == bg).all():
        raise ValueError("Missing immutable reference")
    sid = np.array([k for k, r in keys], dtype=np.int32)
    params = np.array([np.frombuffer(r) for k, r in keys])
    p = library(root, dev)
    persist(p, choices=catalog, sid=sid, params=params, bg=bg,
            width=np.array([gate.width[key] for key in keys]), seconds=perf_counter()-start)
    print("domain", dev, len(keys), round(perf_counter()-start, 2), flush=True)


def signature(sid, params):
    h = hashlib.sha256(identity().encode())
    h.update(sid.tobytes())
    h.update(params.tobytes())
    return h.hexdigest()


def blockfile(root, dev, m, state):
    return root/f"lib_{dev}_{m}_{state}.npz"


def condense(task):
    from .tol_geometry import ProcessWall
    root, dev, m, state = task
    start = perf_counter()
    with np.load(library(root, dev)) as cat:
        sid, params = cat["sid"], cat["params"]
    path = blockfile(root, dev, m, state)
    digest = signature(sid, params)
    if path.exists():
        with np.load(path) as f:
            if f["key"].item() != digest or f["state"] != state or int(f["m"]) != m:
                raise ValueError("Stale library")
        return
    profile, depth, kappa = ALL_STATES[state]
    wall = ProcessWall(archived_workflow(root)[0], *GEOMETRY[profile], samples=SAMPLES)
    drag = 12/(depth/800)**2
    blocks = [condense_tile(*distances(wall, int(k), x, m), m, 6, drag) for k, x in zip(sid, params, strict=True)]
    S, d, B, flags, asym = map(np.array, zip(*blocks))
    if np.any(flags[:, :2]):
        raise ValueError("Trace cut in library")
    persist(path, S=S, d=d, B=B, flags=flags, key=digest, state=state, m=m, seconds=perf_counter()-start)
    print("library", dev, m, state, len(sid), round(perf_counter()-start, 1), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--devices", nargs="+", choices=ORDER, default=ORDER)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stage", choices=("domain", "blocks", "both"), default="both")
    args = p.parse_args()
    root = args.root.resolve()
    archived_workflow(root)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.stage != "blocks":
            list(pool.map(build, [(root, d) for d in args.devices]))
        if args.stage != "domain":
            list(pool.map(condense, [(root, d, m, s) for d in args.devices for s in TRAIN for m in MESHES]))


if __name__ == "__main__":
    main()
