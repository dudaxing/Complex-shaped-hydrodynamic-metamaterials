"""Finite-height MAC condensation for the locked 40 mm manufacturing experiment.

Run from a checkout with the CAD and MKL extras. Each task constructs the
catalogue once, and solves all eighteen devices and an open reference array.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for env in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[env] = "1"

import numpy as np

from . import port_operator as op
from .limit_wall import uniform
from .neighbor_fields import geometry_id, persist
from .study_lattice_mfdco import archived_workflow
from .tol_layouts import load_layouts


# Absolute displacement in um, convex opening radius in um, local linear shrinkage.
GEOMETRY = {
    "nominal": (0., 0., 0.),
    "minus2": (-2., 0., 0.), "plus2": (2., 0., 0.),
    "minus5": (-5., 0., 0.), "plus5": (5., 0., 0.),
    "round10": (0., 10., 0.), "round20": (0., 20., 0.),
    "shrink25": (0., 0., .0025), "shrink50": (0., 0., .005),
    "expand50": (0., 0., -.005),
    "mix_minus": (-5., 20., .005), "mix_plus": (5., 20., .005),
    "mix_inner": (-2., 10., .0025), "mix_outer": (2., 10., .0025),
}
# A tuple encodes the geometry, depth in um and lateral viscosity factor.
# A zero depth here is reserved for the infinite-depth Stokes control.
STATES = {name: (name, 1600, 1.) for name in GEOMETRY}
STATES.update({f"d{d}": ("nominal", d, 1.) for d in (1520, 1560, 1580, 1620, 1640, 1680, 1760)})
STATES.update(stokes=("nominal", 0, 1.), parabola=("nominal", 1600, 1.2))
SAMPLES = 2880


def identity():
    folder = Path(__file__).parent
    sources = {}
    for name in ("tol_geometry.py", "tol_flow.py", "tol_layouts.py", "port_operator.py",
                 "neighbor_schur.py", "data/tol_v6_layouts.npz", "data/limit_layouts.npz",
                 "data/limit_results.json", "_v6_frozen/study_v6_tomas_micro.py"):
        raw = (folder / name).read_bytes()
        if name.endswith((".py", ".json")):
            raw = raw.replace(b"\r\n", b"\n")
        sources[name] = hashlib.sha256(raw).hexdigest()
    return hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()


def run_path(root, mesh, order, name):
    return root / f"M{mesh}_R{order}_{name}.npz"


def layout_ids(layouts):
    """Hash by the actual parameters and share repeated tiles, never by CAD labels."""
    mapping = {}
    ids = {}
    for name, (sid, params) in layouts.items():
        tiles = [(int(k), p.tobytes()) for k, p in zip(sid.flat, params.reshape(-1, 9), strict=True)]
        ids[name] = np.array([mapping.setdefault(k, len(mapping)) for k in tiles], dtype=np.int32)
    return list(mapping), ids


def run(task):
    from .tol_geometry import ProcessWall
    root, mesh, order, name, fingerprint, keep = task
    file = run_path(root, mesh, order, name)
    if identity() != fingerprint:
        raise ValueError("Inputs changed after start")
    if file.exists():
        with np.load(file, allow_pickle=False) as f:
            if f["identity"].item() != fingerprint or f["state"].item() != name:
                raise ValueError(f"Stale {file}")
            if not keep or "blocks" in f:
                return
    start = perf_counter()
    micro = archived_workflow(root)[0]
    layouts = {("bg", "uniform"): uniform(), **load_layouts()}
    keys, ids = layout_ids(layouts)
    geom, depth, kappa = STATES[name]
    wall = ProcessWall(micro, *GEOMETRY[geom], samples=SAMPLES)
    drag = 12./(depth/800)**2/kappa if depth else 0.
    blocks = []
    for kind, raw in keys:
        p = np.frombuffer(raw, dtype=np.float64)
        sdf, changed = op.distances(wall, kind, p, mesh)
        blocks.append(op.condense_tile(sdf, changed, mesh, order, drag))
    changes = np.array([b[3] for b in blocks])
    print("blocks", mesh, order, name, len(keys), changes.sum(axis=0),
          round(perf_counter()-start, 1), flush=True)
    data = []
    for key, (sid, params) in layouts.items():
        indices = ids[key]
        u, diag = op._global([blocks[i] for i in indices], 50, order)
        data.append((u/kappa, geometry_id(sid, params), changes[indices].sum(axis=0),
                     diag["rel_res"], diag["flux_res"], diag["reciprocity"]))
    fields, digests, edits, residuals, flux, symmetry = zip(*data)
    extra = {}
    if keep:
        extra = dict(blocks=np.stack([b[0] for b in blocks]), rhs=np.stack([b[1] for b in blocks]),
                     base=np.stack([b[2] for b in blocks]), flags=changes)
    if identity() != fingerprint:
        raise ValueError("Inputs changed during solve")
    persist(file, fields=fields, names=list(layouts), keys=digests, edits=edits, residuals=residuals,
            flux=flux, symmetry=symmetry, local_sym=max(b[4] for b in blocks), identity=fingerprint,
            mesh=mesh, order=order, state=name, seconds=perf_counter()-start, unique=len(keys),
            ndof=diag["ndof"], **extra)
    print("done", mesh, order, name, round(perf_counter()-start, 1), max(residuals), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--meshes", nargs="+", type=int, default=(30, 40))
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--states", nargs="+", choices=STATES, default=list(STATES))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    archived_workflow(root)
    fingerprint = identity()
    tasks = [(root, m, args.order, name, fingerprint,
              name in ("nominal", "minus2", "plus2", "minus5", "plus5") and args.order == 6)
             for name in args.states for m in args.meshes]
    if len(set(tasks)) != len(tasks) or any(not 1 <= args.order <= m for m in args.meshes):
        parser.error("Unique state/mesh pairs and a valid order are required")
    print(f"batch {len(tasks)} {fingerprint}", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run, tasks))


if __name__ == "__main__":
    main()
