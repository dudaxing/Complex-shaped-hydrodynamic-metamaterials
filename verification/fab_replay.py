"""Independent R6 channel replay of the manufacturing winners, without backgrounds.

Run python -B -m verification.fab_replay layouts.npz output/Fab1/replay
--workers 12 --phase both. Each source stores its two unintegrated R6 fields.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
from . import port_operator as op
from .fab_qa import load_layouts
from .neighbor_fields import DEVICES, archived_workflow, geometry_id, persist
from .tol_compare import STRESS
from .tol_extra import SPATIAL, pattern
from .tol_flow import GEOMETRY, SAMPLES, identity, layout_ids
from .tol_response import ALL_STATES, MESHES, SCENARIOS


ORDER = 6
KEEP = ("minus2", "nominal", "plus2")
UNIFORM = tuple(dict.fromkeys(SCENARIOS[s][1] for s in STRESS if s not in SPATIAL))
LIBRARY = ("blocks", "rhs", "base", "flags")


def winners(path, devices=DEVICES):
    if not devices or len(set(devices)) != len(devices) or not set(devices) <= set(DEVICES):
        raise ValueError("Expected unique device names")
    all_pairs = load_layouts(path, ["robust"])
    if any((d, "robust") not in all_pairs for d in devices):
        raise ValueError("Missing manufacturing winner")
    return {(d, "robust"): all_pairs[d, "robust"] for d in devices}


def fingerprint():
    digest = hashlib.sha256(identity().encode())
    for name in ("fab_replay.py", "tol_extra.py", "tol_response.py"):
        digest.update(Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def path_for(root, mesh, state):
    return root/f"M{mesh}_{state}.npz"


def metadata(mesh, state, layouts, total, digest):
    if mesh not in MESHES or state not in (*UNIFORM, *SPATIAL):
        raise ValueError("Unsupported replay source")
    name, depth, kappa = ALL_STATES[state if state in UNIFORM else "nominal"]
    if kappa != 1. or depth <= 0:
        raise ValueError("The stress panel uses one finite-depth model")
    return dict(mesh=mesh, state=state, order=ORDER, depth_um=depth,
                drag=12./(depth/800.)**2, samples=SAMPLES,
                names=list(layouts), keys=[geometry_id(*a) for a in layouts.values()],
                unique=total if state in UNIFORM else 0, solves=len(layouts),
                identity=identity(), replay_id=digest, ndof=op._indices(50, ORDER)[-1])


def checksum(data):
    digest = hashlib.sha256()
    for key in ("fields", "edits", "residuals", "flux", "symmetry", *LIBRARY):
        if key in data:
            digest.update(np.ascontiguousarray(data[key]).view(np.uint8))
    return digest.hexdigest()


def validate(data, meta):
    if any(k not in data or not np.array_equal(data[k], v) for k, v in meta.items()):
        raise ValueError("Stale R6 replay layout, source or mesh")
    n, u = meta["solves"], meta["unique"]
    shapes = dict(fields=(n, 50, 50, 2, 2), edits=(n, 3), residuals=(n,), flux=(n,), symmetry=(n,))
    if meta["state"] in KEEP:
        dim = 8*ORDER+5
        shapes.update(blocks=(u, dim, dim), rhs=(u, dim, 2), base=(u, 2, 2), flags=(u, 3))
    elif any(k in data for k in LIBRARY):
        raise ValueError("Unexpected tile library")
    for k, shape in shapes.items():
        if k not in data or data[k].shape != shape or not np.isfinite(data[k]).all():
            raise ValueError(f"Missing or invalid replay array {k}")
    for k in ("edits", "flags"):
        if k in data and (np.any(data[k] < 0) or np.any(data[k][:, :2])):
            raise ValueError("Inadmissible trace clipping")
    for k in ("residuals", "flux", "symmetry"):
        if np.any(data[k] < 0) or np.max(data[k]) >= 1.e-7:
            raise ValueError(f"R6 diagnostic failed: {k}")
    if not 0 < float(data["seconds"]) < np.inf or checksum(data) != data["sha256"]:
        raise ValueError("Invalid replay time or checksum")


def uniform_blocks(micro, keys, meta):
    from .tol_geometry import ProcessWall
    name = ALL_STATES[meta["state"]][0]
    wall = ProcessWall(micro, *GEOMETRY[name], samples=SAMPLES)
    blocks = []
    for kind, raw in keys:
        sdf, changes = op.distances(wall, kind, np.frombuffer(raw, dtype=np.float64), meta["mesh"])
        if any(changes[:2]):
            raise ValueError(f"Trace clipping in {meta['state']} M{meta['mesh']}")
        blocks.append(op.condense_tile(sdf, changes, meta["mesh"], ORDER, meta["drag"]))
    return blocks, np.array([b[3] for b in blocks])


def spatial_blocks(root, mesh, layouts, total, digest):
    blocks, flags = [], []
    for name in KEEP:
        with np.load(path_for(root, mesh, name), allow_pickle=False) as source:
            data = dict(source)
        validate(data, metadata(mesh, name, layouts, total, digest))
        blocks.extend(zip(data["blocks"], data["rhs"], data["base"], strict=True))
        flags.append(data["flags"])
    return blocks, np.concatenate(flags)


def indices(ids, total, case, state):
    if state in UNIFORM:
        return ids[case]
    sign, mode = state.split("_")
    offsets = (1 if sign == "plus2" else -1)*pattern(mode, case[0]).ravel()
    return ids[case]+(offsets+1)*total


def run(job):
    root, mesh, state, layouts, digest = job
    start = perf_counter()
    path = path_for(root, mesh, state)
    keys, ids = layout_ids(layouts)
    meta = metadata(mesh, state, layouts, len(keys), digest)
    if fingerprint() != digest:
        raise ValueError("Replay code changed after launch")
    if path.exists():
        with np.load(path, allow_pickle=False) as source:
            validate(dict(source), meta)
        return
    if state in SPATIAL:
        blocks, flags = spatial_blocks(root, mesh, layouts, len(keys), digest)
    else:
        blocks, flags = uniform_blocks(archived_workflow(root)[0], keys, meta)
    results = []
    for case in layouts:
        idx = indices(ids, len(keys), case, state)
        u, diag = op._global([blocks[i] for i in idx], 50, ORDER)
        results.append((u, flags[idx].sum(axis=0), diag["rel_res"], diag["flux_res"], diag["reciprocity"]))
    fields, edits, residuals, flux, symmetry = (np.stack(x) for x in zip(*results))
    data = dict(meta, fields=fields, edits=edits, residuals=residuals, flux=flux, symmetry=symmetry)
    if state in KEEP:
        data.update(blocks=np.stack([b[0] for b in blocks]), rhs=np.stack([b[1] for b in blocks]),
                    base=np.stack([b[2] for b in blocks]), flags=flags)
    data.update(seconds=perf_counter()-start, sha256=checksum(data))
    validate(data, meta)
    if fingerprint() != digest:
        raise ValueError("Replay code changed during solve")
    persist(path, **data)
    print("R6", mesh, state, meta["unique"], len(layouts), round(data["seconds"], 2),
          float(residuals.max()), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("layouts", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--devices", choices=DEVICES, nargs="+", default=DEVICES)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--phase", choices=("uniform", "spatial", "both"), default="both")
    args = p.parse_args()
    if args.workers < 1:
        p.error("Use at least one worker")
    layouts = winners(args.layouts, args.devices)
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    digest = fingerprint()
    if args.phase != "spatial":
        archived_workflow(root)
    with ProcessPoolExecutor(args.workers) as pool:
        for phase, sources in (("uniform", UNIFORM), ("spatial", SPATIAL)):
            if args.phase in ("both", phase):
                jobs = [(root, m, s, layouts, digest) for s in sources for m in MESHES]
                print(phase, len(jobs), "sources x", len(layouts), "devices", flush=True)
                list(pool.map(run, jobs))


if __name__ == "__main__":
    main()
