"""Direct whole-domain MAC controls for reoptimized manufacturing layouts.

Input pairs use <device>__<tag>__sid and <device>__<tag>__params.
Outputs are the two unintegrated channel responses. Apply tol_response.couple
once, after loading, for the physical depth and gap of each scenario.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
import re
from time import perf_counter

if __name__ == "__main__":
    for name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np

from .limit_wall import assemble
from .neighbor_fields import DEVICES, archived_workflow, geometry_id, persist
from .tol_direct import _connected, _hash, location, solve
from .tol_flow import GEOMETRY, SAMPLES, identity
from .tol_joint import LABELS
from .tol_response import ALL_STATES, MESHES, SCENARIOS

STATES = ("nominal", "minus5", "plus5", *LABELS.values())
SUPPORTED = tuple(s for s, (group, *_) in SCENARIOS.items()
                  if group not in ("similarity", "spatial", "model"))


def specification(state):
    if state not in SUPPORTED:
        raise ValueError(f"Unsupported channel state {state}")
    _, source, height, gap, scale = SCENARIOS[state]
    profile, depth, kappa = ALL_STATES[source]
    if depth != height+gap or kappa != 1. or scale != 1.:
        raise ValueError("Channel depth and viscosity must match the process")
    return dict(geometry=GEOMETRY[profile], samples=SAMPLES, height_um=height, gap_um=gap,
                drag=12./(depth/800.)**2)


def fingerprint():
    digest = hashlib.sha256(identity().encode())
    for name in ("fab_mac.py", "tol_direct.py", "limit_wall.py", "neighbor_fields.py"):
        digest.update(Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def load_layouts(file, devices=None, tags=None):
    """Load an explicit device/tag product or all available pairs if unfiltered."""
    pairs = {}
    with np.load(file, allow_pickle=False) as data:
        if len(data.files) != len(set(data.files)):
            raise ValueError("Repeated NPZ key")
        keys = {}
        for name in data.files:
            parts = name.split("__")
            if len(parts) != 3 or parts[2] not in ("sid", "params"):
                continue
            device, tag, kind = parts
            if device not in DEVICES or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", tag):
                raise ValueError(f"Invalid layout key {name}")
            keys.setdefault((device, tag), {})[kind] = name
        for case, files in keys.items():
            d, v = case
            if (devices and d not in devices) or (tags and v not in tags):
                continue
            if set(files) != {"sid", "params"}:
                raise ValueError(f"Missing array for {case}")
            sid, p = data[files["sid"]], data[files["params"]]
            if (sid.shape != (50, 50) or sid.dtype.kind not in "iu"
                    or p.shape != (50, 50, 9) or p.dtype.kind != "f" or p.itemsize != 8
                    or not np.isin(sid, np.arange(6)).all() or not np.isfinite(p).all()
                    or np.any(p[..., :2] <= 0)):
                raise ValueError(f"Invalid geometry for {case}")
            pairs[case] = sid.astype(np.int32), p.astype(np.float64)
    if (not pairs or len({(d, v.lower()) for d, v in pairs}) != len(pairs)
            or (devices and set(devices) != {d for d, v in pairs})
            or (tags and set(tags) != {v for d, v in pairs})
            or (devices and tags and len(pairs) != len(devices)*len(tags))):
        raise ValueError("Missing or ambiguous device/tag selection")
    return pairs


def validate(data, expected):
    """Fail closed on stale parameters, changed fields or failed linear solves."""
    if not all(np.array_equal(data[k], v) for k, v in expected.items()):
        raise ValueError("MAC configuration or geometry mismatch")
    u, residual = data["fields"], data["residuals"]
    if (u.shape != (50, 50, 2, 2) or not np.isfinite(u).all()
            or _hash(u) != data["field_sha256"] or residual.shape != (2,)
            or not np.all((0 <= residual) & (residual < 1.e-7))
            or not 0 < data["seconds"] < np.inf or not 0 < data["peak_mib"] < np.inf
            or not 0 < data["ndof"] <= data["nnz"] or not 0 <= data["sealed"] < (50*expected["mesh"])**2):
        raise ValueError("Invalid MAC response or diagnostics")
    K = u.mean(axis=(0, 1))
    if not (np.linalg.norm(K-K.T) <= 1.e-9 and np.linalg.eigvalsh(K)[0] > 0
            and np.linalg.eigvalsh(K)[1]*expected["drag"] <= 1.+1.e-9):
        raise ArithmeticError("Non-reciprocal or non-passive mobility")


def direct(wall, pair, mesh, drag):
    """No trace projection, reduced matrices or inherited nominal fields."""
    grids = assemble(wall, *pair, mesh)
    sealed = _connected(grids)
    return dict(sealed=sealed, **solve(grids, mesh, drag))


def task(job):
    from .tol_geometry import ProcessWall
    path, pair, meta = job
    micro = archived_workflow(path.parent)[0]
    start = perf_counter()
    wall = ProcessWall(micro, *meta["geometry"], samples=SAMPLES)
    result = direct(wall, pair, meta["mesh"], meta["drag"])
    result.update(meta, seconds=perf_counter()-start, field_sha256=_hash(result["fields"]))
    if fingerprint() != meta["identity"] or geometry_id(*pair) != meta["key"]:
        raise ValueError("MAC code or geometry changed during solve")
    validate(result, meta)
    persist(path, **result)
    print("done", path.name, round(result["seconds"], 2), result["ndof"], flush=True)


def pending(root, layouts, meshes=MESHES, states=STATES):
    if (not meshes or not states or len(set(meshes)) != len(meshes) or len(set(states)) != len(states)
            or not set(meshes) <= set(MESHES)):
        raise ValueError("Use unique states and supported mesh sizes")
    digest = fingerprint()
    jobs = []
    for state in states:
        for m in meshes:
            for (d, tag), pair in layouts.items():
                path = location(root, m, state, (d, tag))
                meta = dict(device=d, tag=tag, mesh=m, state=state, key=geometry_id(*pair),
                            identity=digest, **specification(state))
                if path.exists():
                    with np.load(path, allow_pickle=False) as data:
                        validate(data, meta)
                else:
                    jobs.append((path, pair, meta))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("layouts", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--meshes", type=int, choices=MESHES, nargs="+", default=MESHES)
    p.add_argument("--states", choices=SUPPORTED, nargs="+", default=STATES)
    p.add_argument("--devices", choices=DEVICES, nargs="+")
    p.add_argument("--tags", nargs="+")
    args = p.parse_args()
    if args.workers < 1:
        p.error("Use at least one worker")
    root = args.root.resolve()
    layouts = load_layouts(args.layouts, args.devices, args.tags)
    jobs = pending(root, layouts, args.meshes, args.states)
    total = len(layouts)*len(args.meshes)*len(args.states)
    print(f"MAC systems {total}, validated cache {total-len(jobs)}, pending {len(jobs)}", flush=True)
    if jobs:
        root.mkdir(exist_ok=True, parents=True)
        archived_workflow(root)
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(task, jobs))
        if pending(root, layouts, args.meshes, args.states):
            raise RuntimeError("Incomplete MAC output")


if __name__ == "__main__":
    main()
