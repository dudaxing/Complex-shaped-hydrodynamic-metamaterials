"""Exact, cache-aware R6 replay of one joint manufacturing winner.

The resulting M{mesh}_{state}.npz files pass fab_replay.validate unchanged.
Keep one device per output directory. The three spatial libraries are built
before any mixed-offset assembly. No background or direct solve is performed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import lru_cache
import hashlib
import os
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

if __name__ == "__main__":
    for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
from . import fab_replay as fr
from .fab_catalog import TRAIN, blockfile, library, signature
from .fab_generate import P0
from .limit_wall import uniform
from .neighbor_fields import DATA
from .tol_flow import run_path
from .tol_layouts import load_layouts


class Job(NamedTuple):
    root: Path
    fab: Path
    tol: Path
    layouts: dict
    mesh: int
    state: str
    digest: str

    @property
    def dev(self):
        return next(iter(self.layouts))[0]

    @property
    def file(self):
        return fr.path_for(self.root, self.mesh, self.state)


@lru_cache(maxsize=1)
def previous():
    with (DATA/"fab_replay.csv").open(encoding="utf8") as handle:
        records = {(r["device"], int(r["mesh"]), r["source"]): r for r in csv.DictReader(handle)}
    return fr.winners(DATA/"fab_winners.npz"), records


def old_path(job):
    return fr.path_for(job.fab/("replay_"+job.dev), job.mesh, job.state)


def original(job):
    """Bind the old winner to the separately archived layout and replay checksum."""
    winners, records = previous()
    name = job.dev, "robust"
    old = {name: winners[name]}
    keys = fr.layout_ids(old)[0]
    with np.load(old_path(job), allow_pickle=False) as f:
        data = dict(f)
    fr.validate(data, fr.metadata(job.mesh, job.state, old, len(keys), job.digest))
    row = records[job.dev, job.mesh, job.state]
    if data["sha256"].item() != row["checksum"] or data["keys"][0] != row["key"]:
        raise ValueError("Previous replay differs from its published checksum")
    return keys, data


@lru_cache(maxsize=1)
def tolerance_keys():
    layouts = {("bg", "uniform"): uniform(), **load_layouts()}
    return fr.layout_ids(layouts)[0], list(layouts), [fr.geometry_id(*pair) for pair in layouts.values()]


def take(wanted, slots, keys, source, labels=fr.LIBRARY):
    """Select only exact shape-ID and float64-byte matches, preserving new order."""
    lookup = {k: i for i, k in enumerate(keys)}
    if len(lookup) != len(keys):
        raise ValueError("Duplicate block key")
    pairs = [(i, lookup[key]) for i, key in enumerate(wanted) if slots[i] is None and key in lookup]
    if not pairs:
        return 0
    dst, src = map(list, zip(*pairs))
    arrays = []
    size = 8*fr.ORDER+5
    for label, shape in zip(labels, ((size, size), (size, 2), (2, 2), (3,)), strict=True):
        a = source[label]
        if a.shape != (len(keys), *shape):
            raise ValueError(f"Bad cached block shape {label}")
        arrays.append(a[src])
    if not all(np.isfinite(x).all() for x in arrays) or np.any(arrays[-1][:, :2]):
        raise ValueError("Nonfinite or clipped cached block")
    for i, block in zip(dst, zip(*arrays), strict=True):
        slots[i] = block
    return len(pairs)


def recover(job, keys, old=None):
    slots = [None]*len(keys)
    counts = dict(reused_fab=0, reused_domain=0, reused_tol=0)
    if old is not None:
        counts["reused_fab"] = take(keys, slots, *old)
    if job.state in TRAIN:
        for root in (job.fab if job.dev in P0 else job.fab/"others", job.root.parent):
            file = blockfile(root, job.dev, job.mesh, job.state)
            if None not in slots or not file.is_file():
                continue
            with np.load(library(root, job.dev), allow_pickle=False) as cat:
                sid, params = cat["sid"], cat["params"]
            domain = [(int(k), p.tobytes()) for k, p in zip(sid, params, strict=True)]
            with np.load(file, allow_pickle=False) as f:
                if (f["key"].item() != signature(sid, params) or f["m"].item() != job.mesh
                        or f["state"].item() != job.state):
                    raise ValueError("Stale MF-DCO domain")
                counts["reused_domain"] += take(keys, slots, domain, f, ("S", "d", "B", "flags"))
    file = run_path(job.tol, job.mesh, fr.ORDER, job.state)
    if None in slots and job.state in (*fr.KEEP, "minus5", "plus5") and file.is_file():
        ks, names, hashes = tolerance_keys()
        with np.load(file, allow_pickle=False) as f:
            if (f["identity"].item() != fr.identity() or f["state"].item() != job.state
                    or f["mesh"].item() != job.mesh or f["order"].item() != fr.ORDER
                    or not np.array_equal(f["names"], names) or f["keys"].tolist() != hashes):
                raise ValueError("Stale tolerance library")
            if "blocks" in f:
                counts["reused_tol"] = take(keys, slots, ks, f)
    return slots, counts


def wall_file(job):
    profile = fr.ALL_STATES[job.state][0]
    return job.root/"walls"/f"M{job.mesh}_{profile}.npz"


def wall_digest(data):
    h = hashlib.sha256()
    for key in ("pressure", "u", "v", "flags"):
        h.update(np.ascontiguousarray(data[key]).view(np.uint8))
    return h.hexdigest()


def wall_meta(job):
    return dict(mesh=job.mesh, profile=fr.ALL_STATES[job.state][0], replay_id=job.digest,
                key=fr.geometry_id(*next(iter(job.layouts.values()))))


def read_wall(job):
    with np.load(wall_file(job), allow_pickle=False) as f:
        data = dict(f)
    if (any(data[k].item() != x for k, x in wall_meta(job).items())
            or data["sha256"].item() != wall_digest(data) or data["flags"][:, :2].any()):
        raise ValueError("Incompatible shared wall samples")
    return data


def prepare_wall(job):
    """Compute geometric samples once across depths. Never share a shifted Schur matrix."""
    from .tol_geometry import ProcessWall
    path = wall_file(job)
    if path.exists():
        read_wall(job)
        return
    start = perf_counter()
    data = wall_meta(job)
    keys = fr.layout_ids(job.layouts)[0]
    wall = ProcessWall(fr.archived_workflow(job.root)[0], *fr.GEOMETRY[data["profile"]], samples=fr.SAMPLES)
    samples, flags = zip(*(fr.op.distances(wall, k, np.frombuffer(raw), job.mesh) for k, raw in keys))
    if np.any(np.asarray(flags)[:, :2]):
        raise ValueError("Clipping in shared wall")
    data.update(zip(("pressure", "u", "v"), map(np.stack, zip(*samples))))
    data.update(flags=np.asarray(flags), seconds=perf_counter()-start)
    path.parent.mkdir(exist_ok=True)
    fr.persist(path, sha256=wall_digest(data), **data)


def assemble(job, meta, keys, ids, old, shared):
    counts = dict(reused_whole=0, fresh_solves=1, new_blocks=0, reused_fab=0,
                  reused_domain=0, reused_tol=0, shared_wall=int(shared))
    if job.state in fr.SPATIAL:
        blocks, flags = fr.spatial_blocks(job.root, job.mesh, job.layouts, len(keys), job.digest)
    else:
        blocks, hits = recover(job, keys, old)
        counts.update(hits)
        missing = [i for i, b in enumerate(blocks) if b is None]
        counts["new_blocks"] = len(missing)
        if shared and missing:
            wall = read_wall(job)
            for i in missing:
                sdf = tuple(wall[k][i] for k in ("pressure", "u", "v"))
                blocks[i] = fr.op.condense_tile(sdf, wall["flags"][i], job.mesh, fr.ORDER, meta["drag"])
        elif missing:
            micro = fr.archived_workflow(job.root)[0]
            fresh, _ = fr.uniform_blocks(micro, [keys[i] for i in missing], meta)
            for i, block in zip(missing, fresh, strict=True):
                blocks[i] = block
        flags = np.stack([b[3] for b in blocks])
    idx = fr.indices(ids, len(keys), next(iter(job.layouts)), job.state)
    field, diag = fr.op._global([blocks[i] for i in idx], 50, fr.ORDER)
    data = dict(meta, **counts, fields=field[None], edits=flags[idx].sum(axis=0, keepdims=True),
                residuals=np.array([diag["rel_res"]]), flux=np.array([diag["flux_res"]]),
                symmetry=np.array([diag["reciprocity"]]))
    if job.state in fr.KEEP:
        data.update(blocks=np.stack([b[0] for b in blocks]), rhs=np.stack([b[1] for b in blocks]),
                    base=np.stack([b[2] for b in blocks]), flags=flags)
    data.update(sha256=fr.checksum(data))
    return data


def validate(data, meta):
    fr.validate(data, meta)
    whole = int(data["reused_whole"])
    actual = sum(int(data[k]) for k in ("new_blocks", "reused_fab", "reused_tol", "reused_domain"))
    if (whole not in (0, 1) or int(data["fresh_solves"]) != 1-whole
            or actual != meta["unique"]*(1-whole)):
        raise ValueError("Incorrect joint replay work counts")


def run(job, shared=False):
    start = perf_counter()
    keys, ids = fr.layout_ids(job.layouts)
    meta = fr.metadata(job.mesh, job.state, job.layouts, len(keys), job.digest)
    if job.file.exists():
        with np.load(job.file, allow_pickle=False) as f:
            validate(dict(f), meta)
        return
    winners, _ = previous()
    same = fr.geometry_id(*winners[job.dev, "robust"]) == meta["keys"][0]
    old = original(job) if (same or job.state in fr.KEEP) and old_path(job).is_file() else None
    if same and old is not None:
        data = old[1]
        data.update(reused_whole=1, fresh_solves=0, new_blocks=0, reused_fab=0, reused_domain=0,
                    reused_tol=0, shared_wall=0)
    else:
        data = assemble(job, meta, keys, ids, old, shared)
    data["seconds"] = perf_counter()-start
    validate(data, meta)
    if job.digest != fr.fingerprint():
        raise ValueError("R6 implementation changed during replay")
    fr.persist(job.file, **data)
    print(job.file.name, "whole", data["reused_whole"], "new", data["new_blocks"],
          round(data["seconds"], 3), flush=True)


def schedule(jobs, workers):
    """Use the old field only on an identical layout. Otherwise solve each array."""
    groups, singles, spatial = {}, [], []
    winners, _ = previous()
    for job in jobs:
        if job.file.is_file() or (old_path(job).is_file()
                and fr.geometry_id(*winners[job.dev, "robust"]) == fr.geometry_id(*next(iter(job.layouts.values())))):
            run(job)
        elif job.state in fr.SPATIAL:
            spatial.append(job)
        elif job.state in TRAIN or job.state in fr.KEEP:
            singles.append(job)
        else:
            groups.setdefault(wall_file(job), []).append(job)
    if not (singles or groups or spatial):
        return
    fr.archived_workflow(jobs[0].root)
    with ProcessPoolExecutor(workers) as pool:
        waiting = {pool.submit(prepare_wall, group[0]): group for group in groups.values() if len(group) > 1}
        singles.extend(g[0] for g in groups.values() if len(g) == 1)
        pending = [pool.submit(run, j) for j in singles]
        for task in as_completed(waiting):
            task.result()
            pending.extend(pool.submit(run, j, True) for j in waiting[task])
        for task in pending:
            task.result()
        list(pool.map(run, spatial))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("layouts", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--devices", choices=fr.DEVICES, nargs=1, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fab", type=Path, default=Path("output/Fab1"))
    p.add_argument("--tol", type=Path, default=Path("output/Tol_v1"))
    p.add_argument("--phase", choices=("both", "uniform", "spatial"), default="both")
    args = p.parse_args()
    if args.workers < 1:
        p.error("Use at least one worker")
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    layouts = fr.winners(args.layouts, args.devices)
    sources = {"uniform": fr.UNIFORM, "spatial": fr.SPATIAL,
               "both": (*fr.UNIFORM, *fr.SPATIAL)}[args.phase]
    digest = fr.fingerprint()
    jobs = [Job(root, args.fab.resolve(), args.tol.resolve(), layouts, mesh, s, digest)
            for s in sources for mesh in reversed(fr.MESHES)]
    schedule(jobs, args.workers)


if __name__ == "__main__":
    main()
