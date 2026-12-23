"""Counterfactual R6 fields for the existing complex concentrators, outside design budgets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np

from reproduction import geometry
from . import port_operator as op
from .fab_generate import load
from .joint_replay import Job, recover
from .limit_wall import uniform
from .neighbor_fields import DATA, geometry_id, persist
from .tol_flow import identity, layout_ids
from .tol_response import MESHES

DEV = "comp_conc"
ARMS = ("robust", "joint", "secondary")
PROFILES = ("nominal", "plus5")
ROOT = Path("output/GuardGrowth")
ORD = 6


def designs():
    tag = DEV, "robust"
    names = ("fab_winners", "joint_winners", "joint_secondary")
    return {a: load(DATA/(f+".npz"))[tag] for a, f in zip(ARMS, names, strict=True)}


def partitions():
    x, y = geometry.unit_centroids_mm()
    theta = np.arctan2(y, x)
    lo, hi = geometry.r1_complex_conc(theta), geometry.r2_complex(theta)
    r = (np.hypot(x, y)-lo)/(hi-lo)
    zones = geometry.device_region_masks(x, y, DEV)
    tiers = tuple(zones[1] & (3*r >= j) & (3*r < j+1) for j in range(3))
    if (not np.all(sum(zones) == 1) or not np.array_equal(sum(tiers), zones[1])
            or not all(a.any() for a in (*zones, *tiers))):
        raise ValueError("Partition does not cover the concentrator")
    return zones, tiers


def switched(parts, mask):
    return np.logical_or.reduce([p & bool(mask & 1 << j) for j, p in enumerate(parts)])


def plan():
    """code = geometry ID + catalogue length times the local offset switch."""
    pairs = {**designs(), "uniform": uniform()}
    keys, ids = layout_ids(pairs)
    zones, tiers = partitions()
    for arm in ARMS:
        if np.any((ids[arm] != ids["robust"]) & ~zones[1].ravel()):
            raise ValueError("Unanticipated non-shell changes")
    cases = {}
    for arm in pairs:
        for mask in range(8):
            cases["wall", arm, mask] = ids[arm]+len(keys)*switched(zones, mask).ravel()
    for arm in ARMS[1:]:
        for mask in range(1, 7):
            idx = np.where(switched(tiers, mask).ravel(), ids[arm], ids["robust"])
            for s, state in enumerate(PROFILES):
                cases[state, arm, mask] = idx+s*len(keys)
    return pairs, keys, cases


def experiment_id(pairs, cases):
    h = hashlib.sha256(identity().encode())
    for name, pair in pairs.items():
        h.update((name+geometry_id(*pair)).encode())
    for key, indices in cases.items():
        h.update(str(key).encode())
        h.update(np.asarray(indices, dtype="<i4").tobytes())
    return h.hexdigest()


def run(job):
    root, mesh, fab, joint = job
    pairs, keys, cases = plan()
    start = perf_counter()
    blocks = []
    for s in PROFILES:
        item = Job(joint/f"replay_{DEV}", fab, fab.parent/"Tol_v1",
                   {(DEV, "robust"): pairs["robust"]}, mesh, s, "")
        values, counts = recover(item, keys)
        if counts["reused_domain"] != len(keys) or any(b is None for b in values):
            raise ValueError("Expected exact joint and manufacturing catalogue hits")
        blocks.extend(values)
    flags = np.stack([x[3] for x in blocks])
    if flags[:, :2].any():
        raise ValueError("Trace clipping")
    load_s = perf_counter()-start
    print(mesh, len(blocks), "blocks", len(cases), "cases", flush=True)
    rows = []
    for name, code in cases.items():
        now = perf_counter()
        u, diag = op._global([blocks[i] for i in code], 50, ORD)
        rows.append((u, diag["rel_res"], diag["flux_res"], diag["reciprocity"],
                     flags[code, 2].sum(), perf_counter()-now))
        if len(rows) % 8 == 0:
            print(mesh, len(rows), "solved", round(perf_counter()-start, 2), flush=True)
    fields = np.stack([row[0] for row in rows])
    persist(root/f"growth_{mesh}.npz", **dict(zip(
        ("fields", "residual", "flux", "reciprocity", "sealed", "seconds"),
        zip(*rows), strict=True)), mesh=mesh, order=ORD, read_s=load_s, nblocks=len(blocks),
        field_sha=hashlib.sha256(fields.tobytes()).hexdigest(), signature=experiment_id(pairs, cases))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--fab", type=Path, default=Path("output/Fab1"))
    p.add_argument("--joint", type=Path, default=Path("output/Joint1"))
    p.add_argument("--workers", type=int, default=2, choices=(1, 2))
    a = p.parse_args()
    a.root.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(run, [(a.root, m, a.fab, a.joint) for m in MESHES]))
