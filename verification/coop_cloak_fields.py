"""Two mesh, two channel factorial substitutions at the circular cloak mid-shell."""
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
from .floor_cloak_fields import fingerprint
from .joint_replay import Job, recover
from .neighbor_fields import DATA, geometry_id, persist
from .tol_flow import layout_ids
from .tol_response import MESHES

DEVICES = ("circ_cloak",)
ROOT = Path("output/CoopCloak")
NAMES = ("size_angle", "family", "single", "neighbor")
SOURCES = ("nominal", "plus5")


def different(a, b):
    return (a[0] != b[0]) | (a[1] != b[1]).any(axis=-1)


def frozen():
    d, = DEVICES
    guard, balance = (load(DATA/(p+"_winners.npz"))[d, "robust"] for p in ("guard", "balance"))
    margin = load(DATA/"balance_shortlist.npz")[d, "margin"]
    full = load(DATA/"floor_winners.npz")[d, "full"]
    return guard, balance, margin, full


def partition(guard, balance, margin, full):
    d, = DEVICES
    x, y = geometry.unit_centroids_mm()
    r = (np.hypot(x, y)-geometry.CIRC_R1)/(geometry.CIRC_R2-geometry.CIRC_R1)
    shell = geometry.device_region_masks(x, y, d)[1]
    target = different(guard, balance) & (r >= 1/3) & (r < 2/3)
    ix, iy = np.indices(target.shape)
    a, b = np.nonzero(target)
    dist = np.maximum(abs(ix[..., None]-a), abs(iy[..., None]-b)).min(axis=2)
    if np.any(different(balance, full) & (dist <= 3)):
        raise ValueError("Unexpected historical local edits")
    new_shape = guard[0] != balance[0]
    new_length = guard[1][..., 0] != balance[1][..., 0]
    masks = (target & ~new_shape & new_length, target & new_shape, target & ~new_shape & ~new_length,
             shell & (dist == 1) & different(full, margin))
    if (tuple(t.sum() for t in masks) != (4, 4, 1, 4) or np.any(sum(masks) > 1)
            or not np.array_equal(sum(masks[:3]), target)):
        raise ArithmeticError("Groups differ from the archived pair")
    return masks, dist, shell


def layouts(d):
    if d not in DEVICES:
        raise ValueError(d)
    guard, balance, margin, full = frozen()
    masks, _, _ = partition(guard, balance, margin, full)
    cases = {}
    for m in range(16):
        k, p = (v.copy() for v in full)
        for j, mask in enumerate(masks):
            donor = guard if j < 3 else margin
            if m & (1 << j):
                k[mask], p[mask] = donor[0][mask], donor[1][mask]
        cases[m] = k, p
    if len({geometry_id(*x) for x in cases.values()}) != 16:
        raise ArithmeticError("Repeated geometry in intervention cube")
    return cases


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
