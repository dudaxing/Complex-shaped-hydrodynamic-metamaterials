"""Add angle and coupled shape moves to a frozen MF-DCO manufacturing library."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
from .fab_generate import tile, Filter, load, ORDER, VARIANTS
from .fab_catalog import library, TRAIN, MESHES, signature, condense
from .fab_search import surroundings, loadlib
from .neighbor_fields import archived_workflow, persist, geometry_id, DATA
from .fab_panel import read
from .fab_kernel import kernel
from .tol_flow import SAMPLES

ACTIONS = ((1., 1., -2.5), (1., 1., 2.5), (1.025, .98, -5.), (1.025, .98, 5.))


def previous(root):
    return root.parent/"Fab1"


def old(root, dev):
    return surroundings(previous(root), dev)


def build(job):
    root, dev = job
    begin = perf_counter()
    micro = archived_workflow(root)[0]
    gate = Filter(micro)
    with np.load(library(old(root, dev), dev)) as f:
        base, k0, x0, bg = (f[k] for k in ("choices", "sid", "params", "bg"))
    keys = {tile(k, x): i for i, (k, x) in enumerate(zip(k0, x0, strict=True))}
    count = len(keys)
    if count != len(k0):
        raise ValueError("Unexpected duplicates")
    trial = load(previous(root)/f"trial_{dev}.npz")
    check = {q["variant"]: q["key"] for q in read(DATA/"fab_rank.csv") if q["device"] == dev}
    starts = []
    for v in VARIANTS:
        a, b = trial[dev, v]
        if geometry_id(a, b) != check[v]:
            raise ValueError("Stale starting point")
        starts.append([keys[tile(k, x)] for k, x in zip(a.flat, b.reshape(-1, 9), strict=True)])
    starts = np.array(starts, dtype=np.int32)
    added = np.full((len(ACTIONS), len(k0)), -1, np.int32)
    for i in np.unique(starts):
        if i == bg:
            added[:, i] = i
            continue
        for j, action in enumerate(ACTIONS):
            p = x0[i].copy()
            p[:2] *= action[:2]
            p[2] += np.deg2rad(action[2])
            p = gate.project(int(k0[i]), p)
            key = tile(k0[i], p)
            added[j, i] = keys.setdefault(key, len(keys))
    menu = np.vstack((base, added[:, starts].reshape(-1, 2500)))
    new = list(keys)[count:]
    sid = np.array([k for k, _ in new], np.int32)
    params = np.array([np.frombuffer(x) for _, x in new])
    if menu.min() < 0 or menu.max() != len(keys)-1:
        raise ValueError("Invalid library")
    margin, radius, extent = np.inf, 0., 0.
    for k, x in zip(sid, params, strict=True):
        xy = 800*micro.shape_local_polygon(int(k), x, n_pts=SAMPLES)
        margin = min(margin, kernel(xy))
        radius = max(radius, np.linalg.norm(xy, axis=1).max())
        c, s = np.cos(x[2]), np.sin(x[2])
        extent = max(extent, abs(xy@np.array([[c, s], [-s, c]])).max())
    if not (margin > 0 and radius <= 1000 and extent <= 380.50000001):
        raise ValueError("Invalid trace reserve")
    width = np.array([gate.width[key] for key in new])
    persist(library(root, dev), choices=menu, starts=starts, sid=sid, params=params,
            base_count=count, old_signature=signature(k0, x0), bg=bg, width=width,
            margin=margin, radius=radius, extent=extent, seconds=perf_counter()-begin)
    print(dev, count, len(new), margin, min(width), perf_counter()-begin, flush=True)


def domain(root, dev):
    with np.load(library(old(root, dev), dev)) as a, np.load(library(root, dev)) as b:
        sig = signature(a["sid"], a["params"]), signature(b["sid"], b["params"])
        if b["old_signature"] != sig[0] or np.min(b["width"]) < 80.2:
            raise ValueError("Domain mismatch")
        return (np.r_[a["sid"], b["sid"]], np.vstack((a["params"], b["params"])),
                b["starts"], b["choices"], sig)


def blocks(root, dev, mesh, state, sig):
    x, y = (loadlib(p, dev, mesh, state, s) for p, s in zip((old(root, dev), root), sig, strict=True))
    return tuple(np.concatenate((a, b)) for a, b in zip(x, y, strict=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--devices", nargs="+", choices=ORDER, default=ORDER)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    archived_workflow(root)
    with ProcessPoolExecutor(args.workers) as pool:
        pending = [pool.submit(build, (root, d)) for d in args.devices]
        jobs = []
        for d, work in zip(args.devices, pending, strict=True):
            work.result()
            for m in reversed(MESHES):
                for state in TRAIN:
                    jobs.append(pool.submit(condense, (root, d, m, state)))
        for work in jobs:
            work.result()
