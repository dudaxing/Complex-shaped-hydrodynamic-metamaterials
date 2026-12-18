"""Compute and lock r=6 rankings on frozen MF-DCO menus without fine MAC labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .grid_panel import NAMES, STEM, keys, panel
from .grid_policy import MESHES, METHODS, losses, propose, transport
from .neighbor_fields import (DATA, archived_workflow, bind, masks, observation,
                              persist, target)
from .port_operator import solve
from .study_lattice_mfdco import REV, dump

ORDER = 6


def digest(*values):
    h = hashlib.sha256()
    for a in values:
        h.update(np.asarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


def predict_grid(work, dev, rows, m, aligned=False, cache=None):
    micro, _, cap = archived_workflow(work)
    core, _, outer = masks(cap, dev)
    if cache is None:
        cache = {}

    def run(sid, p):
        start = perf_counter()
        if aligned:
            from .grid_alignment import solve_aligned
            u, d = solve_aligned(micro, cap, sid, p, m, ORDER, cache)
        else:
            u, d = solve(micro, sid, p, m, ORDER, cache)
        return u, dict(**d, sec=perf_counter()-start)

    p0 = np.zeros((50, 50, 9))
    p0[..., :2] = .56
    bg, info = run(np.zeros((50, 50), int), p0)
    results, diagnostics = [], [info]
    for sid, p in rows:
        u, info = run(sid, p)
        results.append(observation(u, bg, core, outer))
        diagnostics.append(info)
    return np.stack(results), diagnostics


def inputs(name):
    with np.load(DATA/(STEM+"_fields.npz")) as a:
        return a[name+"_anchor"], a[name+"_goal"]


def prefix(name, mesh, aligned):
    return f"r6_{name}_{mesh}"+("_aligned" if aligned else "")


def get(work, name, m, aligned=False):
    base = prefix(name, m, aligned)
    info = json.loads((work/(base+".json")).read_text())
    with np.load(work/(base+".npz")) as a:
        z = a["z"]
    if (info["keys"] != keys(name) or info["digest"] != digest(z) or
            (info["mesh"], info["r"], info["aligned"], info["V6"]) != (m, ORDER, aligned, REV)):
        raise ValueError("stale response")
    return z, info


def evaluate(task):
    work, name, m, aligned = task
    base = prefix(name, m, aligned)
    if (work/(base+".json")).exists():
        get(*task)
        return
    dev = name.rsplit("_", 1)[0]
    z, diagnostics = predict_grid(work, dev, panel(name), m, aligned)
    if m == 20 and not aligned:
        with np.load(DATA/(STEM+"_fields.npz")) as a:
            np.testing.assert_allclose(z, a[name+"_Z6"], rtol=1.e-6, atol=1.e-9)
    persist(work/(base+".npz"), z=z)
    dump(work/(base+".json"), dict(mesh=m, r=ORDER, V6=REV, aligned=aligned, keys=keys(name),
                                    diagnostics=diagnostics, digest=digest(z)))
    print(base, round(sum(t["sec"] for t in diagnostics), 1), flush=True)


def freeze(work, name, aligned):
    rows = [get(work, name, m, aligned and m != 20) for m in MESHES]
    h0, goal = inputs(name)
    _, _, cap = archived_workflow(work)
    np.testing.assert_allclose(goal, target(cap, name.rsplit("_", 1)[0]), atol=1.e-13)
    z = np.stack([a[0] for a in rows])
    scores = losses(transport(z, h0), goal)
    record = dict(keys=keys(name), digest=digest(z, h0, goal), aligned25=aligned,
                  loss=scores.tolist(), proposals={k: propose(scores, k) for k in METHODS})
    if aligned:
        record["aligned30"] = True
    file = work/(name+("_aligned" if aligned else "")+"_grid_lock.json")
    if file.exists():
        old = json.loads(file.read_text())
        if old != record:
            raise ValueError("previously locked predictions changed")
    else:
        dump(file, record)
        print("locked", name, record["proposals"], flush=True)
    return record, z, [a[1] for a in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--world", action="store_true",
                        help="sample M25 and M30 in physical coordinates, use the existing r6 M20")
    parser.add_argument("--names", nargs="+", choices=NAMES, default=NAMES)
    args = parser.parse_args()
    work = args.work.resolve()
    bind(work)
    archived_workflow(work)
    grid = [25, 30] if args.world else [30, 20, 25]
    jobs = [(work, n, m, args.world) for n in args.names for m in grid]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(evaluate, jobs))
    for name in args.names:
        freeze(work, name, args.world)


if __name__ == "__main__":
    main()
