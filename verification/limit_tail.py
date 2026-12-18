"""Post-lock check: finish both lifted grids for every adaptive finalist.
These extra diagnostics never enter the actual design.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import sleep

import numpy as np

from reproduction.em_solver import _cutcell_alpha
from .grid_geometry import active
from .limit_bound import bound
from .limit_search import STAGES, menu, source_signature
from .limit_wall import MESH, Wall, assemble
from .neighbor_fields import archived_workflow, geometry_id
from .port_operator import distances
from .port_search import ARMS, label
from .study_lattice_mfdco import dump


def stencil(micro, layout, m):
    """Check all MAC masks, then every cut link without an all-domain link dictionary."""
    wall = Wall(micro)
    sid, params = layout
    grids = assemble(wall, sid, params, m)
    glob = active(*(d > 0 for d in grids))
    cache = {}
    changed = np.zeros(3, int)
    num = nonzero = 0
    delta = 0.
    for i, j in np.ndindex(sid.shape):
        p, k = params[i, j], int(sid[i, j])
        key = k, p.tobytes()
        if key not in cache:
            d, _ = distances(wall, k, p, m)
            masks = active(*(t > 0 for t in d), connected=False)
            cuts = []
            if not all(z[[0, -1]].all() and z[:, [0, -1]].all() for z in masks):
                raise ValueError("inactive seam")
            for l in (1, 2):
                for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    loc = masks[l]
                    x, y = np.where(loc & ~np.roll(loc, (-a, -b), axis=(0, 1)))
                    alpha = _cutcell_alpha(d[l][x, y], d[l][x+a, y+b], .05)
                    cuts.append((l, x, y, a, b, alpha))
            cache[key] = masks, cuts
        masks, cuts = cache[key]
        for idx, local in enumerate(masks):
            part = glob[idx][i*m:i*m+local.shape[0], j*m:j*m+local.shape[1]]
            changed[idx] += np.count_nonzero(local != part)
        for l, x, y, a, b, alpha in cuts:
            x, y = x+i*m, y+j*m
            actual = _cutcell_alpha(.08*grids[l][x, y], .08*grids[l][x+a, y+b], .05)
            diff = abs(alpha-actual)
            delta = max(delta, float(diff.max(initial=0.)))
            nonzero += int(np.sum(diff > 1.e-10))
            num += len(x)
    return dict(mask_mismatch=changed.tolist(), alpha_max=delta, links=num, changed=nonzero)


def run(task):
    work, dev, matched, stage = task
    root = stage+"_"+label(dev, matched)
    output = work/(root+"_tail.json")
    if output.exists():
        return
    record = json.loads((work/(root+"_decisions.json")).read_text())
    j = record["methods"]["adaptive"]["proposal"]
    layouts = menu(work, dev, matched, stage)[2]
    micro = archived_workflow(work)[0]
    result = {}
    for i in (0, j):
        if stage == "early" and i == 0:
            continue  # common anchor already checked in plain
        for m in MESH[1:]:
            l = layouts[i]
            bound(work, dev, l, m)
            result[f"{m}_{i}"] = dict(key=geometry_id(*l), **stencil(micro, l, m))
    dump(output, result)
    print("audit", root, flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    work = a.work.resolve()
    source_signature(work)
    remaining = [(work, d, b, s) for d, b in ARMS for s in STAGES]
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = []
        while remaining:
            for t in remaining.copy():
                key = t[3]+"_"+label(t[1], t[2])
                if a.wait and not (work/(key+"_decisions.json")).is_file():
                    continue
                jobs.append(pool.submit(run, t))
                remaining.remove(t)
            for job in jobs:
                if job.done():
                    job.result()
            if remaining:
                sleep(6)
        for job in jobs:
            job.result()
