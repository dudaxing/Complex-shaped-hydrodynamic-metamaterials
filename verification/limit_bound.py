"""Geometric bounds on two-load responses, using only local full trace blocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .grid_panel import NAMES, panel
from .limit_residual import radius, solve_bounded
from .limit_wall import Wall, init, uniform
from .neighbor_fields import archived_workflow, masks, observation, geometry_id, persist

STEPS = 6


def corrected(work, layout, m, cache=None, *, steps=STEPS):
    key = geometry_id(*layout)
    path = work/f"lift{steps}_{m}_{key}.npz"
    if not path.is_file():
        start = perf_counter()
        micro = archived_workflow(work)[0]
        u, d = solve_bounded(Wall(micro), None, *layout, m, 6, {} if cache is None else cache, steps=steps)
        meta = dict(key=key, mesh=m, steps=steps, sec=perf_counter()-start,
                    **{k: v for k, v in d.items() if np.isscalar(v)})
        persist(path, u=u, coarse=d["coarse"], gamma=d["gamma"], meta=json.dumps(meta, allow_nan=False))
        print("lift", m, key[:9], round(meta["sec"], 2), flush=True)
    with np.load(path) as a:
        result = dict(a)
    d = json.loads(result.pop("meta").item())
    if d["key"] != key or d["mesh"] != m or d["steps"] != steps:
        raise ValueError("stale lifted response")
    return dict(**d, **result)


def estimate(item, background, core, outer, coarse=False):
    """Convert energy majorants into radii for W and C in units of one pitch."""
    col = "coarse" if coarse else "u"
    u, b = item[col], background[col]
    h = observation(u, b, core, outer)
    wo = b[outer].reshape(-1, 2)
    dc = b[core].mean(axis=0)
    sb = np.linalg.svd(wo, compute_uv=False)
    sd = np.linalg.svd(dc, compute_uv=False)
    do, bo = (radius(x, outer, coarse=coarse) for x in (item, background))
    di, bi = (radius(x, core, mean=True, coarse=coarse) for x in (item, background))
    if min(sb[-1]-bo, sd[-1]-bi) <= 0.:
        raise ArithmeticError("reference may be singular")
    # Sylvester bound for the perturbation of the Gram square root.
    gram = (2*sb[0]+bo)*bo/(2*sb[-1]-bo)
    dw = (do+bo+np.linalg.norm(h[:-2], 2)*gram)/(sb[-1]-bo)
    dc = (di+np.linalg.norm(h[-2:], 2)*bi)/(sd[-1]-bi)
    return h, np.array([dw, dc])


def bound(work, dev, layout, m, cache=None, *, steps=STEPS):
    case = corrected(work, layout, m, cache, steps=steps)
    bg = corrected(work, uniform(), m, cache, steps=steps)
    core, _, outer = masks(archived_workflow(work)[2], dev)
    h, eps = estimate(case, bg, core, outer)
    return h, eps, [{k: v for k, v in entry.items() if np.isscalar(v)} for entry in (case, bg)]


def task(args):
    work, name, m = args
    layout = panel(name)[0] if name else uniform()
    corrected(work, layout, m)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    work = args.work.resolve()
    init(work)
    jobs = [(work, n, m) for n in (None, *NAMES) for m in (25, 30)]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(task, jobs))
