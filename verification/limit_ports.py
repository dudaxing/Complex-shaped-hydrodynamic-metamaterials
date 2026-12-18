"""Lazy uniform-wall interface solves; the cache never contains full MAC labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from .grid_panel import NAMES, panel
from .limit_wall import MESH, Wall, init, uniform
from .neighbor_fields import archived_workflow, geometry_id, masks, observation, persist
from .port_operator import solve


def fetch(work, layout, m, r=6, cache=None):
    key = geometry_id(*layout)
    path = work/f"port_{m}_{r}_{key}.npz"
    if not path.is_file():
        micro = archived_workflow(work)[0]
        start = perf_counter()
        y, d = solve(Wall(micro), *layout, m, r, {} if cache is None else cache)
        info = dict(**d, sec=perf_counter()-start, mesh=m, order=r, key=key)
        persist(path, y=y, info=json.dumps(info, allow_nan=False))
    with np.load(path, allow_pickle=False) as f:
        y, info = f["y"], json.loads(f["info"].item())
    if (key, m, r) != (info["key"], info["mesh"], info["order"]):
        raise ValueError("bad port cache")
    return y, info


class Responses:
    def __init__(self, work, dev):
        self.work = work
        self.mask = masks(archived_workflow(work)[2], dev)
        self.log = {}
        self.cache = {}

    def at(self, layout, m, r=6):
        def get(row):
            key = m, r, geometry_id(*row)
            if key not in self.log:
                self.log[key] = fetch(self.work, row, m, r, self.cache)
            return self.log[key][0]
        return observation(get(layout), get(uniform()), self.mask[0], self.mask[2])

    def calls(self):
        return [x[1] for x in self.log.values()]


def warm(task):
    work, name = task
    z = Responses(work, name.rsplit("_", 1)[0])
    for m in MESH:
        z.at(panel(name)[0], m)
    print(name, "R6 anchor ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.work.resolve()
    init(root)
    for m in MESH:
        fetch(root, uniform(), m)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(warm, [(root, n) for n in NAMES]))
