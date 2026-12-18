"""Independent labels on common unions, kept separate from design callbacks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .limit_ports import fetch
from .limit_wall import MESH, raw, uniform
from .neighbor_fields import archived_workflow, geometry_id, masks
from .neighbor_search import rebuild
from .port_search import ARMS, catalog, label
from .tangent_search import STAGES, bind, load, path


def union(work, dev, b):
    keys, ids, d, stages = [], [], [], {}
    for s in STAGES:
        info, ar, pilots, names, _ = load(work, dev, b, s)
        mapping = []
        for i, k in enumerate(names):
            if k not in keys:
                keys.append(k)
                ids.append(ar["idx"][i])
                d.append(ar["D"][i])
            j = keys.index(k)
            np.testing.assert_array_equal(ids[j], ar["idx"][i])
            np.testing.assert_allclose(d[j], ar["D"][i], atol=1.e-11)
            mapping.append(j)
        assert mapping[0] == 0
        stages[s] = dict(index=mapping, pilots=pilots, search=info)
    return keys, np.stack(ids), np.stack(d), stages


def holdout(work, name, stages):
    out = {0}
    for s, obj in stages.items():
        decisions = json.loads(path(work, name, s, "decisions.json").read_text())
        for rec in decisions.values():
            out.add(obj["index"][rec["proposal"]])
    return sorted(out)


def solve(job):
    w, dev, key, index, grids, kind = job
    if dev:
        shell = masks(archived_workflow(w)[2], dev)[1]
        layout = rebuild(catalog(w)[0], shell, index)
    else:
        layout = uniform()
    assert geometry_id(*layout) == key
    for m in grids:
        if kind == "ports":
            fetch(w, layout, m)
        else:
            raw(w, layout, m)


def jobs(w, kind):
    grids = MESH if kind in ("ports", "panel") else (int(kind),)
    tasks = []

    def add(dev, k, ids):
        missing = [m for m in grids if not (w/(f"port_{m}_6_{k}.npz" if kind == "ports" else
                                               f"snap_{m}_{k}.npz")).is_file()]
        if missing:
            tasks.append((w, dev, k, ids, missing, kind))
    add(None, geometry_id(*uniform()), None)
    for dev, b in ARMS:
        name = label(dev, b)
        keys, idx, _, stages = union(w, dev, b)
        use = range(len(keys)) if grids == MESH else holdout(w, name, stages)
        print(name, len(keys), len(use), flush=True)
        for i in use:
            add(dev, keys[i], idx[i])
    return tasks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("kind", choices=("ports", "panel", "35", "40"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    w = args.work.resolve()
    bind(w)
    tasks = jobs(w, args.kind)
    print("missing", len(tasks), sum(len(t[4]) for t in tasks), flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(solve, tasks))
