"""Collect locked choices, measured union and held-out responses. No new solves."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import sleep

import numpy as np

from .collect_limit import check, read
from .grid_forecast import digest
from .limit_bound import bound
from .limit_ports import Responses
from .limit_wall import MESH, measure, raw, uniform
from .neighbor_fields import DATA, REV, archived_workflow, masks, target
from .neighbor_search import rebuild
from .port_search import ARMS, catalog, label
from .study_lattice_mfdco import dump
from .tangent_panel import holdout, union
from .tangent_policy import POLICIES, BUDGET
from .tangent_search import STAGES, bind, path

EXTERNAL = (35, 40)


def pack(work, dev, b):
    db, cap = catalog(work)[0], archived_workflow(work)[2]
    arrays = {k: {} for k in ("layouts", "ports", "mac", "lift")}
    bg = uniform()
    old = read(DATA/"limit_results.json")["cases"]
    name = label(dev, b)
    keys, ids, d, stages = union(work, dev, b)
    for s in ("plain", "early"):
        source = old[name]["stages"][s]["search"]
        assert [q["key"] for q in stages[s]["search"]["rows"]] == [q["key"] for q in source["rows"]]
    obs = masks(cap, dev)
    arrays["layouts"].update({name: ids, name+"_D": d, name+"_shell": obs[1]})
    models = [rebuild(db, obs[1], i) for i in ids]
    row = dict(keys=keys, goal=target(cap, dev).tolist(),
               stages=stages, metrics={}, corrections={})
    z = Responses(work, dev)
    for m in MESH:
        for layout in models:
            check(work, layout, m, "port")
        arrays["ports"][f"{name}_{m}"] = np.stack([z.at(l, m) for l in models])
    hold = holdout(work, name, stages)
    row["external"] = hold
    for m in (*MESH, *EXTERNAL):
        mac, stats = [], []
        for i in hold if m in EXTERNAL else range(len(keys)):
            check(work, models[i], m, "snap")
            h, met = measure(work, dev, models[i], m)
            assert met["key"] == keys[i]
            mac.append(h)
            stats.append(dict(i=i, **met))
        arrays["mac"][f"{name}_{m}"] = np.stack(mac)
        row["metrics"][str(m)] = stats
    for g, m in enumerate(MESH[1:], 1):
        check(work, bg, m, "lift6")
        for i in hold:
            check(work, models[i], m, "lift6")
            field, eps, meta = bound(work, dev, models[i], m)
            assert meta[0]["key"] == keys[i]
            tag = f"{m}_{i}"
            arrays["lift"][name+"_"+tag] = field
            row["corrections"][tag] = dict(bounds=eps.tolist(), info=meta)
    for s, obj in stages.items():
        choices = read(path(work, name, s, "decisions.json"))
        assert list(choices) == list(POLICIES)
        for policy, rec in choices.items():
            assert rec["pre"] == read(path(work, name, s, policy+"_lock.json"))
            assert len(rec["calls"]) == BUDGET
            j = obj["index"][rec["proposal"]]
            assert j != 0 and rec["queries"] == [keys[0], keys[j]]
            assert rec["trial"] == digest(arrays["mac"][name+"_20"][j])
        obj["decisions"] = choices
    print(name, len(keys), len(hold), flush=True)
    return row, arrays


def ready(w, name):
    keys, extra = set(), set()
    for s in STAGES:
        lock = path(w, name, s, "decisions.json")
        if not lock.is_file():
            return False
        for rec in read(lock).values():
            keys.update(rec["pre"]["keys"])
            extra.update(rec["queries"])
    return (all((w/f"snap_{m}_{k}.npz").is_file() and
                (w/f"port_{m}_6_{k}.npz").is_file() for k in keys for m in MESH)
            and all((w/f"snap_{m}_{k}.npz").is_file() for k in extra for m in EXTERNAL))


def batches(work, workers, wait):
    if workers == 1:
        for dev, b in ARMS:
            name = label(dev, b)
            while wait and not ready(work, name):
                sleep(15)
            yield name, pack(work, dev, b)
        return
    with ProcessPoolExecutor(workers) as pool:
        pending, jobs = list(ARMS), {}
        while pending:
            for dev, b in pending.copy():
                name = label(dev, b)
                if wait and not ready(work, name):
                    continue
                jobs[name] = pool.submit(pack, work, dev, b)
                pending.remove((dev, b))
            if pending:
                sleep(15)
        for dev, b in ARMS:
            name = label(dev, b)
            yield name, jobs[name].result()


def collect(work, workers=3, wait=False):
    bind(work)
    db = catalog(work)[0]
    arrays = {k: {} for k in ("layouts", "ports", "mac", "lift")}
    result = dict(V6=REV, sources=read(work/"tangent_source.json"), cases={})
    bg = uniform()
    for m in (*MESH, *EXTERNAL):
        check(work, bg, m, "snap")
    for m in MESH:
        check(work, bg, m, "port")
    result["background_sec"] = float(raw(work, bg, 20)["sec"])
    for name, (row, data) in batches(work, workers, wait):
        result["cases"][name] = row
        for k, block in data.items():
            arrays[k].update(block)
    ls = arrays["layouts"]
    unique = np.unique(np.concatenate([ls[k].ravel() for k in result["cases"]]))
    ls.update(ids=unique, shape_id=db["shape_id"][unique], params=db["params"][unique])
    for k, a in arrays.items():
        np.savez_compressed(DATA/f"tangent_{k}.npz", **a)
    dump(DATA/"tangent_results.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--wait", action="store_true", help="wait for concurrently produced labels")
    args = p.parse_args()
    collect(args.work.resolve(), args.workers, args.wait)
