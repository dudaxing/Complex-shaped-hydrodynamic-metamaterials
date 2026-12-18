"""Uniform-wall MF-DCO: batch comparisons or one live two-observation design."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from time import sleep

import numpy as np

from .grid_forecast import digest
from .limit_bound import bound
from .limit_policy import adapt, propose, update
from .limit_ports import Responses
from .limit_search import STAGES, generate, menu, source_signature
from .limit_wall import MESH, measure
from .neighbor_fields import DEVICES, archived_workflow, persist, target
from .port_search import ARMS, label
from .study_lattice_mfdco import dump

MODES = ("legacy", "shared", "all", "phase", "screen", "adaptive")


def locked(path, metadata):
    if path.is_file():
        if json.loads(path.read_text()) != metadata:
            raise ValueError(f"previous decision changed in {path.name}")
    else:
        dump(path, metadata)


def design(task):
    work, dev, matched, stage, method = task
    root = stage+"_"+label(dev, matched)
    out = work/(root+("_"+method if method else "")+"_decisions.json")
    meta, arrays, layouts = menu(work, dev, matched, stage)
    h0, goal = arrays["H0"], target(archived_workflow(work)[2], dev)
    keys = [r["key"] for r in meta["rows"]]
    cache, methods = {}, {}

    def evaluate(mode):
        z = Responses(work, dev)
        if stage == "early":
            for m in MESH:
                z.at(layouts[0], m)
        policy = "screen" if mode == "adaptive" else mode

        def lookup(g, i):
            return z.at(layouts[i], MESH[g])

        j, fields, lock = propose(h0, goal, lookup, policy)
        lock.update(keys=keys, digest=digest(h0, goal, fields), stage=stage, mode=mode)
        locked(work/(root+"_"+mode+"_proposal.json"), lock)
        if j == 0:
            raise ValueError("a non-anchor proposal is required")
        if j not in cache:
            cache[j] = measure(work, dev, layouts[j], 20)
        trial, stats = cache[j]
        i, y, post = update(h0, trial, goal, fields, j, policy)
        calls = z.calls()
        entry = dict(queries=[[20, 0], [20, j]], lock=lock, trial_digest=digest(trial),
                     trial=stats, calls=calls, post=post.tolist())
        if mode == "adaptive":
            details, lift_fields, blocks = [], {}, {}

            def lift(g, k):
                h, eps, info = bound(work, dev, layouts[k], MESH[g], blocks.setdefault(g, {}))
                details.append(dict(g=g, i=k, radii=eps.tolist(), info=info))
                lift_fields[f"z{g}_{k}"] = h
                return h, float(np.linalg.norm(eps))

            i, history, pair, error = adapt(y, j, lock["scale"], goal, lift)
            entry.update(**history, lifted=details)
            persist(work/(root+"_upgrade.npz"), pair=pair, error=error, **lift_fields)
        entry.update(proposal=j, selected=i, key=keys[i])
        return entry

    for mode in ([method] if method else MODES):
        methods[mode] = evaluate(mode)
    if method:
        row = methods[method]["selected"]
        persist(work/(root+"_"+method+"_layout.npz"), sid=layouts[row][0], params=layouts[row][1],
                idx=arrays["idx"][row])
    locked(out, dict(name=root, methods=methods))
    print(root, [(k, v["proposal"], v["selected"], len(v.get("lifted", []))) for k, v in methods.items()],
          flush=True)


def ready(work, n):
    folder = work/(n+"_menu.json")
    if not folder.is_file():
        return False
    menu_data = json.loads(folder.read_text())
    if "generation" not in menu_data:
        return False
    keys = [r["key"] for r in menu_data["rows"]]
    # Batch scheduling only. No observation value is inspected.
    return all((work/f"port_{m}_6_{k}.npz").is_file() for m in MESH for k in keys)


def batch(work, workers, wait):
    tasks = [(d, b) for d, b in ARMS]
    futures = []
    with ProcessPoolExecutor(workers) as pool:
        while tasks:
            for dev, b in tasks.copy():
                n = label(dev, b)
                if wait and not all(ready(work, s+"_"+n) for s in STAGES):
                    continue
                futures.append(pool.submit(both, (work, dev, b)))
                tasks.remove((dev, b))
            for f in futures:
                if f.done():
                    f.result()
            if tasks:
                sleep(5)
        for f in futures:
            f.result()


def both(task):
    for s in STAGES:
        design((*task, s, None))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--device", choices=DEVICES)
    p.add_argument("--matched", action="store_true")
    p.add_argument("--stage", choices=STAGES, default="early")
    p.add_argument("--method", choices=MODES, default="adaptive")
    p.add_argument("--wait", action="store_true", help="batch: allow a running limit_panel ports job")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    work = a.work.resolve()
    source_signature(work)
    if a.device:
        task = work, a.device, a.matched, a.stage
        generate(task)
        design((*task, a.method))
    else:
        batch(work, a.workers, a.wait)
