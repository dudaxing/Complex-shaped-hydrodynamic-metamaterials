"""Post-lock wall consistency and clearance checks on all finalists, including pilots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import sleep

import numpy as np

from .limit_clearance import contour_check
from .limit_tail import stencil
from .neighbor_fields import DATA, archived_workflow, masks
from .neighbor_search import rebuild
from .port_search import ARMS, catalog, label
from .study_lattice_mfdco import dump
from .tangent_search import STAGES, bind, load, path


def check(task):
    w, dev, k, ids = task
    micro, _, cap = archived_workflow(w)
    shell = masks(cap, dev)[1]
    db = catalog(w)[0]
    grid = np.full(shell.shape, -1, dtype=int)
    grid[shell] = ids
    geo = contour_check(micro, db)(grid)
    geo["thickness_um"] = float(db["h_eff_um"][ids].min())
    layout = rebuild(db, shell, ids)
    old = json.loads((DATA/"limit_certificates.json").read_text())["rows"]
    for m in (25, 30):
        tag = f"{m}_{k}"
        geo[m] = old[tag]["stencil"] if tag in old else stencil(micro, layout, m)
    dump(w/f"audit_{k}.json", geo)
    return k


def run(w, workers, wait):
    tasks = [(dev, b, s) for dev, b in ARMS for s in STAGES]
    todo = {}
    with ProcessPoolExecutor(workers) as pool:
        while tasks:
            for dev, b, s in tasks.copy():
                lock = path(w, label(dev, b), s, "decisions.json")
                if wait and not lock.exists():
                    continue
                choices = json.loads(lock.read_text())
                _, a, _, keys, _ = load(w, dev, b, s)
                for i in sorted({0, *(r["proposal"] for r in choices.values())}):
                    k = keys[i]
                    if k not in todo:
                        todo[k] = None if (w/f"audit_{k}.json").is_file() else pool.submit(
                            check, (w, dev, k, a["idx"][i]))
                tasks.remove((dev, b, s))
            if tasks:
                sleep(12)
        results = {}
        for k, future in todo.items():
            if future:
                assert future.result() == k
            results[k] = json.loads((w/f"audit_{k}.json").read_text())
    dump(DATA/"tangent_audit.json", results)
    print(len(results), min(v["1280"]["min_gap_um"] for v in results.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    root = a.work.resolve()
    bind(root)
    run(root, a.workers, a.wait)
