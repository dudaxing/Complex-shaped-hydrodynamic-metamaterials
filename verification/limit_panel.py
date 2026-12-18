"""Independent three-grid audits plus M35 for winners, anchors and screened finalists."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import sleep

from .limit_ports import Responses
from .limit_search import STAGES, menu, source_signature
from .limit_wall import HOLD, MESH, raw
from .neighbor_fields import geometry_id
from .port_search import ARMS, label


def solve(task):
    work, dev, matched, stage, i, m = task
    row = menu(work, dev, matched, stage)[2][i]
    raw(work, row, m)


def reduced(task):
    work, dev, matched = task
    z = Responses(work, dev)
    for stage in STAGES:
        for row in menu(work, dev, matched, stage)[2]:
            for m in MESH:
                z.at(row, m)
    print("ports", label(dev, matched), len(z.log), flush=True)


def jobs(work, dev, matched, kind):
    name = label(dev, matched)
    if kind == "ports":
        return [(work, dev, matched)]
    seen = set()
    batch = []
    for stage in STAGES:
        meta = menu(work, dev, matched, stage)[0]
        if kind == "holdout":
            path = work/(stage+"_"+name+"_decisions.json")
            choices = json.loads(path.read_text())["methods"]
            indices = sorted({0, choices["screen"]["proposal"]} | {e["selected"] for e in choices.values()})
            meshes = (HOLD,)
        else:
            indices = range(7)
            meshes = MESH if kind == "panel" else (int(kind),)
        for i in indices:
            key = meta["rows"][i]["key"]
            for m in meshes:
                if (m, key) not in seen and not (work/f"snap_{m}_{key}.npz").exists():
                    batch.append((work, dev, matched, stage, i, m))
                    seen.add((m, key))
    return batch


def run(work, kind, workers, wait):
    source_signature(work)
    queue = list(ARMS)
    futures = []
    with ProcessPoolExecutor(workers) as pool:
        while queue:
            for dev, match in list(queue):
                name = label(dev, match)
                required = "decisions" if kind == "holdout" else "menu"
                if wait and not all((work/(s+"_"+name+"_"+required+".json")).is_file()
                                    for s in STAGES):
                    continue
                if wait and required == "menu" and not all(
                        "generation" in json.loads((work/(s+"_"+name+"_menu.json")).read_text())
                        for s in STAGES):
                    continue
                batch = jobs(work, dev, match, kind)
                print(kind, name, "jobs", len(batch), flush=True)
                futures.extend(pool.submit(reduced if kind == "ports" else solve, t) for t in batch)
                queue.remove((dev, match))
            for f in futures:
                if f.done():
                    f.result()
            if queue:
                sleep(4)
        for f in futures:
            f.result()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("kind", choices=("ports", "panel", "20", "25", "30", "holdout"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--wait", action="store_true", help="allow a parallel producer")
    a = p.parse_args()
    run(a.work.resolve(), a.kind, a.workers, a.wait)
