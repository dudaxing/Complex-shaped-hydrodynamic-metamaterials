"""Freeze the six-mode decision for a finite-band menu before MAC validation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .band_search import check_work
from .neighbor_fields import (DEVICES, archived_workflow, cache_path, mac_observation,
                              masks, norms, persist, target)
from .port_search import ARMS, label, read_menu
from .study_lattice_mfdco import dump
from .study_ports import M, R2, digest, evaluate, layouts


def frozen(work, name):
    record = json.loads((work/f"{name}_band_lock.json").read_text())
    if record["sha256"] != digest(work, name) or (record["m"], record["r"]) != (M, R2):
        raise ValueError("band proposal inputs changed")
    for k, v in record["predictions"].items():
        if record["proposal"][k] != 1+np.argmin([met["L"] for met in v[1:]]):
            raise ValueError("inconsistent proposal")
    return record


def predict(d, z, h0):
    return dict(field=h0+(d-d[0]), raw6=z, port6=h0+(z-z[0]))


def rank(task):
    work, dev, matched = task
    name = label(dev, matched)
    file = work/f"{name}_band_lock.json"
    if file.exists():
        return frozen(work, name)
    micro, _, cap = archived_workflow(work)
    _, arrays, rows = layouts(work, dev, matched)
    z, diagnostics, bg = evaluate(micro, masks(cap, dev), rows, R2)
    values = predict(arrays["D"], z, arrays["H0"])
    goal = target(cap, dev)
    scores = {k: [norms(f, goal) for f in v] for k, v in values.items()}
    proposal = {k: 1+int(np.argmin([r["L"] for r in v[1:]])) for k, v in scores.items()}
    persist(work/f"{name}_port.npz", Z6=z)
    record = dict(m=M, r=R2, proposal=proposal, background=bg, diagnostics=diagnostics,
                  predictions=scores, sha256=digest(work, name))
    dump(file, record)
    print(name, "locked", proposal, flush=True)
    return record


def sample(work, dev, matched, mesh, i):
    name = label(dev, matched)
    lock = frozen(work, name)
    source, _, rows = layouts(work, dev, matched)
    path = work/f"{name}_band_{mesh}_{i}.json"
    key = source["rows"][i]["key"]
    identity = dict(key=key, mesh=mesh, index=i, sha256=lock["sha256"])
    if path.exists():
        record = json.loads(path.read_text())
        if any(record[k] != v for k, v in identity.items()):
            raise ValueError("stale metric")
        return record
    cached = cache_path(work, mesh, key).exists()
    t = perf_counter()
    _, met = mac_observation(work, dev, *rows[i], mesh)
    elapsed = perf_counter()-t
    record = dict(**identity, metrics=met, sec=elapsed, cached=cached)
    dump(path, record)
    print(name, mesh, i, round(met["L"], 7), round(elapsed, 1), flush=True)
    return record


def selected(task):
    work, dev, matched = task
    name = label(dev, matched)
    file = work/f"{name}_band_choice.json"
    lock = frozen(work, name)
    info, _ = read_menu(work, dev, matched)
    j = lock["proposal"]["port6"]
    trial = sample(*task, M, j)
    i = j if trial["metrics"]["L"] <= info["anchor"]["L"] else 0
    decision = dict(proposal=j, selected=i, key=info["rows"][i]["key"], sha256=lock["sha256"])
    if file.exists():
        if json.loads(file.read_text()) != decision:
            raise ValueError("acceptance changed")
    else:
        dump(file, decision)
        print(name, "selected", i, flush=True)
    return decision


def design(task):
    rank(task)
    return selected(task)


def extra(task):
    *arm, mesh, i = task
    choice = selected(arm)
    if mesh in (25, 30):
        i = choice["selected"]
    return sample(*arm, mesh, i)


def queue(tasks):
    proposals = [selected(task)["proposal"] for task in tasks]
    # Interleave devices, starting with the independent grids.
    fine = [(*t, m, None) for m in (30, 25) for t in tasks]
    rest = [(*t, M, i) for i in range(1, 7) for t, p in zip(tasks, proposals) if i != p]
    return fine+rest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--devices", nargs="+", choices=DEVICES)
    p.add_argument("--step", choices=("rank", "design", "audit", "run", "collect"), default="run")
    a = p.parse_args()
    if a.step == "collect" and a.devices:
        p.error("collection requires all six devices")
    work = a.work.resolve()
    check_work(work)
    tasks = [(work, dev, matched) for dev, matched in ARMS if not a.devices or dev in a.devices]
    with ProcessPoolExecutor(a.workers) as pool:
        if a.step == "rank":
            list(pool.map(rank, tasks))
        if a.step in ("run", "design"):
            list(pool.map(design, tasks))
        if a.step in ("run", "audit"):
            list(pool.map(extra, queue(tasks)))
    if a.step in ("run", "collect") and len(tasks) == len(ARMS):
        from .collect_band import collect
        collect(work)


if __name__ == "__main__":
    main()
