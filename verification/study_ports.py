"""Lock reduced-response rankings, then run independent M20 and M25 audits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .neighbor_fields import (archived_workflow, bind, cache_path, geometry_id, mac_observation,
                              masks, norms, observation, persist, target)
from .neighbor_search import rebuild
from .port_operator import solve
from .port_search import ARMS, check_sources, label, read_menu
from .study_lattice_mfdco import dump, load_panel


M, R, R2 = 20, 4, 6
COMPARE = ("field", "port", "port6")


def predict(d, z, z6, anchor):
    field = anchor + (d-d[0])
    legacy = d.copy()
    legacy[:, :-2] *= 1.02
    legacy[:, -2:] = field[:, -2:]
    return dict(legacy=legacy, field=field, raw=z, port=anchor+(z-z[0]),
                raw6=z6, port6=anchor+(z6-z6[0]))


def digest(work, name):
    sig = hashlib.sha256()
    for suffix in ("menu.json", "menu.npz", "port.npz"):
        sig.update((work/f"{name}_{suffix}").read_bytes())
    return sig.hexdigest()


def frozen(work, name):
    decision = json.loads((work/f"{name}_lock.json").read_text())
    if decision["sha256"] != digest(work, name) or decision["mesh"] != M or decision["r"] != [R, R2]:
        raise ValueError("menu or prediction changed")
    for key, scores in decision["predictions"].items():
        expected = min(range(1, len(scores)), key=lambda i: scores[i]["L"])
        if expected != decision["proposal"][key]:
            raise ValueError("proposal is inconsistent with the locked losses")
    return decision


def layouts(work, dev, matched):
    _, _, cap = archived_workflow(work)
    info, arrays = read_menu(work, dev, matched)
    db = load_panel(work/"catalog", "deployed")
    shell = masks(cap, dev)[1]
    result = []
    for idx, row in zip(arrays["idx"], info["rows"], strict=True):
        sid, p = rebuild(db, shell, idx)
        assert row["key"] == geometry_id(sid, p)
        result.append((sid, p))
    return info, arrays, result


def evaluate(micro, mask, rows, order):
    core, shell, outer = mask
    cache, response, diagnostics = {}, [], []
    t = perf_counter()
    p0 = np.zeros((*shell.shape, 9))
    p0[..., :2] = .56
    bg, bg_diag = solve(micro, np.zeros(shell.shape, int), p0, M, order, cache)
    bg_diag["sec"] = perf_counter()-t
    for sid, p in rows:
        start = perf_counter()
        u, diag = solve(micro, sid, p, M, order, cache)
        response.append(observation(u, bg, core, outer))
        diagnostics.append(dict(**diag, sec=perf_counter()-start))
    return np.stack(response), diagnostics, bg_diag


def rank(task):
    work, dev, matched = task
    name = label(dev, matched)
    file = work/f"{name}_lock.json"
    if file.exists():
        return frozen(work, name)["proposal"]
    micro, _, cap = archived_workflow(work)
    mask = masks(cap, dev)
    _, arrays, rows = layouts(work, dev, matched)
    t = perf_counter()

    z, diagnostics, bg_diag = evaluate(micro, mask, rows, R)
    z6, diagnostics6, bg_diag6 = evaluate(micro, mask, rows, R2)
    pred = predict(arrays["D"], z, z6, arrays["H0"])
    goal = target(cap, dev)
    metrics = {k: [norms(f, goal) for f in values] for k, values in pred.items()}
    choices = {k: min(range(1, len(rows)), key=lambda i: table[i]["L"])
               for k, table in metrics.items()}
    persist(work/f"{name}_port.npz", Z=z, Z6=z6)
    dump(file, dict(mesh=M, r=[R, R2], proposal=choices, sha256=digest(work, name), predictions=metrics,
                    background=bg_diag, diagnostics=diagnostics,
                    background6=bg_diag6, diagnostics6=diagnostics6))
    print(name, "locked", choices, "seconds", round(perf_counter()-t, 1), flush=True)
    return choices


def audit(task):
    work, dev, matched, mesh, i = task
    name = label(dev, matched)
    lock = frozen(work, name)
    info, _, rows = layouts(work, dev, matched)
    record = work/f"{name}_{mesh}_{i}.json"
    identity = dict(key=info["rows"][i]["key"], mesh=mesh, sha256=lock["sha256"])
    if record.exists():
        previous = json.loads(record.read_text())
        if any(previous.get(k) != v for k, v in identity.items()):
            raise ValueError("outdated audit record, use a fresh workspace")
    else:
        cached = cache_path(work, mesh, identity["key"]).exists()
        t = perf_counter()
        _, metrics = mac_observation(work, dev, *rows[i], mesh)
        sec = perf_counter()-t
        dump(record, dict(**identity, sec=sec, cached=cached, metrics=metrics))
        print(name, mesh, i, round(metrics["L"], 6), round(sec, 1), flush=True)


def validation(task):
    work, dev, matched = task
    name = label(dev, matched)
    lock = frozen(work, name)
    info, arrays, rows = layouts(work, dev, matched)
    actual, meta, timing = [arrays["H0"]], [info["anchor"]], {}
    for i in range(1, len(rows)):
        audit((*task, 20, i))
        f, met = mac_observation(work, dev, *rows[i], 20)
        actual.append(f)
        meta.append(met)
        timing[str(i)] = json.loads((work/f"{name}_20_{i}.json").read_text())
    selected = {}
    for model in COMPARE:
        i = lock["proposal"][model]
        selected[model] = i if meta[i]["L"] <= meta[0]["L"] else 0
    persist(work/f"{name}_audit.npz", H=np.array(actual))
    dump(work/f"{name}_audit.json", dict(M20=meta, selected=selected,
         seconds={k: v["sec"] for k, v in timing.items()},
         cached={k: v["cached"] for k, v in timing.items()}))
    return [(*task, 25, i) for i in sorted(set(selected.values()))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--step", choices=("rank", "audit", "collect", "run"), default="run")
    p.add_argument("--devices", nargs="+", choices=sorted({dev for dev, _ in ARMS}))
    args = p.parse_args()
    if args.step == "collect" and args.devices:
        p.error("--step collect requires all devices")
    work = args.work.resolve()
    bind(work)
    check_sources(work)
    tasks = [(work, dev, matched) for dev, matched in ARMS
             if not args.devices or dev in args.devices]
    with ProcessPoolExecutor(args.workers) as pool:
        if args.step in ("rank", "run"):
            list(pool.map(rank, tasks))
        if args.step in ("audit", "run"):
            for _, dev, matched in tasks:
                frozen(work, label(dev, matched))
            list(pool.map(audit, [(*t, 20, i) for i in range(1, 7) for t in tasks]))
            fine = list(pool.map(validation, tasks))
            list(pool.map(audit, [t for series in fine for t in series]))
    if args.step in ("collect", "run") and len(tasks) == len(ARMS):
        from .collect_ports import collect
        collect(work)


if __name__ == "__main__":
    main()
