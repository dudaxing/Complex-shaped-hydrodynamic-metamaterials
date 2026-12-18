"""A second stopping rule: use residual bounds on BOTH fine grids before stopping.

The shortlist and two M20 measurements are exactly those of 'screen'.
No fine MAC response is read. The residual bound refers to the untruncated
trace system on the same grid, subject to the conditions in LIMIT_THEORY_ZH.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np

from .grid_forecast import digest
from .limit_bound import bound
from .limit_design import design, locked
from .limit_policy import pair_interval
from .limit_search import STAGES, generate, menu, source_signature, weights
from .limit_wall import MESH, measure
from .neighbor_fields import DEVICES, archived_workflow, persist, target
from .port_search import ARMS, label


def guard(h0, hj, goal, request, levels=(4, 6)):
    """Level-by-level recomputation. 'request' returns two fields and two radii."""
    fields = np.stack([np.stack((h0, hj))]*3)
    radii = np.zeros((3, 2))
    indices = {1: 0, 2: 0}
    w = weights()
    history = []

    def query(g):
        fields[g], radii[g] = request(g, levels[indices[g]])
        if not (np.isfinite(fields[g]).all() and np.isfinite(radii[g]).all()
                and (radii[g] >= 0).all()):
            raise ValueError("invalid enclosure")

    for g in indices:
        query(g)
    while True:
        state = pair_interval(fields, radii, goal)
        state["levels"] = [levels[k] for k in indices.values()]
        history.append(state)
        remaining = [g for g, k in indices.items() if k+1 < len(levels)]
        if state["resolved"] or not remaining:
            break
        g = max(remaining, key=lambda a: ((1.+w[a])*radii[a].sum(), a))
        indices[g] += 1
        state["request"] = g
        query(g)
    selected = int(state["upper"][1] <= state["upper"][0])
    return selected, history


def run(task):
    work, dev, matched, stage, single = task
    root = stage+"_"+label(dev, matched)
    if single:
        generate((work, dev, matched, stage))
        design((work, dev, matched, stage, "screen"))
    file = work/(root+("_screen" if single else "")+"_decisions.json")
    lock = json.loads(file.read_text())["methods"]["screen"]
    j = lock["proposal"]
    meta, arr, layouts = menu(work, dev, matched, stage)
    assert [r["key"] for r in meta["rows"]] == lock["lock"]["keys"]
    assert lock["queries"] == [[20, 0], [20, j]]
    hj, _ = measure(work, dev, layouts[j], 20)
    assert digest(hj) == lock["trial_digest"]
    goal = target(archived_workflow(work)[2], dev)
    out, logs = {}, {}

    def request(g, steps):
        cache, pair, widths = {}, [], []
        for i in (0, j):
            h, eps, info = bound(work, dev, layouts[i], MESH[g], cache, steps=steps)
            key = f"{steps}_{MESH[g]}_{i}"
            out[key] = h
            logs[key] = dict(info=info, bounds=eps.tolist())
            pair.append(h)
            widths.append(np.linalg.norm(eps))
        return pair, widths

    winner, hist = guard(arr["H0"], hj, goal, request)
    row = j if winner else 0
    path = work/(root+"_guard.json")
    if path.is_file():
        # Concurrent cache warmers can time the same response twice. Preserve
        # the first timing and compare every field, radius and decision statistic.
        old = json.loads(path.read_text())["logs"]
        for tag, record in logs.items():
            for k, diag in enumerate(record["info"]):
                diag["sec"] = old[tag]["info"][k]["sec"]
        with np.load(work/(root+"_guard.npz")) as previous:
            for tag, value in out.items():
                np.testing.assert_array_equal(previous[tag], value)
    locked(path, dict(proposal=j, selected=row, history=hist, logs=logs,
                      key=meta["rows"][row]["key"]))
    persist(work/(root+"_guard.npz"), **out, sid=layouts[row][0], params=layouts[row][1])
    print(root, j, row, hist[-1]["levels"], hist[-1]["resolved"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--device", choices=DEVICES)
    p.add_argument("--stage", choices=STAGES, default="early")
    p.add_argument("--matched", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    w = args.work.resolve()
    source_signature(w)
    if args.device:
        run((w, args.device, args.matched, args.stage, True))
    else:
        tasks = [(w, d, b, s, False) for d, b in ARMS for s in STAGES]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(run, tasks))
