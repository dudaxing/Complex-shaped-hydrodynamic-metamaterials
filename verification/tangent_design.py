"""Run a fixed-budget design or a batch. No fine-grid MAC imports in the policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .grid_forecast import digest
from .grid_policy import losses
from .limit_bound import bound
from .limit_design import locked
from .limit_policy import pair_interval
from .limit_ports import Responses
from .limit_search import extend
from .limit_wall import MESH, measure
from .neighbor_fields import DEVICES, archived_workflow, geometry_id, persist, target
from .port_search import ARMS, label
from .tangent_policy import BUDGET, POLICIES, choose
from .tangent_search import STAGES, bind, generate, load, path


def outcome(y, goal):
    cost = losses(extend(y), goal)
    diff = cost[:, 1]-cost[:, 0]
    return float(diff.min()+diff.max())


def decision(w, dev, b, s, policy, bundle, cache, lift=True):
    name = label(dev, b)
    info, ar, pilots, keys, layouts = bundle
    h0, goal = ar["H0"], target(archived_workflow(w)[2], dev)
    z = Responses(w, dev)

    def fetch(g, i):
        return z.at(layouts[i], MESH[g])

    j, pred, trace = choose(h0, goal, ar["idx"], pilots, policy, fetch)
    calls = z.calls()
    assert len(calls) == BUDGET
    used = {(c["mesh"], c["key"]) for c in calls}
    assert all((x["mesh"], x["key"]) in used for x in info["generation"]["r6"])
    lock = dict(name=name, stage=s, selector=policy, keys=keys, pilots=pilots,
                proposal=j, trace=trace, fields=digest(h0, goal, pred))
    locked(path(w, name, s, policy+"_lock.json"), lock)
    hj, trial = measure(w, dev, layouts[j], 20)
    assert trial["key"] == keys[j] and j != 0
    y = np.stack([h0, hj])[None]+(pred[:, [0, j]]-pred[0, [0, j]])
    margin = outcome(y, goal)
    record = dict(proposal=j, pre=lock, calls=calls, post=margin, unlifted=j if margin <= 0 else 0,
                  queries=[keys[0], keys[j]], trial=digest(hj))
    if not lift:
        return record
    radius = np.zeros((3, 2))
    records = {}
    for g in (1, 2):
        for a, row in enumerate((0, j)):
            k = MESH[g], keys[row]
            if k not in cache:
                cache[k] = bound(w, dev, layouts[row], k[0])
            field, eps, meta = cache[k]
            assert meta[0]["key"] == k[1]
            y[g, a] = field
            radius[g, a] = np.linalg.norm(eps)
            records[f"{g}_{a}"] = dict(bounds=eps.tolist(), info=meta)
    state = pair_interval(y, radius, goal)
    winner = j if state["upper"][1] <= state["upper"][0] else 0
    return dict(**record, corrections=records, state=state, selected=winner, key=keys[winner])


def _without_seconds(value):
    """Ignore wall-clock variation on replay, keeping all numerical and budget fields."""
    if isinstance(value, dict):
        return {k: _without_seconds(v) for k, v in value.items() if k != "sec"}
    if isinstance(value, list):
        return [_without_seconds(v) for v in value]
    return value


def lock_results(file, choices):
    # Concurrent, identical cache fills can have different durations. Keep the
    # first record intact. Proposal locks themselves are still compared verbatim.
    if file.is_file():
        if _without_seconds(json.loads(file.read_text())) != _without_seconds(choices):
            raise ValueError(f"previous decision changed in {file.name}")
    else:
        locked(file, choices)


def run(task):
    w, dev, b, stages, policies, single, lift = task
    name = label(dev, b)
    cache = {}
    for s in stages:
        if single:
            generate((w, dev, b, s))
        bundle = load(w, dev, b, s)
        choices = {}
        for policy in policies:
            rec = decision(w, dev, b, s, policy, bundle, cache, lift=lift)
            choices[policy] = rec
            if single and lift:
                sid, params = bundle[-1][rec["selected"]]
                assert geometry_id(sid, params) == rec["key"]
                persist(path(w, name, s, policy+"_layout.npz"), sid=sid, params=params)
        kind = "decisions" if lift else "shortlist"
        file = path(w, name, s, (policies[0]+"_" if single else "")+kind+".json")
        lock_results(file, choices)
        print(name, s, [(k, v["proposal"], v.get("selected")) for k, v in choices.items()], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--device", choices=DEVICES)
    p.add_argument("--matched", action="store_true")
    p.add_argument("--stage", choices=STAGES, default="mixed")
    p.add_argument("--selector", choices=POLICIES, default="active")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--shortlist", action="store_true", help="stop before the common correction")
    a = p.parse_args()
    work = a.work.resolve()
    bind(work)
    if a.device:
        run((work, a.device, a.matched, [a.stage], [a.selector], True, not a.shortlist))
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            jobs = [(work, d, b, STAGES, POLICIES, False, not a.shortlist) for d, b in ARMS]
            list(pool.map(run, jobs))
