"""Two full M20 observations per decision, with a live MF-DCO entry point."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .band_conserve import proposed
from .band_extra import check
from .grid_forecast import ORDER, digest, freeze, inputs, predict_grid
from .grid_panel import NAMES, panel
from .grid_policy import METHODS, MESHES, decide, losses, propose, transport
from .neighbor_fields import (DEVICES, archived_workflow, bind, mac_observation, persist, target)
from .port_search import label, prepare, search
from .study_lattice_mfdco import dump
from .study_ports import layouts


def record(work, name, aligned, z, anchor, goal, rows, lock, methods=METHODS):
    """Simulate one independent path per method. Reuse an identical trial across paths."""
    dev = name.rsplit("_", 1)[0]
    trials, result = {}, {}
    for k in methods:
        calls = []

        def trial(j):
            if calls or j != lock["proposals"][k]:
                raise RuntimeError("only one locked nonanchor M20 trial allowed")
            calls.append(j)
            if j not in trials:
                trials[j] = mac_observation(work, dev, *rows[j], 20)[0]
            return trials[j]

        decision = decide(z, anchor, goal, k, trial)
        j, i = decision["proposal"], decision["selected"]
        if calls != [j]:
            raise AssertionError("unexpected trial budget")
        result[k] = dict(**decision, trial_digest=digest(trials[j]), key=lock["keys"][i],
                         queries=[[20, 0], [20, j]])
    return dict(name=name, world_fine=aligned, lock=lock, methods=result)


def archive_design(work, name, aligned):
    lock, z, _ = freeze(work, name, aligned)
    h0, goal = inputs(name)
    rec = record(work, name, aligned, z, h0, goal, panel(name), lock)
    path = work/(name+("_aligned" if aligned else "")+"_grid_choices.json")
    if path.is_file():
        if json.loads(path.read_text()) != rec:
            raise ValueError("changed decisions")
    else:
        dump(path, rec)
    return rec


def design(work, dev, matched, method="robust", aligned=True):
    """Run a fresh conservative search. No archived candidate menu or validation query."""
    check(work)
    if not (work/"catalog"/"deployed.npy").exists():
        prepare(work)
    task = work, dev, matched
    search(task, design=proposed)
    info, arrays, rows = layouts(*task)
    _, _, cap = archived_workflow(work)
    name, goal = label(dev, matched), target(cap, dev)
    h0 = arrays["H0"]
    cheap = method in ("trace", "common")
    policy = "robust" if cheap else method
    start = perf_counter()
    fields, diag = [], []
    for m in MESHES:
        if method == "legacy" and m != 20:
            fields.append(fields[0])
            continue
        requested = rows[:1] if cheap and m != 20 else rows
        z, diagnostics = predict_grid(work, dev, requested, m, aligned and m != 20)
        fields.append(z)
        diag.append(dict(mesh=m, diagnostics=diagnostics))
    sec = perf_counter()-start
    if cheap:
        from .grid_drift import shared
        z = shared(fields[0], np.stack([f[0] for f in fields]), method)
    else:
        z = np.stack(fields)
    pre = losses(transport(z, h0), goal)
    lock = dict(keys=[r["key"] for r in info["rows"]], digest=digest(z, h0, goal),
                computed_grids=[d["mesh"] for d in diag], proposals={policy: propose(pre, policy)},
                loss=pre[:1].tolist() if method == "legacy" else pre.tolist())
    base = name+"_"+method+("_world" if aligned else "_local")
    dump(work/(base+"_proposal.json"), lock)
    result = record(work, name, aligned, z, h0, goal, rows, lock, [policy])
    if cheap:
        result["methods"][method] = result["methods"].pop(policy)
    entry = result["methods"][method]
    if method == "legacy":
        for k in ("predicted", "updated"):
            entry[k] = entry[k][:1]
    i = entry["selected"]
    dump(work/(base+"_choice.json"), dict(**result, diagnostics=diag, interface_sec=sec))
    persist(work/(base+"_layout.npz"), sid=rows[i][0], params=rows[i][1], idx=arrays["idx"][i])
    print(base, entry, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--device", choices=DEVICES, help="live MF-DCO instead of the frozen panel")
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--method", choices=(*METHODS, "trace", "common"), default="robust")
    parser.add_argument("--local", action="store_true", help="local sampling at both finer grids")
    args = parser.parse_args()
    work = args.work.resolve()
    if args.device:
        design(work, args.device, args.matched, args.method, not args.local)
    else:
        bind(work)
        for name in NAMES:
            archive_design(work, name, not args.local)
            print("locked decisions", name, flush=True)


if __name__ == "__main__":
    main()
