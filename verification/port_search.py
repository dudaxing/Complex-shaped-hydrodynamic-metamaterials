"""Paired three-start V6 searches. Only one full Stokes observation per arm."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from . import port_maps as maps
from .neighbor_fields import (DEVICES, archived_workflow, bind, cache_path, darcy,
                              geometry_id, mac_observation, masks, norms, persist, target, warm)
from .neighbor_search import gap_checker, prepare, rebuild, tensor
from .study_lattice_mfdco import TENSOR_KEYS, dump, identify, load_panel, lookup_key

SEEDS = (0, 1, 2)
BUDGET = (56, 40)
ARMS = [(dev, matched) for dev in DEVICES for matched in (False, True)]


def label(dev, matched):
    return dev + ("_matched" if matched else "_free")


def check_sources(work):
    """Require a new search directory if a design or reduction algorithm changes."""
    files = ("port_search.py", "port_maps.py", "port_operator.py", "neighbor_schur.py",
             "study_lattice_mfdco.py", "neighbor_search.py", "lattice_coupling.py",
             "check_mfdco_clearance.py", "study_ports.py")
    signature = {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                 for f in files}
    manifest = work/"port_sources.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            raise ValueError("changed algorithms require a fresh experiment directory")
    else:
        dump(manifest, signature)


@lru_cache(maxsize=1)
def catalog(work):
    db = load_panel(work/"catalog", "deployed")
    lookup = {lookup_key(*a): j for j, a in enumerate(
        zip(db["shape_id"], db["params"], *(db[k] for k in TENSOR_KEYS)))}
    return db, lookup


def proposed(cap, dev, x, db):
    return cap.design_tomas_clearance_safe(dev, maps.kfunc(cap, dev, x),
                                           db, enforce_gmin_um=8.15)


def certified(dev, x):
    for n in (256, 512, 1024, 2048):
        info = maps.certificate(dev, x, ns=n, nt=4*n)
        if info["lower_bound"] > maps.GATE:
            return dict(**info, ns=n, nt=4*n)
    return None


def search(task, design=proposed, *, observation=None, refine=None, prefix="", strategy=None):
    """Use the same optimizer and budget with optional measurement and stage-two score.

    refine(h0, goal, anchor_D, first_D) returns a function of the corrected
    Darcy field. The first three searches have already finished at this point.
    Alternatively strategy.initialize receives the three feasible records and
    the index of the anchor. strategy.evaluate also sees the layout and seed.
    """
    work, dev, matched = task
    name = prefix+label(dev, matched)
    if (work/f"{name}_menu.json").exists():
        return
    micro, _, cap = archived_workflow(work)
    db, lookup = catalog(work)
    mask, goal = masks(cap, dev), target(cap, dev)
    setup = cap._setup_darcy_two_basis(N=50)
    gap = gap_checker(db, micro, mask[1])
    active = maps.free(dev, matched)
    lo, hi = np.array(maps.bounds(dev)).T
    records, audits, runs, selected = {}, {}, [], []
    if strategy is not None and refine is not None:
        raise ValueError("choose only one refinement callback")
    score = None
    now = perf_counter()
    audit_time = 0.

    def run(seed, start, stage, offset=None):
        t = perf_counter()
        trace, order = [], {}
        before = len(records)

        def objective(z):
            x = start.copy()
            x[active] = z
            try:
                des = design(cap, dev, x, db)
            except ValueError as exc:
                if not str(exc).startswith("bounds"):
                    raise
                trace.append(None)
                return 10.
            key = geometry_id(des["unit_shape_id"], des["unit_params"])
            if key not in records:
                records[key] = dict(idx=identify(des, db, lookup), D=darcy(tensor(des), setup, mask),
                                    thickness=float(des["h_eff_min_um"]),
                                    repaired=int(des["n_clearance_repaired_cells"]))
            f = records[key]["D"].copy()
            if offset is None:
                f[:-2] *= 1.02
            else:
                f += offset
            if stage and strategy is not None:
                loss = strategy.evaluate(seed, f, records[key]["idx"])
            else:
                loss = score(f) if stage and score is not None else norms(f, goal)["L"]
            trace.append(loss)
            order.setdefault(key, (loss, x))
            return loss

        z0 = start[active]
        step = (hi-lo)[active] * (.04 if stage == 0 else .02)
        step[z0+step > hi[active]] *= -1
        simplex = np.vstack((z0, z0+np.diag(step)))
        minimize(objective, z0, method="Nelder-Mead",
                 options=dict(maxfev=BUDGET[stage], xatol=0., fatol=0., initial_simplex=simplex))
        if len(trace) != BUDGET[stage] or not order:
            raise RuntimeError((name, stage, seed, len(trace)))
        runs.append(dict(seed=seed, stage=stage, start=start.tolist(), trace=trace,
                         unique=len(order), solves=len(records)-before, sec=perf_counter()-t))
        return sorted(((key, *v) for key, v in order.items()), key=lambda a: a[1])

    def passes(row):
        nonlocal audit_time
        t = perf_counter()
        key, _, x = row
        if key not in audits:
            audits[key] = gap(records[key]["idx"])
        cert = certified(dev, x)
        audit_time += perf_counter()-t
        return (records[key]["thickness"] >= 8.-1.e-4 and audits[key]["pass_8um"] and cert)

    def select(row, seed, role):
        key, loss, x = row
        rec = records[key]
        selected.append(dict(key=key, seed=seed, role=role, loss=loss, x=x.tolist(),
                             thickness=rec["thickness"], repaired=rec["repaired"],
                             clearance=audits[key], certificate=certified(dev, x)))

    first = []
    for seed in SEEDS:
        x = maps.initial(cap, dev, seed)
        result = run(seed, maps.project(dev, x) if matched else x, 0)
        first.append(next(r for r in result if passes(r)))
    win = min(SEEDS, key=lambda i: first[i][1])
    select(first[win], win, "anchor")
    anchor = first[win][0]
    sid, p = rebuild(db, mask[1], records[anchor]["idx"])
    assert geometry_id(sid, p) == anchor
    cached = cache_path(work, 20, anchor).exists()
    t = perf_counter()
    if observation is None:
        h0, met = mac_observation(work, dev, sid, p, 20)
    else:
        h0, met, cached = observation(work, dev, sid, p, 20)
    anchor_time = perf_counter()-t
    print(name, "anchor", win, round(met["L"], 6), "sec", round(anchor_time, 1), flush=True)
    delta = h0-records[anchor]["D"]
    if strategy is not None:
        strategy.initialize(h0, goal, win, [records[k] for k, _, _ in first])
    score = None if refine is None else refine(
        h0, goal, records[anchor]["D"], np.stack([records[k]["D"] for k, _, _ in first]))
    pools = [run(i, first[i][2], 1, delta) for i in SEEDS]
    taken = [anchor]
    for role in ("best", "diverse"):
        for i, pool in enumerate(pools):
            options = [r for r in pool if r[0] not in taken]
            if role == "diverse":
                def distance(r):
                    return min(np.count_nonzero(records[k]["idx"] != records[r[0]]["idx"])
                               for k in taken)
                options = sorted(options[:10], key=distance, reverse=True) + options[10:]
            choice = next(r for r in options if passes(r))
            select(choice, i, role)
            taken.append(choice[0])
    persist(work/f"{name}_menu.npz", H0=h0, **{k: np.stack([records[j][k] for j in taken])
                                               for k in ("idx", "D")})
    dump(work/f"{name}_menu.json", dict(device=dev, matched=matched, active=active,
         runs=runs, rows=selected, unique=len(records), checked=len(audits), anchor=met,
         timing=dict(search=perf_counter()-now, anchor=anchor_time,
                     anchor_cached=cached, audit=audit_time)))
    print(name, "done", len(records), "distinct", round(perf_counter()-now, 1), flush=True)


def read_menu(work, dev, matched):
    name = label(dev, matched)
    info = json.loads((work/f"{name}_menu.json").read_text(encoding="utf8"))
    with np.load(work/f"{name}_menu.npz") as f:
        arrays = dict(f)
    return info, arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--prepare", action="store_true", help="initialize a fresh workspace")
    args = p.parse_args()
    work = args.work.resolve()
    bind(work)
    check_sources(work)
    if args.prepare:
        prepare(work)
        for m in (20, 25):
            warm((work, None, m))
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(search, [(work, *a) for a in ARMS]))


if __name__ == "__main__":
    main()
