"""Boundary-compatible complex rotator restart. A=0 and B=-1 follow from P(0)=P(1)=0.

This is a separate mechanism experiment and is not used to select any of the
six-device benchmark models. Reuses the same angle predictor and coupled score.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .neighbor_fields import (DATA, M, archived_workflow, bind, darcy, geometry_id,
                              mac_observation, masks, norms, target)
from .neighbor_mfdco import corrections
from .neighbor_periodic import periodic_grid
from .neighbor_search import diverse, gap_checker, rebuild, tensor
from .study_lattice_mfdco import TENSOR_KEYS, dump, identify, load_panel, lookup_key

DEVICE = "comp_rot"


def compute(job):
    work, sid, p, m = job
    return mac_observation(work, DEVICE, sid, p, m)


def run(work, workers):
    bind(work)
    micro, _, cap = archived_workflow(work)
    setup = cap._setup_darcy_two_basis(N=50)
    mask = masks(cap, DEVICE)
    goal = target(cap, DEVICE)
    db = load_panel(work/"catalog", "deployed")
    lookup = {lookup_key(*a): j for j, a in enumerate(
        zip(db["shape_id"], db["params"], *(db[k] for k in TENSOR_KEYS)))}
    gap = gap_checker(db, micro, mask[1])

    def search(start, anchor=None):
        rows, trace = {}, []
        def fun(z):
            x = np.array([0., -1., *z])
            try:
                des = cap.design_tomas_clearance_safe(DEVICE, cap._make_codesign_kfunc(DEVICE, x),
                                                       db, enforce_gmin_um=8.15)
            except ValueError as exc:
                if not str(exc).startswith(("bounds", "5D complex", "5D discrete")):
                    raise
                trace.append(None)
                return 10.
            key = geometry_id(des["unit_shape_id"], des["unit_params"])
            if key not in rows:
                D = darcy(tensor(des), setup, mask)
                F = D.copy()
                if anchor is None:
                    F[:-2] *= 1.02
                else:
                    F += anchor
                rows[key] = dict(x=x.tolist(), idx=identify(des, db, lookup), D=D,
                                 value=norms(F, goal)["L"], thickness=float(des["h_eff_min_um"]))
            trace.append(rows[key]["value"])
            return trace[-1]
        minimize(fun, np.asarray(start)[2:], method="Nelder-Mead",
                 options=dict(maxfev=150, xatol=2e-3, fatol=5e-4))
        return rows, trace

    first, trace1 = search(cap._initial_codesign_vec(DEVICE))
    key = min(first, key=lambda k: first[k]["value"])
    base = first[key]
    sid, params = rebuild(db, mask[1], base["idx"])
    H0, h0 = compute((work, sid, params, 20))
    print("boundary restart", base["x"], "M20", h0, flush=True)
    rows, trace2 = search(base["x"], H0-base["D"])
    assert key in rows
    keys = diverse(rows, [key], count=6)
    selected = []
    for k in keys:
        obj = rows[k]
        obj["gap"] = gap(obj["idx"])
        if obj["gap"]["pass_8um"] and obj["thickness"] >= 8.-1.e-4:
            selected.append(k)
    assert selected[0] == key and len(selected) >= 2
    shapes = [rebuild(db, mask[1], rows[k]["idx"]) for k in selected]
    D = np.array([rows[k]["D"] for k in selected])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        coarse = list(pool.map(compute, [(work, s, p, M) for s, p in shapes]))
        cache = {}
        P = np.array([darcy(periodic_grid(micro, s, p, M, cache), setup, mask) for s, p in shapes])
        A = np.array([f for f, _ in coarse])
        pred = corrections(D, P, A, H0)
        scores = {method: [norms(f, goal) for f in vals] for method, vals in pred.items()}
        choice = {method: min(range(1, len(selected)), key=lambda i: vals[i]["L"])
                  for method, vals in scores.items()}
        report = dict(x_fixed=[0., -1.], trace1=trace1, trace2=trace2,
                      candidate=[dict(key=k, **{name: rows[k][name] for name in
                                              ("x", "gap", "thickness")}) for k in selected],
                      M14=[v for _, v in coarse], scores=scores, proposal=choice)
        dump(work/"compatible_lock.json", report)
        print("boundary proposals", choice, flush=True)
        # Evaluate all for diagnosis only after choosing from the low-fidelity predictions.
        high = list(pool.map(compute, [(work, s, p, 20) for s, p in shapes]))
        champion = {a: (i if high[i][1]["L"] <= h0["L"] else 0) for a, i in choice.items()}
        indices = sorted(set(champion.values()) | {0})
        fine = list(pool.map(compute, [(work, *shapes[i], 25) for i in indices]))
    result = dict(**report, M20=[h for _, h in high], selected=champion,
                  M25={str(i): v for i, (_, v) in zip(indices, fine)})
    dump(DATA/"neighbor_boundary_results.json", result)
    np.savez_compressed(DATA/"neighbor_boundary_layouts.npz",
                         sid=np.stack([s for s, _ in shapes]), params=np.stack([p for _, p in shapes]),
                         shell=mask[1], D=D, P=P, A=A, H=np.stack([h for h, _ in high]))
    print(champion, result["M25"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.work.resolve(), args.workers)
