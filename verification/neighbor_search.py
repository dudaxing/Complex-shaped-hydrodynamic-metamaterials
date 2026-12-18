"""Build MF-DCO alternatives using the full field from the first high-fidelity solve.

Only the two existing parameter vectors are used for warm starts. No second-pass
or fine-grid Stokes fields enter this stage.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .check_mfdco_clearance import DIRECTIONS, N_PTS, _minimum, _neighbors
from .lattice_coupling import matrices
from .neighbor_fields import (DEVICES, DATA, M, archived_workflow, bind, darcy, geometry_id,
                              mac_observation, masks, norms, persist, read_report, target)
from .study_lattice_mfdco import (SHA_FIELDS, TENSOR_KEYS, deployed_surrogate, dump, identify,
                                   load_panel, lookup_key, v6_catalog)


def prepare(work):
    bind(work)
    cat = work/"catalog"
    cat.mkdir(exist_ok=True)
    # Rebuild predictions, not a copy of the old direct database.
    db = v6_catalog(cat)
    coeff = {float(k): v for k, v in read_report()["full"]["beta"]["coefficients"].items()}

    def beta(n, phi, level):
        assert n == 4 and level == 16
        return coeff[phi]

    k = matrices(*(db[key] for key in TENSOR_KEYS))
    predicted, _, seen, _ = deployed_surrogate(db["shape_id"], db["params"], k, beta)
    masked = k.copy()
    masked[~seen] = np.nan
    repeat = deployed_surrogate(db["shape_id"], db["params"], masked, beta)[0]
    np.testing.assert_array_equal(predicted, repeat)
    persist(cat/"geometry.npz", **{k: db[k] for k in SHA_FIELDS})
    np.save(cat/"deployed.npy", predicted)


def tensor(des):
    return matrices(*(des[key+"_matched"] for key in TENSOR_KEYS))


def gap_checker(db, micro, shell):
    @lru_cache(maxsize=None)
    def poly(i):
        p = np.zeros(9)
        p[:2] = .56
        sid = 0
        if i >= 0:
            p, sid = db["params"][i], int(db["shape_id"][i])
        a = micro.shape_world_polygon(sid, p, 0., 0., n_pts=N_PTS)
        if not np.all(np.abs(a) < .5):
            raise ValueError("out of cell")
        z = a @ DIRECTIONS
        return a, z.min(0), z.max(0)

    pairs = _neighbors(shell.shape)
    def gap(idx):
        grid = np.full(shell.shape, -1, int)
        grid[shell] = idx
        return _minimum(grid, pairs, poly, micro)
    return gap


def diverse(records, start, count=7):
    """Retain incumbent, old update, best field trial, then diverse good trials."""
    out = list(dict.fromkeys(start))
    order = sorted(records, key=lambda k: records[k]["value"])
    if order[0] not in out:
        out.append(order[0])
    pool = [k for k in order if k not in out][:30]
    while len(out) < count and pool:
        def score(k):
            return min(np.sum(records[k]["idx"] != records[z]["idx"]) for z in out)
        key = max(pool, key=score)
        pool.remove(key)
        out.append(key)
    return out


def propose(task):
    work, dev = task
    micro, _, cap = archived_workflow(work)
    db = load_panel(work/"catalog", "deployed")
    lookup = {lookup_key(*a): j for j, a in enumerate(
        zip(db["shape_id"], db["params"], *(db[k] for k in TENSOR_KEYS)))}
    mask, goal = masks(cap, dev), target(cap, dev)
    setup = cap._setup_darcy_two_basis(N=50)
    gap = gap_checker(db, micro, mask[1])
    hist = read_report()["cases"][dev+"_deployed"]["passes"]
    with np.load(DATA/"lattice_mfdco_layouts.npz") as ar:
        old = ar[dev+"_deployed"]

    def design(x):
        return cap.design_tomas_clearance_safe(dev, cap._make_codesign_kfunc(dev, x),
                                               db, enforce_gmin_um=8.15)

    d0 = design(hist[0]["x"])
    direct0, _ = mac_observation(work, dev, d0["unit_shape_id"], d0["unit_params"], 20)
    delta = direct0-darcy(tensor(d0), setup, mask)
    records, trace = {}, []

    def add(x):
        des = design(x)
        key = geometry_id(des["unit_shape_id"], des["unit_params"])
        if key not in records:
            f = darcy(tensor(des), setup, mask)
            idx = identify(des, db, lookup)
            records[key] = dict(x=np.asarray(x).tolist(), value=norms(f+delta, goal)["L"], idx=idx,
                                darcy=f, thickness=float(des["h_eff_min_um"]),
                                repaired=int(des["n_clearance_repaired_cells"]))
        return key

    def objective(x):
        try:
            key = add(x)
        except ValueError as exc:
            if not str(exc).startswith(("bounds", "Helical rotator", "5D complex", "5D discrete")):
                raise
            trace.append(None)
            return 10.
        trace.append(records[key]["value"])
        return trace[-1]

    baseline = [add(h["x"]) for h in hist]
    for j, k in enumerate(baseline):
        np.testing.assert_array_equal(records[k]["idx"], old[j])
        np.testing.assert_allclose(norms(records[k]["darcy"], goal)["E"],
                                   hist[j]["darcy"]["E_worst"], atol=1.e-10)
    minimize(objective, np.array(hist[0]["x"]), method="Nelder-Mead",
             options=dict(maxfev=150, xatol=2e-3, fatol=5e-4))
    selected, arrays = [], {}
    for k in diverse(records, baseline):
        row = records[k].copy()
        idx, f = row.pop("idx"), row.pop("darcy")
        audit = gap(idx)
        if row["thickness"] < 8.-1.e-4 or not audit["pass_8um"]:
            if k in baseline:
                raise ValueError(f"old layout fails clearance {dev} {k}")
            continue
        j = len(selected)
        sid, p = rebuild(db, mask[1], idx)
        assert geometry_id(sid, p) == k
        arrays.update({f"idx{j}": idx, f"D{j}": f})
        selected.append(dict(**row, key=k, clearance=audit))
    persist(work/f"{dev}_menu.npz", **arrays)
    dump(work/f"{dev}_menu.json", dict(rows=selected, trace=trace, unique=len(records),
         legacy=baseline.index(baseline[1])))
    print(dev, "calls", len(trace), "distinct", len(records), "proposals", len(selected), flush=True)


def rebuild(db, shell, idx):
    sid = np.zeros(shell.shape, int)
    p = np.zeros((*shell.shape, 9))
    p[:, :, :2] = .56
    sid[shell], p[shell] = db["shape_id"][idx], db["params"][idx]
    return sid, p


def menu(work, dev):
    rows = json.loads((work/f"{dev}_menu.json").read_text())["rows"]
    _, _, cap = archived_workflow(work)
    mask = masks(cap, dev)
    db = load_panel(work/"catalog", "deployed")
    result = []
    with np.load(work/f"{dev}_menu.npz") as ar:
        for j, record in enumerate(rows):
            sid, params = rebuild(db, mask[1], ar[f"idx{j}"])
            if record["key"] != geometry_id(sid, params):
                raise ValueError("layout digest mismatch")
            result.append((sid, params, ar[f"D{j}"]))
    return result


def evaluate(task):
    work, dev, mesh = task
    for j, (sid, params, _) in enumerate(menu(work, dev)):
        _, met = mac_observation(work, dev, sid, params, mesh)
        print(dev, j, mesh, round(met["L"], 7), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--step", choices=("prepare", "propose", "coarse", "audit", "run"), default="run")
    args = parser.parse_args()
    work = args.work.resolve()
    bind(work)
    if args.step in ("prepare", "run"):
        prepare(work)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.step in ("propose", "run"):
            list(pool.map(propose, [(work, dev) for dev in DEVICES]))
        if args.step in ("coarse", "run"):
            list(pool.map(evaluate, [(work, dev, M) for dev in DEVICES]))
        if args.step == "audit":
            list(pool.map(evaluate, [(work, dev, 20) for dev in DEVICES]))


if __name__ == "__main__":
    main()
