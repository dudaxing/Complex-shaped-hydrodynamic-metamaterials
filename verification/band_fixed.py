"""Comp-cloak full solves at fixed previous x, separate from all search menus."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import band_conserve, band_rule
from .band_search import check_work
from .collect_band import old_metrics, read
from .neighbor_fields import (DATA, archived_workflow, darcy, geometry_id, mac_observation,
                              masks, norms, observation, target)
from .neighbor_search import gap_checker, tensor
from .port_operator import solve
from .port_search import catalog, label
from .study_lattice_mfdco import dump, identify

DEV = "comp_cloak"
MESHES = (20, 25, 30)
RULES = ("average", "band", "conserve")


def run(task):
    work, matched, rule = task
    name = label(DEV, matched)
    control = read("band_control")["cases"][name]
    x, ix = control["x"], control["index"]
    micro, _, cap = archived_workflow(work)
    db, lookup = catalog(work)
    mask = masks(cap, DEV)
    goal = target(cap, DEV)
    if rule == "conserve":
        des = band_conserve.proposed(cap, DEV, x, db)
    else:
        f = band_rule.corrected(cap, DEV, x, cost=0. if rule == "average" else band_rule.FACE_COST)
        des = cap.design_tomas_clearance_safe(DEV, f, db, enforce_gmin_um=8.15)
    sid, params = des["unit_shape_id"], des["unit_params"]
    key = geometry_id(sid, params)
    gap = gap_checker(db, micro, mask[1])(identify(des, db, lookup))
    result = dict(key=key, h=float(des["h_eff_min_um"]), gap=gap)
    setup = cap._setup_darcy_two_basis(N=50)
    result["darcy"] = norms(darcy(tensor(des), setup, mask), goal)
    with np.load(DATA/"port_mfdco_fields.npz") as a:
        h0, z0 = a[name+"_H"][ix], a[name+"_Z6"][ix]
    p = np.zeros_like(params)
    p[..., :2] = .56
    cache = {}
    bg, _ = solve(micro, np.zeros_like(sid), p, 20, 6, cache)
    u, _ = solve(micro, sid, params, 20, 6, cache)
    z = observation(u, bg, mask[0], mask[2])
    fields = {name+"_"+rule+"_Z6": z}
    result["port6"] = norms(h0+(z-z0), goal)
    if rule != "conserve":
        assert key == control[rule]["key"]
        np.testing.assert_allclose(result["port6"]["L"], control[rule]["port6"]["L"], atol=1.e-11)
    for m in MESHES:
        f, met = mac_observation(work, DEV, sid, params, m)
        result["M"+str(m)] = met
        fields[f"{name}_{rule}_M{m}"] = f
        print(name, rule, m, met["L"], flush=True)
    return result, fields


def collect(work, workers):
    control = read("band_control")["cases"]
    old, refined = read("port_mfdco_results")["cases"], read("port_mfdco_refinement")
    cases, data = {}, {}
    for matched in (False, True):
        name = label(DEV, matched)
        row = control[name]
        ix, key, mets = old_metrics(old, refined, name)
        assert ix == row["index"] and key == row["center"]["key"]
        center = {k: row["center"][k] for k in ("key", "h", "gap", "port6", "darcy")}
        center.update({"M"+str(m): v for m, v in zip(MESHES, mets, strict=True)})
        cases[name] = dict(x=row["x"], index=ix, center=center)
    tasks = [(work, j, r) for j in (False, True) for r in RULES]
    with ProcessPoolExecutor(workers) as pool:
        for task, (record, fields) in zip(tasks, pool.map(run, tasks), strict=True):
            cases[label(DEV, task[1])][task[2]] = record
            data.update(fields)
    np.savez_compressed(DATA/"band_fixed_fields.npz", **data)
    dump(DATA/"band_fixed_results.json", dict(cases=cases))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path, help="prepared first-layer experiment")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    work = args.work.resolve()
    check_work(work)
    collect(work, args.workers)
