"""Single-device finite-band design and independent archived-response checks."""
import argparse
from pathlib import Path

import numpy as np

from . import band_conserve, band_extra, band_rule, band_search, band_study
from .collect_band import read
from .neighbor_fields import (DATA, DEVICES, archived_workflow, bind, geometry_id, mac_observation,
                              masks, norms, observation, persist, target)
from .port_operator import solve
from .port_search import label, prepare, search
from .replay_neighbors import recover
from .study_ports import layouts


def design(work, dev, matched, rule):
    if rule == "band":
        band_search.check_work(work)
        model = band_rule
    elif rule == "conserve":
        band_extra.check(work)
        model = band_conserve
    else:
        raise ValueError("unknown rule")
    if not (work/"catalog"/"deployed.npy").is_file():
        prepare(work)
    task = (work, dev, matched)
    search(task, design=model.proposed)
    decision = band_study.design(task)
    _, arrays, rows = layouts(*task)
    i = decision["selected"]
    result = work/(label(dev, matched)+"_design.npz")
    persist(result, sid=rows[i][0], params=rows[i][1], idx=arrays["idx"][i])
    print(decision, result)


def replay(work, dev, matched, rule, mesh, index):
    bind(work)
    micro, _, cap = archived_workflow(work)
    name = label(dev, matched)
    stem = {"band": "band_mfdco", "conserve": "band_extra"}[rule]
    record = read(stem+"_results")["cases"][name]
    v = record["validation"]
    i = v["selected"] if index is None else index
    with np.load(DATA/(stem+"_layouts.npz")) as archive:
        sid, p = recover(archive, name, i)
    if geometry_id(sid, p) != record["search"]["rows"][i]["key"]:
        raise ValueError("geometry changed")
    with np.load(DATA/(stem+"_fields.npz")) as archive:
        if mesh == 6:
            cache = {}
            params = np.zeros_like(p)
            params[..., :2] = .56
            bg, _ = solve(micro, np.zeros_like(sid), params, 20, 6, cache)
            u, info = solve(micro, sid, p, 20, 6, cache)
            core, _, outer = masks(cap, dev)
            f = observation(u, bg, core, outer)
            ref = archive[name+"_Z6"][i]
            print("Interface residual", info["rel_res"])
        else:
            f, _ = mac_observation(work, dev, sid, p, mesh)
            ref = None
            if mesh == 20:
                if rule == "band":
                    ref = archive[name+"_H"][i]
                elif i in (0, v["proposal"]):
                    ref = archive[name+("_anchor" if i == 0 else "_trial")]
                elif (DATA/"band_extra_audit.npz").is_file():
                    audit = read("band_extra_audit")["cases"][name]
                    if audit["keys"][i] != record["search"]["rows"][i]["key"]:
                        raise ValueError("retrospective audit does not match the selected menu")
                    with np.load(DATA/"band_extra_audit.npz") as extra:
                        ref = extra[name+"_H"][i]
            elif i == v["selected"]:
                ref = archive[name+f"_M{mesh}"]
        if ref is not None:
            np.testing.assert_allclose(f, ref, atol=2.e-8, rtol=1.e-6)
            print("Archived field verified")
        else:
            print("Additional validation outside the archived budget")
    print(name, i, mesh, norms(f, target(cap, dev)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("device", choices=DEVICES)
    parser.add_argument("--rule", choices=("band", "conserve"), default="band")
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--design", action="store_true",
                        help="run the search and two full M20 solves, instead of replaying a design")
    parser.add_argument("--mesh", type=int, choices=(6, 20, 25, 30), default=6)
    parser.add_argument("--index", type=int, choices=range(7))
    args = parser.parse_args()
    task = (args.work.resolve(), args.device, args.matched, args.rule)
    if args.design:
        if args.index is not None or args.mesh != 6:
            parser.error("--index and --mesh are for replay")
        design(*task)
    else:
        replay(*task, args.mesh, args.index)
