"""Join locked designs with the uniform-wall holdouts, without solving new cases."""
import argparse
from pathlib import Path
import json

import numpy as np

from .grid_forecast import digest
from .limit_bound import STEPS, bound
from .limit_cell import periodic
from .limit_design import MODES
from .limit_ports import Responses
from .limit_search import K, REF, STAGES, menu, source_signature, weights
from .limit_wall import HOLD, MESH, measure, raw, uniform
from .neighbor_fields import DATA, archived_workflow, geometry_id, masks, target, velocity
from .port_search import ARMS, catalog, label
from .study_lattice_mfdco import REV, dump


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def check(work, layout, m, kind):
    key = geometry_id(*layout)
    file = work/(f"port_{m}_6_{key}.npz" if kind == "port" else f"{kind}_{m}_{key}.npz")
    if not file.is_file():
        raise FileNotFoundError(file)


def pack(work, dev, matched, save, external):
    name = label(dev, matched)
    cap = archived_workflow(work)[2]
    goal = target(cap, dev)
    shell = masks(cap, dev)[1]
    save["layouts"][name+"_shell"] = shell
    record = dict(goal=goal.tolist(), stages={}, metrics={}, lifts={})
    rows, ids = {}, {}
    winners = {0}
    for stage in STAGES:
        root = stage+"_"+name
        search, ar, group = menu(work, dev, matched, stage)
        choices = read(work/(root+"_decisions.json"))["methods"]
        assert list(choices) == list(MODES)
        ix = []
        for l, j in zip(group, ar["idx"], strict=True):
            key = geometry_id(*l)
            rows[key], ids[key] = l, j
            ix.append(list(rows).index(key))
        assert ix[0] == 0 and len(set(ix)) == 7
        for k, e in choices.items():
            j, i = e["proposal"], e["selected"]
            assert j > 0 and i in (0, j) and e["queries"] == [[20, 0], [20, j]]
            assert e["key"] == geometry_id(*group[i])
            assert e["lock"] == read(work/(root+"_"+k+"_proposal.json"))
            winners.add(ix[i])
        with np.load(work/(root+"_upgrade.npz")) as f:
            for k in ("pair", "error"):
                save["upgrades"][root+"_"+k] = f[k]
        save["layouts"][root+"_D"] = ar["D"]
        record["stages"][stage] = dict(index=ix, search=search, methods=choices)
        winners.add(ix[choices["screen"]["proposal"]])
    save["layouts"][name] = np.stack(list(ids.values()))
    record["keys"] = list(rows)
    bg = uniform()
    ports = Responses(work, dev)
    for m in MESH:
        for layout in [bg, *rows.values()]:
            check(work, layout, m, "port")
        save["ports"][f"{name}_{m}"] = np.stack([ports.at(l, m) for l in rows.values()])
    record["ports"] = ports.calls()
    jobs = {m: list(range(len(rows))) for m in MESH}
    if external:
        jobs.update({33: [0], HOLD: sorted(winners), 40: [0]})
    for m, use in jobs.items():
        data, metrics = [], []
        for i in use:
            l = rows[record["keys"][i]]
            check(work, l, m, "snap")
            f, met = measure(work, dev, l, m)
            data.append(f)
            metrics.append(dict(i=i, **met))
        save["mac"][f"{name}_{m}"] = np.stack(data)
        record["metrics"][str(m)] = metrics
    h = save["mac"][name+"_20"]
    lifts = {(m, 0) for m in MESH[1:]}
    for stage, group in record["stages"].items():
        ix = group["index"]
        for e in group["methods"].values():
            # Reused on-disk M20 observations should be byte-identical on this host.
            assert e["trial_digest"] == digest(h[ix[e["proposal"]]])
        for x in group["methods"]["adaptive"]["lifted"]:
            lifts.add((MESH[x["g"]], ix[x["i"]]))
        t = group["search"]["runs"]
        assert [(q["seed"], len(q["trace"])) for q in t] == [(i, n) for n in (56, 40) for i in range(3)]
    for m, i in sorted(lifts):
        layout = rows[record["keys"][i]]
        for l in (bg, layout):
            check(work, l, m, "lift"+str(STEPS))
        f, eps, info = bound(work, dev, layout, m)
        save["upgrades"][f"{name}_{m}_{i}"] = f
        record["lifts"][f"{m}_{i}"] = dict(i=i, mesh=m, radii=eps.tolist(), info=info)
    return record

def collect(work):
    source_signature(work)
    save = {k: {} for k in ("layouts", "ports", "mac", "upgrades")}
    micro = archived_workflow(work)[0]
    db = catalog(work)[0]
    cases = {}
    for dev, matched in ARMS:
        name = label(dev, matched)
        cases[name] = pack(work, dev, matched, save, True)
        print("verified", name, flush=True)
    a = save["layouts"]
    ids = np.unique(np.concatenate([a[k].ravel() for k in cases]))
    a.update(ids=ids, shape_id=db["shape_id"][ids], params=db["params"][ids])
    bg = {}
    core = masks(archived_workflow(work)[2], "comp_cloak")[0]
    for m in (*MESH, 33, HOLD, 40):
        x = raw(work, uniform(), m)
        u = velocity(x)[core]
        ux = u[:, 0, 0]
        bg[m] = dict(periodic=periodic(micro, "square", m)["mean"], speed=float(x["ux_x"].mean()),
                     cloak_core_speed=float(np.trace(u.mean(0))/2), cloak_core_cv=float(ux.std()/ux.mean()),
                     res=float(x["rel_res"]), ties=x["ties"].tolist(), sec=float(x["sec"]))
    np.testing.assert_allclose([bg[m]["periodic"] for m in MESH], K, atol=1.e-13, rtol=1.e-10)
    for k, values in save.items():
        np.savez_compressed(DATA/f"limit_{k}.npz", **values)
    dump(DATA/"limit_results.json", dict(V6=REV, mesh=MESH, ref=REF, weights=weights().tolist(),
                                         backgrounds=bg, cases=cases))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    args = p.parse_args()
    collect(args.work.resolve())
