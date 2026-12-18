"""Recheck the locked decisions and publish replayable fields and geometry."""
import csv
import json

import numpy as np

from .neighbor_fields import DATA, archived_workflow, darcy, geometry_id, mac_observation, masks, norms, target
from .neighbor_mfdco import field_error
from .neighbor_search import tensor
from .port_search import (ARMS, BUDGET, SEEDS, catalog, certified, label, proposed)
from .study_lattice_mfdco import REV, TENSOR_KEYS, dump, identify
from .study_ports import COMPARE, M, R, R2, frozen, layouts, predict


def assess(pred, actual, goal, labels, proposal):
    est = np.array([norms(f, goal)["L"] for f in pred])
    assert int(np.argmin(est[1:]))+1 == proposal
    errors = [field_error(f, h, goal) for f, h in zip(pred[1:], actual[1:], strict=True)]
    means = {k: float(np.mean([row[k] for row in errors])) for k in errors[0]}
    i, j = np.triu_indices(len(est)-1, 1)
    a, b = est[1:], labels[1:]
    product = (a[i]-a[j])*(b[i]-b[j])
    rate = float(np.mean((product > 0)+0.5*(product == 0)))
    accepted = proposal if labels[proposal] <= labels[0] else 0
    return dict(errors=errors, mean=means, pair_accuracy=rate, accepted=accepted,
                top1=bool(proposal == 1+np.argmin(b)),
                regret=float(labels[accepted]-labels.min()),
                regret_proposal=float(labels[proposal]-b.min()))


def collect(work):
    _, _, cap = archived_workflow(work)
    setup = cap._setup_darcy_two_basis(N=50)
    db, lookup = catalog(work)
    cases, fields, archive, ids, summary = {}, {}, {}, [], []
    for dev, matched in ARMS:
        name = label(dev, matched)
        lock = frozen(work, name)
        source, arrays, geometry = layouts(work, dev, matched)
        mask, goal = masks(cap, dev), target(cap, dev)
        with np.load(work/f"{name}_port.npz") as f:
            z, z6 = f["Z"], f["Z6"]
        audit = json.loads((work/f"{name}_audit.json").read_text())
        with np.load(work/f"{name}_audit.npz") as f:
            h = f["H"]
        d, idx = arrays["D"], arrays["idx"]
        np.testing.assert_array_equal(h[0], arrays["H0"])
        for i, row in enumerate(source["rows"]):
            des = proposed(cap, dev, row["x"], db)
            assert geometry_id(des["unit_shape_id"], des["unit_params"]) == row["key"]
            np.testing.assert_array_equal(identify(des, db, lookup), idx[i])
            np.testing.assert_allclose(darcy(tensor(des), setup, mask), d[i], atol=1.e-11)
            cert = certified(dev, row["x"])
            assert cert and abs(cert["lower_bound"]-row["certificate"]["lower_bound"]) < 1.e-12
            hf, info = mac_observation(work, dev, *geometry[i], M)
            np.testing.assert_allclose(hf, h[i], atol=1.e-12)
            np.testing.assert_allclose(info["L"], audit["M20"][i]["L"], atol=1.e-12)
        labels = np.array([met["L"] for met in audit["M20"]])
        audit.update(M25={}, seconds25={})
        for i in sorted(set(audit["selected"].values())):
            sample = json.loads((work/f"{name}_25_{i}.json").read_text())
            hf, info = mac_observation(work, dev, *geometry[i], 25)
            np.testing.assert_allclose(info["L"], sample["metrics"]["L"], atol=1.e-12)
            audit["M25"][str(i)] = info
            audit["seconds25"][str(i)] = sample["sec"]
            fields[f"{name}_M25_{i}"] = hf
        values = predict(d, z, z6, h[0])
        evaluation = {}
        for method, forecasts in values.items():
            np.testing.assert_allclose(
                [norms(f, goal)["L"] for f in forecasts],
                [p["L"] for p in lock["predictions"][method]], atol=1.e-12, rtol=1.e-11)
            prop = lock["proposal"][method]
            ev = assess(forecasts, h, goal, labels, prop)
            evaluation[method] = ev
            if method not in COMPARE:
                continue
            choice = ev["accepted"]
            assert audit["selected"][method] == choice
            final = audit["M25"][str(choice)]
            row = source["rows"][choice]
            sec = source["timing"]["search"]+audit["seconds"][str(prop)]
            cost = 0.
            if method != "field":
                suffix = "6" if method == "port6" else ""
                cost = lock["background"+suffix]["sec"]
                cost += sum(v["sec"] for v in lock["diagnostics"+suffix])
            summary.append(dict(device=dev, matched=int(matched), method=method, proposal=prop,
                 accepted=choice, L20_anchor=labels[0], L20_proposal=labels[prop], L20=labels[choice],
                 L20_best=labels.min(), regret20=ev["regret"], pair_accuracy=ev["pair_accuracy"],
                 **{k: final[k] for k in ("E", "J", "L", "polar_iso_gain", "polar_rot_deg",
                                         "cv", "Ep_worst_mPa", "alpha_worst_deg", "res")},
                 **{"mae_"+k: v for k, v in ev["mean"].items()}, min_h=row["thickness"],
                 min_gap=row["clearance"]["min_gap_um"], routing_sec=cost, pipeline_sec=sec+cost))
        cases[name] = dict(search=source, decision=lock, validation=audit, evaluation=evaluation)
        for k, a in dict(H=h, D=d, Z=z, Z6=z6, goal=goal).items():
            fields[f"{name}_{k}"] = a
        archive[name] = idx
        archive[name+"_shell"] = mask[1]
        ids.append(idx.ravel())
    sel = np.unique(np.concatenate(ids))
    archive["ids"] = sel
    for field in ("params", "shape_id", "h_eff_um", *TENSOR_KEYS):
        archive[field] = db[field][sel]
    np.savez_compressed(DATA/"port_mfdco_layouts.npz", **archive)
    np.savez_compressed(DATA/"port_mfdco_fields.npz", **fields)
    with (DATA/"port_mfdco_summary.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    dump(DATA/"port_mfdco_results.json", dict(mesh=M, orders=[R, R2], V6=REV, budget=BUDGET,
         seeds=SEEDS, methods=COMPARE, cases=cases))
    print(len(sel), "rows in catalogue subset,", len(cases), "panels verified")
