"""Verify all decisions and archive finite-band and paired center controls."""
import csv
import json

import numpy as np

from .band_control import assess as layer_metrics, moments
from .band_rule import FACE_COST, QUAD, proposed
from .band_study import frozen, predict, sample, selected
from .collect_ports import assess
from .neighbor_budget import direct_panel
from .neighbor_fields import DATA, archived_workflow, darcy, geometry_id, mac_observation
from .neighbor_fields import masks, norms, target
from .neighbor_search import gap_checker, tensor
from .port_maps import kfunc
from .port_search import ARMS, BUDGET, SEEDS, catalog, certified, label
from .study_lattice_mfdco import REV, TENSOR_KEYS, dump, identify
from .study_ports import M, R2, layouts


def read(stem):
    return json.loads((DATA/(stem+".json")).read_text())


def old_metrics(cases, refined, name):
    c = cases[name]
    old = c["validation"]
    i = old["selected"]["port6"]
    key = c["search"]["rows"][i]["key"]
    assert refined[name]["key"] == key
    return i, key, [old["M20"][i], old["M25"][str(i)], refined[name]["M30"]]


def rebuild_and_check(work, task, db, lookup, direct, old, design=proposed):
    _, dev, matched = task
    name = label(dev, matched)
    micro, _, cap = archived_workflow(work)
    source, arrays, geometry = layouts(work, dev, matched)
    d, idx = arrays["D"], arrays["idx"]
    lock = frozen(work, name)
    assert len(geometry) == 7 and len(source["runs"]) == 6
    for r, s in zip(source["runs"], old["search"]["runs"], strict=True):
        assert r["seed"] == s["seed"] and r["stage"] == s["stage"]
        assert len(r["trace"]) == len(s["trace"]) == BUDGET[r["stage"]]
        if r["stage"] == 0:
            np.testing.assert_array_equal(r["start"], s["start"])
    mask = masks(cap, dev)
    setup = cap._setup_darcy_two_basis(N=50)
    gap = gap_checker(db, micro, mask[1])
    checks = []
    for i, row in enumerate(source["rows"]):
        des = design(cap, dev, row["x"], db)
        np.testing.assert_array_equal(identify(des, db, lookup), idx[i])
        assert geometry_id(des["unit_shape_id"], des["unit_params"]) == row["key"]
        grid = tensor(des)
        np.testing.assert_allclose(darcy(grid, setup, mask), d[i], atol=1.e-11)
        assert row["thickness"] >= 8.-1.e-4
        audit = gap(idx[i])
        assert audit["pass_8um"] and abs(audit["min_gap_um"]-row["clearance"]["min_gap_um"]) < 1.e-8
        cert = certified(dev, row["x"])
        assert cert and abs(cert["lower_bound"]-row["certificate"]["lower_bound"]) < 1.e-12
        bands = moments(dev, kfunc(cap, dev, row["x"]))
        record = dict(deployed=layer_metrics(grid, bands))
        grid[mask[1]] = direct[idx[i]]
        record["direct"] = layer_metrics(grid, bands)
        checks.append(record)
    return dict(hash=lock["sha256"], checks=checks)


def prepare_checks(work):
    _, _, cap = archived_workflow(work)
    db, lookup = catalog(work)
    sid, params, direct = direct_panel(work, cap)
    np.testing.assert_array_equal(sid, db["shape_id"])
    np.testing.assert_array_equal(params, db["params"])
    old = read("port_mfdco_results")["cases"]
    for arm in ARMS:
        name = label(*arm)
        path = work/(name+"_geometry_checks.json")
        if path.is_file() and json.loads(path.read_text())["hash"] == frozen(work, name)["sha256"]:
            continue
        record = rebuild_and_check(work, (work, *arm), db, lookup, direct, old[name])
        dump(path, record)
        print(name, "all seven layouts verified", flush=True)


def collect(work):
    prepare_checks(work)
    _, _, cap = archived_workflow(work)
    db, _ = catalog(work)
    old, refined = read("port_mfdco_results")["cases"], read("port_mfdco_refinement")
    cases, fields, archive, ids, rows = {}, {}, {}, [], []
    for dev, matched in ARMS:
        name, task = label(dev, matched), (work, dev, matched)
        source, arrays, geometry = layouts(*task)
        lock = frozen(work, name)
        choice = selected(task)
        i = choice["selected"]
        goal = target(cap, dev)
        h, truth, times = [], [], {}
        for j, layout in enumerate(geometry):
            if j:
                record = sample(*task, M, j)
                times[str(j)] = record["sec"]
                ref = record["metrics"]
            else:
                ref = source["anchor"]
            f, met = mac_observation(work, dev, *layout, M)
            np.testing.assert_allclose(met["L"], ref["L"], atol=1.e-13)
            truth.append(met)
            h.append(f)
        h = np.stack(h)
        np.testing.assert_allclose(h[0], arrays["H0"], atol=1.e-12)
        with np.load(work/f"{name}_port.npz") as z:
            z6 = z["Z6"]
        d = arrays["D"]
        evaluation = {}
        values = np.array([r["L"] for r in truth])
        for method, v in predict(d, z6, h[0]).items():
            np.testing.assert_allclose([norms(f, goal)["L"] for f in v],
                                       [r["L"] for r in lock["predictions"][method]], atol=1.e-12)
            evaluation[method] = assess(v, h, goal, values, lock["proposal"][method])
        assert i == evaluation["port6"]["accepted"]
        validation = dict(M20=truth, seconds20=times, **choice)
        final = [truth[i]]
        for mesh in (25, 30):
            ref = sample(*task, mesh, i)
            f, met = mac_observation(work, dev, *geometry[i], mesh)
            np.testing.assert_allclose(met["L"], ref["metrics"]["L"], atol=1.e-13)
            validation["M"+str(mesh)] = met
            validation["seconds"+str(mesh)] = ref["sec"]
            fields[f"{name}_M{mesh}"] = f
            final.append(met)
        sec = lock["background"]["sec"]+sum(r["sec"] for r in lock["diagnostics"])
        total = source["timing"]["search"]+sec+times[str(choice["proposal"])]
        checks = json.loads((work/(name+"_geometry_checks.json")).read_text())
        assert checks["hash"] == lock["sha256"]
        cases[name] = dict(search=source, decision=lock, validation=validation, evaluation=evaluation,
                           layers=checks["checks"], interface_sec=sec, pipeline_sec=total)
        cases[name]["baseline_choice"] = old[name]["validation"]["selected"]["port6"]
        for rule, (k, key, results) in [("center", old_metrics(old, refined, name)),
                                        ("band", (i, choice["key"], final))]:
            for mesh, met in zip((20, 25, 30), results, strict=True):
                rows.append(dict(device=dev, matched=int(matched), rule=rule, index=k, mesh=mesh,
                   **{s: met[s] for s in ("E", "J", "L", "cv", "polar_iso_gain", "polar_rot_deg",
                                          "Ep_worst_mPa", "alpha_worst_deg", "ndof", "res")}, key=key))
        for k, a in dict(H=h, D=d, Z6=z6, goal=goal).items():
            fields[f"{name}_{k}"] = a
        archive[name] = arrays["idx"]
        archive[name+"_shell"] = masks(cap, dev)[1]
        ids.append(archive[name].ravel())
    sel = np.unique(np.concatenate(ids))
    archive["ids"] = sel
    for key in ("params", "shape_id", "h_eff_um", *TENSOR_KEYS):
        archive[key] = db[key][sel]
    np.savez_compressed(DATA/"band_mfdco_layouts.npz", **archive)
    np.savez_compressed(DATA/"band_mfdco_fields.npz", **fields)
    with (DATA/"band_mfdco_summary.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    dump(DATA/"band_mfdco_results.json", dict(V6=REV, budget=BUDGET, seeds=SEEDS,
         mesh=M, order=R2, quadrature=QUAD, face_weight=FACE_COST, cases=cases))
    print(len(sel), "distinct rows,", len(rows), "grid results verified")
