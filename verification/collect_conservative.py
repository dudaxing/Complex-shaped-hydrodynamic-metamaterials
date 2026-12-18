"""Verify conservative targets, their realization and the six-mode holdout decisions."""
import numpy as np

from reproduction.geometry import unit_centroids_mm
from .band_conserve import balance, corrected, groups
from .band_control import metric2
from .band_rule import QUAD, average, mixed
from .band_study import frozen, predict, sample, selected
from .collect_band import read, rebuild_and_check
from .neighbor_budget import direct_panel
from .neighbor_fields import DATA, archived_workflow, mac_observation, masks, norms, target
from .port_maps import kfunc
from .port_search import ARMS, BUDGET, SEEDS, catalog, label
from .study_lattice_mfdco import REV, TENSOR_KEYS, dump
from .study_ports import M, R2, layouts


def column_error(mean, grid, group):
    count = np.bincount(group)
    residual = np.zeros((len(count), 3))
    np.add.at(residual, group, grid-mean)
    errors = np.sqrt(metric2(residual/count[:, None]))
    return dict(rms=float(np.sqrt(np.mean(errors**2))), max=float(errors.max()))


def audit_columns(cap, dev, x, mask, grid, actual):
    X, Y = unit_centroids_mm()
    base = kfunc(cap, dev, x)
    xx, xy, yy = corrected(cap, dev, x)(X, Y)
    projected = np.stack((xx, xy, xy, yy), -1).reshape(50, 50, 2, 2)
    lookup = np.zeros(mask.shape, int)
    lookup[mask] = np.arange(mask.sum())
    out = {}
    for side, (use, group, n, rho, length) in zip(("inner", "outer"), groups(dev)):
        t = average(base, X, Y, use, n, QUAD)
        desired, limit = balance(t, group, rho)
        np.testing.assert_allclose(mixed(projected[use], n), desired, atol=1.e-11)
        check = column_error(t, desired, group)
        if check["max"] > 1.e-10:
            raise ArithmeticError("inconsistent conserved targets")
        out[side] = dict(columns=len(limit), limited=int(np.sum(limit < 1.)),
                         min_factor=float(limit.min()), max_distance=float(length.max()),
                         target=check, deployed=column_error(t, mixed(grid[lookup[use]], n), group),
                         direct=column_error(t, mixed(actual[lookup[use]], n), group))
    return out


def collect(work):
    from .band_conserve import proposed
    _, _, cap = archived_workflow(work)
    db, lookup = catalog(work)
    sid, params, direct = direct_panel(work, cap)
    np.testing.assert_array_equal(sid, db["shape_id"])
    np.testing.assert_array_equal(params, db["params"])
    old = read("port_mfdco_results")["cases"]
    cases, fields, archive, ids = {}, {}, {}, []
    for dev, matched in ARMS:
        name, task = label(dev, matched), (work, dev, matched)
        info, arrays, geometry = layouts(*task)
        lock = frozen(work, name)
        choice = selected(task)
        i, prop = choice["selected"], choice["proposal"]
        mask, goal = masks(cap, dev), target(cap, dev)
        check = rebuild_and_check(work, task, db, lookup, direct, old[name], proposed)
        idx = arrays["idx"]
        forecast = dict()
        with np.load(work/f"{name}_port.npz") as z:
            z6 = z["Z6"]
        d = arrays["D"]
        for method, predictions in predict(d, z6, arrays["H0"]).items():
            forecast[method] = [norms(f, goal)["L"] for f in predictions]
            np.testing.assert_allclose(forecast[method], [r["L"] for r in lock["predictions"][method]],
                                       rtol=1.e-11, atol=1.e-12)
            assert 1+np.argmin(forecast[method][1:]) == lock["proposal"][method]
        columns = []
        for j, row in enumerate(info["rows"]):
            k = np.stack([db[t][idx[j]] for t in ("Kxx", "Kxy", "Kxy", "Kyy")], -1)
            columns.append(audit_columns(cap, dev, row["x"], mask[1], k.reshape(-1, 2, 2), direct[idx[j]]))
        records = {}
        for index, mesh, suffix in ((0, 20, "anchor"), (prop, 20, "trial"),
                                    (i, 25, "M25"), (i, 30, "M30")):
            ref = sample(*task, mesh, index) if index or mesh != 20 else dict(
                metrics=info["anchor"], sec=info["timing"]["anchor"])
            f, met = mac_observation(work, dev, *geometry[index], mesh)
            np.testing.assert_allclose(met["L"], ref["metrics"]["L"], atol=1.e-12)
            fields[f"{name}_{suffix}"] = f
            records[suffix] = met
            records[suffix+"_sec"] = ref["sec"]
        np.testing.assert_allclose(fields[name+"_anchor"], arrays["H0"], atol=1.e-12)
        assert i == (prop if records["trial"]["L"] <= records["anchor"]["L"] else 0)
        records["M20"] = records["trial" if i else "anchor"]
        for key, a in dict(D=d, Z6=z6, goal=goal).items():
            fields[f"{name}_{key}"] = a
        archive[name] = idx
        archive[name+"_shell"] = mask[1]
        ids.append(idx.ravel())
        sec = lock["background"]["sec"]+sum(r["sec"] for r in lock["diagnostics"])
        total = info["timing"]["search"]+sec+records["trial_sec"]
        cases[name] = dict(search=info, decision=lock, validation=dict(**choice, **records),
                           columns=columns, layers=check["checks"], interface_sec=sec, pipeline_sec=total)
        print(name, i, *(round(records["M"+str(m)]["L"], 6) for m in (20, 25, 30)), flush=True)
    rows = np.unique(np.concatenate(ids))
    archive["ids"] = rows
    for key in ("shape_id", "params", "h_eff_um", *TENSOR_KEYS):
        archive[key] = db[key][rows]
    np.savez_compressed(DATA/"band_extra_layouts.npz", **archive)
    np.savez_compressed(DATA/"band_extra_fields.npz", **fields)
    dump(DATA/"band_extra_results.json", dict(V6=REV, mesh=M, order=R2, seeds=SEEDS,
                                              budget=BUDGET, cases=cases))
