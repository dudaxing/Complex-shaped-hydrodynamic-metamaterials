"""Frozen x controls: center sampling, area averaging, and contact penalty."""
import argparse
import json
from pathlib import Path

import numpy as np

from reproduction.geometry import unit_centroids_mm
from .band_rule import FACE_COST, QUAD, adjust, average, contacts, corrected, mixed
from .lattice_coupling import matrices
from .neighbor_budget import direct_panel
from .neighbor_fields import (DATA, archived_workflow, darcy, geometry_id, masks, norms,
                              observation, target)
from .neighbor_search import gap_checker, tensor
from .port_maps import kfunc
from .port_operator import solve
from .port_search import ARMS, catalog, label
from .study_lattice_mfdco import dump, identify

QUADS = (4, 8, 16, 32, 64)


def metric2(delta):
    """Half the squared Frobenius norm of the full two-by-two mixed matrix."""
    return .5*(delta[..., 0]**2+2.*delta[..., 1]**2+delta[..., 2]**2)


def measure(t, desired, faces):
    ref = np.array([1., 0., 1.])
    drift = metric2(t-ref)
    fidelity = metric2(t-desired)
    residual = metric2(t-adjust(desired, faces))
    cost = fidelity+FACE_COST*faces*drift
    exact = (1.+FACE_COST*faces)*residual+FACE_COST*faces/(1.+FACE_COST*faces)*metric2(desired-ref)
    np.testing.assert_allclose(cost, exact, atol=1.e-12)
    return dict(jump=float(np.sqrt(drift.mean())), fit=float(np.sqrt(fidelity.mean())),
                cost=float(cost.mean()), optimality_gap=float(((1.+FACE_COST*faces)*residual).mean()))


def moments(dev, base, audit=False):
    X, Y = unit_centroids_mm()
    result = {}
    for side, (use, faces, n) in zip(("inner", "outer"), contacts(dev)):
        vals = {q: average(base, X, Y, use, n, q) for q in (QUADS if audit else (QUAD,))}
        t = vals[QUAD]
        assert np.max(abs(t[:, 0]-t[:, 2])) < 1.e-10
        test = dict()
        if audit:
            refined = []
            xx, yy = X[use], Y[use]
            for start in range(0, len(n), 8):
                p = slice(start, start+8)
                shift = np.arange(128)*(.08/128)+.04/128-.04
                k = matrices(*base(xx[p, None, None]+shift[None, :, None],
                                   yy[p, None, None]+shift[None, None, :]))
                refined.append(mixed(k, n[p, None, None, :]).mean((1, 2)))
            ref = np.concatenate(refined)
            for q, sample in vals.items():
                v = metric2(sample-ref)
                test[str(q)] = dict(mse=float(v.mean()), maximum=float(np.sqrt(v.max())))
        result[side] = (use, faces, n, t, test)
    return result


def assess(grid, moments_by_side):
    result = {}
    for side, (use, faces, n, avg, _) in moments_by_side.items():
        result[side] = measure(mixed(grid[use], n), avg, faces)
    return result


def main(work):
    micro, _, cap = archived_workflow(work)
    db, lookup = catalog(work)
    sid, params, direct = direct_panel(work, cap)
    np.testing.assert_array_equal(sid, db["shape_id"])
    np.testing.assert_array_equal(params, db["params"])
    score = json.loads((DATA/"port_mfdco_results.json").read_text())["cases"]
    cache = {}
    p = np.zeros((50, 50, 9))
    p[..., :2] = .56
    bg, _ = solve(micro, np.zeros((50, 50), int), p, 20, 6, cache)
    setup = cap._setup_darcy_two_basis(N=50)
    X, Y = unit_centroids_mm()
    cases = {}
    for dev, matched in ARMS:
        name = label(dev, matched)
        mask, goal = masks(cap, dev), target(cap, dev)
        gap = gap_checker(db, micro, mask[1])
        rec = score[name]
        ix = rec["validation"]["selected"]["port6"]
        row = rec["search"]["rows"][ix]
        x = row["x"]
        with np.load(DATA/"port_mfdco_fields.npz") as ar:
            h0, z0 = ar[name+"_H"][ix], ar[name+"_Z6"][ix]
        base = kfunc(cap, dev, x)
        values = moments(dev, base, audit=True)
        record = dict(x=x, index=ix, quadrature={k: r[-1] for k, r in values.items()})
        for method, function in (("center", base), ("average", corrected(cap, dev, x, cost=0.)),
                                 ("band", corrected(cap, dev, x))):
            des = cap.design_tomas_clearance_safe(dev, function, db, enforce_gmin_um=8.15)
            ids = identify(des, db, lookup)
            audit = gap(ids)
            key = geometry_id(des["unit_shape_id"], des["unit_params"])
            if method == "center":
                assert row["key"] == key
                z = z0
            else:
                u, _ = solve(micro, des["unit_shape_id"], des["unit_params"], 20, 6, cache)
                z = observation(u, bg, mask[0], mask[2])
            exact = tensor(des)
            exact[mask[1]] = direct[ids]
            objective = matrices(*function(X, Y))
            record[method] = dict(key=key, gap=audit, h=float(des["h_eff_min_um"]),
                    desired=assess(objective, values), deployed=assess(tensor(des), values),
                    direct=assess(exact, values), port6=norms(h0+(z-z0), goal),
                    darcy=norms(darcy(tensor(des), setup, mask), goal))
        cases[name] = record
        print(name, [round(record[k]["port6"]["L"], 6) for k in ("center", "average", "band")],
              flush=True)
    dump(DATA/"band_control.json", dict(cases=cases, q=QUAD, reference=128, penalty=FACE_COST))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    main(parser.parse_args().work.resolve())
