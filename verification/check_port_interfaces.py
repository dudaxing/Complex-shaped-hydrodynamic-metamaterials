"""Read-only audit of analytic interface limits and first-layer cell tensors."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from reproduction.geometry import device_region_masks, get_device_boundaries, unit_centroids_mm
from reproduction.transforms import rotate_polar_tensor
from .lattice_coupling import distance, matrices
from .neighbor_budget import direct_panel
from .neighbor_fields import geometry_id
from .neighbor_search import rebuild
from .port_maps import jacobian, kfunc, project
from .port_search import ARMS, label, read_menu
from .study_lattice_mfdco import (DATA, REV, TENSOR_KEYS, archived_workflow, dump,
                                  load_panel, v6_catalog)


SECTORS = 8
SIDES = ("inner", "outer")
ANGLES = np.linspace(0., 2.*np.pi, 2048, endpoint=False)


def edge_counts(side, shell):
    """Number of shared Cartesian faces with the specified adjacent region."""
    count = np.zeros_like(shell, dtype=int)
    count[:-1] += side[1:]
    count[1:] += side[:-1]
    count[:, :-1] += side[:, 1:]
    count[:, 1:] += side[:, :-1]
    return count*shell


def layers(dev, X, Y):
    core, shell, outside = device_region_masks(X, Y, dev)
    regions = {}
    for i, region in enumerate((core, outside)):
        counts = edge_counts(region, shell)
        edge = counts > 0
        th = np.arctan2(Y[edge], X[edge]) % (2.*np.pi)
        bins = np.floor(th*SECTORS/(2.*np.pi)+1.e-12).astype(int) % SECTORS
        sizes = np.bincount(bins, minlength=SECTORS)
        if np.any(sizes == 0):
            raise ValueError(f"Empty sector for {dev}, {SIDES[i]}")
        inner, outer = get_device_boundaries(dev)[:2]
        r = np.hypot(X[edge], Y[edge])
        s = np.log(r/inner(th))/np.log(outer(th)/inner(th))
        radial = abs(r-(inner, outer)[i](th))*1000.
        info = dict(cells=len(th), faces=int(counts.sum()), sector_cells=sizes.tolist(),
                    mean_depth_s=float(np.mean(abs(i-s))), max_depth_s=float(np.max(abs(i-s))),
                    mean_radial_um=float(radial.mean()), max_radial_um=float(radial.max()))
        regions[SIDES[i]] = (edge[shell], th, bins, counts[edge], abs(i-s), info)
    return shell, regions


def boundary(dev, x, s, theta):
    """Shell tensor including both endpoint limits, in Cartesian axes."""
    a, b, c, d = jacobian(dev, x, s, theta)
    det = a*d-b*c
    if np.min(det) <= 0:
        raise ArithmeticError("Nonpositive interface Jacobian")
    k = matrices(*rotate_polar_tensor((d*d+b*b)/det, -(d*c+a*b)/det,
                                      (a*a+c*c)/det, theta))
    # Avoid the roundoff of cos² + sin² only where J is exactly identity.
    k[(a == 1.) & (b == 0.) & (c == 0.) & (d == 1.)] = np.eye(2)
    return k


def matched_slope(dev, x, i, theta):
    """One-sided derivative of AIRM distance to I per unit inward depth."""
    r1, r2, dr1, dr2 = get_device_boundaries(dev)
    span = np.log(r2(theta)/r1(theta))
    sign = 1.-2.*i
    if dev == "circ_rot":
        radial = np.log(x[4])*sign*(6.+12.*x[8])
        twist = x[3]*(sign*(6.+12.*x[7])-x[2])+8.*x[9]*np.sin(4.*theta)
        return np.sqrt(2.)*np.hypot(radial, twist)/span
    dp = sign*(6.+12.*x[-1])-x[2]
    angle = x[4] if dev.startswith("comp") else 0.
    gamma = (dr1, dr2)[i](theta)/(r1, r2)[i](theta)
    return np.sqrt(2.)*abs(dp)*np.hypot(np.log(x[3]), angle)*np.hypot(1., gamma)/span


def measure(dev, x, i, region, ideal, predicted, direct, matched):
    use, theta, bins, weights, depth, info = region
    target, selected, actual = ideal[use], predicted[use], direct[use]
    limit = boundary(dev, x, i, theta)
    eye = np.eye(2)
    vals = dict(limit=distance(eye, limit), target=distance(eye, target),
                deployed=distance(eye, selected), direct=distance(eye, actual),
                sampling=distance(limit, target), fit=distance(target, selected),
                direct_fit=distance(target, actual), label_error=distance(selected, actual))
    # The distinction between a jump to the background and a fit error matters.
    for left, right, diff in (("limit", "target", "sampling"), ("target", "deployed", "fit"),
                              ("target", "direct", "direct_fit"), ("deployed", "direct", "label_error")):
        if (abs(vals[left]-vals[right]) > vals[diff]+1.e-11).any():
            raise ArithmeticError("Inconsistent distances")
    angular = distance(eye, boundary(dev, x, i, ANGLES))
    sizes = np.asarray(info["sector_cells"])
    stats = dict(
        angular_limit=dict(mean=float(angular.mean()), maximum=float(angular.max()),
                           sector_mean=angular.reshape(SECTORS, -1).mean(axis=1).tolist()),
        mean={k: float(v.mean()) for k, v in vals.items()},
        face_mean={k: float(np.average(v, weights=weights)) for k, v in vals.items()},
        p95={k: float(np.percentile(v, 95)) for k, v in vals.items()},
        maximum={k: float(v.max()) for k, v in vals.items()},
        sector_mean={k: (np.bincount(bins, weights=v)/sizes).tolist() for k, v in vals.items()})
    if matched:
        slope = matched_slope(dev, x, i, theta)
        h = 1.e-6
        d1, d2 = [distance(eye, boundary(dev, x, i+(1-2*i)*step, theta))
                  for step in (h, 2.*h)]
        err = abs((2.*d1-.5*d2)/h-slope)
        if np.max(err) > 1.e-5:
            raise ArithmeticError(f"Invalid endpoint slope for {dev}, {i}: {np.max(err)}")
        stats["matched_slope"] = dict(mean=float(slope.mean()), max_fd_error=float(err.max()),
                                      linear_estimate=float(np.mean(slope*depth)),
                                      sector_mean=(np.bincount(bins, weights=slope)/sizes).tolist())
    return stats


def arm_stats(rows, side):
    metrics = rows[0][side]["mean"]
    out = {stat: {k: np.mean([row[side][stat][k] for row in rows], axis=0).tolist()
                  for k in metrics} for stat in ("mean", "face_mean", "sector_mean")}
    out["angular_limit"] = float(np.mean([row[side]["angular_limit"]["mean"] for row in rows]))
    return out


def inputs(work, cap, tmp, data=DATA):
    if work is not None:
        db = load_panel(work/"catalog", "deployed")
        ids, params, direct = direct_panel(work, cap)
        np.testing.assert_array_equal(ids, db["shape_id"])
        np.testing.assert_array_equal(params, db["params"])
        panels = {}
        for arm in ARMS:
            menu, arrays = read_menu(work, *arm)
            panels[label(*arm)] = (menu, arrays["idx"])
        return db, direct, panels, np.arange(len(ids))
    # Replay without an optimization workspace. Preserve original row numbers:
    # different V6 tables can contain geometrically identical entries.
    report = json.loads((data/"port_mfdco_results.json").read_text(encoding="utf8"))
    if report["V6"] != REV:
        raise ValueError("Different V6 reference")
    with np.load(data/"port_mfdco_layouts.npz", allow_pickle=False) as archive:
        db = {k: archive[k] for k in ("shape_id", "params", *TENSOR_KEYS)}
        rows = archive["ids"]
        panels = {name: (entry["search"], archive[name]) for name, entry in report["cases"].items()}
    if not np.all(np.diff(rows) > 0):
        raise ValueError("Unsorted archived indices")
    raw = v6_catalog(tmp/"catalog")
    for k in ("shape_id", "params"):
        np.testing.assert_array_equal(raw[k][rows], db[k])
    return db, matrices(*(raw[k][rows] for k in TENSOR_KEYS)), panels, rows


def audit(work, cap, tmp, data=DATA):
    db, direct, panels, catalog_rows = inputs(work, cap, tmp, data)
    predict = matrices(*(db[k] for k in TENSOR_KEYS))
    X, Y = unit_centroids_mm()
    result = dict(v6_commit=REV, sector_edges_deg=np.linspace(0., 360., SECTORS+1).tolist(),
                  angular_nodes=len(ANGLES), layers={}, cases={})
    for dev, matched in ARMS:
        name = label(dev, matched)
        menu, indices = panels[name]
        if menu["device"] != dev or menu["matched"] != matched or len(menu["rows"]) != 7:
            raise ValueError(f"Incomplete or invalid menu {name}")
        shell, regions = layers(dev, X, Y)
        result["layers"][dev] = {k: r[-1] for k, r in regions.items()}
        rows = []
        for row, source in zip(menu["rows"], indices, strict=True):
            idx = np.searchsorted(catalog_rows, source)
            np.testing.assert_array_equal(catalog_rows[idx], source)
            if geometry_id(*rebuild(db, shell, idx)) != row["key"]:
                raise ValueError(f"Menu digest mismatch: {name}")
            x = np.asarray(row["x"], float)
            if matched:
                np.testing.assert_array_equal(x, project(dev, x))
            ideal = matrices(*kfunc(cap, dev, x)(X, Y))[shell]
            record = {k: row[k] for k in ("key", "seed", "role")}
            record["idx_sha256"] = hashlib.sha256(source.tobytes()).hexdigest()
            for i, side in enumerate(SIDES):
                stats = measure(dev, x, i, regions[side], ideal, predict[idx], direct[idx], matched)
                if matched and stats["angular_limit"]["maximum"] > 1.e-12:
                    raise ArithmeticError("Nonzero theoretical jump after matching")
                record[side] = stats
            rows.append(record)
        result["cases"][name] = dict(rows=rows, averages={s: arm_stats(rows, s) for s in SIDES})
        print(name, len(rows), "layouts", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, nargs="?", help="optional read-only search workspace")
    parser.add_argument("--output", type=Path, default=DATA/"port_interfaces.json")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        _, _, cap = archived_workflow(Path(tmp))
        result = audit(args.work.resolve() if args.work else None, cap, Path(tmp))
    dump(args.output, result)


if __name__ == "__main__":
    main()
