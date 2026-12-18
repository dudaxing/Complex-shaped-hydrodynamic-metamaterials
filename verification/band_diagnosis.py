"""Finite-depth and catalogue diagnostics for the two complex-cloak menus.

Only archived Stokes observations are used. Counterfactuals re-evaluate the
target, V6 matching and the 50 x 50 Darcy model without optimizing layouts.
"""
import argparse
from itertools import permutations
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.ndimage import distance_transform_cdt
from scipy.spatial import cKDTree

from reproduction.geometry import get_device_boundaries, unit_centroids_mm
from .lattice_coupling import coordinates, distance, matrices
from .neighbor_fields import (bind, cache_path, darcy, geometry_id, mac_observation,
                              masks, norms, read_report, reference, target)
from .neighbor_search import gap_checker
from .port_maps import GATE, certificate, kfunc, profile
from .port_search import label, proposed
from .study_lattice_mfdco import (DATA, REV, TENSOR_KEYS, archived_workflow, deployed_surrogate,
                                  dump, identify, lookup_key, v6_catalog)


DEV = "comp_cloak"
PARAMS = ("A", "B", "C", "eta", "omega", "d")
ZONES = ("inner1", "inner2", "middle", "outer2", "outer1")
ARMS = (label(DEV, False), label(DEV, True))
I = np.eye(2)


def shells(mask):
    core, shell, outer = mask
    depths = [distance_transform_cdt(~side, metric="taxicab")[shell] for side in (core, outer)]
    i, o = depths
    parts = dict(zip(ZONES, (i == 1, i == 2, (i > 2) & (o > 2), o == 2, o == 1)))
    np.testing.assert_array_equal(np.sum(list(parts.values()), axis=0), np.ones(len(i)))
    return parts


def profile_prime(x, s):
    a, b, c, _, _, d = x
    z = 2.*s-1.
    return 2.*a+6.*b*z+c*(.5-1.5*z*z)+d*(6.*z-18.*z**7)


def signed_jump(x, s, theta):
    """Signed AIRM radius and its s derivative, including regular zeros of P."""
    a, b, c, eta, omega, d = x
    r1, r2, dr1, dr2 = get_device_boundaries(DEV)
    span = np.log(r2(theta)/r1(theta))
    g1, g2 = dr1(theta)/r1(theta), dr2(theta)/r2(theta)
    gamma = g1+s*(g2-g1)
    p, dp = profile(s, a, b, c, d), profile_prime(x, s)
    alpha = np.log(eta)
    v = alpha+omega*gamma
    det = 1.-p*v/span
    if np.any(det <= 0.):
        raise ArithmeticError("Folding map")
    detp = -(dp*v+p*omega*(g2-g1))/span
    factor = np.hypot(alpha, omega)*np.hypot(1., gamma)/(2.*span*np.sqrt(det))
    g = p*factor
    gp = factor*(dp+p*(gamma*(g2-g1)/(1.+gamma**2)-.5*detp/det))
    return 2.*np.sqrt(2.)*np.arcsinh(g), 2.*np.sqrt(2.)*gp/np.hypot(1., g)


def radial_band(x, edge, layer, ntheta=1024, nq=24):
    """Area-weighted mean squared AIRM on successive 80 um radial strips."""
    theta = np.arange(ntheta)[None, :]*(2.*np.pi/ntheta)
    nodes, w = np.polynomial.legendre.leggauss(nq)
    depth = .08*(layer-.5+.5*nodes[:, None])
    r1, r2 = get_device_boundaries(DEV)[:2]
    inner, outer = r1(theta), r2(theta)
    r = (inner, outer)[edge]+(1.-2.*edge)*depth
    if np.any((r <= inner) | (r >= outer)):
        raise ArithmeticError("Band extends past the opposite interface")
    s = np.log(r/inner)/np.log(outer/inner)
    area = r*w[:, None]
    edge_val, _ = signed_jump(x, float(edge), theta)
    continuous, _ = signed_jump(x, s, theta)
    return [float(np.sum(area*z*z)/area.sum()) for z in (edge_val, continuous)]


def paths(values, groups):
    """Signed and absolute mean marginal changes on complete valid paths."""
    rows = []
    for order in permutations(range(len(groups))):
        code = 0
        step = np.empty((len(groups), len(values[0])))
        for j in order:
            nxt = code | groups[j]
            if nxt not in values:
                break
            step[j] = np.asarray(values[nxt])-values[code]
            code = nxt
        else:
            rows.append(step)
    if not rows:
        raise ArithmeticError("No admissible exchange path")
    rows = np.asarray(rows)
    np.testing.assert_allclose(rows.mean(axis=0).sum(axis=0),
                               np.asarray(values[sum(groups)])-values[0], atol=1.e-11)
    return dict(paths=len(rows), signed=rows.mean(axis=0).tolist(),
                absolute=np.abs(rows).mean(axis=0).tolist())


class Catalogue:
    """Exact independent AIRM minimum using log-Euclidean lower bounds."""

    def __init__(self, k):
        self.k = k
        self.tree = cKDTree(np.sqrt(2.)*coordinates(k))

    def minimum(self, ideal):
        points = np.sqrt(2.)*coordinates(ideal)
        _, first = self.tree.query(points)
        limit = distance(ideal, self.k[first])
        indices = self.tree.query_ball_point(points, limit+1.e-10)
        counts = np.array([len(bucket) for bucket in indices])
        if np.min(counts) == 0:
            raise ArithmeticError("Empty catalogue neighborhood")
        d = distance(np.repeat(ideal, counts, axis=0), self.k[np.concatenate(indices)])
        return np.minimum.reduceat(d, np.cumsum(counts)-counts)


def trace_and_skew(c):
    return [.5*float(c[0][0]+c[1][1]), .5*float(c[1][0]-c[0][1])]


def response(f, goal):
    met = norms(f, goal)
    met["trace_half"], met["skew"] = trace_and_skew(met["C"])
    return met


def theory_core(x):
    c, s = np.cos(x[4]), np.sin(x[4])
    return x[3]*np.array([[c, -s], [s, c]])


class Study:
    def __init__(self, work):
        _, _, self.cap = archived_workflow(work)
        self.mask = masks(self.cap, DEV)
        self.sh = self.mask[1]
        self.zones = shells(self.mask)
        self.setup = self.cap._setup_darcy_two_basis(N=50)
        self.goal = target(self.cap, DEV)
        self.X, self.Y = unit_centroids_mm()
        self.theta = np.arctan2(self.Y[self.sh], self.X[self.sh])
        r1, r2 = get_device_boundaries(DEV)[:2]
        span = np.log(r2(self.theta)/r1(self.theta))
        self.s = np.log(np.hypot(self.X[self.sh], self.Y[self.sh])/r1(self.theta))/span
        raw = v6_catalog(work/"catalog")
        self.direct = matrices(*(raw[k] for k in TENSOR_KEYS))
        coeff = {float(k): v for k, v in read_report()["full"]["beta"]["coefficients"].items()}
        self.predict = deployed_surrogate(raw["shape_id"], raw["params"], self.direct,
                                          lambda n, phi, level: coeff[phi])[0]
        self.db = dict(raw, Kxx=self.predict[:, 0, 0], Kxy=self.predict[:, 0, 1],
                       Kyy=self.predict[:, 1, 1])
        self.lookup = {lookup_key(*a): j for j, a in enumerate(zip(
            raw["shape_id"], raw["params"], *(self.db[k] for k in TENSOR_KEYS)))}
        self.catalogue = Catalogue(self.direct)

    def solve(self, k):
        grid = np.broadcast_to(I, (*self.sh.shape, 2, 2)).copy()
        grid[self.sh] = k
        return darcy(grid, self.setup, self.mask)

    def swaps(self, ideal, chosen):
        vals = {}
        for code in range(32):
            arr = ideal.copy()
            for j, use in enumerate(self.zones.values()):
                if code & (1 << j):
                    arr[use] = chosen[use]
            row = response(self.solve(arr), self.goal)
            vals[code] = [row[k] for k in ("E", "J", "L", "trace_half", "skew")]
        return paths(vals, [1, 2, 4, 8, 16])

    def evaluate(self, x, frozen=None, selected=False):
        cert = certificate(DEV, x)
        row = dict(x=x.tolist(), lower_bound=cert["lower_bound"], sample_min=cert["sample_min"])
        if cert["lower_bound"] <= GATE:
            if cert["sample_min"] > GATE or frozen is not None:
                raise ArithmeticError(("Unresolved Jacobian certificate", x, cert))
            return row
        design = proposed(self.cap, DEV, x, self.db)
        key = geometry_id(design["unit_shape_id"], design["unit_params"])
        idx = identify(design, self.db, self.lookup)
        if frozen is not None:
            if key != frozen["key"]:
                raise ValueError("Archive geometry differs")
            np.testing.assert_array_equal(idx, frozen["idx"])
        ideal = matrices(*kfunc(self.cap, DEV, x)(self.X, self.Y))[self.sh]
        deploy, direct = self.predict[idx], self.direct[idx]
        lower = self.catalogue.minimum(ideal)
        jump, _ = signed_jump(x, self.s, self.theta)
        np.testing.assert_allclose(abs(jump), distance(ideal, I), atol=1.e-12)
        fit = distance(ideal, direct)
        if np.any(lower > fit+1.e-11):
            raise ArithmeticError("Catalogue distance exceeds realized error")
        quantities = dict(target=abs(jump), deployed=distance(deploy, I), direct=distance(direct, I),
                          reach=lower, fit=fit, excess=fit-lower, label=distance(deploy, direct))
        pred_field = self.solve(deploy)
        if frozen is not None:
            np.testing.assert_allclose(pred_field, frozen["D"], atol=1.e-11, rtol=1.e-10)
        row.update(key=key, repaired=int(design["n_clearance_repaired_cells"]),
                   continuum_core=theory_core(x).tolist(),
                   ideal=response(self.solve(ideal), self.goal),
                   deployed=response(pred_field, self.goal),
                   direct=response(self.solve(direct), self.goal))
        if selected:
            row["darcy_swaps"] = self.swaps(ideal, direct)
        row["bands"] = {}
        for name, use in dict(**self.zones, shell=np.ones(len(self.s), bool)).items():
            b = {k: float(v[use].mean()) for k, v in quantities.items()}
            b["negative"] = int(np.sum(jump[use] < 0))
            b["reach_gt_0.1"] = int(np.sum(lower[use] > .1))
            row["bands"][name] = b
        if frozen is not None:
            self.detail(row, x, jump, quantities, selected)
        return row

    def detail(self, row, x, jump, quantities, selected):
        a, b, c, _, _, d = x
        poly = profile(np.polynomial.Polynomial([0., 1.]), a, b, c, d)
        row["interior_roots_s"] = [float(z.real) for z in poly.roots()
                                   if abs(z.imag) < 1.e-10 and 1.e-9 < z.real < 1.-1.e-9]
        row["edges"] = {}
        for edge, side in enumerate(("inner", "outer")):
            q0, qp = signed_jump(x, float(edge), self.theta)
            first = self.zones[side+"1"]
            row["edges"][side] = dict(P=float(profile(edge, a, b, c, d)),
                                      P_prime=float(profile_prime(x, edge)),
                                      jump=float(np.mean(abs(q0[first]))),
                                      signed_inward=float((1-2*edge)*qp[first].mean()))
            for layer in (1, 2):
                name = side+str(layer)
                use = self.zones[name]
                tangent = q0+qp*(self.s-edge)
                levels = radial_band(x, edge, layer)
                if selected:
                    fine = radial_band(x, edge, layer, 2048, 48)
                    row["bands"][name]["quadrature_max_delta"] = float(
                        np.max(abs(np.subtract(fine, levels))))
                levels.extend(float(np.mean(quantities[k][use]**2))
                              for k in ("target", "deployed", "direct"))
                row["bands"][name].update(
                    mean_depth=float(abs(self.s[use]-edge).mean()),
                    linear=float(abs(tangent[use]).mean()),
                    nonlinear_mae=float(abs(tangent[use]-jump[use]).mean()),
                    energy=levels, increments=np.diff(levels).tolist())


def vector(row):
    out = {name+"_"+k: row["bands"][name][k] for name in (*ZONES, "shell")
           for k in ("target", "direct", "reach", "fit")}
    out.update({"darcy_"+k: row["direct"][k] for k in ("E", "J", "L", "trace_half", "skew")})
    return out


def run(tmp):
    study = Study(tmp)
    history = json.loads((DATA/"port_mfdco_results.json").read_text(encoding="utf8"))
    fine = json.loads((DATA/"port_mfdco_refinement.json").read_text(encoding="utf8"))
    if history["V6"] != REV:
        raise ValueError("Unexpected revision")
    out = dict(v6_revision=REV, device=DEV, parameters=PARAMS,
               zones={k: int(m.sum()) for k, m in study.zones.items()},
               catalogue_rows=len(study.direct), archived={}, controls={})
    endpoints = []
    with np.load(DATA/"port_mfdco_layouts.npz") as layouts, np.load(DATA/"port_mfdco_fields.npz") as fields:
        for arm in ARMS:
            report = history["cases"][arm]
            val = report["validation"]
            pick = val["selected"]["port6"]
            rows = []
            for i, entry in enumerate(report["search"]["rows"]):
                frozen = dict(key=entry["key"], idx=layouts[arm][i], D=fields[arm+"_D"][i])
                row = study.evaluate(np.array(entry["x"]), frozen, i == pick)
                row.update(index=i, seed=entry["seed"], role=entry["role"], M20=val["M20"][i])
                if i == pick:
                    if fine[arm]["key"] != row["key"]:
                        raise ValueError("M30 selection differs")
                    row.update(M25=val["M25"][str(i)], M30=fine[arm]["M30"])
                    endpoints.append(row)
                rows.append(row)
            out["archived"][arm] = dict(selected=pick, rows=rows)
            print(arm, "verified", len(rows), flush=True)
    for arm, row in zip(ARMS, endpoints, strict=True):
        controls = {}
        for name, entries in (("nominal_eta", [3]), ("zero_twist", [4]), ("nominal", [3, 4])):
            x = np.array(row["x"])
            x[entries] = np.array([0., 0., 0., np.exp(-1.), 0., 0.])[entries]
            controls[name] = study.evaluate(x)
        out["controls"][arm] = controls
    free, matched = [np.asarray(row["x"]) for row in endpoints]
    experiments, valid = {}, {}
    for code in range(64):
        x = np.where((code >> np.arange(6)) & 1, matched, free)
        row = endpoints[code//63] if code in (0, 63) else study.evaluate(x)
        entry = dict(x=x.tolist(), lower_bound=row["lower_bound"], sample_min=row["sample_min"])
        if "key" in row:
            v = vector(row)
            entry.update(key=row["key"], metrics=v)
            valid[code] = np.asarray(list(v.values()))
        experiments[str(code)] = entry
    out.update(exchanges=experiments, columns=list(vector(endpoints[0])),
               separate=paths(valid, [1, 2, 4, 8, 16, 32]), grouped=paths(valid, [3, 4, 8, 16, 32]))
    return out


def posthoc(work, background=None):
    """Isolated check of code 60 only, never a candidate for budgeted ranking."""
    bind(work)
    meshes = (20, 25, 30)
    if background is not None:
        if background == work:
            raise ValueError("Use a separate working directory")
        manifest = "mac_manifest.json"
        if json.loads((background/manifest).read_text()) != json.loads((work/manifest).read_text()):
            raise ValueError("Different MAC manifest")
        for m in meshes:
            dst, src = (cache_path(path, m, "background") for path in (work, background))
            if not dst.exists():
                shutil.copyfile(src, dst)
            if src.read_bytes() != dst.read_bytes():
                raise ValueError("Background copy differs")
    study = Study(work)
    micro, _, cap = archived_workflow(work)
    data = json.loads((DATA/"band_diagnosis_results.json").read_text())
    case = data["exchanges"]["60"]
    parents = [data["archived"][name] for name in ARMS]
    xf, xm = [g["rows"][g["selected"]]["x"] for g in parents]
    x = np.array(xf[:2]+xm[2:])
    np.testing.assert_array_equal(x, case["x"])
    design = proposed(cap, DEV, x, study.db)
    idx = identify(design, study.db, study.lookup)
    sid, params = design["unit_shape_id"], design["unit_params"]
    if geometry_id(sid, params) != case["key"]:
        raise ValueError("Changed centre-matched layout")
    audit = gap_checker(study.db, micro, study.sh)(idx)
    cert = certificate(DEV, x)
    if audit["min_gap_um"] <= 0 or cert["lower_bound"] <= GATE:
        raise ValueError("Invalid post hoc geometry")
    print("code 60", case["key"], "clearance", audit, flush=True)
    metrics = dict(code=60, device=DEV, post_hoc=True, v6_commit=REV, key=case["key"],
                   x=x.tolist(), clearance=audit, thickness=float(design["h_eff_min_um"]),
                   repaired=int(design["n_clearance_repaired_cells"]), certificate=cert,
                   observations={})
    fields = dict(sid=sid, params=params, idx=idx)
    for m in meshes:
        bg = reference(work, m)
        start = perf_counter()
        field, met = mac_observation(work, DEV, sid, params, m)
        if not max(float(bg["rel_res"]), met["res"]) < 1.e-8:
            raise ArithmeticError("Stokes residual too large")
        metrics["observations"][f"M{m}"] = dict(**met, bg_res=float(bg["rel_res"]))
        fields[f"M{m}"] = field
        dump(work/"code60_metrics.json", metrics)
        print(m, met["E"], met["J"], met["L"], "sec", perf_counter()-start, flush=True)
    np.savez_compressed(DATA/"band_diagnosis_60.npz", **fields)
    dump(DATA/"band_diagnosis_60.json", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--posthoc", type=Path, help="separate workspace for the code 60 check")
    parser.add_argument("--background", type=Path, help="optional read-only matching MAC workspace")
    args = parser.parse_args()
    if args.posthoc:
        posthoc(args.posthoc.resolve(), args.background.resolve() if args.background else None)
    elif args.background:
        parser.error("--background requires --posthoc")
    else:
        with TemporaryDirectory() as folder:
            dump(DATA/"band_diagnosis_results.json", run(Path(folder)))
