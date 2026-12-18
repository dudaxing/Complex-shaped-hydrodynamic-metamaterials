"""Evaluate fixed-lattice predictors against frozen archives and direct PDE solutions.

Run from the repository root with python -m verification.study_lattice_coupling.
The V6 data are read from a pinned Git object, without switching branches.
"""
import io
import json
from pathlib import Path
import subprocess
import numpy as np

from .lattice_coupling import angular_interpolant, coordinates, distance, matrices, predict, permeability

DATA = Path(__file__).resolve().parent / 'data'
REV = "38a13bf75838086cfc32d3edddf1dfb49212e1e2"
TAGS = ["3d", "ellipse_dense", "s2_capsule_dense", "s3_superellipse_dense",
        "s4_fish_dense", "gielis_active9d", "hex_d6"]
NAMES = ["rectangle", "ellipse", "capsule", "superellipse", "fish", "gielis"]
METHODS = ["rigid", "two", "linear", "three"]


def archive(tag):
    grid = "36" if tag == "hex_d6" else "40"
    filename = f"stokes_full_tensor_{tag}_N{grid}.npz"
    if tag == "3d":
        source = DATA / filename
    else:
        try:
            raw = subprocess.check_output(
                ["git", "show", f"{REV}:verification/data/{filename}"], cwd=DATA
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(
                f"V6 catalog archive '{filename}' at Git commit {REV[:7]} is not available locally. "
                "Run 'git fetch origin v6-tomas-supershapes' to enable raw catalog recomputation."
            ) from exc
        source = io.BytesIO(raw)
    with np.load(source, allow_pickle=False) as f:
        return {k: f[k] for k in ("Kxx", "Kxy", "Kyy", "params", "w", "h", "theta",
                                 "shape_id", "g_per_um", "h_eff_um", "max_box") if k in f}


def cohort(d, sid, n):
    """Complete angle panels inside one fundamental sector only."""
    if sid == 0:
        w, h, t = (d[k] for k in ("w", "h", "theta"))
        p = np.column_stack((w, h, t))
        c, s = np.cos(t), np.sin(t)
        box = np.maximum(w*abs(c)+h*abs(s), w*abs(s)+h*abs(c))
        gap = np.minimum.reduce([
            np.hypot(np.maximum(0, abs(i*c+j*s)-w), np.maximum(0, abs(-i*s+j*c)-h))
            for i, j in ((1, 0), (0, 1), (1, 1), (1, -1))])
        ok = (h >= .1-1e-9) & (box <= .95+1e-9) & (gap >= .1-1e-9)
    else:
        p = d["params"]
        ok = d["shape_id"] == sid
        if n == 4:
            ok &= ((d["h_eff_um"] >= 8-1e-6) & (d["g_per_um"] >= 8-1e-6)
                   & (d["max_box"] <= .950001))
    ok &= p[:, 0] > p[:, 1]+1e-9
    step = 2.5 if n == 6 and sid == 2 else 5.
    angles = np.arange(0., 180/n+.01, step)
    degrees = np.degrees(p[:, 2])
    groups = {}
    for i in np.flatnonzero(ok & (degrees >= -1e-7) & (degrees <= 180/n+1e-7)):
        j = round(degrees[i]/step)
        if abs(degrees[i]-j*step) < 1.e-7:
            key = tuple(np.delete(p[i], 2))
            groups.setdefault(key, {}).setdefault(j, i)
    complete = [key for key, g in groups.items() if len(g) == len(angles)]
    idx = np.array([[groups[key][j] for j in range(len(angles))] for key in complete])
    k = matrices(*(d[name][idx] for name in ("Kxx", "Kxy", "Kyy")))
    return angles, k, np.array(complete)


def scores(d):
    return dict(mean=float(d.mean()), median=float(np.median(d)), p95=float(np.percentile(d, 95)),
                worst=float(d.max()), above_012=int((d > .12).sum()))


def higher_order(angles, k, n, anchor_idx):
    """Same queries for the original 3-point method and a nested 5-point panel."""
    train = np.asarray(anchor_idx)
    ix = np.delete(np.arange(len(angles)), train)
    theta = np.radians(angles[ix])
    ref = k[:, ix]
    pred = predict(k[:, train[::2]], theta, n, np.radians(angles[train[2]]))
    pred["five"] = angular_interpolant(k[:, train], np.radians(angles[train]), theta, n)
    return {name: distance(val, ref) for name, val in pred.items()}


def compare(angles, k, n, middle):
    test = ~np.isin(angles, [0., middle, 180/n])
    assert test.sum() == len(angles)-3
    ref = k[:, test]
    pred = predict(k[:, ~test], np.radians(angles[test]), n, np.radians(middle))
    err = {key: distance(v, ref) for key, v in pred.items()}
    z = coordinates(k[:, -1], np.pi/n)
    mirror = permeability(z*np.array([1., 1., -1.]), np.pi/n)
    results = dict(groups=len(ref), tests=int(np.prod(ref.shape[:2])),
                   calibration_deg=angles[~test].tolist(), test_deg=angles[test].tolist(),
                   mirror_distance=scores(distance(k[:, -1], mirror)),
                   errors={key: scores(x) for key, x in err.items()},
                   three_beats_linear=int((err["three"] < err["linear"]).sum()))
    return results, err, ref, pred


def nearest_study(actual, predictions):
    """Only the held-out rectangle orientations; no inferred rotated labels."""
    from reproduction.geometry import N_UNITS, device_region_masks, unit_centroids_mm
    from reproduction.transforms import permeability_tensor_field
    x, y = unit_centroids_mm(N_UNITS)
    devices = ("circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot")
    def full_log(k):
        m, u, v = np.moveaxis(coordinates(k.reshape(-1, 2, 2)), -1, 0)
        r = np.hypot(u, v)
        fac = np.divide(np.sinh(r), r, out=np.ones_like(r), where=r > 0)
        return m, np.cosh(r), u*fac, v*fac

    def expand(k):
        # Apply orthogonal covariance equally to the reference and all predictors.
        z = coordinates(k)
        return np.stack([permeability(z*[1, sig, sig*mirror])
                         for sig in (-1, 1) for mirror in (-1, 1)])

    libraries = {name: full_log(expand(k)) for name, k in dict(oracle=actual, **predictions).items()}
    def distances(chunk, lib):
        m, a, b, c = (x[:, None] for x in chunk)
        u, A, B, C = lib
        h = np.arccosh(np.maximum(1., a*A-b*B-c*C))
        return np.sqrt(2*((m-u)**2+h*h))
    rows = {}
    for key in devices:
        shell = device_region_masks(x, y, key)[1]
        target = matrices(*(a[shell] for a in permeability_tensor_field(
            x, y, key, mode="inferred_exponential")))
        acc = {k: [] for k in libraries}
        for i in range(0, len(target), 64):
            chunk = full_log(target[i:i+64])
            truth = distances(chunk, libraries["oracle"])
            for name, lib in libraries.items():
                ix = np.argmin(truth if name == "oracle" else distances(chunk, lib), axis=1)
                acc[name].extend(truth[np.arange(len(ix)), ix])
        rows[key] = acc
    rows["pooled"] = {name: sum((row[name] for row in rows.values()), []) for name in libraries}
    return {k: {name: scores(np.array(v)) for name, v in sub.items()} for k, sub in rows.items()}


def database_study():
    out = {}
    extra = []
    failures = []
    all_errors = {name: [] for name in METHODS}
    for sid, tag in enumerate(TAGS[:6]):
        deg, k, shapes = cohort(archive(tag), sid, 4)
        metrics, err, ref, pred = compare(deg, k, 4, 20.)
        out["D4_"+NAMES[sid]] = metrics
        if sid == 0:
            out["rectangle_lookup"] = nearest_study(ref, pred)
        mask = np.ones(len(shapes), dtype=bool)
        if sid == 5:
            # Retain only the distinct dogbone template; others reproduce
            # ellipse/superellipse geometries. Parameters: w,h,a,b,m,n1,n2,n3.
            mask = np.all(np.isclose(shapes[:, 2:], [1., 1., 4., .7, 1.4, 1.4]), axis=1)
            assert mask.sum() == 45
            out["D4_gielis_subset"] = compare(deg, k[mask], 4, 20.)[0]
        extra.append(higher_order(deg, k[mask], 4, [0, 2, 4, 7, 9]))
        failures.append(np.stack([err["rigid"][mask], distance(pred["rigid"][mask], pred["two"][mask]),
                                  distance(pred["rigid"][mask], pred["three"][mask])]))
        for name in METHODS:
            all_errors[name].append(err[name][mask])
    err = {name: np.concatenate(xs) for name, xs in all_errors.items()}
    out["D4_pooled"] = dict(groups=len(err["rigid"]), tests=err["rigid"].size,
                            errors={name: scores(d) for name, d in err.items()},
                            by_angle={name: d.mean(axis=0).tolist() for name, d in err.items()})
    out["D4_five_comparison"] = {
        name: scores(np.concatenate([d[name] for d in extra])) for name in extra[0]}
    actual, two, three = np.concatenate(failures, axis=1)
    out["failure_diagnosis"] = {}
    for name, dhat in [("two", two), ("three", three)]:
        out["failure_diagnosis"][name] = {}
        for tol in [.08, .12, .20]:
            bad, flag = actual > tol, dhat > tol
            out["failure_diagnosis"][name][str(tol)] = dict(
                tp=int((bad & flag).sum()), fn=int((bad & ~flag).sum()),
                fp=int((~bad & flag).sum()), tn=int((~bad & ~flag).sum()),
                sensitivity=float(flag[bad].mean()), specificity=float((~flag[~bad]).mean()))
    hexdb = archive(TAGS[-1])
    for sid in (2, 3):
        deg, k, _ = cohort(hexdb, sid, 6)
        out["D6_"+NAMES[sid]] = compare(deg, k, 6, 15.)[0]
    return out


def tensor(rows):
    return matrices(*[np.array([r[k] for r in rows]) for k in ("Kxx", "Kxy", "Kyy")])


def direct_study():
    grid = json.loads((DATA/"lattice_stokes_holdout_results.json").read_text(encoding="utf-8"))
    fem = json.loads((DATA/"lattice_fem_results.json").read_text(encoding="utf-8"))["rows"]
    rows = grid["rows"]
    mac = {}
    for case, res in sorted(set((r["case"], r["N"]) for r in rows)):
        sub = [r for r in rows if r["case"] == case and r["N"] == res and r["split"] != "symmetry"]
        sub.sort(key=lambda r: r["angle_deg"])
        a = np.array([r["angle_deg"] for r in sub])
        k = tensor(sub)
        comp = compare(a, k[None], 4, 22.5)[0]
        more = higher_order(a, k[None], 4, [0, 2, 4, 6, 8])
        mac[f"{case}_{res}"] = dict(stats=comp["errors"],
                                    nested={key: scores(x) for key, x in more.items()}, eig=np.linalg.eigvalsh(k).tolist(),
                                    max_rigid=float(distance(k, permeability(
                                        coordinates(k[0]), np.radians(a))).max()))
    ellipses = {}
    for n in (4, 6):
        for phi in (.05, .30):
            previous = None
            for level in (8, 16, 24):
                sub = [r for r in fem if r["n"] == n and r["fraction"] == phi
                       and r["level"] == level and r["s"] > .3]
                sub.sort(key=lambda r: r["phase"])
                k = tensor(sub)
                ang = np.array([r["phase"] for r in sub])*180/n
                comp = compare(ang, k[None], n, 90/n)[0]
                eig = np.linalg.eigvalsh(k)
                metric = dict(stats=comp["errors"], eig=eig.tolist(),
                              ratio_ends=(eig[[0, -1], 1]/eig[[0, -1], 0]).tolist())
                if previous is not None:
                    metric["mesh_change"] = scores(distance(k, previous))
                previous = k
                if n == 4 and level == 24:
                    match = [r for r in rows if r["shape"] == "ellipse" and r["N"] == 240
                             and abs(r["solid_fraction"]-phi) < 1e-8 and r["split"] != "symmetry"]
                    match.sort(key=lambda r: r["angle_deg"])
                    assert np.allclose(ang, [r["angle_deg"] for r in match])
                    metric["vs_cutcell"] = scores(distance(k, tensor(match)))
                ellipses[f"{n}_{phi}_{level}"] = metric
    diag = dict(n_fem=len(fem), n_cutcell=len(rows),
                fem_max_residual=max(r["residual"] for r in fem),
                fem_max_reciprocity=max(r["reciprocity"] for r in fem),
                cutcell_max_residual=max(r["rel_res"] for r in rows),
                cutcell_max_covariance=max(max(r["reflection"], r["quarter_turn"])
                                           for r in grid["covariance_rel_frobenius"]))
    series = scaling(fem)
    return dict(mac=mac, ellipses=ellipses, scaling=series, diagnostics=diag,
                transfer=transfer(series, fem))


def transfer(scaling_rows, fem):
    """Predict the mismatch at NEW aspect ratios using two s=.04 orientations."""
    out = {}
    for n in (4, 6):
        for phi in (.15, .30):
            group = f"{n}_{phi}_24"
            beta = scaling_rows[group]["curves"]["beta_est"][2]
            cases = {}
            cases_s = [.01, .02, .08, .16]
            if phi == .30:
                cases_s.append(np.log(2)/2)
            for s in cases_s:
                sub = [r for r in fem if r["n"] == n and r["level"] == 24 and
                       r["fraction"] == phi and abs(r["s"]-s) < 1e-10]
                sub.sort(key=lambda r: r["phase"])
                theta = np.array([r["phase"] for r in sub])*np.pi/n
                k = tensor(sub)
                truth = distance(k, permeability(coordinates(k[0]), theta))
                estimated = 2*np.sqrt(2)*abs(beta)*s**(n//2-1)*np.abs(np.sin(n*theta/2))
                cases[f"{s:.5f}"] = dict(actual_peak=float(truth.max()),
                    predicted_peak=float(estimated.max()),
                    relative_L2=float(np.linalg.norm(truth-estimated)/np.linalg.norm(truth)))
            out[group] = cases
    return out


def scaling(fem):
    info = {}
    for n in (4, 6):
        for phi in (.15, .30):
            for level in (8, 16, 24):
                sub = [r for r in fem if r["n"] == n and r["fraction"] == phi
                       and r["level"] == level and 0 < r["s"] < .3]
                a = np.array([.01, .02, .04, .08, .16])
                k = tensor(sorted(sub, key=lambda r: (r["s"], r["phase"]))).reshape(-1, 4, 2, 2)
                t = np.array([0., .35, .5, 1.])*np.pi/n
                z = coordinates(k, t)
                # Common test angle 0.35*pi/n, held out even for the three-angle predictor.
                est = predict(k[:, [0, 2, 3]], t[1:2], n)
                curves = {name: distance(y[:, 0], k[:, 1]) for name, y in est.items()}
                curves["trace"] = abs(z[:, 0, 0]-z[:, -1, 0])
                curves["dev"] = abs(z[:, 0, 1]-z[:, -1, 1])
                curves["beta_est"] = .5*(z[:, 0, 1]-z[:, -1, 1])/a**(n//2-1)
                slopes = {name: float(np.polyfit(np.log(a[:4]), np.log(y[:4]), 1)[0])
                          for name, y in curves.items() if name != "beta_est"}
                info[f"{n}_{phi}_{level}"] = dict(s=a.tolist(), slopes=slopes,
                                                    curves={name: y.tolist() for name, y in curves.items()})
    return info


def main():
    out = dict(v6_commit=REV, direct=direct_study(), archives=database_study())
    p = DATA / "lattice_coupling_results.json"
    p.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("Wrote", p)


if __name__ == "__main__":
    main()
