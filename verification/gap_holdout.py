"""Conditional out-of-grid tests using only the 5202573 concentrator records.

All observations have the original lateral geometry. The fab response at a target
grid is scored only after prediction and is never part of its own secant update.
"""
import argparse
import csv
import hashlib
import io
from itertools import combinations
import math

import numpy as np

from .conc_batch import label
from .conc_inputs import DATA, KEYS
from .conc_study import field, scenario
from .gap_model import DEPTH, DEVICES, feature, metrics, secant

SOURCE = "5202573efc69dbefd57355611ce2ecccd0cc03b8"
PINS = {
    "fields.npz": "bb71467e06c769ae57b027d732dafed044ea0a338a31a010b3c9b1cbdb3965da",
    "ledger.csv": "7f75001762f2f99bef23693fa964fa3d0b8425bb664b07c49162e78da56b6b46",
    "points.csv": "36f59b567e5f7874662981a16139821b1c227c1126b2e86fb984dbe7828eb92d",
}
GRIDS = {"N": (8, 10, 12, 16, 20, 30), "S": (8, 10, 12, 16), "R": (8, 10, 12, 16)}
LAYOUT = ("closure", "paired", "identity30", "scale30", "secant30",
          "identityM", "scaleM", "secantM")
MID = ("closure", "increment", "power1", "power2", "power3")
SCORES = ("G", "F", "b", "E", "J", "L", "D")
COLUMNS = ("Cxx", "Cxy", "Cyx", "Cyy")


def check(ok, name):
    if not ok:
        raise ValueError(f"Concentrator holdout: {name}")


def old(name):
    raw = (DATA / "conc3d" / name).read_bytes()
    if name.endswith(".csv"):
        raw = raw.replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest() == PINS[name], f"changed {name}")
    if name.endswith(".csv"):
        return list(csv.DictReader(io.StringIO(raw.decode())))
    return np.load(io.BytesIO(raw), allow_pickle=False)


def source():
    """Rebuild C and the full exterior Gram, then check against the old point table."""
    ledger = {r["label"]: r for r in old("ledger.csv")}
    points = {(r["device"], r["variant"], int(r["mesh"]), int(r["level"]), r["scenario"]): r
              for r in old("points.csv")}
    rows = {}
    with old("fields.npz") as bank:
        for s, grids in {**GRIDS, "s": (10,), "r": (10,)}.items():
            t, g = DEPTH[s]
            for m in grids:
                for z in (0, 1):
                    def read(d, v):
                        cost = ledger[label(d, v, m, t, g if z else 0, z)]
                        check(cost["key"] == KEYS[d, v], (d, v, m, s))
                        return field(bank, d, v, m, z, t, g)
                    blank = read("uniform", "bg")
                    for d in DEVICES:
                        for v in ("cad", "fab"):
                            w = feature(d, read(d, v), blank)
                            r = points[d, v, m, z, scenario(t, g)]
                            check(r["key"] == KEYS[d, v], (d, v))
                            compare = dict(zip(COLUMNS, w[3:], strict=True), **metrics(w, d))
                            for k, val in compare.items():
                                ref = float(r["gain" if k == "G" else k])
                                check(abs(val-ref) < 2e-11, (r["scenario"], k, ref, val))
                            rows[d, m, s, z, v] = w
    return rows


def transfer(d, xc, xf, yc, y0, method, donor=None):
    """Transport one nominal feature increment with optional coarser secants."""
    out = yc.copy()
    gs, g0 = metrics(yc, d), metrics(y0, d)
    for block, scale in ((slice(3), (gs["E"]/g0["E"])**2),
                         (slice(3, 7), (gs["G"]-1)/(g0["G"]-1))):
        if method == "secant":
            dx, dy = donor
            op = secant(dx[block], dy[block], scale)
        else:
            check(method in ("identity", "scale"), method)
            op = np.eye(len(yc[block])) * (1. if method == "identity" else scale)
        out[block] += op @ (xf[block]-xc[block])
    return out


def predict(rows, d, m, target, s, method):
    """Never query target-grid fab 3D, even in the nominal part of a drop."""
    check(method in LAYOUT and m in GRIDS[s] and target in GRIDS[s] and m < target, (m, target, s))

    def read(grid, state, z, v):
        check(not (z == 1 and grid >= target and v == "fab"), "target leakage")
        return rows[d, grid, state, z, v]

    def diff(grid, state, z):
        return read(grid, state, z, "fab") - read(grid, state, z, "cad")

    if method == "closure":
        return read(target, s, 0, "fab")
    yc = read(target, s, 1, "cad")
    if method == "paired":
        return yc + diff(target, s, 0)
    fixed = method.endswith("30")
    base = 30 if fixed else target
    donor = None
    if method.startswith("secant"):
        donor = diff(30 if fixed else m, "N", 0), diff(m, s, 1)
    return transfer(d, read(base, "N", 0, "cad"), read(base, "N", 0, "fab"),
                    yc, read(target, "N", 1, "cad"), method.rstrip("M30"), donor)


def interpolate(rows, d, v, state, method):
    """Interpolate mid-gap from same-layout endpoints without observing the midpoint."""
    check(state in ("s", "r") and method in MID, state)
    if method == "closure":
        return rows[d, 10, state, 0, v]
    base = rows[d, 10, "N", 1, v]
    if method == "increment":
        return base + (rows[d, 10, state, 0, v]-rows[d, 10, "N", 0, v])
    p = int(method[-1])
    return base + .5**p * (rows[d, 10, state.upper(), 1, v]-base)


def observe(d, w, nominal):
    vals = metrics(w, d)
    vals["D"] = metrics(nominal, d)["G"]-vals["G"]
    vals.update(zip(COLUMNS, w[3:], strict=True))
    return {k: float(val) for k, val in vals.items()}


def profile(d, w, base, actual, nominal):
    values = observe(d, w, base)
    truth = observe(d, actual, nominal)
    err = {k: values[k]-truth[k] for k in values}
    mat = np.array([err[k] for k in COLUMNS]).reshape(2, 2)
    ev = .5*(w[0]+w[2]-np.hypot(w[0]-w[2], 2*w[1]))
    return dict(C_spectral_error=float(np.linalg.norm(mat, 2)), gram_min=float(ev),
                **{f"pred_{k}": v for k, v in values.items()},
                **{f"true_{k}": v for k, v in truth.items()},
                **{f"err_{k}": v for k, v in err.items()})


def layout_rows(rows):
    for d in DEVICES:
        for s, grids in GRIDS.items():
            for m, target in combinations(grids, 2):
                nearest = grids.index(m)+1 == grids.index(target)
                for method in LAYOUT:
                    trial = predict(rows, d, m, target, s, method)
                    base = predict(rows, d, m, target, "N", method)
                    # The hidden responses are accessed only after both predictions.
                    q = profile(d, trial, base, rows[d, target, s, 1, "fab"], rows[d, target, "N", 1, "fab"])
                    ref = [observe(d, rows[d, target, s, z, "cad"], rows[d, target, "N", z, "cad"])
                           for z in (0 if method == "closure" else 1, 1)]
                    for k in SCORES:
                        q["delta_pred_"+k] = q["pred_"+k] - ref[0][k]
                        q["delta_true_"+k] = q["true_"+k] - ref[1][k]
                    yield dict(device=d, donor=m, mesh=target, state=s, method=method,
                               nearest=int(nearest), **q)


def projection_rows(rows):
    """Post hoc decomposition of the secantM errors. Not used to select any predictor."""
    for d in DEVICES:
        for s, grids in GRIDS.items():
            for m, target in combinations(grids, 2):
                predicted = predict(rows, d, m, target, s, "secantM")
                yc, y0 = (metrics(rows[d, target, state, 1, "cad"], d) for state in (s, "N"))
                for name, block, scale in (("gram", slice(3), (yc["E"]/y0["E"])**2),
                                           ("core", slice(3, 7), (yc["G"]-1)/(y0["G"]-1))):
                    def diff(grid, state, z):
                        return (rows[d, grid, state, z, "fab"]-rows[d, grid, state, z, "cad"])[block]
                    dx, x = diff(m, "N", 0), diff(target, "N", 0)
                    dy, y = diff(m, s, 1), diff(target, s, 1)
                    proj = float((dx@x)/(dx@dx))
                    cosine = float(dx@x / (np.linalg.norm(dx)*np.linalg.norm(x)))
                    err = scale*x-y + proj*(dy-scale*dx)
                    actual = (predicted-rows[d, target, s, 1, "fab"])[block]
                    np.testing.assert_allclose(err, actual, rtol=0, atol=2e-14)
                    yield dict(device=d, mesh=target, donor=m, state=s, block=name,
                               nearest=int(grids.index(m)+1 == grids.index(target)), scale=float(scale),
                               projection=proj, cosine=cosine, secant30=float(np.linalg.norm(dy-y)),
                               scaleM=float(np.linalg.norm(scale*x-y)), secantM=float(np.linalg.norm(err)))


def midpoint_rows(rows):
    for d in DEVICES:
        for state in ("s", "r"):
            for v in ("cad", "fab"):
                for method in MID:
                    trial = interpolate(rows, d, v, state, method)
                    base = rows[d, 10, "N", int(method != "closure"), v]
                    q = profile(d, trial, base, rows[d, 10, state, 1, v], rows[d, 10, "N", 1, v])
                    yield dict(device=d, variant=v, mesh=10, state=state, method=method, **q)


def summarize(name, rows, methods):
    for method in methods:
        cases = [r for r in rows if r["method"] == method]
        gaps = [r for r in cases if r["state"] != "N"]
        values = dict(scope=name, method=method, n=len(cases), gap_n=len(gaps),
                      indefinite=sum(r["gram_min"] < -1.e-12 for r in cases))
        for k in ("C", *SCORES):
            selected = gaps if k == "D" else cases
            errors = [r["C_spectral_error"] if k == "C" else abs(r["err_"+k]) for r in selected]
            values["mae_"+k] = math.fsum(errors)/len(errors)
            values["max_"+k] = max(errors)
            if k != "C":
                values["wrong_"+k] = "" if name == "mid" else sum(
                    r["delta_pred_"+k]*r["delta_true_"+k] <= 0 for r in selected)
        yield values


def tables():
    source_rows = source()
    layout = list(layout_rows(source_rows))
    mid = list(midpoint_rows(source_rows))
    used = [r for r in layout if r["nearest"]]
    summary = [*summarize("nearest", used, LAYOUT), *summarize("all", layout, LAYOUT),
               *summarize("mid", mid, MID)]
    return dict(layout=layout, mid=mid, projection=list(projection_rows(source_rows)), summary=summary)


def run(write=False):
    out = DATA / "gap2"
    if write:
        out.mkdir(exist_ok=True)
    for table, rows in tables().items():
        dest = out / f"holdout_{table}.csv"
        if write:
            with dest.open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        else:
            with dest.open(encoding="utf8") as f:
                for got, ref in zip(rows, csv.DictReader(f), strict=True):
                    check(list(got) == list(ref), dest)
                    for k, v in got.items():
                        if isinstance(v, float):
                            check(math.isclose(v, float(ref[k]), abs_tol=1e-11, rel_tol=1e-9), (k, v))
                        else:
                            check(str(v) == ref[k], (k, v))
        print(dest.name, len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
