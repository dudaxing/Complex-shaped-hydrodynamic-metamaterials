"""Fixed-lid gain floors at zero and 5 micrometre growth, from archived MAC means."""
from fractions import Fraction as Rat
from math import comb, exp, sqrt
from pathlib import Path
import argparse

import numpy as np
from .fab_panel import DATA, read
from .tol_response import write_table
from .guard_growth import admissible

DEV = "comp_conc"
MESHES = (30, 40)
ARMS = ("fab", "joint", "guard", "balance")
WALL = ("nominal", "plus5")
TARGET = exp(.5)


def coefficients():
    """The first eight rows store global and core means, in device/control order."""
    bank = {}
    for name in ("comp", "switch"):
        with np.load(DATA/f"balance_{name}_qr.npz", allow_pickle=False) as archive:
            checks = read(DATA/f"balance_{name}_checks.csv")
            for row in checks:
                if int(row["gap_um"]) != 0:
                    continue
                tag = row["arm"], int(row["mesh"]), row["wall"]
                arr = archive["_".join(map(str, tag))]
                if tag in bank or arr.shape != (14, 6) or not np.isfinite(arr).all():
                    raise ValueError("Bad historical moments")
                bank[tag] = arr[:8, :2].copy().reshape(4, 2, 2)
    if set(bank) != {(a, m, s) for a in ARMS for m in MESHES for s in WALL}:
        raise ValueError("Incomplete historical bank")
    for (a, m, s), x in bank.items():
        if not np.array_equal(x[2:], bank["fab", m, s][2:]):
            raise ValueError("Process background mismatch")
    return bank


def multiply(x, y):
    out = [Rat(0)]*(len(x)+len(y)-1)
    for i, a in enumerate(x):
        for j, b in enumerate(y):
            out[i+j] += a*b
    return out


def minus(x, y):
    return [a-b for a, b in zip(x, y, strict=True)]


def derivative(x):
    return [i*a for i, a in enumerate(x) if i]


def bernstein(x):
    d = len(x)-1
    return [sum(x[i]*Rat(comb(j, i), comb(d, i)) for i in range(j+1)) for j in range(d+1)]


def determinant(A, D):
    a, b, c, d = zip(A, D, strict=True)
    return minus(multiply(a, d), multiply(b, c))


def area_polys(K, A):
    k, a = [[Rat(float(z)) for z in x.flat] for x in (K, A)]
    I = (1, 0, 0, 1)
    num = determinant(a, [(Rat(e, 3)-y-x)/1000 for e, y, x in zip(I, k, a, strict=True)])
    den = determinant(I, [-3*x/1000 for x in k])
    if min(*bernstein(num), *bernstein(den)) <= 0:
        raise ArithmeticError("Positivity was not established")
    return num, den


def proof(arr):
    a, b = area_polys(*arr[:2])
    c, d = area_polys(*arr[2:])
    p, q = multiply(a, d), multiply(c, b)
    v = minus(multiply(derivative(p), q), multiply(p, derivative(q)))
    if v[-1] != 0:
        raise ArithmeticError("Degree cancellation failed")
    beta = bernstein(v[:-1])
    if max(beta) >= 0:
        raise ArithmeticError("Monotonicity was not established")
    return p, q, beta


def at(x, t):
    y = 0
    for a in reversed(x):
        y = y*t+a
    return y


def gain(p, q, t):
    return sqrt(float(at(p, t)/at(q, t)))


def verify_gain(summary):
    """Certify decreasing determinant gain for a fixed 1600 um lid and [0,160] um gap.

    Pass a balance_comp.compact response at one layout, grid and wall offset.
    An ArithmeticError means that this sufficient coefficient test did not pass.
    Only the sign checks use exact rationals. Returned diagnostics are floats.
    """
    arr = np.asarray(summary)
    if (arr.shape != (14, 6) or not np.issubdtype(arr.dtype, np.floating)
            or arr.itemsize > 8 or not np.isfinite(arr).all() or np.any(arr[:8, 2:] != 0)):
        raise ValueError("Expected a finite (14, 6) compressed fixed-lid response")
    p, q, beta = proof(arr[:8, :2].reshape(4, 2, 2))
    return dict(g0=gain(p, q, 0), g160=gain(p, q, 1), beta_max=float(max(beta)),
                beta_min=float(min(beta)))


def log_deriv(p, q, t):
    return .5*float(at(derivative(p), t)/at(p, t)-at(derivative(q), t)/at(q, t))


def max_gap(p, q, floor):
    """Bracket the largest gap in [0,160] respecting a positive lower gain bound."""
    if not 0 < floor < np.inf:
        raise ValueError("Invalid gain floor")
    def safe(h):
        t = (h/160)**3
        return at(p, t) >= Rat(float(floor))**2*at(q, t)
    lo, hi = Rat(0), Rat(160)
    if not safe(lo):
        return None
    if safe(hi):
        return 160., 160.
    for _ in range(36):
        h = (lo+hi)/2
        if safe(h):
            lo = h
        else:
            hi = h
    return float(lo), float(hi)


def catalogue():
    """Historical census. Only the principal eleven have the full previous acceptance flags."""
    bank = {}
    main = {r["tag"]: r for r in read(DATA/"balance_front.csv") if r["device"] == DEV}
    if len(main) != 11:
        raise ValueError("Missing comparison layouts")
    for source in ("balance_direct", "joint_direct", "fab_panel"):
        for r in read(DATA/f"{source}.csv"):
            if r["device"] != DEV or r["scenario"] not in ("nominal", "short160", "plus5"):
                continue
            tag = r.get("tag", r.get("variant"))
            key = r["key"]
            m = int(r["mesh"])
            item = bank.setdefault((key, m), dict(key=key, mesh=m, source=source, tag=tag))
            for name in ("gain", "L"):
                k = r["scenario"]+"_"+name
                if abs(item.setdefault(k, float(r[name]))-float(r[name])) > 1.e-9:
                    raise ValueError("Historical values disagree")
    for row in bank.values():
        row["bias"] = row["nominal_gain"]-TARGET
        row["drift"] = row["short160_gain"]-row["nominal_gain"]
        row["F_short"] = abs(row["short160_gain"]-TARGET)
        row["F_plus"] = abs(row["plus5_gain"]-TARGET)
        tag = row["tag"]
        row["previous_feasible"] = int(main[tag]["feasible"]) if row["source"] == "balance_direct" else ""
    return list(bank.values())


def summary(bank):
    cert = []
    for (arm, m, wall), arr in bank.items():
        p, q, beta = proof(arr)
        n, s = gain(p, q, 0), gain(p, q, 1)
        d, e = [log_deriv(p, q, t)*gain(p, q, t) for t in (0, 1)]
        da, db = [log_deriv(*area_polys(*arr[k:k+2]), 0) for k in (0, 2)]
        cert.append(dict(arm=arm, mesh=m, wall=wall, g0=n, g160=s, bias=n-TARGET, drift=s-n,
                         short_error=TARGET-s, peak_error=max(abs(n-TARGET), abs(s-TARGET)),
                         log_slope_device=da, log_slope_control=db,
                         slope0=d, slope1=e, tangent_remainder=s-n-d, slope_per_um=3*e/160,
                         **{"beta"+str(i): float(v) for i, v in enumerate(beta)}))
    return cert


def separation(bank, table):
    results = []
    for m in MESHES:
        for wall in WALL:
            for ref in ("fab", "guard", "joint"):
                old = bank[ref, m, wall]
                new = bank["balance", m, wall]
                def shift(x, y):
                    p, q, _ = proof((x[0], y[1], *old[2:]))
                    return gain(p, q, 1)-gain(p, q, 0)
                oo, on, no, nn = (shift(x, y) for x in (old, new) for y in (old, new))
                # K acts on the gap factor. A is the full-depth core response.
                delta_A = .5*((on-oo)+(nn-no))
                delta_K = .5*((no-oo)+(nn-on))
                a, b = table[ref, m, wall], table["balance", m, wall]
                g0_diff = b["g0"]-a["g0"]
                short_diff = b["g160"]-a["g160"]
                if abs(g0_diff+delta_A+delta_K-short_diff) > 1.e-12 or abs(short_diff) < 1.e-12:
                    raise ArithmeticError("Unresolved endpoint difference")
                results.append(dict(reference=ref, mesh=m, wall=wall, delta_nominal=g0_diff,
                                    delta_drift=nn-oo, by_core=delta_A, by_bulk=delta_K,
                                    interaction=nn-no-on+oo, delta_short=short_diff,
                                    nominal_share=g0_diff/short_diff))
    return results


def thresholds(bank, table):
    rows = []
    measurements = {(int(r["mesh"]), r["scenario"]): r for r in read(DATA/"balance_direct.csv")
                    if r["device"] == DEV and r["tag"] == "local"}
    plus_caps = {int(r["mesh"]): float(r["L"]) for r in read(DATA/"balance_direct.csv")
                 if r["device"] == DEV and r["tag"] == "fab" and r["scenario"] == "plus5"}
    for m in MESHES:
        a = table["balance", m, "nominal"]
        b = table["joint", m, "nominal"]
        x = measurements[m, "plus5"]
        _, upper = admissible(plus_caps[m], float(x["E"]), float(x["b"]), float(x["angle_deg"]))
        room = upper-float(x["gain"])
        missing = b["g160"]-a["g160"]
        if not 0 < room < missing:
            raise ValueError("Unexpected conditional margin")
        p, q, _ = proof(bank["balance", m, "nominal"])
        # The archived direct values define the caps. The compact calculation
        # may differ by a few ulps when full fields were summed in another order.
        g0 = float(measurements[m, "short160"]["gain"])
        for fraction in (0., .05, .1, .25, .5, .75, 1.):
            floor = g0+fraction*(b["g160"]-g0)
            low, high = max_gap(p, q, floor)
            rows.append(dict(mesh=m, fraction=fraction, cap_F=TARGET-floor, min_gain=floor,
                             required_gain=floor-g0, available=room,
                             conditional_fraction=room/missing,
                             residual=max(floor-g0-room, 0.), gap_low=low, gap_high=high))
    return rows


def generate():
    bank = coefficients()
    rows = summary(bank)
    table = {(q["arm"], q["mesh"], q["wall"]): q for q in rows}
    return dict(census=catalogue(), cert=rows, split=separation(bank, table),
                steps=thresholds(bank, table))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in generate().items():
        write_table(args.out/f"floor_gain_{name}.csv", rows)
        print(name, len(rows))
