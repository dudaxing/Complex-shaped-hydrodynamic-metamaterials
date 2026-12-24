"""Offline coupled gain budgets for the complex concentrator. No new flow solves."""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .balance_model import CASES, MESHES, DATA, read, write_table
from .floor_gain import DEV, TARGET, proof, gain, log_deriv
from .guard_error import derivatives, field_features
from .guard_growth import admissible
from .guard_growth_fields import partitions
from .neighbor_fields import geometry_id


ARMS = ("full", "free", "five")
OLD = (("full", "fab"), ("full", "joint"), ("full", "robustness"), ("full", "local"))
BASE = ("full", "trial")
TESTS = tuple((a, t) for a in ARMS for t in ("trial", "refine"))
GOAL = TARGET*np.eye(2)


def frozen():
    rows = {(q["arm"], q["tag"], int(q["mesh"]), q["scenario"]): q
            for q in read(DATA/"floor_direct.csv") if q["device"] == DEV}
    if len(rows) != len(ARMS)*13*len(CASES):
        raise ValueError("Missing historical endpoints")
    return rows


def coordinates(rows, which, m):
    n, s, p = (rows[(*which, m, k)] for k in ("nominal", "short160", "plus5"))
    return np.array([float(p["E"]), np.radians(float(p["angle_deg"])), float(p["gain"]),
                     float(p["b"]), float(s["gain"]), float(n["gain"])])


def target(rows, m, level):
    tag = "trial" if level == "full" else "fab"
    return float(rows["full", "joint", m, "short160"]["gain"]), float(rows["full", tag, m, "plus5"]["L"])


def joint_loss(e, theta, g, b):
    a = np.hypot(g, b)
    J = np.hypot(a-TARGET*np.cos(theta), TARGET*np.sin(theta))+b
    return np.hypot(e, J)


def stress(x, tg):
    e, theta, g, b, gs = x[:5]
    hit, tau = tg
    return joint_loss(e, theta, g+max(hit-gs, 0.), b)/tau


def headroom(x, tau):
    e, theta, _, b = x[:4]
    values = admissible(tau, e, b, np.degrees(theta))
    if values is None:
        raise ArithmeticError("No valid gain interval")
    return values[1]


def budget(x, tg):
    e, theta, g, b, gs, g0 = x
    hit, tau = tg
    high = headroom(x, tau)
    if (gs > hit+1.e-12 or np.hypot(g, b) < TARGET*np.cos(theta)
            or np.hypot(high, b) < TARGET*np.cos(theta)):
        raise ArithmeticError("Expected short undershoot and upper gain branch")
    t = stress(x, tg)
    delta = hit-gs+g-high
    if abs(delta) > 1.e-12 and (t > 1) != (delta > 0):
        raise ArithmeticError("Virtual loss differs from feasibility inequality")
    return dict(gn=g0, gs=gs, gp=g, drift=gs-g0, increment=g-g0, E=e, b=b, theta=theta,
                hit=hit, tau=tau, short_gap=hit-gs, high=high, available=high-g,
                deficit=delta, T=t, realized=joint_loss(e, theta, g, b)/tau)


def components(x, ref, tg):
    """Average all six orders of (exterior, phase, anti-conformal amplitude)."""
    tau = tg[1]
    delta = np.zeros(4)
    for order in permutations((0, 1, 3)):
        v = ref.copy()
        for j in order:
            before = headroom(v, tau)
            v[j] = x[j]
            delta[j] += (headroom(v, tau)-before)/6
    change = np.array(x)-ref
    drift, increment = change[4]-change[5], change[2]-change[5]
    relief = budget(ref, tg)["deficit"]-budget(x, tg)["deficit"]
    if abs(relief-(delta.sum()+drift-increment)) > 1.e-12:
        raise ArithmeticError("Unaccounted slack")
    return dict(d_g0=change[5], d_short=change[4], d_drift=drift, d_inc=increment,
                by_E=delta[0], by_angle=delta[1], by_b=delta[3], relief=relief)


def requirements(x, tg):
    """Boundary of an algebraic relaxation that reduces E and b simultaneously."""
    e, phi, g, b, gs = x[:5]
    target_g, tau = tg
    v = g+max(target_g-gs, 0.)
    def lifted(u, w):
        return joint_loss(u*e, phi, v, w*b)/tau
    r = brentq(lambda y: lifted(y, y)-1., 0., 1.)
    for pct in (0, 25, 50, 75, 100):
        keep = 1-pct/100
        j = lifted(0., keep)
        allowed = 0. if j > 1 else tau*np.sqrt((1-j)*(1+j))
        yield dict(drop_b_pct=pct, attainable=int(j <= 1), max_E=allowed,
                   required_E_pct=100*max(1-allowed/e, 0.) if j <= 1 else "",
                   T_fixed_E=lifted(1., keep), common_pct=100*(1-r))


def z2x(n, s, p):
    return np.r_[field_features(p, GOAL), field_features(s, GOAL)[2], field_features(n, GOAL)[2]]


def direction(x, dx, tg):
    """Smooth upper branch only. Derivatives with respect to the saved block path."""
    e, phi, g, b, gs = x[:5]
    de, dp, dg, db, ds = dx[:5]
    hit, tau = tg
    if gs >= hit:
        raise ArithmeticError("Expected a strictly active short gain gap")
    v = g+hit-gs
    def partials(w):
        a = np.hypot(w, b)
        ell = np.hypot(a-TARGET*np.cos(phi), TARGET*np.sin(phi))
        J = ell+b
        da = (a-TARGET*np.cos(phi))/ell
        dJg = da*w/a
        dJb = 1+da*b/a
        dJp = TARGET*a*np.sin(phi)/ell
        return J*dJg, e*de+J*(dJb*db+dJp*dp)
    coef, step = partials(v)
    dt = (step+coef*(dg-ds))/(tau*joint_loss(e, phi, v, b))
    coef, step = partials(headroom(x, tau))
    if coef <= 0:
        raise ArithmeticError("Degenerate gain interval")
    return dt, dg-ds+step/coef


def differences(rows):
    records = []
    with np.load(DATA/"floor_probe.npz", allow_pickle=False) as file:
        for a in ARMS:
            for m in MESHES:
                def find(wall, key):
                    return file[f"{DEV}__{a}__{wall}__M{m}__{key}"]
                def combine(k):
                    if not np.array_equal(find("nominal", "cells"), find("plus5", "cells")):
                        raise ValueError("Different perturbation directions")
                    return (*find("nominal", k), find("plus5", k)[0])
                n, s, p = combine("z")
                dn, ds, dp = combine("dz")
                x = z2x(n, s, p)
                dx = np.r_[derivatives(p, dp, GOAL), derivatives(s, ds, GOAL)[2],
                           derivatives(n, dn, GOAL)[2]]
                tg = target(rows, m, "full")
                expected = direction(x, dx, tg)
                for j in range(4):
                    h = 2.**(-10-j)
                    k = "corners"+str(j)
                    corners = [budget(z2x(*find("nominal", k)[i], find("plus5", k)[i, 0]), tg)
                               for i in (0, 1)]
                    fd = np.array([(corners[0][b]-corners[1][b])/(2*h) for b in ("T", "deficit")])
                    err = abs(fd-expected)
                    records.append(dict(arm=a, mesh=m, step=h, dT=expected[0], fdT=fd[0],
                                        d_deficit=expected[1], fd_deficit=fd[1],
                                        error_T=err[0], error_deficit=err[1]))
    return records


def candidates(rows):
    """Compare three prediction stages at the same historical nominations."""
    results = []
    with np.load(DATA/"floor_observations.npz", allow_pickle=False) as file:
        for a, t in TESTS:
            for m in MESHES:
                q = rows[a, t, m, "nominal"]
                tg = target(rows, m, "full")
                truth = budget(coordinates(rows, (a, t), m), tg)
                i = [CASES.index((m, k)) for k in ("nominal", "short160", "plus5")]
                for method in ("tangent", "legacy", "z"):
                    z = file[DEV+"__"+a+"_"+q["label"]+"__"+method]
                    x = z2x(*z[i])
                    entry = dict(arm=a, tag=t, mesh=m, method=method)
                    entry["pred_T"] = stress(x, tg)
                    entry["actual_T"] = truth["T"]
                    entry["error_T"] = abs(entry["actual_T"]-entry["pred_T"])
                    entry["error_gs"] = abs(truth["gs"]-x[4])
                    results.append(entry)
    return results


def geometries(rows):
    _, regions = partitions()
    with np.load(DATA/"balance_shortlist.npz", allow_pickle=False) as old, np.load(
            DATA/"floor_shortlist.npz", allow_pickle=False) as data:
        def pair(lib, name):
            return tuple(lib[DEV+"__"+name+"__"+s] for s in ("sid", "params"))
        local = pair(old, "local")
        summary = []
        for arm, tag in TESTS:
            x = pair(data, arm+"_"+tag)
            q = rows[arm, tag, 30, "nominal"]
            if q["key"] != geometry_id(*x):
                raise ArithmeticError("Layout mismatch")
            center = local if tag == "trial" else pair(data, arm+"_trial")
            ds = x[0] != center[0]
            dp = x[1] != center[1]
            active = ds | np.any(dp, axis=-1)
            if int(active.sum()) != sum(int((r & active).sum()) for r in regions):
                raise ArithmeticError("Unexpected change outside the shell")
            summary.append(dict(arm=arm, tag=tag, key=q["key"], label=q["label"],
                                count=int(active.sum()), changes_id=int(ds.sum()),
                                changes_angle=int(dp[:, :, 2].sum()),
                                **{band: int((r & active).sum()) for band, r in
                                   zip(("inner", "middle", "outer"), regions, strict=True)}))
    return summary


def closed(rows):
    records = []
    with np.load(DATA/"floor_continuous.npz", allow_pickle=False) as file:
        for a, t in (("full", "trial"), ("free", "refine"), ("five", "trial")):
            for m in MESHES:
                for w, s in (("nominal", "short160"), ("plus5", "plus5_short160")):
                    x = file[f"{DEV}_{a}_{m}_{w}"][:8, :2].reshape(4, 2, 2)
                    p, q, _ = proof(x)
                    n, g = gain(p, q, 0), gain(p, q, 1)
                    diff = max(abs(value-float(rows[a, t, m, which]["gain"]))
                               for which, value in ((w, n), (s, g)))
                    if diff > 1.e-11:
                        raise ArithmeticError("Wrong fixed-lid coefficients")
                    records.append(dict(arm=a, tag=t, mesh=m, wall=w, g0=n, g160=g,
                                        drift=g-n, d_last=3./160*g*log_deriv(p, q, 1), error=diff))
    return records


def generate():
    rows = frozen()
    main, shares, limits = [], [], []
    for m in MESHES:
        ref = coordinates(rows, BASE, m)
        for level in ("full", "fab"):
            tg = target(rows, m, level)
            for a, t in (*OLD, *TESTS):
                x = coordinates(rows, (a, t), m)
                ids = dict(arm=a, tag=t, mesh=m, limit=level)
                report = budget(x, tg)
                main.append(dict(**ids, **report))
                if (a, t) in TESTS:
                    shares.append(dict(**ids, **components(x, ref, tg)))
                    for item in requirements(x, tg):
                        limits.append(dict(**ids, **item))
    return dict(budget=main, effects=shares, tradeoff=limits, derivative=differences(rows),
                errors=candidates(rows), geometry=geometries(rows), closed=closed(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name, data in generate().items():
        write_table(args.out/f"coop_gain_{name}.csv", data)
        print(name, len(data))
