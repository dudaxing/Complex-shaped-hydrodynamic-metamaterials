"""Per-case a posteriori estimates, plus finite-difference checks of functional derivatives."""
import numpy as np
from .guard_error import polar, split, field_features, derivatives, compare
from .balance_model import (PRIORITY, CASES, SLOTS, TOL, limits, reduce_cases, DATA, read, write_table)


def finite_difference(search, obs):
    """Directional derivatives in observable space. No finite differences through the PDE here."""
    rows = []
    for d in PRIORITY:
        q = next(x for x in search if x["device"] == d and x["slot"] == "balanced")
        start = q["start"]+("_00" if int(q["stage"]) == 0 else "_10")
        goal = obs[d+"__goal"]
        base = obs[d+"__"+start+"__z"]
        direction = obs[d+"__"+q["label"]+"__tangent"]-base
        for i, (m, scenario) in enumerate(CASES):
            u, v = polar(split(base[i], goal)[1])
            dv = polar(split(direction[i], np.zeros((2, 2)))[1])[1]
            A = split(base[i], goal)[0]
            H = split(direction[i], np.zeros_like(goal))[0]
            # Scale the test perturbation to stay away from nonsmooth points.
            scale = min(1., .2*np.linalg.norm(v)/max(np.linalg.norm(dv), 1.e-18),
                        .1*np.diff(np.linalg.eigvalsh(A))[0]/max(np.linalg.norm(H, 2), 1.e-18))
            z, dz = base[i], scale*direction[i]
            analytic = derivatives(z, dz, goal)
            for h in (.5, .25, .125, .0625, .03125):
                fd = (field_features(z+h*dz, goal)-field_features(z-h*dz, goal))/(2*h)
                rows.append(dict(device=d, mesh=m, scenario=scenario, label=q["label"],
                                 scale=scale, h=h, **{"error_"+k: x for k, x in
                                 zip(("E", "theta", "gain", "b"), abs(fd-analytic), strict=True)}))
    return rows


def risk_table(dev, reports):
    def summarize(sign):
        x = np.array([[r[q]+sign*r[h] for r in reports]
                      for q, h in (("L", "bound_L"), ("F", "bound_F"), ("b", "bound_C"))])
        a, b, c = np.maximum(x, 0.)
        return reduce_cases(dev, a, b, c if dev.endswith("rot") else None)
    lo, center, hi = [summarize(sign) for sign in (-1, 0, 1)]
    n = limits(dev)[1]

    def flag(a):
        return int(max(np.max(a[4]), a[0]/n) <= 1.+TOL)

    return dict(N=center[0], W=center[1], R=center[2], N_lower=lo[0], W_lower=lo[1], R_lower=lo[2],
                N_upper=hi[0], W_upper=hi[1], R_upper=hi[2], score=center[5], score_lower=lo[5],
                score_upper=hi[5], certain=flag(hi), possible=flag(lo), point=flag(center),
                ratio=np.max(center[4]), bound_ratio=np.max(hi[4]))


def build(folder=DATA):
    search = read(folder/"balance_search.csv")
    truth = read(folder/"balance_direct.csv")
    match = {(q["device"], q["tag"], int(q["mesh"]), q["scenario"]): q for q in truth}
    reports, envelope = [], []
    with np.load(folder/"balance_observations.npz", allow_pickle=False) as obs:
        fd = finite_difference(search, obs)
        for dev in PRIORITY:
            goal = obs[dev+"__goal"]
            for tag in (*SLOTS, "local"):
                trial, = [q for q in search if q["device"] == dev and q["slot"] == tag]
                for method in ("z", "legacy", "tangent"):
                    vals = obs[dev+"__"+trial["label"]+"__"+method]
                    head = dict(device=dev, tag=tag, method=method, label=trial["label"])
                    case = []
                    for z, (m, s) in zip(vals, CASES, strict=True):
                        actual = match[dev, tag, m, s]
                        if actual["key"] != trial["key"]:
                            raise ValueError("Wrong prediction pairing")
                        case.append(dict(**head, mesh=m, scenario=s, **compare(dev, z, goal, actual)))
                    reports.extend(case)
                    envelope.append(dict(**head, **risk_table(dev, case)))
    return reports, envelope, fd


if __name__ == "__main__":
    for name, table in zip(("errors", "envelope", "derivative"), build(), strict=True):
        write_table(DATA/f"balance_{name}.csv", table)
