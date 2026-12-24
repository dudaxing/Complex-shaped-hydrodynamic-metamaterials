"""Attribution of squared loss on three measured growth cases at both grids."""
from itertools import permutations
from math import atan2, hypot, sin, cos, sqrt
import numpy as np
from scipy.optimize import brentq
from .coop_analysis import DATA, ORDER, SOURCES, MESHES, records
from .coop_plus import EXTRA


def components(r):
    a, b, c, d = (float(r["C"+k]) for k in ("xx", "xy", "yx", "yy"))
    y = np.array([float(r["E"]), sqrt(a*d-b*c), .5*hypot(a-d, c+b), atan2(c-b, a+d)])
    if not y[1] > 0 or not abs(y[1]-float(r["gain"])) < 1.e-10:
        raise ArithmeticError("Unverified response coordinates")
    return y


def squared(y, goal):
    E, k, b, theta = y
    a = hypot(k, b)
    return E**2+(hypot(a*cos(theta)-goal, a*sin(theta))+b)**2


def compare(before, after, goal):
    x, y = map(components, (before, after))
    base, value = squared(x, goal), squared(y, goal)
    if max(abs(sqrt(v)-float(r["L"])) for v, r in ((base, before), (value, after))) > 1.e-10:
        raise ArithmeticError("Loss decomposition failed")
    gains = np.zeros(4)
    for perm in permutations(range(4)):
        u = x.copy()
        prev = base
        for j in perm:
            u[j] = y[j]
            total = squared(u, goal)
            gains[j] += (total-prev)/24.
            prev = total
    if abs(gains.sum()-(value-base)) > 1.e-14:
        raise ArithmeticError("Budget did not telescope")

    def delta(b):
        u = y.copy()
        u[2] = b
        return squared(u, goal)-base

    # For a fixed measured gain, exterior and angle, J increases strictly with b.
    if value <= base:
        status, need = "pass", 0.
    elif delta(0.) > 0.:
        status, need = "insufficient", ""
    else:
        status, need = "conditional", y[2]-brentq(delta, 0., y[2], xtol=1.e-15)
    return dict(b0=x[2], b=y[2], delta_b=y[2]-x[2],
                **dict(zip(("by_E", "by_gain", "by_b", "by_angle"), gains, strict=True)),
                dL2=value-base, ratio=sqrt(value/base), reset_b_ratio=sqrt((base+delta(x[2]))/base),
                zero_b_ratio=sqrt((base+delta(0.))/base), status=status, reduction=need)


def growth(dest=DATA):
    direct = {(r["device"], r["arm"], r["tag"], int(r["mesh"])): r for r in records("direct", dest)
              if r["scenario"] == "plus5"}
    extra = {(r["device"], r["variant"], int(r["mesh"]), r["scenario"]): r for r in records("plus", dest)}
    with np.load(dest/"coop_observations.npz") as z:
        for d in ORDER[:2]:
            goal = z[d+"__goal"]
            np.testing.assert_allclose(goal, np.eye(2)*goal[0, 0], atol=1.e-14)
            for v in SOURCES:
                arm, tag = v.split("_")
                for m in MESHES:
                    for s in ("plus5", *EXTRA):
                        if s == "plus5":
                            b, x = direct[d, arm, "full", m], direct[d, arm, tag, m]
                        else:
                            b, x = extra[d, "full", m, s], extra[d, v, m, s]
                        yield dict(device=d, variant=v, mesh=m, scenario=s, key=x["key"], ref=b["key"],
                                   **compare(b, x, goal[0, 0]))
