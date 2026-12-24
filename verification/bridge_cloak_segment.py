"""Diagnostic support inequalities along closed response segments. No layout selection."""
import numpy as np
from .bridge_cloak import COMMON, DATA, MESHES, STATES
from .floor_cloak import value
from .tol_response import PITCH, Q, write_table
from .floor_panel import process

CASES = tuple((m, s) for m in MESHES for s in STATES)
METHODS = ("R0", "M4", "M12", "fix7", "fix15", "lift8", "lift11", "R7", "R11", "R15")
ALLOWANCES = (0., .01, .025, .1)
NOM = [i for i, (m, s) in enumerate(CASES) if s == "nominal"]
SPEED = np.array([Q*1.e12/(50*PITCH*sum(process(s)[2:4])) for m, s in CASES])


def pencil(archive, method, start="M3"):
    def block(name):
        i = 2*COMMON.index(name)
        return slice(i, i+2)
    a, b = block(start), block(method)
    data = []
    for m, s in CASES:
        g = archive[f"M{m}_{s}"]
        g = np.stack([g[0]+g[1], g[2]])
        x, y = g[:, a, a], g[:, b, b]
        cross = g[:, a, b]+g[:, b, a]
        data.append(np.stack([x, cross-2*x, x+y-cross]))
    return np.stack(data)


def values(coef, t):
    a, b, c = np.moveaxis(coef, 1, 0)
    r = np.linalg.eigvalsh(a+t*(b+t*c))[..., 1]
    if not np.all(r > 0):
        raise ValueError("Degenerate loss")
    return np.sqrt(np.column_stack([r.sum(axis=1), r[:, 0]]))


def active(field):
    return (NOM[np.argmax(field[NOM, 0])], np.argmax(field[:, 0]), np.argmax(field[:, 1]))


def label(i):
    m, s = CASES[i]
    return f"M{m}/{s}"


def support(coef):
    initial, final = values(coef, 0.), values(coef, 1.)
    n, w, k = active(initial)
    loss = [value(q, 0.) for q in coef]
    ext = [value(q[:, :1], 0.) for q in coef]
    deriv = np.column_stack([np.array(v)[:, 1] for v in (loss, ext)])
    if np.max(abs(initial-np.column_stack([np.array(v)[:, 0] for v in (loss, ext)]))) > 1.e-13:
        raise ArithmeticError("Spectral mismatch")
    if np.min(final-initial-deriv) < -1.e-13:
        raise ArithmeticError("Invalid endpoint support")
    row = {"min_gap": min(t[-1] for t in loss)}
    for axis, i, j, region in (("N", n, 0, NOM), ("W", w, 0, slice(None)), ("K", k, 1, slice(None))):
        row[axis+"_case"] = label(i)
        row[axis+"_slope"] = deriv[i, j]
        row[axis+"_delta"] = final[region, j].max()-initial[i, j]
    for j, metric in enumerate(("L", "E")):
        d = SPEED*(final[:, j]-initial[:, j])
        row[metric+"_case"] = label(np.argmax(d))
        row[metric+"_max_um_s"] = float(d.max())
        row[metric+"_worse"] = int(np.sum(d > 1.e-10))
    slope = SPEED[:, None]*deriv
    i, j = np.unravel_index(np.argmax(slope), slope.shape)
    row.update(physical_case=label(i), physical_metric=("L", "E")[j], physical_slope=slope[i, j])
    return row


def extent(coef, row, allowance):
    """Feasible prefix for N,W,K and the paired physical tolerances, only in response space."""
    h = values(coef, 0.)

    def violation(t):
        r = values(coef, t)
        return max(r[NOM, 0].max()-h[NOM, 0].max(), *(r.max(axis=0)-h.max(axis=0)),
                   np.max(r-h-allowance/SPEED[:, None]))

    if (max(row[k+"_slope"] for k in ("N", "W", "K")) > 0. or
            (allowance == 0. and row["physical_slope"] > 0.)):
        return 0., 0.
    if violation(1.) <= 0.:
        return 1., 1.
    lo, hi = 0., 1.
    for _ in range(48):
        mid = (lo+hi)*.5
        if violation(mid) <= 0.:
            lo = mid
        else:
            hi = mid
    if not violation(lo) <= 0. < violation(hi):
        raise ArithmeticError("Invalid feasibility bracket")
    return lo, hi


def diagnose(archive):
    for method in METHODS:
        coef = pencil(archive, method)
        row = dict(method=method, **support(coef))
        for eps in ALLOWANCES:
            lo, hi = extent(coef, row, eps)
            name = f"t_{int(1000*eps):03d}"
            row[name+"_lo"], row[name+"_hi"] = lo, hi
        yield row


if __name__ == "__main__":
    with np.load(DATA/"bridge_cloak_gram.npz") as data:
        write_table(DATA/"bridge_cloak_support.csv", list(diagnose(data)))
