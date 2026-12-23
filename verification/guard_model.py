"""Functional requirements and seven-observable scores for the guard study."""
from functools import lru_cache
import numpy as np
from reproduction import geometry
from .fab_panel import DATA, read
from .joint_search import CASES, MESHES
from .fab_adjoint import loss2

STARTS = ("fab", "joint", "secondary")
SLOTS = ("robustness", "nominal", "margin")
PRIORITY = ("circ_rot", "comp_conc", "comp_rot", "comp_cloak", "circ_cloak", "circ_conc")
TOL = 1.e-10  # dimensionless ratio tolerance, not a physical margin


def angle(dev):
    return np.degrees(geometry.CIRC_ROT_ANGLE if dev == "circ_rot" else geometry.COMP_ROT_ANGLE)


def function(dev, e, theta, gain):
    if dev.endswith("rot"):
        return np.abs((theta-angle(dev)+180.) % 360.-180.)
    if dev.endswith("conc"):
        return np.abs(gain-(1.5 if dev == "circ_conc" else np.exp(.5)))
    if not dev.endswith("cloak"):
        raise ValueError(dev)
    return e


def polar_b(dev, theta, gain, J):
    """Recover anti-linear amplitude from archived metrics, for either rotation angle."""
    if not dev.endswith("rot"):
        raise ValueError("Requires a unit rotation target")
    d = np.sin(np.radians(theta-angle(dev))/2.)**2
    lo, hi = 0., J
    for _ in range(60):
        b = (lo+hi)/2
        a = np.hypot(gain, b)
        err = np.sqrt((a-1.)**2+4*a*d)+b-J
        if err > 0.:
            hi = b
        else:
            lo = b
    if not (gain > 0 and J >= 0 and abs(err) < 1.e-10):
        raise ValueError("Invalid polar reconstruction")
    return b


def from_logs(dev, rows):
    lut = {(int(q["mesh"]), q["scenario"]): q for q in rows}
    if len(lut) != len(rows) or set(lut) != set(CASES):
        raise ValueError("Incomplete or duplicate training records")
    L, E, J, g, t = (np.array([float(lut[k][name]) for k in CASES])
                     for name in ("L", "E", "J", "gain", "angle_deg"))
    if (not np.isfinite([L, E, J, g, t]).all() or np.min([L, E, J]) < 0. or
            np.max(abs(L-np.hypot(E, J))) > 1.e-10 or not np.all(g > 0)):
        raise ArithmeticError("Invalid direct metrics")
    b = np.array([polar_b(dev, x, y, z) for x, y, z in zip(t, g, J, strict=True)]) if dev.endswith("rot") else None
    return L, function(dev, E, t, g), b


def observed(dev, z, goal):
    """Input dimensions: (scenario, optional batch, 7). Reconstruct C before taking its polar part."""
    L = np.sqrt(loss2(z))
    x, y, w, p, q, r, s = np.moveaxis(z, -1, 0)
    if dev.endswith("cloak"):
        return L, np.sqrt(np.maximum(.5*(x+w+np.hypot(x-w, 2*y)), 0.)), None
    a, f, h, d = goal.ravel()
    p, q, r, s = p+a, q+f, r+h, s+d
    if np.any(p*s-q*r <= 0.):
        raise ArithmeticError("Non-positive core determinant")
    if dev.endswith("rot"):
        theta = np.degrees(np.arctan2(r-q, p+s))
        return L, function(dev, None, theta, None), .5*np.hypot(p-s, q+r)
    return L, function(dev, None, None, np.sqrt(p*s-q*r)), None


def reduce_cases(L, F, b):
    """Order by metric then mesh. Each entry is a separate inequality."""
    nom = [i for i, (_, s) in enumerate(CASES) if s == "nominal"]
    pos = [i for i, (_, s) in enumerate(CASES) if s == "plus5"]
    worst = np.stack([np.max(F[[i for i, (k, _) in enumerate(CASES) if k == m]], axis=0)
                      for m in MESHES])
    parts = [L[nom], F[nom], worst, L[pos]]
    if b is not None:
        parts.append(b[nom])
    return np.max(L[nom], axis=0), np.max(L, axis=0), np.concatenate(parts, axis=0)


def names(dev):
    items = ["L0", "F0", "Fpeak", "Lplus"]+(["b0"] if dev.endswith("rot") else [])
    return [f"{k}_{m}" for k in items for m in MESHES]


@lru_cache(None)
def previous(dev):
    return {q["variant"]: q["tag"] for q in read(DATA/"joint_extended.csv") if q["device"] == dev}


def old_tag(dev, v):
    return previous(dev)["robust" if v == "fab" else v]


@lru_cache(None)
def history(dev, v):
    return [q for q in read(DATA/"joint_direct.csv") if q["device"] == dev and q["tag"] == old_tag(dev, v)]


@lru_cache(None)
def reference(dev):
    n, w, caps = reduce_cases(*from_logs(dev, history(dev, "fab")))
    if not np.all(caps > 1.e-12):
        raise ValueError("Use absolute limits for a zero reference")
    return n, w, caps


def fit(dev, summary, rule="risk"):
    """Smoothness is not required. Tangent proposals always face nonlinear and MAC re-evaluation."""
    N, W, metrics = summary
    n, w, caps = reference(dev)
    c = metrics/caps.reshape((-1,)+(1,)*(metrics.ndim-1))
    obj = W/w+.25*N/n if rule != "nominal" else N/n+.25*W/w
    if rule == "open":
        return obj
    extra = .025 if rule == "margin" else .002
    v = np.maximum(c-1.+extra, 0.)
    return obj+6*v.max(axis=0)+2*v.sum(axis=0)


def assessment(dev, summary):
    N, W, metrics = summary
    ratios = metrics/reference(dev)[2]
    index = int(np.argmax(ratios))
    if not np.isfinite([N, W, *ratios]).all():
        raise ArithmeticError("Non-finite observations")
    return dict(N=float(N), W=float(W), max_ratio=float(ratios[index]), binding=names(dev)[index],
                feasible=int(ratios[index] <= 1.+TOL),
                **dict(zip(names(dev), map(float, metrics), strict=True)))
