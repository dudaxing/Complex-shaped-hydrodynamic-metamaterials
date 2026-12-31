"""Exact finite differences on paired two-load, depth-integrated fields.

D = G_start - G_end and db = b_end - b_start. Region terms are additive
contributions to core observations, not independent local flow experiments.
"""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import binary_erosion

from reproduction import geometry
from .neighbor_fields import masks


PAIRS = (("cad", "fab"), ("new", "cad"), ("new", "fab"))
STEPS = (("N", "s"), ("N", "S"), ("N", "r"), ("N", "R"),
         ("s", "S"), ("r", "R"), ("r", "s"), ("R", "S"))


def _check(value, expected):
    if not np.allclose(value, expected, rtol=2.e-11, atol=3.e-13):
        raise ArithmeticError(f"Mechanism reconstruction failed: {value} vs {expected}")


@lru_cache(None)
def _regions(device):
    if device not in ("circ_conc", "comp_conc"):
        raise ValueError("Unknown concentrator")
    core = masks(geometry, device)[0]
    bulk = binary_erosion(core)  # one pitch, four neighbours
    return core, core & ~bulk, bulk


def _anti(c):
    return .5*np.stack((c[..., 0, 0]-c[..., 1, 1], c[..., 0, 1]+c[..., 1, 0]), axis=-1)


def _length(x):
    return np.hypot(x[..., 0], x[..., 1])


def _root(a):
    det = np.linalg.det(a)
    if not np.isfinite(det) or det <= 0:
        raise ValueError("Nonpositive response determinant")
    return np.sqrt(det)


def _secant(w0, w1):
    den = _length(w0)+_length(w1)
    return (w0+w1)/den if den else np.zeros(2)


@dataclass(frozen=True)
class _State:
    A: np.ndarray
    B: np.ndarray
    a_parts: np.ndarray
    b_parts: np.ndarray
    inv: np.ndarray
    C: np.ndarray
    G: float
    w: np.ndarray
    b: float


def _state(r):
    core, rim, bulk = _regions(r["device"])
    n = core.sum()

    def split(name, field):
        x = np.asarray(r[field], dtype=float)
        a = np.asarray(r[name], dtype=float)
        if (x.shape != (50, 50, 2, 2) or a.shape != (2, 2)
                or not np.isfinite(x).all() or not np.isfinite(a).all()):
            raise ValueError("Invalid two-load field or core matrix")
        _check(x[core].mean(axis=0), a)
        return a, np.stack([x[zone].sum(axis=0)/n for zone in (rim, bulk)])

    a, ap = split("A", "u")
    b, bp = split("B", "blank")
    gain = _root(a)/_root(b)
    inv = np.linalg.inv(b)
    c = a@inv
    w = _anti(c)
    _check(_root(c), gain)
    return _State(a, b, ap, bp, inv, c, gain, w, _length(w))


def _regional(x):
    # Subtract each region's own blank. Their sum removes only I.
    w = _anti((x.a_parts-x.b_parts)@x.inv)
    _check(w.sum(axis=0), x.w)
    u, v = _length(w)
    return w, u, v, max(0., u+v-x.b)


def _static(x, d):
    core, rim, bulk = _regions(d)
    w, u, v, cancel = _regional(x)
    cross = 2*(w[0]@w[1])
    projection = w@_secant(x.w, x.w)
    _check(projection.sum(), x.b)
    _check(u*u+v*v+cross, x.b*x.b)
    return dict(core_count=int(core.sum()), rim_count=int(rim.sum()), bulk_count=int(bulk.sum()),
                G=x.G, b=x.b, w1=x.w[0], w2=x.w[1], w1_rim=w[0, 0], w2_rim=w[0, 1],
                w1_bulk=w[1, 0], w2_bulk=w[1, 1], b_rim=projection[0], b_bulk=projection[1],
                norm_rim=u, norm_bulk=v, cross_b2=cross, b_cancel=cancel)


def _roots(a, b, step):
    """Exact sqrt(det) increments by zone, as in conc_reversal.det_parts."""
    m = (a+b)/2
    cofactor = np.array([[m[1, 1], -m[1, 0]], [-m[0, 1], m[0, 0]]])
    v0, v1 = _root(a), _root(b)
    terms = (step*cofactor).sum(axis=(-2, -1))/(v0+v1)
    _check(terms.sum(), v1-v0)
    return v0, v1, terms


def _four(label, parts):
    return {label+"_"+key: val for key, val in (
        ("core_rim", parts[0, 0]), ("core_bulk", parts[0, 1]),
        ("bg_rim", parts[1, 0]), ("bg_bulk", parts[1, 1]),
        ("core", parts[0].sum()), ("bg", parts[1].sum()),
        ("rim", parts[:, 0].sum()), ("bulk", parts[:, 1].sum()),
        ("abs_sum", np.abs(parts).sum()))}


def _step(x, y):
    """Symmetric finite differences, with D counted positive for a loss."""
    da, db = y.a_parts-x.a_parts, y.b_parts-x.b_parts
    a0, a1, p = _roots(x.A, y.A, da)
    b0, b1, q = _roots(x.B, y.B, db)
    d = np.stack([-.5*(1/b0+1/b1)*p, .5*(a0+a1)/(b0*b1)*q])
    # The inverse difference is symmetric under endpoint interchange.
    di = -.5*(x.inv@db@y.inv+y.inv@db@x.inv)
    dc = np.stack([da@((x.inv+y.inv)/2), ((x.A+y.A)/2)@di])
    _check(dc.sum(axis=(0, 1)), y.C-x.C)
    beta = _anti(dc)@_secant(x.w, y.w)
    D, delta_b = x.G-y.G, y.b-x.b
    _check(d.sum(), D)
    _check(beta.sum(), delta_b)
    # Second identity: split D by the two complex channels of C.
    def radius_sq(c):
        return .25*((c[0, 0]+c[1, 1])**2+(c[1, 0]-c[0, 1])**2)
    dr = (radius_sq(x.C)-radius_sq(y.C))/(x.G+y.G)
    dw = delta_b*(x.b+y.b)/(x.G+y.G)
    _check(dr+dw, D)
    _, u0, v0, c0 = _regional(x)
    _, u1, v1, c1 = _regional(y)
    _check((u1-u0)+(v1-v0)+(c0-c1), delta_b)
    out = dict(G_start=x.G, G_end=y.G, b_start=x.b, b_end=y.b,
               core_relative=a1/a0-1, bg_relative=b1/b0-1,
               D=D, db=delta_b, D_radius=dr, D_b=dw,
               db_norm_rim=u1-u0, db_norm_bulk=v1-v0, db_from_cancel=c0-c1,
               **_four("D", d), **_four("db", beta))
    return out


def _pair(ref, var, old, new):
    """Same-state direct change plus nominal-to-state mixed difference."""
    change = _step(ref, var)
    values = dict(delta_G=-change["D"], delta_b=change["db"],
                  delta_G_rim=-change["D_rim"], delta_G_bulk=-change["D_bulk"],
                  delta_b_rim=change["db_rim"], delta_b_bulk=change["db_bulk"],
                  delta_b_norm_rim=change["db_norm_rim"], delta_b_norm_bulk=change["db_norm_bulk"],
                  delta_b_from_cancel=change["db_from_cancel"])
    channels = ("D", "db", "D_radius", "D_b", "D_core", "D_bg", "D_rim", "D_bulk",
                "db_core", "db_bg", "db_rim", "db_bulk",
                "db_norm_rim", "db_norm_bulk", "db_from_cancel")
    if old is not None and new is not None:
        before = _step(old, new)
        x, y = _step(old, ref), _step(new, var)
        values.update(delta_G0=-before["D"], delta_b0=before["db"])
        for k in channels:
            values["delta_"+k] = y[k]-x[k]
        _check(values["delta_D"], values["delta_G0"]-values["delta_G"])
        _check(values["delta_db"], values["delta_b"]-values["delta_b0"])
        # Independent layout-first spatial accounting for the same contrasts.
        for zone in ("rim", "bulk"):
            values["direct_D_"+zone] = change["D_"+zone]-before["D_"+zone]
            values["direct_db_"+zone] = change["db_"+zone]-before["db_"+zone]
        for q in ("D", "db"):
            _check(values["direct_"+q+"_rim"]+values["direct_"+q+"_bulk"],
                   values["delta_"+q])
    else:
        values.update(dict.fromkeys((
            "delta_G0", "delta_b0", *("delta_"+k for k in channels),
            "direct_D_rim", "direct_db_rim", "direct_D_bulk", "direct_db_bulk"), ""))
    return values


def tables(rows):
    """Build CSV-ready tables. Only compare matched geometries and background fields."""
    grouped = defaultdict(dict)
    keys, backgrounds = {}, {}
    for row in rows:
        d, v, k, s, key = (row[name] for name in
                           ("device", "variant", "method", "scenario", "key"))
        m, z = int(row["mesh"]), int(row["level"])
        if (m < 1 or m != float(row["mesh"]) or z != float(row["level"])
                or k not in ("mac", "fit") or z < (-1 if k == "fit" else 0)
                or s not in ("N", "S", "s", "R", "r") or v not in ("cad", "fab", "new")
                or not key or keys.setdefault((d, v), key) != key):
            raise ValueError("Invalid grid, assembly or geometry key")
        group = grouped[d, k, m, z]
        if (s, v) in group:
            raise ValueError("Duplicate mechanism state")
        part = _state(row)
        blank = np.asarray(row["blank"], dtype=float)
        b, x = backgrounds.setdefault((d, k, m, z, s), (part.B, blank))
        if not np.array_equal(b, part.B) or not np.array_equal(x, blank):
            raise ValueError("Layout comparison requires shared background fields")
        group[s, v] = part

    states, losses, pairs = [], [], []
    for (d, k, m, z), group in sorted(grouped.items()):
        grid = dict(device=d, method=k, mesh=m, level=z)
        for (s, v), item in sorted(group.items()):
            meta = dict(grid, variant=v, key=keys[d, v], scenario=s)
            states.append(dict(meta, **_static(item, d)))
            for start, end in STEPS:
                if end == s and (start, v) in group:
                    losses.append(dict(meta, start=start, **_step(group[start, v], item)))
            for left, right in PAIRS:
                if v == left and (s, right) in group:
                    vals = _pair(group[s, right], item, group.get(("N", right)), group.get(("N", v)))
                    pairs.append(dict(meta, reference=right, reference_key=keys[d, right], **vals))
    return dict(mech_state=states, mech_loss=losses, mech_pair=pairs)
