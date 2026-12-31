"""Unequal horizontal grid ratios, nested vertical levels and paired gain ranks.

No solver imports. tables(points) only compares actual matched observations.
The reported extrapolations and increments are diagnostics, not error bounds.
"""
from collections import defaultdict
from itertools import pairwise
import math


TARGET = {"circ_conc": 1.5, "comp_conc": math.exp(.5)}
FIELDS = ("gain", "F", "E", "J", "L", "b", "dP_Pa")
VARIANTS = ("cad", "fab")
OBS = tuple(f"{k}_{v}" for k in FIELDS for v in VARIANTS) + ("d_G", "m_G", "delta_F")


def _tol(*values):
    return 64 * math.ulp(max(1., *map(abs, values)))


def richardson(meshes, values, kink=False):
    """Evaluate one 1/M power model on a strictly increasing mesh triple.

    Return empty fields instead of a zero order or NaN for a rejected fit.
    """
    a, b, c = meshes
    u, v, w = values
    if not (0 < a < b < c and all(map(math.isfinite, (*meshes, *values)))):
        raise ValueError("Need three finite observations on increasing positive meshes")
    lam, nu = math.log1p((b-a)/a), math.log1p((c-b)/b)
    x, y = v-u, w-v
    floor = _tol(u, v, w)
    r = x/y if abs(y) > floor else ""
    out = dict(change12=x, change23=y, ratio=r, ratio_min=lam/nu,
               p="", extrapolated="", correction="")
    if kink:
        return dict(out, status="target_kink")
    if min(abs(x), abs(y)) <= floor:
        return dict(out, status="unresolved")
    if r < 0:
        return dict(out, status="oscillatory")
    if r <= lam/nu + _tol(r, lam/nu):
        return dict(out, status="nonpositive_order")

    # The ratio grows strictly from lam/nu. Its numerator alone reaches r
    # at the upper endpoint. The second increment supplies the tail sign.
    lo, hi = 0., math.log1p(r)/lam
    for _ in range(96):
        p = (lo + hi)/2
        if p == lo or p == hi:
            break
        if math.expm1(p*lam) < -r*math.expm1(-p*nu):
            lo = p
        else:
            hi = p
    p = (lo + hi)/2
    step = y*math.exp(-p*nu)/-math.expm1(-p*nu)
    out.update(status="candidate", p=p, extrapolated=w+step, correction=step)
    return out


def _index(points):
    raw = defaultdict(dict)
    for point in points:
        device, scenario, variant = (point[k] for k in ("device", "scenario", "variant"))
        m, z = int(point["mesh"]), int(point["level"])
        if (device not in TARGET or variant not in VARIANTS or not scenario or m < 1
                or z not in range(4) or m != float(point["mesh"]) or z != float(point["level"])):
            raise ValueError("Unknown specimen or discretization")
        key = device, scenario, m, z
        if variant in raw[key]:
            raise ValueError(f"Duplicate observation {key} {variant}")
        r = {k: float(point[k]) for k in FIELDS}
        if not all(math.isfinite(x) and x >= 0 for x in r.values()):
            raise ValueError(f"Invalid metric {key} {variant}")
        f = abs(r["gain"] - TARGET[device])
        if not math.isclose(r["F"], f, rel_tol=1.e-10, abs_tol=1.e-12):
            raise ValueError(f"Inconsistent gain and F {key} {variant}")
        r["F"] = f
        raw[key][variant] = r

    groups = defaultdict(dict)
    for (d, s, m, z), pair in raw.items():
        if set(pair) != set(VARIANTS):
            raise ValueError(f"Unpaired observation {(d, s, m, z)}")
        r = {f"{k}_{v}": pair[v][k] for k in FIELDS for v in VARIANTS}
        x, y = r["gain_cad"] - TARGET[d], r["gain_fab"] - TARGET[d]
        r.update(d_G=x-y, m_G=.5*(x+y), delta_F=abs(x)-abs(y))
        groups[d, s][m, z] = r
    return groups


def _rank(r):
    if abs(r["delta_F"]) <= _tol(r["gain_cad"], r["gain_fab"]):
        return "tie"
    return "cad" if r["delta_F"] < 0 else "fab"


def _refinement(d, s, rows, start, end, axis, last):
    m0, z0 = start
    m, z = end
    a, b = rows[start], rows[end]
    dx, dy = (abs(b[k]-a[k]) for k in ("gain_cad", "gain_fab"))
    r0, r1 = _rank(a), _rank(b)
    flip = r0 != r1 and "tie" not in (r0, r1)
    source = ""
    if flip:
        source = "d_G" if (a["d_G"] < 0) != (b["d_G"] < 0) else "m_G"
    radius = abs(b["delta_F"])/2
    out = dict(device=d, scenario=s, axis=axis, mesh0=m0, level0=z0, mesh=m, level=z,
               last=int(last), rank0=r0, rank=r1, rank_flip=int(flip), flip_factor=source,
               delta_F0=a["delta_F"], delta_F=b["delta_F"], rank_radius=radius,
               gain_cad0=a["gain_cad"], gain_fab0=a["gain_fab"],
               max_gain_drift=max(dx, dy), sum_gain_drift=dx+dy,
               drift_within_radius=int(max(dx, dy) < radius),
               paired_drift_within_margin=int(dx+dy < 2*radius))
    out.update(b)
    out.update({"drift_"+k: b[k]-a[k] for k in OBS})
    # A mixed increment exists only on a measured four-corner rectangle.
    earlier = [n for n, j in rows if j == z and n < m and (n, z0) in rows] if axis == "vertical" else []
    n = max(earlier, default=None)
    out.update(interaction_mesh=n if n is not None else "")
    for k in ("gain_cad", "gain_fab", "delta_F"):
        out["interaction_"+k] = (out["drift_"+k] - (rows[n, z][k]-rows[n, z0][k])
                                 if n is not None else "")
    return out


def _crosses(r, field, target):
    if field == "delta_F":
        variants = VARIANTS
    elif field.startswith("F_"):
        variants = (field[2:],)
    else:
        return False
    for variant in variants:
        g = [row["gain_"+variant] for row in r]
        if min(g)-_tol(*g) <= target <= max(g)+_tol(*g):
            return True
    return False


def _orders(d, s, rows, z, meshes):
    last = {}
    for j in range(min(2, len(meshes)-1), len(meshes)):
        triple = meshes[max(0, j-2):j+1]
        records = [rows[m, z] for m in triple]
        head = [""]*(3-len(triple))
        for k in OBS:
            v = [r[k] for r in records]
            if len(v) == 3:
                result = richardson(triple, v, _crosses(records, k, TARGET[d]))
            else:
                result = dict(change12="", change23=v[-1]-v[0] if len(v) == 2 else "",
                              ratio="", ratio_min="", p="", extrapolated="",
                              correction="", status="insufficient")
            p_diff = extrap_diff = ""
            if k in last and last[k]["status"] == result["status"] == "candidate":
                p_diff = result["p"] - last[k]["p"]
                extrap_diff = result["extrapolated"] - last[k]["extrapolated"]
            last[k] = result
            a, b, c = head + triple
            x, y, w = head + v
            yield dict(device=d, scenario=s, level=z, quantity=k, last=int(j == len(meshes)-1),
                       mesh1=a, mesh2=b, mesh3=c, value1=x, value2=y, value3=w, **result,
                       change_p=p_diff, change_extrapolated=extrap_diff)


def tables(points):
    """Produce CSV-ready records without assuming a common support across scenarios.

    Require each point to have a matched fab/CAD partner. Missing *pairs* are
    allowed. Z0 is a separate 2.5D model and never a vertical refinement.
    """
    convergence, refinement = [], []
    for (d, s), rows in sorted(_index(points).items()):
        for z in sorted({j for _, j in rows}):
            meshes = sorted(m for m, j in rows if j == z)
            convergence.extend(_orders(d, s, rows, z, meshes))
            for n, m in pairwise(meshes):
                refinement.append(_refinement(d, s, rows, (n, z), (m, z), "horizontal", m == meshes[-1]))
        for m in sorted({i for i, _ in rows}):
            levels = sorted(z for i, z in rows if i == m and z > 0)
            for q, z in pairwise(levels):
                refinement.append(_refinement(d, s, rows, (m, q), (m, z), "vertical", z == levels[-1]))
    return dict(convergence=convergence, refinement=refinement)
