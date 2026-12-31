"""Matched concentrator ladders. All tail assumptions are conditional.

Input rows need device, variant, method, mesh, level, scenario, A, B.
A and B are the depth-integrated device and blank core matrices. Horizontal
and rectangular tails concern numerical sequences only, not physical bounds.
"""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations

import numpy as np

from . import gap_bound as gb


RATES = (.25, .5, .75, .9)
PAIRS = (("cad", "fab"), ("new", "cad"), ("new", "fab"))
SERIES = ("device", "variant", "reference", "scenario", "quantity")


def _index(records):
    raw = defaultdict(dict)
    blanks, keys = {}, {}
    for r in records:
        d, v, s, mode = (r[k] for k in ("device", "variant", "scenario", "method"))
        m, z = int(r["mesh"]), int(r["level"])
        if (d not in ("circ_conc", "comp_conc") or v not in ("cad", "fab", "new")
                or mode not in ("mac", "fit") or s not in ("N", "S", "R", "s", "r")
                or m < 1 or (z < 0 and not (mode == "fit" and z == -1))
                or m != float(r["mesh"]) or z != float(r["level"])):
            raise ValueError("Invalid grid, device, method or assembly")
        if "key" in r and keys.setdefault((d, v), r["key"]) != r["key"]:
            raise ValueError(f"Changed geometry for {d} {v}")
        key = d, mode, s, z, m
        if v in raw[key]:
            raise ValueError(f"Duplicate layout at {key}: {v}")
        a, b = (np.asarray(r[k], dtype=float) for k in ("A", "B"))
        for x in (a, b):
            if x.shape != (2, 2) or not np.isfinite(x).all() or not np.linalg.det(x) > 0:
                raise ValueError(f"Expected orientation-preserving response at {key}")
        if not np.array_equal(b, blanks.setdefault(key, b)):
            raise ValueError(f"Different backgrounds at {key}")
        raw[key][v] = a, b
    return raw


def _mid(band):
    # The endpoints are dyadic floats. Preserve both outward roundings when
    # testing whether adjacent increments allow a proposed contraction.
    if band.status == "unresolved":
        raise ValueError("Missing discrete observation")
    lo, hi = Fraction(band.lo), Fraction(band.hi)
    return (lo+hi)/2, (hi-lo)/2


def _cols(band, prefix=""):
    return {prefix+k: v for k, v in dict(lo=band.lo if band.status != "unresolved" else "",
                                        hi=band.hi if band.status != "unresolved" else "",
                                        status=band.status, sign=gb.compare(band)).items()}


def _ladders(raw):
    # Each series has its own common mesh support. In particular, nominal
    # solves on an unpaired finer grid never enter a gap loss or a rank.
    series = defaultdict(dict)
    for (d, mode, s, z, m), rows in sorted(raw.items()):
        nominal = raw.get((d, mode, "N", z, m), {})
        for v, ref in [(v, "") for v in sorted(rows)] + list(PAIRS):
            names = (v, ref) if ref else (v,)
            if not all(n in rows for n in names):
                continue
            base = ("delta_F", "delta_b", "separation", "midpoint") if ref else ("G", "b", "F")
            for q in base:
                series[d, v, ref, s, q, mode, z][m] = None
            if s != "N" and all(n in nominal for n in names):
                q = "delta_D" if ref else "D"
                series[d, v, ref, s, q, mode, z][m] = None

    @lru_cache(None)
    def channel(d, mode, s, z, meshes, v, rho):
        # rho=None means the exact arithmetic of recorded binary matrices
        # alone. Never infer PDE accuracy from this zero perturbation.
        mats = [raw[d, mode, s, z, m][v][0] if v else
                next(iter(raw[d, mode, s, z, m].values()))[1] for m in meshes]
        radius = 0 if rho is None else gb.matrix_tail(mats, rho)
        return mats[-1], radius

    @lru_cache(None)
    def bands(d, mode, s, z, meshes, v, ref, rho):
        bi, eb = channel(d, mode, s, z, meshes, "", rho)
        a, ea = channel(d, mode, s, z, meshes, v, rho)
        goal = gb.target(d)
        if not ref:
            return gb.metrics(a, bi, ea, eb, goal, proved=rho is None)
        other, eo = channel(d, mode, s, z, meshes, ref, rho)
        r = gb.paired(a, other, bi, ea, eo, eb, goal, proved=rho is None)
        left = bands(d, mode, s, z, meshes, v, "", rho)
        right = bands(d, mode, s, z, meshes, ref, "", rho)
        r["delta_b"] = gb.loss(left["b"], right["b"])
        return r

    def evaluate(key, meshes, rho):
        d, v, ref, s, q, mode, z = key
        r = bands(d, mode, s, z, meshes, v, ref, rho)
        if q in ("D", "delta_D"):
            nominal = bands(d, mode, "N", z, meshes, v, ref, rho)
            name = "separation" if ref else "G"
            return gb.loss(nominal[name], r[name])
        return r[q]

    for key, grid in series.items():
        for m in grid:
            grid[m] = _mid(evaluate(key, (m,), None))
    return series, evaluate


def _points(base, grid, meshes):
    prev = None
    for m in meshes:
        x, e = grid[m]
        # A midpoint of adjacent binary64 endpoints need not be representable.
        # Include the shift introduced by the printed binary64 centre.
        cx = float(x)
        rad = gb.scalar(e+abs(Fraction(cx)-x), proved=True).hi
        yield dict(base, mesh=m, last=int(m == meshes[-1]), value=cx,
                   rounding=rad, prev_mesh=prev or "",
                   drift=float(x-grid[prev][0]) if prev else "",
                   sign=gb.compare(gb.scalar(x, e, proved=True)))
        prev = m


def _sequence(base, grid, meshes, key, evaluate, cross):
    for scope in ("all", "last2"):
        support = meshes if scope == "all" else meshes[-2:]
        val, err = zip(*(grid[m] for m in support), strict=True)
        critical = ""
        if len(support) >= 2:
            margin = abs(val[-1])-err[-1]
            change = abs(val[-1]-val[-2])+err[-1]+err[-2]
            if margin > 0:
                critical = gb.scalar(margin/(margin+change), proved=True).lo
        for rho in RATES:
            scalar = gb.tail(val, rho, errors=err)
            matrix = evaluate(key, support, rho)
            cross[key[:5]+(key[-1], scope, rho)][key[-2]] = (support[-1], grid[support[-1]], scalar, matrix)
            yield dict(base, scope=scope, rho=rho, count=len(support), meshes=" ".join(map(str, support)),
                       mesh=support[-1], value=float(val[-1]), rho_last_sign=critical,
                       **_cols(scalar), **_cols(matrix, "matrix_"),
                       reason=scalar.notes if scalar.status == "unresolved" else "")


def _overlap(a, b):
    if "unresolved" in (a.status, b.status):
        return "unresolved"
    return "disjoint" if max(a.lo, b.lo) > min(a.hi, b.hi) else "overlap"


def _contains(a, point):
    if a.status == "unresolved":
        return ""
    x, e = point
    return int(a.lo <= x-e and x+e <= a.hi)


def _compare(cross):
    for key, both in sorted(cross.items()):
        if set(both) != {"mac", "fit"}:
            continue
        z, scope, rho = key[5:]
        m, x, left, lm = both["mac"]
        p, y, right, rm = both["fit"]
        # The no-gap Z1 pair shares vertical trial profiles. In a gap the
        # fitted calculation lacks the additional MAC interface mode. No
        # horizontal extrapolation can identify that modelling difference.
        same = z == 0 or (z == 1 and key[3] == "N")
        overlap = gb.crosscheck(left, right, same_target=same)
        mo = gb.crosscheck(lm, rm, same_target=same)
        yield dict(zip(SERIES, key[:5], strict=True), level=z, scope=scope, rho=rho, mac_mesh=m, fit_mesh=p,
                   mac_value=float(x[0]), fit_value=float(y[0]), fit_minus_mac=float(y[0]-x[0]),
                   common_modes=int(same), compatibility=_overlap(left, right) if same else "different_modes",
                   mac_covers_fit=_contains(left, y),
                   fit_covers_mac=_contains(right, x), **_cols(overlap),
                   matrix_compatibility=_overlap(lm, rm) if same else "different_modes",
                   **_cols(mo, "matrix_"))


def _rectangles(layers):
    """First use the finest two values on each axis, even if a corner is missing.

    If that rectangle is incomplete, also expose the finest complete lower
    rectangle. It does not silently replace the requested frontier.
    """
    zlist = sorted(layers)
    mlist = sorted(set().union(*(set(grid) for grid in layers.values())))
    frontier = tuple(mlist[-2:]), tuple(zlist[-2:])
    yield "frontier", *frontier
    complete = []
    for za, zb in combinations(zlist, 2):
        available = sorted(set(layers[za]) & set(layers[zb]))
        if len(available) >= 2:
            complete.append((tuple(available[-2:]), (za, zb)))
    if complete:
        best = max(complete, key=lambda r: (r[0][1], r[1][1], r[0][0], r[1][0]))
        if best != frontier:
            yield "lower", *best


def _joint(by_level):
    for key, layers in sorted(by_level.items()):
        base = dict(zip(SERIES, key[:5], strict=True), method=key[5])
        # Expose the finest actual vertical pair, even when it is at a much
        # coarser horizontal resolution than the target rectangle.
        common = [(m, zb, za) for za, zb in combinations(sorted(layers), 2)
                  for m in set(layers[za]) & set(layers[zb])]
        vm, vb, va = max(common, default=("", "", ""))
        dv = float(layers[vb][vm][0]-layers[va][vm][0]) if common else ""
        base.update(observed_mesh=vm, observed_level0=va, observed_level=vb, observed_drift_level=dv)
        for scope, ms, zs in _rectangles(layers):
            m0, m = (ms[0] if len(ms) == 2 else None), ms[-1]
            z0, z = (zs[0] if len(zs) == 2 else None), zs[-1]
            corners = [[layers.get(j, {}).get(i) for j in (z0, z)] for i in (m0, m)]
            n = sum(q is not None for row in corners for q in row)
            vals = [[q[0] if q is not None else None for q in row] for row in corners]
            err = [[q[1] if q is not None else None for q in row] for row in corners]
            a, b = vals[0]
            c, d = vals[1]
            for rho in RATES:
                rect = gb.rectangle(vals, rho, rho, mixed=(rho, rho), errors=err)
                # Widths conditional on the per-step hypotheses for this
                # recorded ladder. Algebraic, geometry and physical model
                # errors are separate and cannot be inferred from these.
                r = Fraction(rho)/(1-Fraction(rho))
                h = r*(abs(d-b)+err[0][1]+err[1][1]) if None not in (b, d) else None
                v = r*(abs(d-c)+err[1][0]+err[1][1]) if None not in (c, d) else None
                mixed = r*r*(abs(d-c-b+a)+sum(sum(row) for row in err)) if n == 4 else None
                full = gb.budget(horizontal=h, vertical=v, mixed=mixed)
                yield dict(base, scope=scope, mesh0=m0 or "", mesh=m, level0=z0 or "", level=z,
                           corners=n, rho=rho, value=float(d) if d is not None else "",
                           drift_mesh=float(d-b) if None not in (b, d) else "",
                           drift_level=float(d-c) if None not in (c, d) else "",
                           interaction=float(d-c-b+a) if n == 4 else "",
                           **_cols(rect), **_cols(full, "full_"), missing=full.notes)


def tables(records):
    """CSV-ready diagnostics for any available mesh support; no implicit padding."""
    series, evaluate = _ladders(_index(records))
    point_rows, tail_rows = [], []
    cross, positive = defaultdict(dict), defaultdict(dict)
    for key, grid in sorted(series.items()):
        mode, level = key[-2:]
        base = dict(zip(SERIES, key[:5], strict=True), method=mode, level=level)
        meshes = tuple(sorted(grid))
        point_rows.extend(_points(base, grid, meshes))
        tail_rows.extend(_sequence(base, grid, meshes, key, evaluate, cross))
        if level > 0:
            positive[key[:-1]][level] = grid
    return dict(limit_mesh=point_rows, limit_tail=tail_rows,
                limit_cross=list(_compare(cross)), limit_joint=list(_joint(positive)))
