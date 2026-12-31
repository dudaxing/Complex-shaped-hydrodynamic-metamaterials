"""Variational bounds for global mobility, independent of computed flow fields.

The envelope uses dimension limits only. The polygon refinement uses the
frozen polygon at 2880 samples before any fit or wall discretization.
Pressure is the power-conjugate difference for the four-side open problem.
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
import math

import numpy as np

from .gap_bound import _round
from .gap_fitted import _geometry
from .neighbor_fields import geometry_id


PITCH_UM = 800
DRIVE = Q("0.00372") * Q("1.624e-6") / (60*Q("0.0008")**3)
DEPTH = {"N": (1600, 0), "s": (1600, 80), "S": (1600, 160),
         "r": (1680, 80), "R": (1760, 160)}
N = 50
SCALE = 2**28
MARGIN = 8


@dataclass(frozen=True)
class Profile:
    # Units are 1/SCALE in pitch coordinates, relative to the cell centre.
    lo: tuple
    hi: tuple
    area: Q  # proved lower area, square pitches
    radius: int  # inscribed square half-width, units of 1/SCALE


@lru_cache(None)
def _rotation(angle):
    """Nearest integers to scaled Taylor sums, each error below one unit."""
    t = Q(float(angle))
    if abs(t) > 2:
        raise ValueError("Angle outside the verified Taylor range")
    term, c, s = Q(1), Q(1), Q(0)
    for n in range(1, 20):
        term *= t/n
        if n % 2:
            s += term if n % 4 == 1 else -term
        else:
            c += term if n % 4 == 0 else -term
    if 2*SCALE*abs(t)**20 >= math.factorial(20):
        raise ArithmeticError("Taylor remainder")
    return round(c*SCALE), round(s*SCALE)


def _fan(xy):
    """Certified support and lower area for perturbations of integer vertices."""
    if np.max(np.abs(xy))+MARGIN >= SCALE//2:
        raise ValueError("Polygon has no proved separation from the cell edges")
    x, y = xy.T
    a, b = np.roll(x, -1), np.roll(y, -1)
    det = x*b-y*a
    count = np.count_nonzero((y <= 0) & (b > 0))
    margin = 4*SCALE*MARGIN
    if count != 1 or det.min() <= margin:
        raise ValueError("Unverified star fan or winding")
    n = len(xy)
    twice = (int(det.sum()) if int(det.max())*n < 2**63 else sum(map(int, det)))
    area = Q(twice-n*margin, 2*SCALE**2)
    # Every true boundary point has infinity norm at least this distance
    # to the supporting line. Winding one keeps the central square inside.
    radius = int(((det-margin)//(np.abs(a-x)+np.abs(b-y)+4*MARGIN)).min())
    return Profile(tuple(map(int, xy.min(axis=0)-MARGIN)),
                   tuple(map(int, xy.max(axis=0)+MARGIN)), area, radius)


@lru_cache(maxsize=4096)
def _profile(kind, params):
    if not 0 <= kind <= 5 or len(params) != 9 or min(params[:2]) <= 0:
        raise ValueError("Unknown or invalid source wall")
    w, h, angle = params[:3]
    if (kind == 3 and params[3] <= 0) or (kind == 5 and min(params[3:5]+params[6:]) <= 0):
        raise ValueError("Invalid source exponents")
    c, s = _rotation(angle)
    points = _geometry().shape_local_polygon(kind, params, n_pts=2880)
    if not np.isfinite(points).all() or np.abs(points).max() >= 1:
        raise ValueError("Vertices outside safe integer range")
    uv = np.floor(points*SCALE).astype(np.int64)
    xy = (uv @ np.array([[c, s], [-s, c]], dtype=np.int64))//SCALE
    # Include the rounded rotation used by the fitted code as well.
    ca, sa = math.cos(angle), math.sin(angle)
    rounded = points @ np.array([[ca, sa], [-sa, ca]])
    if np.max(np.abs(rounded*SCALE-xy)) >= MARGIN-1:
        raise ValueError("Rounded rotation exceeds the verified enclosure")
    polygon = _fan(xy)
    # A dimension-only fallback covers analytic curves with the same local
    # bounding box; no support or quadrature fit enters this estimate.
    u = math.ceil((max(w, h) if kind == 2 else w)*SCALE/2)
    v = math.ceil(h*SCALE/2)

    def extent(i, j):
        return ((abs(i)+1)*u+(abs(j)+1)*v+SCALE-1)//SCALE+2*MARGIN

    box = extent(c, s), extent(s, c)
    if any(a < -r or b > r for a, b, r in zip(polygon.lo, polygon.hi, box, strict=True)):
        raise ArithmeticError("Source polygon exceeds the dimension envelope")
    # Count only disjoint, unrotated rectangles known to lie in their cells.
    area = Q(w)*Q(h) if kind == 0 and angle == 0 and max(w, h) <= 1 else Q(0)
    radius = math.floor(min(w, h)*SCALE/2) if area else 0
    return Profile(tuple(-r for r in box), box, area, radius), polygon


def _slits(blocked):
    """Complement of projected closed obstacle intervals within [0,N]."""
    end = N*SCALE
    left = 0
    slits = []
    for lo, hi in sorted(blocked):
        a, b = max(0, lo), min(end, hi)
        if a >= b:
            continue
        if left < a:
            slits.append((Q(a-left, SCALE), left == 0))
        left = max(left, b)
    if left < end:
        slits.append((Q(end-left, SCALE), True))
    return tuple(slits)


def _log_short(q):
    """Upper bound for log on [1,2] by a finite atanh series."""
    if not 1 <= q <= 2:
        raise ValueError("Range reduction")
    y = (q-1)/(q+1)
    return 2*(sum((y**i/i for i in range(1, 20, 2)), Q(0))
              +y**21/(21*(1-y*y)))


@lru_cache(maxsize=4096)
def _wall(radius):
    """Unit-cell horizontal flux majorant around a known central square."""
    r, R = Q(radius, SCALE), Q(1, 2)
    if not 0 < r <= R:
        raise ValueError("No positive square")
    ratio = R/r
    powers = 0
    while ratio > 2:
        ratio /= 2
        powers += 1
    log = _log_short(ratio)+powers*_log_short(Q(2))
    integral = Q(8, 3)*(R**4*log-R**2*(R**2-r**2)+(R**4-r**4)/4)
    return Q(math.ceil(integral*2**40), 2**40)


def _geometry_data(pair):
    sid, params = pair
    if (sid.shape != (N, N) or params.shape != (N, N, 9) or not np.isfinite(params).all()
            or sid.dtype.kind not in "iu" or params.dtype != np.float64):
        raise ValueError("Wrong source device geometry")
    bounds = [[set(), set()], [set(), set()]]
    solid = [Q(0), Q(0)]
    usable = [[Q(0), Q(0), Q(0)] for _ in range(2)]
    for ij in np.ndindex(sid.shape):
        profiles = _profile(int(sid[ij]), tuple(map(float, params[ij])))
        for k, p in enumerate(profiles):
            solid[k] += p.area
            if p.radius:
                usable[k][0] += 1
                usable[k][1] += p.area
                usable[k][2] += _wall(p.radius)
            for axis in (0, 1):
                # Matrix indexing is (x,y). Flow along x projects onto y.
                j = 1-axis
                center = ij[j]*SCALE+SCALE//2
                bounds[k][axis].add((center+p.lo[j], center+p.hi[j]))
    return {(domain, axis): (_slits(bounds[k][i]), solid[k]/N**2,
                              tuple(a/N**2 for a in usable[k]))
            for k, domain in enumerate(("envelope", "polygon"))
            for i, axis in enumerate(("x", "y"))}


def _channel(length, free, height):
    """Optimized polynomial trial. A free outer wall is a symmetry plane."""
    width = length*2 if free else length
    f = Q(5, 72)*width**3*height**3/(width**2+height**2)
    return f/2 if free else f


def _sum_channels(slits, height):
    return sum((_channel(w, free, height) for w, free in slits), Q(0))/N


def _energy(slits, solid, t, gap, wall=(Q(0), Q(0), Q(0))):
    if not 0 <= solid <= 1 or not 0 <= gap < t:
        raise ValueError("Invalid domain")
    empty, top = t**3/12, gap**3/12
    # Lower layer channels plus an independent trial in the open gap.
    split = _sum_channels(slits, t-gap)+top
    # Full channels plus the gap. Account for their vertical shear cross term.
    channels = _sum_channels(slits, t)
    ratio = top/empty
    if channels > empty:
        raise ValueError("Overlapping trial channels")
    joint = channels
    if gap:
        joint += (top-ratio*channels)**2/(top-ratio**2*channels)
    lower = max(split, joint)
    vertical = empty*(1-solid)+top*solid
    # In cells with an inscribed square, combine two equilibrated fluxes.
    frac, part, cost = wall
    if not 0 <= part <= min(frac, solid) or cost < 0 or frac > 1:
        raise ValueError("Invalid cell wall certificate")
    s = t-gap
    V = empty*(frac-part)+top*part
    H = s*cost+frac*gap**3/3
    J = top*frac+(frac-part)*s*gap**2/4
    mix = (V*H-J**2)/(V+H-2*J) if J < min(V, H) else min(V, H)
    upper = vertical-V+mix
    if not 0 <= lower <= upper or not upper:
        raise ArithmeticError("Energy enclosure is inconsistent")
    return dict(K_lo=_round(lower, False), K_hi=_round(upper, True),
                dP_lo=_round(DRIVE/upper, False), dP_hi=_round(DRIVE/lower, True) if lower else "",
                solid_fraction_lo=_round(solid, False), n_strips=len(slits),
                open_fraction_lo=_round(sum((w for w, _ in slits), Q(0))/N, False),
                K_full_channel=_round(channels, False), K_tip_only=_round(top, False),
                K_lower_split=_round(split, False), K_lower_joint=_round(joint, False),
                K_empty=_round(empty, True), K_vertical=_round(vertical, True),
                wall_fraction=_round(frac, False))


def bounds(pair, scenario):
    """Produce both enclosure families in both axial directions."""
    return _evaluate(_geometry_data(pair), scenario)


def _evaluate(data, scenario):
    depth, gap = DEPTH[scenario]
    t, b = Q(depth, PITCH_UM), Q(gap, PITCH_UM)
    return {(family, axis): _energy(slits, frac, t, b, wall)
            for (family, axis), (slits, frac, wall) in data.items()}


def tables(rows, layouts):
    """Bounds depend only on the geometry; observations are overlaid separately."""
    groups = defaultdict(list)
    tag_keys = {}
    for r in rows:
        d, v, tag, key, s = (r[k] for k in ("device", "variant", "tag", "key", "scenario"))
        if (d not in ("comp_conc", "circ_conc") or s not in DEPTH or
                v not in ("cad", "fab", "new") or (v in ("cad", "fab") and tag != v)
                or tag_keys.setdefault((d, v), (tag, key)) != (tag, key)):
            raise ValueError("Unexpected layout, scenario or key")
        groups[d, v, tag, key].append(r)
    panels, compare = [], []
    for (d, v, tag, key), group in sorted(groups.items()):
        meta, pair, _ = layouts[d][tag]
        if (meta["key"] != key or geometry_id(*pair) != key or
                meta["tag"] != tag or meta["device"] != d):
            raise ValueError("Wrong energy witness geometry")
        data = _geometry_data(pair)
        grid = {}
        for s in sorted({r["scenario"] for r in group}):
            grid[s] = _evaluate(data, s)
            depth, gap = DEPTH[s]
            for (family, axis), b in grid[s].items():
                panels.append(dict(device=d, variant=v, tag=tag, key=key, scenario=s,
                                   depth_um=depth, gap_um=gap, axis=axis, domain=family, **b))
        seen = set()
        for r in group:
            s, k, m, z = (r[t] for t in ("scenario", "method", "mesh", "level"))
            if (s, k, m, z) in seen:
                raise ValueError("Duplicate global observation")
            seen.add((s, k, m, z))
            field = np.asarray(r["u"], dtype=float)
            if field.shape != (N, N, 2, 2) or not np.isfinite(field).all():
                raise ValueError("Unexpected depth-integrated field")
            obs = field.mean(axis=(0, 1))
            for i, axis in enumerate(("x", "y")):
                x = float(obs[i, i])
                if not 0 < x < math.inf:
                    raise ValueError("Invalid global response")
                record = dict(device=d, variant=v, tag=tag, key=key, scenario=s,
                              method=k, mesh=m, level=z, axis=axis, K=x, dP_Pa=float(DRIVE)/x)
                for family in ("envelope", "polygon"):
                    b = grid[s][family, axis]
                    record["within_"+family] = int(b["K_lo"] <= x <= b["K_hi"])
                compare.append(record)
    return dict(energy_bounds=panels, energy_compare=compare)
