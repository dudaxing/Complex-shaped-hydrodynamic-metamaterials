"""Intervals for the locked two-load concentrators. No PDE solve or fit.

'certified' means the stated mathematical target under supplied proved bounds.
It does not validate a caller's model, geometry or identification of the limit.
All float inputs are treated as their binary values, never as error-free PDE data.
See GAP_BOUND_ZH.md for hypotheses and the direction of each difference.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import inf, isfinite, isqrt, nextafter

import numpy as np


@dataclass(frozen=True)
class Band:
    lo: float
    hi: float
    status: str
    notes: str = ""

    def __post_init__(self):
        if self.status not in ("certified", "conditional", "unresolved"):
            raise ValueError("unknown certificate status")
        if self.status == "unresolved":
            if (self.lo, self.hi) != (-inf, inf):
                raise ValueError("unresolved intervals cannot carry finite estimates")
        elif not (isfinite(self.lo) and isfinite(self.hi) and self.lo <= self.hi):
            raise ValueError("invalid interval")

    def record(self, prefix=""):
        return {prefix+k: v if not isinstance(v, float) or isfinite(v) else ""
                for k, v in vars(self).items()}


def unknown(reason):
    return Band(-inf, inf, "unresolved", reason)


def _q(x):
    if isinstance(x, (bool, np.bool_)):
        raise ValueError("boolean is not a numerical bound")
    if isinstance(x, (int, np.integer)):
        return Q(int(x))
    if isinstance(x, (Q, str)):
        return Q(x)
    if not isfinite(x):
        raise ValueError("finite numbers required")
    return Q(*x.as_integer_ratio())


def _nonneg(x):
    q = _q(x)
    if q < 0:
        raise ValueError("negative radius")
    return q


def _sqrt(x):
    """Lower and upper dyadic bounds by integer square root."""
    x = _nonneg(x)
    n, d = x.numerator, x.denominator
    bits = max(0, 128+(d.bit_length()-n.bit_length()+1)//2)
    z = isqrt((n << (2*bits))//d)
    lo = Q(z, 1 << bits)
    return lo, lo if lo*lo == x else Q(z+1, 1 << bits)


def _round(q, up):
    y = float(q)
    if up and _q(y) < q:
        return nextafter(y, inf)
    if not up and _q(y) > q:
        return nextafter(y, -inf)
    return y


def _band(lo, hi, proved, reason):
    return Band(_round(lo, False), _round(hi, True),
                "certified" if proved else "conditional", reason)


def _all(*bands):
    return all(i.status == "certified" for i in bands)


def _missing(*bands):
    return any(i.status == "unresolved" for i in bands)


def _end(a):
    return _q(a.lo), _q(a.hi)


def _radius(x, proved):
    if x is None:
        return unknown("missing radius")
    if isinstance(x, Band):
        if x.status != "unresolved" and x.lo < 0:
            raise ValueError("negative radius")
        return x
    return _band(0, _nonneg(x), proved, "input radius")


def target(device):
    """True CAD target, with a geometric remainder for exp(1/2)."""
    if device == "circ_conc":
        return Band(1.5, 1.5, "certified", "3/2")
    if device != "comp_conc":
        raise ValueError("unknown concentrator")
    s = term = Q(1)
    for i in range(1, 25):
        term /= 2*i
        s += term
    return _band(s, s+term/50/(1-Q(1, 52)), True, "exp(1/2) Taylor enclosure")


def scalar(value, radius=0, *, proved=False):
    """Enclose a value with an absolute error. Radius may itself be a Band."""
    r = _radius(radius, proved)
    if _missing(r):
        return r
    v, e = _q(value), _q(r.hi)
    return _band(v-e, v+e, _all(r), r.notes)


def compare(band):
    """Interval sign only. Always retain the status separately."""
    if band.lo > 0:
        return "positive"
    if band.hi < 0:
        return "negative"
    return "tie" if band.lo == band.hi == 0 else "undecided"


def loss(g0, gg):
    """Signed loss D=G_nominal-G_gap; also general interval subtraction."""
    if _missing(g0, gg):
        return unknown("unbounded difference")
    x, y = _end(g0)
    a, b = _end(gg)
    return _band(x-b, y-a, _all(g0, gg), "first minus second")


def transfer(base, correction):
    """Translate a reference interval by a signed model or geometry discrepancy."""
    if _missing(base, correction):
        return unknown("unbounded transfer")
    x, y = _end(base)
    a, b = _end(correction)
    return _band(x+a, y+b, _all(base, correction), "reference plus discrepancy")


def crosscheck(left, right, *, same_target=True):
    """Both paths must address the same physical observable and limiting domain."""
    if not same_target or _missing(left, right):
        return unknown("no comparable pair of finite bounds")
    lo, hi = max(left.lo, right.lo), min(left.hi, right.hi)
    if lo > hi:
        return unknown("disjoint intervals: check assumptions, pairing and target")
    return _band(lo, hi, _all(left, right), "intersection for the same target")


def budget(*, algebraic=None, horizontal=None, vertical=None, mixed=None,
           geometry=None, model=None, proved=False):
    """Triangle bound. Use explicit zeros only for justified zero terms."""
    values = dict(algebraic=algebraic, horizontal=horizontal, vertical=vertical,
                  mixed=mixed, geometry=geometry, model=model)
    radii = {k: _radius(x, proved) for k, x in values.items()}
    missing = [k for k, r in radii.items() if _missing(r)]
    if missing:
        return unknown("unbounded: "+", ".join(missing))
    return _band(0, sum(_q(r.hi) for r in radii.values()), _all(*radii.values()),
                 "sum of six radii")


def _matrix(a, shape=(2, 2)):
    x = np.asarray(a, dtype=object)
    if x.ndim != 2 or not x.size or (shape is not None and x.shape != shape):
        raise ValueError("matrix dimensions")
    return np.array([_q(t) for t in x.flat], dtype=object).reshape(x.shape)


def _det(a):
    return a[0, 0]*a[1, 1]-a[1, 0]*a[0, 1]


def _sv(a):
    """det, bounds on sigma_max, lower bound on sigma_min and upper nuclear norm."""
    det = _det(a)
    sq = sum(t*t for t in a.flat)
    p, q = _sqrt(sq+2*abs(det))
    r, s = _sqrt(sq-2*abs(det))
    return det, (p+r)/2, (q+s)/2, max(Q(0), (p-s)/2), q


def _tail(values, rho, errors, proved, matrix):
    xs = [_matrix(x) if matrix else _q(x) for x in values]
    if len(xs) < 2 or rho is None:
        return unknown("need two levels and an independent contraction hypothesis")
    r = _nonneg(rho)
    if r >= 1:
        return unknown("no contracting tail")
    if errors is None:
        errors = [0]*len(xs)
    es = [_radius(u, proved) for u in errors]
    if len(es) != len(xs):
        raise ValueError("one algebraic radius per observation")
    if _missing(*es):
        return unknown("missing observation radius")
    upper = None
    for j in range(1, len(xs)):
        diff = xs[j]-xs[j-1]
        lo, hi = _sv(diff)[1:3] if matrix else (abs(diff), abs(diff))
        err = _q(es[j].hi)+_q(es[j-1].hi)
        upper = hi+err if upper is None else min(upper*r, hi+err)
        if lo-err > upper:
            return unknown("ladder contradicts the proposed contraction")
    e = _q(es[-1].hi)+r*upper/(1-r)
    strict = proved and _all(*es)
    reason = "same-family limit with contraction on supplied ladder and all later steps"
    if matrix:
        return _band(0, e, strict, reason)
    return _band(xs[-1]-e, xs[-1]+e, strict, reason)


def tail(values, rho=None, *, errors=None, proved=False):
    """Scalar limit, one discretization family, oldest to finest."""
    return _tail(values, rho, errors, proved, False)


def matrix_tail(mats, rho=None, *, errors=None, proved=False):
    """Spectral-norm distance of a 2x2 matrix limit to the final supplied matrix."""
    return _tail(mats, rho, errors, proved, True)


def rectangle(values, rho_h=None, rho_z=None, *, mixed=None, errors=None, proved=False):
    """Four-corner scalar bound. Rows refine horizontally and columns vertically.

    mixed=(rho_mh, rho_mz) controls all future mixed second differences.
    The four observations alone provide neither these rates nor completeness.
    """
    if mixed is None or rho_h is None or rho_z is None:
        return unknown("need horizontal, vertical and mixed contraction hypotheses")
    samples = np.asarray(values, dtype=object)
    if samples.shape != (2, 2) or any(x is None for x in samples.flat):
        return unknown("incomplete rectangle")
    a, b, c, d = map(_q, samples.flat)
    rates = (rho_h, rho_z, *mixed)
    if any(x is None for x in rates):
        return unknown("missing mixed rate")
    rates = [_nonneg(x) for x in rates]
    if len(rates) != 4 or max(rates) >= 1:
        return unknown("no summable mixed remainder")
    h, z, u, v = (r/(1-r) for r in rates)
    if errors is None:
        errors = [[0, 0], [0, 0]]
    arr = np.asarray(errors, dtype=object)
    if arr.shape != (2, 2):
        raise ValueError("one radius per corner")
    es = [_radius(x, proved) for x in arr.flat]
    if _missing(*es):
        return unknown("missing corner error")
    ea, eb, ec, ed = [_q(x.hi) for x in es]
    r = (ed+h*(abs(d-b)+ed+eb)+z*(abs(d-c)+ed+ec)
         +u*v*(abs(d-c-b+a)+ea+eb+ec+ed))
    return _band(d-r, d+r, proved and _all(*es), "two single tails plus mixed tail")


def residual_radius(system, solution, rhs, observable, inverse):
    """Verified algebraic bound for a small real linear system.

    A possibly rough approximate left inverse is sufficient if the Neumann
    test succeeds. All matrix products are exact rational operations. The
    result applies to this system only, not a PDE or a different stencil.
    """
    a, x, f, l, m = [_matrix(v, None) for v in (system, solution, rhs, observable, inverse)]
    n = len(a)
    if (a.shape != (n, n) or m.shape != a.shape or x.shape != f.shape or
            len(x) != n or l.shape[1] != n):
        raise ValueError("incompatible algebraic system")
    r = np.eye(n, dtype=int)-m@a
    eta = max(abs(r).sum(axis=1))
    if eta >= 1:
        return unknown("approximate inverse fails contraction")
    h = m@(f-a@x)
    rem = abs(l@r).sum(axis=1)[:, None]*abs(h).max(axis=0)[None, :]/(1-eta)
    sq = sum(t*t for t in (abs(l@h)+rem).flat)
    return _band(0, _sqrt(sq)[1], True, "algebraic observation only")


def planar_radius(rel_x, rel_y, mesh, core_area, depth=2, *, path=None, proved=False):
    """Full-height Z0 open MAC only. Inputs are relative saddle residual bounds.

    The output radius is for a depth-integrated mean over whole pitches.
    path, when given, must bound the path from each retained pressure node
    to ground including the final open face. This bound does not require an
    inf-sup estimate from a fit or a second linear solve.
    """
    m, a, t = map(_nonneg, (mesh, core_area, depth))
    if not (m >= 1 and m.denominator == 1 and 0 < a <= 2500 and t > 0):
        raise ValueError("invalid MAC grid or core")
    n = (50*m)**2
    length = n if path is None else _nonneg(path)
    if length < 1:
        raise ValueError("a path includes the open face")
    x, y = _radius(rel_x, proved), _radius(rel_y, proved)
    if _missing(x, y):
        return unknown("missing saddle residual")
    q = 12/t**2
    energy = max(2*m*m/q, (80+q/m**2)*n*min(n, length))
    residual = (50/m)**2*(_q(x.hi)**2+_q(y.hi)**2)
    e = _sqrt(t**2/(q*a)*energy*residual)[1]
    return _band(0, e, proved and _all(x, y), "Z0 MAC before gap transfer, algebraic only")


def closure_radius(A, err_a, err_k, gap, depth=2, *, proved=False):
    """Propagate full-height integrated core and global errors through 2.5D.

    A is the approximate full-height core tensor at the specified plate depth.
    Both lengths use pitch units. Requires a passive true full-height mobility.
    """
    b, t = _nonneg(gap), _nonneg(depth)
    if not b < t:
        raise ValueError("gap must be below plate height")
    ea, ek = _radius(err_a, proved), _radius(err_k, proved)
    if not b:
        return ea
    if _missing(ea, ek):
        return unknown("unbounded full-height response")
    alpha = (b/t)**3
    empty = t**3/12
    k = alpha*_q(ek.hi)/empty
    if k >= 1-alpha:
        return unknown("uncertain gap transfer resolvent")
    size = _sv(_matrix(A)-np.eye(2, dtype=int)*empty)[2]
    return _band(0, _q(ea.hi)+size*k/(1-alpha-k), proved and _all(ea, ek),
                 "2.5D sensitivity only, not a 3D model-error bound")


def stokes_radius(stress, equilibrium, core_area, depth=2, *, proved=False):
    """Integrated core response, exactly solenoidal trial and open-traction stress.

    Both residuals must bound the combined L2 norms over the two loads.
    """
    a, t = _nonneg(core_area), _nonneg(depth)
    if not a or not t:
        raise ValueError("positive area and depth required")
    x, y = (_radius(v, proved) for v in (stress, equilibrium))
    if _missing(x, y):
        return unknown("missing admissible Stokes reconstruction")
    e = _q(x.hi)+t*_q(y.hi)/3  # pi>3 in the vertical Poincare inequality
    return _band(0, e*_sqrt(t**3/(12*a))[1], proved and _all(x, y),
                 "continuum Stokes bound on the reconstructed domain")


def geometry_radius(delta_k, core_area, depth=2, *, delta_core=None,
                    plate_area=2500, proved=False):
    """Domain sandwich. delta_k bounds the mobility jump of the two extremes.

    Optional delta_core bounds the compliance jump under core-only forces.
    Use area in square pitches and the largest admissible depth in pitches.
    """
    a, t, s = map(_nonneg, (core_area, depth, plate_area))
    if not (0 < a <= s and t > 0):
        raise ValueError("invalid domain")
    k = _radius(delta_k, proved)
    h = _radius(delta_core, proved) if delta_core is not None else _band(
        0, t**3/12, True, "empty slab")
    if _missing(k, h):
        return unknown("unbounded sandwich compliance")
    jump = _sqrt(s/a*_q(k.hi)*_q(h.hi))[1]
    return _band(0, jump, proved and _all(k, h), "nested domains and compatible loads required")


def _root_det(a, error):
    """Range of sqrt(det(true A)) over an operator-norm ball."""
    det, _, _, small, nuclear = _sv(a)
    if det <= 0 or small <= error:
        return None
    lower = det-error*nuclear+error**2
    if lower <= 0:
        return None
    return _sqrt(lower)[0], _sqrt(det+error*nuclear+error**2)[1]


def _goal(goal):
    if isinstance(goal, Band):
        return goal
    return scalar(goal, proved=True)


def _abs_interval(lo, hi):
    return max(0, lo, -hi), max(-lo, hi)


def absolute_error(gain, goal):
    goal = _goal(goal)
    if _missing(goal, gain):
        return unknown("missing target or gain")
    d = loss(gain, goal)
    return _band(*_abs_interval(*_end(d)), _all(goal, gain), "absolute gain error")


def metrics(A, B, err_a, err_b, goal, *, proved=False):
    """G, nonconformality b and absolute gain error F from core matrices."""
    a, b = _matrix(A), _matrix(B)
    ea, eb = (_radius(v, proved) for v in (err_a, err_b))
    failure = unknown("missing radius or no orientation-preserving enclosure")
    if not _missing(ea, eb):
        x, y = _q(ea.hi), _q(eb.hi)
        numer, denom = _root_det(a, x), _root_det(b, y)
        if numer and denom:
            ok = _all(ea, eb)
            gain = _band(numer[0]/denom[1], numer[1]/denom[0], ok, "determinant bounds")
            inv = np.array([[b[1, 1], -b[0, 1]], [-b[1, 0], b[0, 0]]], dtype=object)/_det(b)
            c = a@inv
            rad = (x+_sv(c)[2]*y)/(_sv(b)[3]-y)
            lo, hi = _sqrt(((c[0, 0]-c[1, 1])**2+(c[0, 1]+c[1, 0])**2)/4)
            nc = _band(max(0, lo-rad), hi+rad, ok, "spectral perturbation")
            return {"G": gain, "b": nc, "F": absolute_error(gain, goal)}
    return dict.fromkeys(("G", "b", "F"), failure)


def _rank_interval(cad, fab, inv_bg, goal, proved):
    """Optimize |a_c*z-gamma|-|a_f*z-gamma| with shared z and gamma."""
    if _missing(goal):
        return goal
    low, high = _end(goal)
    u, v = inv_bg
    corners = {(z, y) for z in (u, v) for y in (low, high)}
    for a, b in (cad, fab):
        for k in (a, b, (a+b)/2):
            corners.update((z, k*z) for z in (u, v) if low <= k*z <= high)
            if k:
                corners.update((y/k, y) for y in (low, high) if u <= y/k <= v)
    lower, upper = [], []
    for z, y in corners:
        c, d = _abs_interval(z*cad[0]-y, z*cad[1]-y)
        e, f = _abs_interval(z*fab[0]-y, z*fab[1]-y)
        lower.append(c-f)
        upper.append(d-e)
    return _band(min(lower), max(upper), proved and _all(goal), "CAD minus fab absolute error")


def rank(gc, gf, goal):
    """CAD minus fab F, retaining a shared target interval."""
    if _missing(gc, gf):
        return unknown("missing gain enclosure")
    return _rank_interval(_end(gc), _end(gf), (Q(1), Q(1)), _goal(goal), _all(gc, gf))


def paired(Ac, Af, B, err_c, err_f, err_b, goal, *, proved=False):
    """Use one matched background for two layouts in a common scenario."""
    errs = [_radius(x, proved) for x in (err_c, err_f, err_b)]
    goal = _goal(goal)
    failed = dict.fromkeys(("delta_F", "separation", "midpoint"),
                           unknown("paired determinant or uncertainty unresolved"))
    if _missing(*errs, goal):
        return failed
    bounds = [_root_det(_matrix(a), _q(e.hi))
              for a, e in zip((Ac, Af, B), errs, strict=True)]
    if None in bounds:
        return failed
    cad, fab, bg = bounds
    inv = (1/bg[1], 1/bg[0])
    d = [s*z for s in (cad[0]-fab[1], cad[1]-fab[0]) for z in inv]
    g, h = _end(goal)
    lo = (cad[0]+fab[0])*inv[0]/2-h
    hi = (cad[1]+fab[1])*inv[1]/2-g
    return dict(delta_F=_rank_interval(cad, fab, inv, goal, _all(*errs)),
                separation=_band(min(d), max(d), _all(*errs), "G_CAD minus G_fab"),
                midpoint=_band(lo, hi, _all(*errs, goal), "gain midpoint minus target"))
