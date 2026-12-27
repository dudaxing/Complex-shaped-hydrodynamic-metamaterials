"""Global two-condition exclusion for the complex concentrator.

--collect output/Restore1 reads already solved nominal fields. --write exports
the replay. No options replays compact tables, without full fields or solves.
"""
import argparse
from dataclasses import dataclass
from fractions import Fraction as Q
from math import exp, factorial, hypot, isqrt, sqrt
from pathlib import Path

import numpy as np

from .stop_model import ALL, DATA, EPS, TOL, read, scale, write_table

DEVICE = "comp_conc"
BG, H, FAB = "background", "inc", "fab"
TAGS = (BG, *ALL, FAB)
MESHES = (50, 60)
CORE = DATA / "restore_gain_gap_core.csv"
POINTS = DATA / "restore_gain_gap_points.csv"
BOUNDS = DATA / "restore_gain_gap_bounds.csv"
QDRAG = 3
ALPHA = Q(1, 1000)
T, P = 1-ALPHA, ALPHA/QDRAG
SPEED = Q(5075, 12)
TOLERANCE = Q("1e-10")
EPSILON = Q("0.10")
# Guard on archived scalar inputs, entrywise guard on each background core,
# and additive determinant allowance for the numerical passivity test.
OBS, ENTRY, DELTA = Q("1e-10"), Q("1e-14"), Q("2e-13")
GLO = sum(Q(1, 2**k*factorial(k)) for k in range(16))
GHI = GLO + Q(1, 2**16*factorial(16))/(1-Q(1, 34))


def det(x):
    return x[0, 0]*x[1, 1]-x[0, 1]*x[1, 0]


def adj(x):
    return np.array([[x[1, 1], -x[0, 1]], [-x[1, 0], x[0, 0]]])


def close(core, k, alpha=ALPHA):
    """Recover the core after fixed-lid leakage, divided by the common depth."""
    eye = np.eye(2, dtype=int)
    den = eye-alpha*QDRAG*k
    num = (1-alpha)*core+(alpha/QDRAG)*eye-alpha*k
    return num @ adj(den)/det(den)


def collect(root):
    from reproduction import geometry
    from .neighbor_fields import masks
    from .restore_mac import get
    from .stop_high import observe
    from .tol_response import couple
    core = masks(geometry, DEVICE)[0]
    for mesh in MESHES:
        bg = get(root, DEVICE, BG, mesh, "nominal")[0]
        for v in TAGS:
            x, meta, _ = get(root, DEVICE, v, mesh, "nominal")
            r = dict(mesh=mesh, variant=v, key=meta["key"], field_sha256=meta["field_sha256"])
            for name, a in (("core", x[core].mean(axis=0)), ("K", x.mean(axis=(0, 1)))):
                r.update(zip((name+j for j in ("xx", "xy", "yx", "yy")), a.flat, strict=True))
            for h in (0, 160):
                z = observe(DEVICE, couple(x, 2., h/800), couple(bg, 2., h/800))
                r.update({f"{key}{h}": z[key] for key in ("gain", "F", "J", "L", "E")})
            yield r


def matrix(row, name):
    return np.array([Q(row[name+j]) for j in ("xx", "xy", "yx", "yy")]).reshape(2, 2)


def core(row, h):
    if h not in (0, 160):
        raise ValueError("Only nominal and short160 share this comparison")
    a, k = matrix(row, "core"), matrix(row, "K")
    return close(a, k) if h else a


def validate(rows):
    if [(int(r["mesh"]), r["variant"]) for r in rows] != [(m, v) for m in MESHES for v in TAGS]:
        raise ValueError("Incomplete core bank")
    if (EPS != float(EPSILON) or TOL != float(TOLERANCE)
            or any(abs(scale(s)-float(SPEED)) > 1.e-10 for s in ("nominal", "short160"))):
        raise ValueError("Physical units or tolerance changed")
    if len({r["field_sha256"] for r in rows}) != len(rows):
        raise ValueError("Repeated field")
    for r in rows:
        k = matrix(r, "K").astype(float)
        if (not np.allclose(k, k.T, atol=1.e-9, rtol=0.)
                or np.linalg.eigvalsh(k)[0] < 0 or QDRAG*np.linalg.eigvalsh(k)[1] > 1+1.e-9
                or any(len(r[name]) != 64 for name in ("field_sha256", "key"))):
            raise ValueError("Invalid mobility or missing digest")
    if any(len({r["key"] for r in rows if r["variant"] == v}) != 1 for v in TAGS):
        raise ValueError("Cross-grid geometry mismatch")


def measurements(rows):
    for v in ALL+(FAB,):
        r = rows[v]
        line = dict(mesh=int(r["mesh"]), variant=v, key=r["key"])
        for h in (0, 160):
            b = core(rows[BG], h)
            c = (core(r, h) @ adj(b)/det(b)).astype(float)
            gain = sqrt(det(c))
            f = abs(gain-exp(.5))
            j = np.linalg.norm(c-exp(.5)*np.eye(2), 2)
            l = hypot(float(r[f"E{h}"]), j)
            recon = {f"{key}{h}": value for key, value in
                     (("gain", gain), ("F", f), ("J", j), ("L", l))}
            err = max(abs(float(r[k])-z) for k, z in recon.items())
            if not err < 1.e-11:
                raise ArithmeticError("Compact core does not reproduce direct metrics")
            line.update(recon, **{f"error{h}": err})
            for key in ("L", "F"):
                k = key+str(h)
                line["D"+k] = float(SPEED)*(float(r[k])-float(rows[H][k]))
        line["D"] = max(line["D"+s] for s in ("F0", "L0", "F160", "L160"))
        line["pass_D"] = int(line["D"] <= EPS+10*TOL)
        line["pass_F"] = int(float(r["F0"]) <= (1+TOL)*float(rows[FAB]["F0"]))
        yield line


@dataclass(frozen=True)
class Background:
    norm: Q
    lower: Q
    w: Q
    det_lo: Q
    det_hi: Q


def background(b):
    norm = max(max(abs(b).sum(axis=i)) for i in (0, 1))
    lower = min(b[0, 0], b[1, 1]) - abs(b[0, 1]+b[1, 0])/2
    w = (abs(b[0, 0]-b[1, 1])+abs(b[0, 1]+b[1, 0]))/2
    dx = 2*ENTRY
    radius = (2*norm+dx)*dx
    return Background(norm+dx, lower-dx, w+dx, det(b)-radius, det(b)+radius)


def passivity_guard():
    """Both determinant inequalities survive the tolerances in couple()."""
    eta = Q("2e-9")
    u, l = Q(".030"), Q(".005")
    q, a = QDRAG, ALPHA
    if min(l-q*u*u-a*(1+q*q*u*u)/(2*q), T*l-q*u*u) <= 0:
        raise ArithmeticError("Matrix comparison lost")
    linear = 2*a*(u+q*u*u)*eta
    da = a*a*(2/Q(q)+eta)*eta
    fwd = (linear+(1+q*q*u*u)*da)/(T-a*q*eta)**2
    rev = linear+(T+q*u)**2*da
    if max(fwd, rev) >= DELTA:
        raise ArithmeticError("Insufficient guard for accepted asymmetric mobilities")
    return l, u


def sqrt_hi(x):
    # Strict rational upper bound even at perfect squares.
    n = 10**20
    return Q(1+isqrt(x.numerator*n*n//x.denominator), n)


@dataclass(frozen=True)
class Problem:
    b: Background
    bs: Background
    f0: Q
    fs: Q
    l0: Q
    ls: Q
    fab: Q

    @classmethod
    def from_rows(cls, rows):
        return cls(background(core(rows[BG], 0)), background(core(rows[BG], 160)),
                   *(Q(rows[H][k])+OBS for k in ("F0", "F160", "L0", "L160")),
                   Q(rows[FAB]["F0"]))

    def certificate(self, eps=EPSILON, cap=None, r0=None, rs=None):
        d = (eps+10*TOLERANCE)/SPEED
        r0 = self.l0+d if r0 is None else r0
        rs = self.ls+d if rs is None else rs
        cap = (self.fab if cap is None else cap)+OBS
        lo, hi = passivity_guard()
        for b, r, t, p in ((self.b, r0, T, P), (self.bs, rs, 1, -P)):
            if (t*(GLO*b.lower-r*b.norm)+p < lo
                    or t*(GHI+r)*b.norm+abs(p) > hi):
                raise ArithmeticError("Outside the proved matrix comparison domain")
        u = GHI+min((1+TOLERANCE)*cap, self.f0+d)
        v = GLO-self.fs-d
        x = u*u*self.b.det_hi
        y = v*v*self.bs.det_lo
        w = GHI*self.b.w+r0*self.b.norm
        ws = GHI*self.bs.w+rs*self.bs.norm
        if min(x, y-P*P, v, self.bs.det_lo) <= 0:
            raise ArithmeticError("Invalid determinant range")
        # Rational tests: A > B*sqrt(C) iff A > 0 and A*A > B*B*C for B,C > 0.
        left = y-T*T*x-P*P-DELTA
        right = y-T*T*x+P*P-DELTA
        forward = left > 0 and left*left > 4*T*T*P*P*(x+w*w)
        reverse = right > 0 and right*right > 4*P*P*(y+ws*ws)
        gs = sqrt_hi((T*T*x+2*T*P*sqrt_hi(x+w*w)+P*P+DELTA)/self.bs.det_lo)
        return forward, reverse, gs, v


def excluded_through(predicate, upper):
    """Last excluded point on a 1e-9 lattice for a decreasing predicate."""
    n = 10**9
    left, right = 0, int(n*upper)
    if not predicate(Q(0)):
        return None
    if predicate(Q(right, n)):
        raise ValueError("Upper bracket excluded")
    while right > left+1:
        m = (left+right)//2
        if predicate(Q(m, n)):
            left = m
        else:
            right = m
    return float(Q(left, n))


def bounds(m, problem, pts):
    p = problem
    fwd, rev, gs, v = p.certificate()
    floor = SPEED*(GLO-p.fs-gs)
    eps_need = excluded_through(lambda e: any(p.certificate(e)[:2]), 2)
    cap_need = excluded_through(lambda c: any(p.certificate(cap=c)[:2]), Q(".010"))
    j_need = excluded_through(lambda r: p.certificate(r0=r)[0], Q(".50"))
    js_need = excluded_through(lambda r: p.certificate(rs=r)[1], Q(".50"))
    under_fab = [z for z in pts if z["pass_F"]]
    under_d = [z for z in pts if z["pass_D"]]
    both = sum(z["pass_F"]*z["pass_D"] for z in pts)
    if (fwd or rev) and both:
        raise ArithmeticError("Direct witness contradicts the exclusion")
    return dict(mesh=m, Ffab=float(p.fab), F0_pair_hi=float(p.f0+(EPSILON+10*TOLERANCE)/SPEED),
                R0=float(p.l0+(EPSILON+10*TOLERANCE)/SPEED),
                R160=float(p.ls+(EPSILON+10*TOLERANCE)/SPEED),
                gain160_lo_needed=float(v), gain160_hi=float(gs), DF160_lo=float(floor),
                excluded_forward=int(fwd), excluded_reverse=int(rev),
                radius_J0_excluded=j_need, radius_J160_excluded=js_need,
                Fcap_excluded=cap_need, Fcap_witness=min(z["F0"] for z in under_d),
                eps_excluded=eps_need, eps_witness=max(0., min(z["D"] for z in under_fab)),
                pass_D=len(under_d), pass_F=len(under_fab), pass_both=both)


def replay(rows):
    validate(rows)
    pts, boxes = [], []
    for m in MESHES:
        bank = {r["variant"]: r for r in rows if int(r["mesh"]) == m}
        batch = list(measurements(bank))
        pts.extend(batch)
        boxes.append(bounds(m, Problem.from_rows(bank), batch))
    return pts, boxes


def compare(path, table):
    for a, b in zip(read(path), table, strict=True):
        if a.keys() != b.keys():
            raise ValueError(f"Wrong columns in {path}")
        for k, v in b.items():
            if a[k] != ("" if v is None else str(v)):
                if not isinstance(v, (float, np.floating)) or not abs(float(a[k])-v) < 1.e-12:
                    raise ValueError(f"Mismatch for {path}, {k}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.collect:
        items = list(collect(args.collect.resolve()))
        if args.write:
            write_table(CORE, items)
        else:
            compare(CORE, items)
    points, result = replay(read(CORE))
    for path, table in ((POINTS, points), (BOUNDS, result)):
        if args.write:
            write_table(path, table)
        else:
            compare(path, table)
    for box in result:
        print(box)
