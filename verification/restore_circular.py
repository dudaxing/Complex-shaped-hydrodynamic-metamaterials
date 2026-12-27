"""Circular concentrator, two fine grids. Read-only MAC reuse and offline proof.

--collect output/Restore1 compares the compact inputs to existing direct fields.
Add --write to regenerate the compact and derived tables. With no flags, replay.
"""
import argparse
from fractions import Fraction as Q
from math import hypot, sqrt
from pathlib import Path

import numpy as np

from . import restore_gain_gap as gap
from .neighbor_fields import geometry_id, masks
from .stop_model import ALL, DATA, load, read, write_table

DEVICE = "circ_conc"
GOAL = Q(3, 2)
KAPPA = Q("0.00150")
NOMS = tuple(f"{arm}{i}" for arm in ("coupled", "coarse") for i in range(4))
TAGS = gap.TAGS+NOMS
CORE, POINTS, BOUNDS = (DATA/f"restore_circular_{s}.csv" for s in ("core", "points", "bounds"))


def collect(root):
    from reproduction import geometry
    from .restore_batch import owner
    from .restore_mac import get
    from .stop_high import observe
    from .tol_response import couple

    owners = owner(root, DEVICE)
    mask = masks(geometry, DEVICE)[0]
    for m in gap.MESHES:
        bg = get(root, DEVICE, gap.BG, m, "nominal")[0]
        for v in TAGS:
            who = owners.get(v, v)
            x, meta, _ = get(root, DEVICE, who, m, "nominal")
            z = dict(mesh=m, variant=v, owner=who, key=meta["key"], field_sha256=meta["field_sha256"])
            for name, u in (("core", x[mask].mean(axis=0)), ("K", x.mean(axis=(0, 1)))):
                z.update(zip((name+j for j in ("xx", "xy", "yx", "yy")), u.flat, strict=True))
            for h in (0, 160):
                p = observe(DEVICE, couple(x, 2., h/800), couple(bg, 2., h/800))
                z.update({f"{key}{h}": p[key] for key in ("gain", "F", "J", "L", "E")})
            yield z


def perimeter():
    x = np.ones((50, 50), bool)
    x[6:-6, 6:-6] = False
    return x


def protected(pair):
    sid, p = pair
    band = perimeter()
    return np.all(sid[band] == 0) and np.all(p[band] == [.56, .56, 0, 0, 0, 0, 0, 0, 0])


def validate(rows):
    from reproduction import geometry
    from .active_mac import _goal
    from .balance_model import historic
    from .limit_wall import uniform

    gap.validate([r for r in rows if r["variant"] in gap.TAGS])
    if ([(int(r["mesh"]), r["variant"]) for r in rows] !=
            [(m, v) for m in gap.MESHES for v in TAGS]):
        raise ValueError("Incomplete nominal field archive")
    if (not np.array_equal(_goal(DEVICE), float(GOAL)*np.eye(2))
            or (masks(geometry, DEVICE)[1] & perimeter()).any()):
        raise ValueError("Circular target or protected region changed")
    layouts = {v: pair for (d, v), pair in load(DATA/"restore_designs.npz").items()
               if d == DEVICE and v in ALL}
    layouts[gap.FAB] = historic()[DEVICE, gap.FAB]
    layouts[gap.BG] = uniform()
    records = [r for r in read(DATA/"restore_screen.csv") if r["device"] == DEVICE]
    if len(records) != 8 or any(q["tag"] != q["owner"] for q in records):
        raise ValueError("Expected eight distinct nominal check fields")
    menu = load(DATA/"restore_candidates.npz")
    for q in records:
        v = q["tag"]
        pair = menu[DEVICE, f"{q['anchor']}_{int(q['index']):02d}"]
        if geometry_id(*pair) != q["key"]:
            raise ValueError("Candidate differs from the screened geometry")
        layouts[v] = pair
    keys = {v: geometry_id(*pair) for v, pair in layouts.items()}
    if (len(set(keys.values())) != len(TAGS) or not all(map(protected, layouts.values()))
            or len({r["field_sha256"] for r in rows}) != len(rows)):
        raise ValueError("Changed perimeter or duplicate geometry/field")
    for r in rows:
        k = gap.matrix(r, "K").astype(float)
        lo, hi = np.linalg.eigvalsh(k)
        if (r["key"] != keys[r["variant"]] or r["variant"] != r["owner"]
                or len(r["field_sha256"]) != 64 or not np.allclose(k, k.T, atol=1.e-9, rtol=0.)
                or lo < float(KAPPA) or gap.QDRAG*hi > 1+1.e-9):
            raise ValueError("Unexpected geometry, owner or non-passive matrix")


def trial(m):
    """Half of a straight through-slot in the protected six-pitch frame."""
    if m not in gap.MESHES:
        raise ValueError("The cut and strip counts require M50 or M60")
    n = int(Q(".22")*m)
    alpha = Q(".22")*m-n+Q(".49")
    # Even if the two extreme x-faces on each square are counted as cut.
    if 2*int(Q(".28")*m)+1 > Q(".6")*m:
        raise ArithmeticError("Too many possible wall crossings")
    w = 1+Q(".6")*(1/alpha-1)
    z = [(n+Q(".2"))**2-(j+Q(".5"))**2 for j in range(n)]
    energy = (sum((y-x)**2 for x, y in zip(z[:-1], z[1:], strict=True))
              + w*z[-1]**2+Q(gap.QDRAG, m*m)*sum(x*x for x in z))
    k = 22*sum(z)**2/(50*m**3*energy)
    if k < KAPPA:
        raise ArithmeticError("Protected channels no longer certify the proposed lower bound")
    return z, energy, k


def adjusted_alpha(k):
    """Factor out k I before applying the passive determinant inequalities."""
    if not 0 <= k <= Q(".002"):
        raise ValueError("Outside the admitted mobility interval")
    return gap.ALPHA*(1-gap.QDRAG*k)/(1-gap.ALPHA*gap.QDRAG*k)


def certificate(p, k=KAPPA, eps=gap.EPSILON, cap=None):
    # Unlike the complex concentrator, the target is the exact rational 3/2.
    d = (eps+10*gap.TOLERANCE)/gap.SPEED
    r, rs = p.l0+d, p.ls+d
    cap = (p.fab if cap is None else cap)+gap.OBS
    a = adjusted_alpha(k)
    t, h = 1-a, a/gap.QDRAG
    lo, hi = gap.passivity_guard()
    for b, radius, c, shift in ((p.b, r, t, h), (p.bs, rs, 1, -h)):
        if (c*(GOAL*b.lower-radius*b.norm)+shift < lo
                or c*(GOAL+radius)*b.norm+abs(shift) > hi):
            raise ArithmeticError("Outside the matrix comparison domain")
    g0 = GOAL+min((1+gap.TOLERANCE)*cap, p.f0+d)
    gs = GOAL-p.fs-d
    x, y = g0*g0*p.b.det_hi, gs*gs*p.bs.det_lo
    w, ws = GOAL*p.b.w+r*p.b.norm, GOAL*p.bs.w+rs*p.bs.norm
    if min(x, gs, y-h*h, p.bs.det_lo) <= 0:
        raise ArithmeticError("Invalid determinant range")
    left, right = y-t*t*x-h*h-gap.DELTA, y-t*t*x+h*h-gap.DELTA
    fwd = left > 0 and left*left > 4*t*t*h*h*(x+w*w)
    rev = right > 0 and right*right > 4*h*h*(y+ws*ws)
    upper = gap.sqrt_hi((t*t*x+2*t*h*gap.sqrt_hi(x+w*w)+h*h+gap.DELTA)/p.bs.det_lo)
    return fwd, rev, upper, gs


def measurements(bank):
    for v in TAGS[1:]:
        row = bank[v]
        z = dict(mesh=int(row["mesh"]), variant=v, key=row["key"])
        for h in (0, 160):
            b = gap.core(bank[gap.BG], h)
            c = (gap.core(row, h) @ gap.adj(b)/gap.det(b)).astype(float)
            g = sqrt(gap.det(c))
            j = np.linalg.norm(c-float(GOAL)*np.eye(2), 2)
            obs = dict(gain=g, J=j, F=abs(g-float(GOAL)), L=hypot(j, float(row[f"E{h}"])))
            err = max(abs(float(row[f"{name}{h}"])-value) for name, value in obs.items())
            if not err < 1.e-11:
                raise ArithmeticError("Compression mismatch")
            z.update({f"{name}{h}": u for name, u in obs.items()})
            z[f"error{h}"] = err
            for key in (f"L{h}", f"F{h}"):
                z["D"+key] = float(gap.SPEED)*(float(row[key])-float(bank[gap.H][key]))
        z["D"] = max(z["D"+s] for s in ("L0", "F0", "L160", "F160"))
        z["ratio"] = float(row["F0"])/float(bank[gap.FAB]["F0"])
        z["pass_D"] = int(z["D"] <= gap.EPS+10*gap.TOL)
        z["pass_F"] = int(z["ratio"] <= 1+gap.TOL)
        yield z

def summary(m, bank, pts):
    p = gap.Problem.from_rows(bank)
    f0, r0, u0, _ = certificate(p, Q(0))
    _, _, k = trial(m)
    fwd, rev, upper, gs = certificate(p)
    lower = float(gap.SPEED*(GOAL-p.fs-upper))
    both = sum(q["pass_D"]*q["pass_F"] for q in pts)
    if (fwd or rev) and both:
        raise ArithmeticError("A measured layout contradicts the necessary conditions")
    eps = gap.excluded_through(lambda e: any(certificate(p, eps=e)[:2]), 1)
    cap = gap.excluded_through(lambda x: any(certificate(p, cap=x)[:2]), Q(".01"))
    return dict(mesh=m, Ffab=float(p.fab), kappa_trial=float(k), kappa_used=float(KAPPA),
                kappa_seen=min(np.linalg.eigvalsh(gap.matrix(r, "K").astype(float))[0]
                               for r in bank.values()), alpha=float(adjusted_alpha(KAPPA)),
                unprotected_exclusion=int(f0 or r0), unprotected_gain160_hi=float(u0),
                gain160_lo_needed=float(gs), gain160_hi=float(upper), DF160_lo=lower,
                excluded_forward=int(fwd), excluded_reverse=int(rev),
                Fcap_excluded=cap, eps_excluded=eps,
                pass_D=sum(q["pass_D"] for q in pts), pass_F=sum(q["pass_F"] for q in pts),
                pass_both=both)


def replay(rows):
    validate(rows)
    points, boxes = [], []
    for m in gap.MESHES:
        bank = {r["variant"]: r for r in rows if int(r["mesh"]) == m}
        pts = list(measurements(bank))
        points.extend(pts)
        boxes.append(summary(m, bank, pts))
    return points, boxes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.collect:
        rows = list(collect(args.collect.resolve()))
        if args.write:
            write_table(CORE, rows)
        else:
            gap.compare(CORE, rows)
    pts, summary_rows = replay(read(CORE))
    for file, table in ((POINTS, pts), (BOUNDS, summary_rows)):
        if args.write:
            write_table(file, table)
        else:
            gap.compare(file, table)
    for q in summary_rows:
        print(q)
