"""Fixed-lid loss competition for the complex concentrator, using frozen MAC fields."""
import argparse
import heapq
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from reproduction import geometry
from .fab_generate import load
from .fab_panel import read
from .balance_model import anchor, historic, field, history, control, MESHES, DATA
from .guard_growth import admissible, GOAL, split, score
from .neighbor_fields import masks, geometry_id
from .tol_response import couple, write_table

DEV = "comp_conc"
ARMS = ("fab", "joint", "guard")
WALL = ("nominal", "plus5")
EYE = np.eye(2)
Q = 3.  # 12 / (1600/800)^2
ALPHA = .001  # 160 um at a fixed total depth of 1600 um


def compact(u, v, device=DEV):
    """Six-column QR preserves every exterior norm and cross term at every gap."""
    core, _, outer = masks(geometry, device)
    results = []
    for x in (u, v):
        if x.shape != (50, 50, 2, 2) or not np.isfinite(x).all():
            raise ValueError("Invalid response array")
        results.extend((x.mean(axis=(0, 1)), x[core].mean(axis=0)))
    z = [x[outer].reshape(-1, 2) for x in (u, v)]
    z.append(np.tile(EYE, (outer.sum(), 1)))
    r = np.linalg.qr(np.column_stack(z), mode="r")
    return np.vstack((np.pad(np.vstack(results), ((0, 0), (0, 4))), r))


def spectral(a):
    return np.linalg.norm(a, 2)


class Family:
    """t = (gap_um / 160)^3 in [0, 1]. U and V are divided by common depth."""

    def __init__(self, summary):
        if summary.shape != (14, 6) or np.any(summary[:8, 2:] != 0):
            raise ValueError("Wrong coefficient dimensions")
        if not np.isfinite(summary).all():
            raise ValueError("Invalid coefficients")
        self.coeff = summary
        self.h = []
        r = summary[8:]
        self.base = r[:, 4:]/Q
        for k in (0, 1):
            K = summary[4*k:4*k+2, :2]
            A = summary[4*k+2:4*k+4, :2]
            H = Q*K
            if spectral(H) >= 1:
                raise ValueError("Neumann bound requires a strict contraction")
            self.h.append((H, A-EYE/Q, r[:, 2*k:2*k+2]-self.base))
        self.pb = [ALPHA*spectral(EYE-H)/(1-ALPHA*spectral(H))**2 for H, *_ in self.h]

    def fields(self, t):
        if not 0. <= t <= 1.:
            raise ValueError("Outside the specified fixed-lid range")
        out = []
        for H, a, z in self.h:
            M = np.linalg.inv(EYE-ALPHA*t*H)
            P = (1-ALPHA*t)*M
            T = ALPHA*(H-EYE)@M@M
            out.append((EYE/Q+a@P, self.base+z@P, a@T, z@T))
        return out

    def evaluate(self, t):
        (A, U, dA, _), (B, V, dB, _) = self.fields(t)
        C = A@np.linalg.inv(B)
        if np.linalg.det(C) <= 0:
            raise ValueError("Expected positive determinant")
        # V = O R with O orthonormal; Vx and Rx have the same norm.
        R = np.linalg.qr(V, mode="r")
        E = spectral((U-V)@np.linalg.inv(R))
        J = spectral(C-GOAL*EYE)
        g = np.sqrt(np.linalg.det(C))
        rate_A = .5*np.trace(np.linalg.solve(A, dA))
        rate_B = .5*np.trace(np.linalg.solve(B, dB))
        theta = np.degrees(np.arctan2(C[1, 0]-C[0, 1], np.trace(C)))
        return dict(L=np.hypot(E, J), E=E, J=J, gain=g, angle_deg=theta,
                    d_gain=g*(rate_A-rate_B), dlog_device=rate_A, dlog_bg=rate_B, **split(C))

    def variation(self, t, radius):
        """Absolute variation bounds for C and E near t in exact arithmetic."""
        (A, U, _, _), (B, V, _, _) = self.fields(t)
        (da, du), (db, dv) = [(spectral(a)*p*radius, spectral(z)*p*radius)
                              for (_, a, z), p in zip(self.h, self.pb, strict=True)]
        sb = np.linalg.svd(B, compute_uv=False)[-1]-db
        sv = np.linalg.svd(V, compute_uv=False)[-1]-dv
        if min(sb, sv) <= 0:
            return np.inf, np.inf
        C = A@np.linalg.inv(B)
        E = spectral((U-V)@np.linalg.inv(np.linalg.qr(V, mode="r")))
        return (da+spectral(C)*db)/sb, (du+(1+E)*dv)/sv

    def bound(self, t, radius):
        return np.hypot(*self.variation(t, radius))


def peak(f, tol=1.e-8):
    """Branch and bound in t. The queue covers the whole interval at termination."""
    if not 0 < tol < 1:
        raise ValueError("Invalid tolerance")
    best, where = max((f.evaluate(t)["L"], t) for t in (0., 1.))
    queue = []
    calls = 2

    def book(lo, hi):
        nonlocal best, where, calls
        t = (lo+hi)/2
        if not lo < t < hi:
            raise ArithmeticError("Resolution exhausted")
        ell = f.evaluate(t)["L"]
        calls += 1
        if ell > best:
            best, where = ell, t
        heapq.heappush(queue, (-ell-f.bound(t, (hi-lo)/2), lo, hi))

    book(0., 1.)
    while -queue[0][0] > best+tol:
        if calls > 50000:
            raise ArithmeticError("Peak enclosure did not close")
        _, lo, hi = heapq.heappop(queue)
        mid = (lo+hi)/2
        book(lo, mid)
        book(mid, hi)
    return dict(lower=best, upper=max(best, -queue[0][0]), gap_um=160*np.cbrt(where), calls=calls)


def roots(a, b):
    """Locate possible loss crossings with a second curve or with a constant."""
    def diff(t):
        return a.evaluate(t)["L"]-(b.evaluate(t)["L"] if isinstance(b, Family) else b)
    stack, cells = [(0., 1.)], []
    while stack:
        lo, hi = stack.pop()
        x, r = (lo+hi)/2, (hi-lo)/2
        bound = a.bound(x, r)+(b.bound(x, r) if isinstance(b, Family) else 0.)
        if abs(diff(x)) > bound:
            continue
        if hi-lo < 1.e-8:
            if cells and cells[-1][1] == lo:
                cells[-1] = (cells[-1][0], hi)
            else:
                cells.append((lo, hi))
        else:
            stack.extend([(x, hi), (lo, x)])
    result = []
    for lo, hi in cells:
        if diff(lo)*diff(hi) > 0:
            raise ArithmeticError("Possible unresolved tangency")
        root = brentq(diff, lo, hi, xtol=1.e-14)
        result.append(dict(low_um=160*np.cbrt(lo), high_um=160*np.cbrt(hi),
                           switch_um=160*np.cbrt(root), residual=abs(diff(root))))
    return result


def extract(root, winner=False):
    out, checks = {}, []
    for m in MESHES:
        for arm in (("balance",) if winner else ARMS):
            if winner:
                tag, = [q["tag"] for q in read(root/f"front_{DEV}.csv") if int(q["chosen"])]
                pair = load(root/f"best_{DEV}.npz")[DEV, "robust"]
                records = [q for q in read(root/f"direct_{DEV}.csv")
                           if q["tag"] == tag and int(q["mesh"]) == m]
            else:
                tag = anchor(DEV, arm)
                pair = historic()[DEV, tag]
                records = [q for q in history(DEV, tag) if int(q["mesh"]) == m]
            for s in WALL:
                data = field(root, DEV, tag, pair, m, s)
                u, v = data["fields"], control(root.parent, m, s)
                arr = compact(u, v)
                f = Family(arr)
                out[arm+"_"+str(m)+"_"+s] = arr
                for h in (0, 20, 40, 80, 120, 160):
                    raw = score(*(couple(x, 2., h/800) for x in (u, v)))
                    small = f.evaluate((h/160)**3)
                    error = max(abs(raw[k]-small[k]) for k in ("E", "J", "L", "gain", "b"))
                    if error > 1.e-10:
                        raise ArithmeticError("Compressed/full mismatch")
                    if h in (0, 160):
                        label = s if not h else "short160" if s == "nominal" else "plus5_short160"
                        q, = [q for q in records if q["scenario"] == label]
                        if q["key"] != geometry_id(*pair) or any(
                                abs(float(q[k])-raw[k]) > 1.e-10 for k in ("E", "J", "L", "gain", "b")):
                            raise ValueError("Unexpected historical response")
                    checks.append(dict(arm=arm, mesh=m, wall=s, gap_um=h, key=geometry_id(*pair),
                                       field_sha256=str(data["field_sha256"]), error=error, **small))
    return out, checks


def branches(bank, arm, m):
    return [Family(bank[arm+"_"+str(m)+"_"+s]) for s in WALL]


def admissibility(n, p, s, tau_p, tau_s):
    """Conditional nominal gain intervals for two distinct limiting processes."""
    bands = []
    for q, tau in ((p, tau_p), (s, tau_s)):
        interval = admissible(tau, q["E"], q["b"], q["angle_deg"])
        if interval is None or interval[0] <= 0:
            raise ValueError("Expected a nonempty positive band in this study")
        bands.append([x-q["gain"]+n["gain"] for x in interval])
    (pl, ph), (sl, sh) = bands
    return dict(tau_p=tau_p, tau_s=tau_s, plus_lo=pl, plus_hi=ph, short_lo=sl, short_hi=sh,
                overlap=min(ph, sh)-max(pl, sl), actual=n["gain"])


def experiments(bank, arms=ARMS):
    rows, peaks, switches, changes = [], [], [], []
    joint_target = max(branches(bank, "joint", m)[i].evaluate(t)["L"]
                       for m in MESHES for i, t in ((0, 1.), (1, 0.)))
    for m in MESHES:
        plus_limit = branches(bank, "fab", m)[1].evaluate(0.)["L"]
        for arm in arms:
            a, b = branches(bank, arm, m)
            ids = dict(arm=arm, mesh=m)
            for wall, f in zip(WALL, (a, b), strict=True):
                peaks.append(dict(**ids, wall=wall, **peak(f)))
                for h in range(0, 161, 4):
                    rows.append(dict(**ids, wall=wall, gap_um=h, **f.evaluate((h/160)**3)))
            n, s, p, x = (f.evaluate(t) for f in (a, b) for t in (0., 1.))
            vals = admissibility(n, p, s, plus_limit, joint_target)
            changes.append(dict(**ids, **vals, dg_plus=p["gain"]-n["gain"], dg_short=s["gain"]-n["gain"],
                                dg_cross=x["gain"]-n["gain"],
                                int_gain=x["gain"]-s["gain"]-p["gain"]+n["gain"],
                                int_loss=x["L"]-s["L"]-p["L"]+n["L"],
                                int_loss2=x["L"]**2-s["L"]**2-p["L"]**2+n["L"]**2,
                                dlog0=a.evaluate(0.)["d_gain"]/n["gain"],
                                dlog5=b.evaluate(0.)["d_gain"]/p["gain"]))
            for label, comp in (("same_gap", b), ("pure_plus", p["L"])):
                for item in roots(a, comp):
                    switches.append(dict(**ids, comparison=label, **item))
    return dict(curves=rows, peaks=peaks, switches=switches, bands=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output/Balance1"))
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--winner", action="store_true")
    args = parser.parse_args()
    summary, diagnostics = extract(args.root.resolve(), args.winner)
    prefix = "balance_switch" if args.winner else "balance_comp"
    if args.winner:
        with np.load(args.out/"balance_comp_qr.npz") as library:
            tables = experiments({**dict(library), **summary}, ("balance",))
    else:
        tables = experiments(summary)
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out/f"{prefix}_qr.npz", **summary)
    for name, rows in dict(checks=diagnostics, **tables).items():
        write_table(args.out/f"{prefix}_{name}.csv", rows)
        print(name, len(rows))
