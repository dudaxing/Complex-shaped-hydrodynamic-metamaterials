"""Verify continuous fixed-lid functional and loss envelopes on both MAC wall channels."""
import argparse
from pathlib import Path
import numpy as np
from .balance_model import (DATA, PRIORITY, MESHES, field, control, anchor, historic, read, write_table,
                            function, archived_workflow, masks, target, metrics, couple, geometry_id)
from .balance_comp import WALL, Family, spectral, compact, geometry, load

TOL_L = 1.e-7
TOL_F = 1.e-5  # absolute tolerance on F/c, with c=F6(Fab) on this mesh


class Branch(Family):
    def __init__(self, summary, device, goal):
        super().__init__(summary)
        self.device = device
        self.goal = goal

    def point(self, t):
        (A, U, *_), (B, V, *_) = self.fields(t)
        C = A@np.linalg.inv(B)
        if not np.linalg.det(C) > 0:
            raise ValueError("Not orientation preserving")
        E = spectral((U-V)@np.linalg.inv(np.linalg.qr(V, mode="r")))
        gain = np.sqrt(np.linalg.det(C))
        angle = np.degrees(np.arctan2(C[1, 0]-C[0, 1], np.trace(C)))
        L = np.hypot(E, spectral(C-self.goal))
        return L, function(self.device, E, angle, gain), C

    def deviations(self, t, r, C):
        d, e = self.variation(t, r)
        s = np.linalg.svd(C, compute_uv=False)
        if not d < s[1] or not np.isfinite(e):
            return np.inf, np.inf
        if self.device.endswith("rot"):
            f = np.degrees(np.arcsin(2*d/s.sum()))
        elif self.device.endswith("conc"):
            g = np.sqrt(s.prod())
            f = max(np.sqrt((s+d).prod())-g, g-np.sqrt((s-d).prod()))
        else:
            f = e
        return np.hypot(d, e), f


def enclose(branch, c):
    if not c > 0:
        raise ValueError("Expected a positive functional cap")
    l, f, _ = branch.point(0.)
    a, b, _ = branch.point(1.)
    observed = dict(L0=l, L1=a, F0=f, F1=b)
    xl, xf = float(a > l), float(b > f)
    l, f = max(l, a), max(f, b)
    ul, uf = l, f
    stack = [(0., 1.)]
    calls = 2
    while stack:
        left, right = stack.pop()
        t = (left+right)*.5
        if not left < t < right or calls > 100000:
            raise ArithmeticError("Unresolved interval")
        a, b, C = branch.point(t)
        dl, df = branch.deviations(t, (right-left)*.5, C)
        calls += 1
        if a > l:
            l, xl = a, t
        if b > f:
            f, xf = b, t
        if a+dl > l+TOL_L or b+df > f+c*TOL_F:
            stack.extend([(t, right), (left, t)])
        else:
            ul, uf = max(ul, a+dl), max(uf, b+df)
    return dict(**observed, L_lower=l, L_upper=max(l, ul), F_lower=f, F_upper=max(f, uf),
                L_gap=160*np.cbrt(xl), F_gap=160*np.cbrt(xf), cap=c, calls=calls)


def verify(root, devices, folder=DATA):
    cap = archived_workflow(root/"trials")[2]
    rows, coeff = [], {}
    for d in devices:
        table = read(root/f"direct_{d}.csv")
        pick, = [r["tag"] for r in read(root/f"front_{d}.csv") if int(r["chosen"])]
        goal = target(cap, d)
        core, _, ext = masks(geometry, d)
        for arm in ("guard", "balance"):
            tag = pick if arm == "balance" else anchor(d, "guard")
            pair = load(root/f"best_{d}.npz")[d, "robust"] if arm == "balance" else historic()[d, tag]
            key = geometry_id(*pair)
            for m in MESHES:
                subset = [q for q in table if int(q["mesh"]) == m]
                c = max(float(q["F"]) for q in subset if q["tag"] == "fab")
                nominal = 2*control(root.parent, m, "nominal")
                for source in WALL:
                    data = field(root, d, tag, pair, m, source)
                    u, v = data["fields"], control(root.parent, m, source)
                    code = f"{d}_{arm}_{m}_{source}"
                    coeff[code] = compact(u, v, d)
                    branch = Branch(coeff[code], d, goal)
                    error = 0.
                    for h in (0, 20, 40, 80, 120, 160):
                        a, b = (couple(x, 2., h/800.) for x in (u, v))
                        r = metrics(a, b, nominal, core, ext, goal)
                        f = function(d, r["E"], r["angle_deg"], r["gain"])
                        ell, fun, _ = branch.point((h/160.)**3)
                        error = max(error, abs(ell-r["L"]), abs(fun-f))
                        if h in (0, 160):
                            name = source if h == 0 else ("short160" if source == "nominal" else "plus5_short160")
                            ref, = [q for q in subset if q["tag"] == tag and q["scenario"] == name]
                            if ref["key"] != key:
                                raise ValueError("Wrong layout")
                            error = max(error, abs(ell-float(ref["L"])), abs(fun-float(ref["F"])))
                    if not error < 1.e-10:
                        raise ArithmeticError("Inconsistent compressed response")
                    result = enclose(branch, c)
                    rows.append(dict(device=d, arm=arm, mesh=m, wall=source, code=code, key=key,
                                     field_sha256=str(data["field_sha256"]), error=error, **result))
                    print(code, result["calls"], result["F_upper"]/c, flush=True)
    folder.mkdir(exist_ok=True, parents=True)
    write_table(folder/"balance_continuous.csv", rows)
    np.savez_compressed(folder/"balance_continuous.npz", **coeff)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--devices", nargs="+", choices=PRIORITY, default=PRIORITY)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.devices != PRIORITY and (not args.out or args.out.resolve() == DATA.resolve()):
        p.error("For partial results use --out with a scratch directory")
    verify(args.root.resolve(), args.devices, args.out or DATA)
