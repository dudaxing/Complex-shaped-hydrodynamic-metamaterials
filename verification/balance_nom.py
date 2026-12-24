"""Matched MAC endpoint splits and regional counterfactuals for the nominal regressions."""
import argparse
from itertools import permutations
from pathlib import Path
import hashlib
import numpy as np
from reproduction import geometry
from .balance_model import field, history, anchor, historic
from .balance_nom_fields import (ROOT, DEVICES, DATA, MESHES, SOURCES, NAMES, fingerprint,
                                 layouts, geometry_id, tiers)
from .fab_panel import control, read
from .neighbor_fields import masks, observation
from .tol_response import metrics, write_table, couple


COLS = ("L", "L2", "E2", "J2", "mean", "split", "scale", "phase", "skew", "gain", "angle_deg", "b")
SCENARIOS = ("nominal", "short160", "plus5", "plus5_short160")
HISTORY = ("fab", "joint", "secondary", "nominal", "update")


def score(d, y, y0):
    core, _, outer = masks(geometry, d)
    goal = np.exp(-1.) if d == "circ_cloak" else np.exp(1j*geometry.COMP_ROT_ANGLE)
    G = np.array([[goal.real, -goal.imag], [goal.imag, goal.real]])
    a = metrics(y, y0, y0, core, outer, G)
    W = observation(y, y0, core, outer)[:-2]
    A = W.T@W
    xx, xy, yx, yy = [a[k] for k in ("Cxx", "Cxy", "Cyx", "Cyy")]
    u, v = (xx+yy+1j*(yx-xy))/2, (xx-yy+1j*(xy+yx))/2
    if not abs(u) > abs(v):
        raise ValueError("Invalid transfer")
    r = dict(**{k: a[k] for k in ("L", "J", "E", "gain", "angle_deg", "Cxx", "Cxy", "Cyx", "Cyy")},
             **{k+"2": a[k]**2 for k in ("E", "J", "L")}, b=abs(v), scale=(abs(u)-abs(goal))**2,
             phase=4*abs(u)*abs(goal)*np.sin(np.angle(u/goal)/2)**2, skew=abs(v)*(2*a["J"]-abs(v)),
             Gxx=A[0, 0], Gxy=A[0, 1], Gyy=A[1, 1], mean=.5*np.trace(A),
             split=np.hypot(.5*(A[0, 0]-A[1, 1]), A[0, 1]))
    if (abs(r["L2"]-sum(r[k] for k in ("mean", "split", "scale", "phase", "skew"))) > 1.e-12
            or not np.isfinite(list(r.values())).all()):
        raise ArithmeticError("Failed spectral decomposition")
    return r


def shapley(items, bit):
    out = []
    for order in permutations(range(3)):
        m = sum(1 << j for j in order[:order.index(bit)])
        out.append(items[m+(1 << bit)]-items[m])
    return np.mean(out), min(out), max(out)


def controls(root, d, mesh, source, cases):
    with np.load(root/f"{d}_{mesh}_{source}.npz", allow_pickle=False) as f:
        u = f["fields"]
        if (u.shape != (8, 50, 50, 2, 2) or not np.isfinite(u).all() or
                f["signature"] != fingerprint(d, mesh, source, cases)
                or f["field_sha"] != hashlib.sha256(u.tobytes()).hexdigest()):
            raise ValueError("Stale fields")
        logs = []
        for i, pair in cases.items():
            r = {k: f[k][i] for k in ("residual", "flux", "reciprocity", "seconds", "sealed")}
            if not all(0 <= r[k] < 1.e-7 for k in ("residual", "flux", "reciprocity")) or r["seconds"] <= 0:
                raise ArithmeticError("Unconverged response")
            logs.append(dict(device=d, mesh=mesh, source=source, mask=i, key=geometry_id(*pair),
                             field_sha=hashlib.sha256(u[i].tobytes()).hexdigest(), **r,
                             blocks=int(f["nblocks"]) if i == 0 else 0, read_s=float(f["read_s"]) if i == 0 else 0.))
    return u, logs


def analysis(root):
    logs, rows, effects, changes = [], [], [], []
    for d in DEVICES:
        if anchor(d, "guard") != "update":
            raise ValueError("Incorrect historical comparison")
        cases = layouts(d)
        old, new = cases[0], cases[7]
        for k, group in zip(NAMES, tiers(d), strict=True):
            count = lambda a: int(np.sum(a & group))
            changes.append(dict(device=d, region=k, cells=int(group.sum()),
                                changed=count((old[0] != new[0]) | (old[1] != new[1]).any(axis=-1)),
                                family=count(old[0] != new[0]), orientation=count(old[1][..., 2] != new[1][..., 2]),
                                first=count(old[1][..., 0] != new[1][..., 0])))
        for m in MESHES:
            for j, source in enumerate(SOURCES):
                base, log = controls(root, d, m, source, cases)
                logs.extend(log)
                bg = control(root.parent, m, source)
                mac = {t: field(root, d, t, historic()[d, t], m, source)["fields"] for t in HISTORY}
                for gap, scenario in zip((0., .2), SCENARIOS[2*j:2*j+2], strict=True):
                    b = couple(bg, 2., gap)
                    info = dict(device=d, mesh=m, scenario=scenario)
                    for t in HISTORY:
                        pair = historic()[d, t]
                        r = score(d, couple(mac[t], 2., gap), b)
                        ref, = [q for q in history(d, t) if int(q["mesh"]) == m and q["scenario"] == scenario]
                        if (geometry_id(*pair) != ref["key"]
                                or any(abs(float(ref[k])-r[k]) > 1.e-10 for k in ref.keys() & r.keys())):
                            raise ArithmeticError("Inconsistent direct endpoints")
                        rows.append(dict(**info, model="MAC", arm=t, mask="", key=ref["key"], **r))
                    for t, a in (("joint", 0), ("update", 7)):
                        cube = []
                        for i, pair in cases.items():
                            r = score(d, couple(mac[t]+(base[i]-base[a]), 2., gap), b)
                            rows.append(dict(**info, model="R6", arm=t, mask=i, key=geometry_id(*pair), **r))
                            cube.append(r)
                        for col in COLS:
                            values = np.array([q[col] for q in cube])
                            for bit, zone in enumerate(NAMES):
                                mean, lo, hi = shapley(values, bit)
                                effects.append(dict(**info, anchor=t, metric=col, region=zone,
                                                    mean=mean, lo=lo, hi=hi, total=values[7]-values[0]))
    return {"metrics": rows, "effects": effects, "cost": logs, "changes": changes}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--qa", action="store_true")
    a = p.parse_args()
    for name, table in analysis(a.root.resolve()).items():
        write_table(DATA/f"balance_nom_{name}.csv", table)
    if a.qa:
        from .fab_qa import evaluate
        designs = {(d, str(m)): pair for d in DEVICES for m, pair in layouts(d).items()}
        write_table(DATA/"balance_nom_qa.csv", evaluate(designs, workers=2))
