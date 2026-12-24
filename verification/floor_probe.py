"""Independent signed R6 block perturbations, including tied short-pillar and cross risks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from reproduction import geometry
from .balance_model import MESHES, CASES, SPECIAL, DATA, control, target, masks, archived_workflow, write_table
from .floor_model import ORDER, ARMS, folder, history, source, frozen, constants
from .fab_adjoint import evaluate, loss2
from .fab_search import unpack
from .neighbor_fields import geometry_id
from .joint_catalog import domain, blocks
from .guard_error import split
from .guard_model import function
from .balance_probe import dloss

STEPS = (1/1024, 1/2048, 1/4096, 1/8192)


def functional(dev, z, dz, goal):
    A, C = split(z, goal)
    H, D = split(dz, np.zeros((2, 2)))
    theta = np.degrees(np.arctan2(C[1, 0]-C[0, 1], np.trace(C)))
    g = np.sqrt(np.linalg.det(C))
    e, v = np.linalg.eigh(A)
    f = function(dev, np.sqrt(e[1]), theta, g)
    if dev.endswith("rot"):
        u = complex(np.trace(C), C[1, 0]-C[0, 1])
        du = complex(np.trace(D), D[1, 0]-D[0, 1])
        alpha = np.degrees(np.arctan2(goal[1, 0], goal[0, 0]))
        df = np.sign((theta-alpha+180)%360-180)*np.degrees((du/u).imag)
    elif dev.endswith("conc"):
        df = np.sign(g-goal[0, 0])*.5*g*np.trace(np.linalg.solve(C, D))
    else:
        if e[1]-e[0] < 1.e-15:
            raise ArithmeticError("Degenerate exterior norm")
        df = v[:, 1]@H@v[:, 1]/(2*f)
    return f, df


def probe(args):
    base_path, dev, arm, m, wall = args
    steps = STEPS
    root = folder(base_path, arm)
    base = root.parent/"Joint1"
    sid, params, _, _, sig = domain(base, dev)
    tag = "local"
    pair = frozen()[dev, tag]
    path = root/f"run_{dev}_local"
    with np.load(path.with_suffix(".npz")) as f:
        start, end = f["indices"][:2]
    trace = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    for j, x in enumerate((start, end)):
        if geometry_id(*unpack(x, sid, params)) != trace["rows"][j]["key"]:
            raise ValueError("Invalid update geometry")
    if trace["rows"][0]["key"] != history(dev, tag)[0]["key"]:
        raise ValueError("Wrong baseline")
    ids = np.flatnonzero(start != end)
    if len(ids) != 2:
        raise ValueError("Two-cell change expected")
    model = blocks(base, dev, m, wall, sig)
    bg = control(root.parent, m, wall)
    ref = [(2., 0., bg), (2., .2, bg)]
    core, _, exterior = masks(geometry, dev)
    obs = core.ravel(), exterior.ravel(), target(archived_workflow(base_path)[2], dev)
    truth = source(root, dev, tag, pair, m, wall)["fields"].reshape(-1, 2, 2)
    work = []

    def solve(t, lib, x, offset):
        begin = perf_counter()
        raw, z, _, res = evaluate(lib, x, ref, obs, offset=offset)
        work.append(dict(device=dev, arm=arm, wall=wall, mesh=m, t=t, residual=res, seconds=perf_counter()-begin))
        return raw, z

    offset = truth-solve(0., model, start, None)[0]
    q = trace["rows"]
    cases = (wall, "short160" if wall == "nominal" else SPECIAL)
    ii = [CASES.index((m, state)) for state in cases]
    z = np.array(q[0]["z"])[ii]
    dz = np.array(q[1]["tangent"])[ii]-z
    out = dict(z=z, dz=dz, cells=ids)
    x = start.copy()
    x[ids] = len(sid)+np.arange(len(ids))
    rows = []
    for n, step in enumerate(steps):
        corners = []
        for t in (step, -step):
            lib = tuple(np.concatenate([a, a[start[ids]]+t*(a[end[ids]]-a[start[ids]])]) for a in model)
            corners.append(solve(t, lib, x, offset)[1])
        out["corners"+str(n)] = np.stack(corners)
        fd = (corners[0]-corners[1])/(2*step)
        dl = (np.sqrt(loss2(corners[0]))-np.sqrt(loss2(corners[1])))/(2*step)
        for i, case in enumerate(cases):
            f, df = functional(dev, z[i], dz[i], obs[2])
            l = np.sqrt(loss2(z[i]))
            high, low = [functional(dev, x_[i], dz[i], obs[2])[0] for x_ in corners]
            if min(f, l) < 1.e-10:
                raise ArithmeticError("Near a singular point")
            rows.append(dict(device=dev, arm=arm, mesh=m, scenario=case, step=step,
                             err_z=abs(fd[i]-dz[i]).max(), err_L=abs(dl[i]-dloss(z[i], dz[i])),
                             err_F=abs((high-low)/(2*step)-df), L=l, dL=dloss(z[i], dz[i]), F=f, dF=df,
                             plus_L=np.sqrt(loss2(corners[0][i])), plus_F=high,
                             minus_L=np.sqrt(loss2(corners[1][i])), minus_F=low))
    print(dev, arm, wall, m, rows[-1]["err_F"], flush=True)
    return rows, work, {f"{dev}__{arm}__{wall}__M{m}__{k}": v for k, v in out.items()}


def ties(records):
    for d in ORDER:
        for arm in ARMS:
            for s, name in (("short160", "F"), (SPECIAL, "L")):
                for h in STEPS:
                    q = [r for r in records if r["device"] == d and r["arm"] == arm and r["scenario"] == s
                         and float(r["step"]) == h]
                    if [int(r["mesh"]) for r in q] != list(MESHES):
                        raise ValueError("Incomplete mesh pair")
                    _, _, ref, caps, *_ = constants(d, "full")
                    baseline = caps if name == "F" else ref[[5, 11]]

                    def vector(k):
                        return np.array([float(r[k+name]) for r in q])/baseline
                    if np.max(abs(vector("")-1)) > 1.e-9:
                        raise ValueError("The nominal tie was lost")
                    deriv = vector("d")
                    for side, sign in (("plus_", 1), ("minus_", -1)):
                        rate = max(sign*deriv)
                        fd = (max(vector(side))-1)/h
                        yield dict(device=d, arm=arm, risk="S" if name == "F" else "X",
                                   sign=sign, step=h, M30=sign*deriv[0], M40=sign*deriv[1],
                                   derivative=rate, fd=fd, error=abs(fd-rate))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    base = args.base.resolve()
    archived_workflow(base)
    tasks = [(base, d, a, m, s) for d in ORDER for a in ARMS for s in ("nominal", "plus5") for m in MESHES]
    with ProcessPoolExecutor(args.workers) as pool:
        reports = list(pool.map(probe, tasks))
    rows = [r for results in reports for r in results[0]]
    write_table(DATA/"floor_probe.csv", rows)
    write_table(DATA/"floor_probe_cost.csv", [r for results in reports for r in results[1]])
    write_table(DATA/"floor_ties.csv", list(ties(rows)))
    np.savez_compressed(DATA/"floor_probe.npz", **{k: x for _, _, z in reports for k, x in z.items()})
