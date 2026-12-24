"""Independent signed R6 block perturbations, including tied short-pillar and cross risks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from reproduction import geometry
from .balance_model import MESHES, DATA, target, masks, archived_workflow, write_table
from .bridge_model import ORDER, ARMS, folder, history, frozen, constants, scale, equiv, TRAIN as CASES
from .fab_adjoint import evaluate, loss2
from .fab_search import unpack
from .bridge_fields import GROUPS, CHANNELS, ids_for, library, signature, field, background, refs
from .neighbor_fields import geometry_id
from .joint_catalog import domain
from .balance_probe import dloss

STEPS = (1/1024, 1/2048, 1/4096, 1/8192)


from .floor_probe import functional


def probe(args):
    base_path, dev, arm, m, wall = args
    steps = STEPS
    root = folder(base_path, arm)
    base = root.parent/"Joint1"
    sid, params, _, _, sig = domain(base, dev)
    tag = "inc"
    move = 4
    pair = frozen()[dev, tag]
    path = root/f"run_{dev}_inc"
    with np.load(path.with_suffix(".npz")) as f:
        start, end = f["indices"][[0, move]]
    trace = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    for j, x in enumerate((start, end)):
        if geometry_id(*unpack(x, sid, params)) != trace["rows"][move*j]["key"]:
            raise ValueError("Invalid update geometry")
    if trace["rows"][0]["key"] != history(dev, tag)[0]["key"]:
        raise ValueError("Wrong baseline")
    ids = np.flatnonzero(start != end)
    if len(ids) != 2:
        raise ValueError("Two-cell change expected")
    model = library(base_path, dev, m, wall, sig, signature(sid, params))
    ref = refs(background(root.parent, dev, m, wall), wall)
    core, shell, exterior = masks(geometry, dev)
    start, end = (ids_for(a, wall, shell.ravel(), len(sid)) for a in (start, end))
    obs = core.ravel(), exterior.ravel(), target(archived_workflow(base_path)[2], dev)
    truth = field(root, dev, tag, pair, m, wall).reshape(-1, 2, 2)
    work = []

    def solve(t, lib, x, offset):
        begin = perf_counter()
        raw, z, _, res = evaluate(lib, x, ref, obs, offset=offset)
        work.append(dict(device=dev, arm=arm, wall=wall, mesh=m, t=t, residual=res, seconds=perf_counter()-begin))
        return raw, z

    offset = truth-solve(0., model, start, None)[0]
    q = trace["rows"]
    cases = GROUPS[wall]
    ii = [CASES.index((m, state)) for state in cases]
    z = np.array(q[0]["z"])[ii]
    dz = np.array(q[move]["tangent"])[ii]-z
    out = dict(z=z, dz=dz, cells=ids)
    x = start.copy()
    x[ids] = len(model[0])+np.arange(len(ids))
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
            def shear(a):
                xx, xy, yx, yy = a[3:]
                return .5*complex(xx-yy, xy+yx)
            v, dv = shear(z[i]), shear(dz[i])
            db2 = 2*(v.conjugate()*dv).real
            diff2 = (abs(shear(corners[0][i]))**2-abs(shear(corners[1][i]))**2)/(2*step)
            rows.append(dict(device=dev, arm=arm, mesh=m, scenario=case, step=step,
                             db2=db2, err_b2=abs(diff2-db2), err_z=abs(fd[i]-dz[i]).max(), err_L=abs(dl[i]-dloss(z[i], dz[i])),
                             err_F=abs((high-low)/(2*step)-df), L=l, dL=dloss(z[i], dz[i]), F=f, dF=df,
                             plus_L=np.sqrt(loss2(corners[0][i])), plus_F=high,
                             minus_L=np.sqrt(loss2(corners[1][i])), minus_F=low))
    print(dev, arm, wall, m, rows[-1]["err_F"], flush=True)
    return rows, work, {f"{dev}__{arm}__{wall}__M{m}__{k}": v for k, v in out.items()}


def ties(records):
    idx = {(r["device"], r["arm"], r["mesh"], r["scenario"], r["step"]): r for r in records}
    for d in ORDER:
        ref, caps, speeds = constants(d, "train")
        for arm in ARMS:
            for risk, fields, name in (("S", (1, 7), "F"), ("X", (5, 11), "L"),
                                        ("DL", range(18), "L"), ("DF", range(18), "F")):
                for h in STEPS:
                    q = [idx[d, arm, *CASES[j], h] for j in fields]
                    baseline = (caps if name == "F" else ref)[list(fields)]

                    def vector(k):
                        x = np.array([float(r[k+name]) for r in q])
                        if risk in ("S", "X"):
                            return x/baseline
                        if k == "d":
                            if risk == "DF" and d.endswith("rot"):
                                x *= np.pi/180*np.cos(np.deg2rad(baseline)/2)
                            return x*speeds
                        if risk == "DF":
                            x = equiv(d, x)-equiv(d, baseline)
                        else:
                            x = x-baseline
                        return x*speeds
                    target_value = 1. if risk in ("S", "X") else 0.
                    if np.max(abs(vector("")-target_value)) > 1.e-8:
                        raise ValueError("Lost reference tie")
                    deriv = vector("d")
                    for side, sign in (("plus_", 1), ("minus_", -1)):
                        rate = max(sign*deriv)
                        fd = max(vector(side)-vector(""))/h
                        yield dict(device=d, arm=arm, risk=risk, sign=sign, step=h, active=fields[np.argmax(sign*deriv)],
                                   derivative=rate, fd=fd, error=abs(fd-rate), opposite=max(-sign*deriv))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    base = args.base.resolve()
    archived_workflow(base)
    tasks = [(base, d, a, m, s) for d in ORDER for a in ARMS for s in CHANNELS for m in MESHES]
    with ProcessPoolExecutor(args.workers) as pool:
        reports = list(pool.map(probe, tasks))
    rows = [r for results in reports for r in results[0]]
    write_table(DATA/"bridge_probe.csv", rows)
    write_table(DATA/"bridge_probe_cost.csv", [r for results in reports for r in results[1]])
    write_table(DATA/"bridge_ties.csv", list(ties(rows)))
    np.savez_compressed(DATA/"bridge_probe.npz", **{k: x for _, _, z in reports for k, x in z.items()})
