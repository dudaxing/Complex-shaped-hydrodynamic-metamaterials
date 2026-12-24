"""Crossed +5 um channel adjoint verification along the first two-cell update."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from reproduction import geometry
from .balance_model import (PRIORITY, MESHES, CASES, SPECIAL, DATA, history, anchor, control,
                            historic, field, target, masks, archived_workflow, write_table)
from .fab_adjoint import evaluate, loss2
from .fab_search import unpack
from .neighbor_fields import geometry_id
from .joint_catalog import domain, blocks
from .guard_error import split

STEPS = (1/8, 1/16, 1/32, 1/64)
FINE = (1/512, 1/1024, 1/2048, 1/4096)


def dloss(z, dz):
    g, c = split(z, np.zeros((2, 2)))
    dg, dc = split(dz, np.zeros((2, 2)))
    def tangent(a, b):
        eig, vec = np.linalg.eigh(a)
        if eig[1]-eig[0] <= 1.e-15:
            raise ArithmeticError("Multiple active modes")
        return vec[:, 1]@b@vec[:, 1]
    return (tangent(g, dg)+tangent(c.T@c, dc.T@c+c.T@dc))/(2*np.sqrt(loss2(z)))


def probe(args):
    root, dev, m, steps = args
    base = root.parent/"Joint1"
    sid, params, _, _, sig = domain(base, dev)
    tag = anchor(dev, "guard")
    pair = historic()[dev, tag]
    path = root/f"run_{dev}_guard"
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
    model = blocks(base, dev, m, "plus5", sig)
    bg = control(root.parent, m, "plus5")
    ref = [(2., 0., bg), (2., .2, bg)]
    core, _, exterior = masks(geometry, dev)
    obs = core.ravel(), exterior.ravel(), target(archived_workflow(root)[2], dev)
    truth = field(root, dev, tag, pair, m, "plus5")["fields"].reshape(-1, 2, 2)
    work = []

    def solve(t, lib, x, offset):
        begin = perf_counter()
        raw, z, _, res = evaluate(lib, x, ref, obs, offset=offset)
        work.append(dict(device=dev, mesh=m, t=t, residual=res, seconds=perf_counter()-begin))
        return raw, z

    offset = truth-solve(0., model, start, None)[0]
    q = trace["rows"]
    ii = [CASES.index((m, state)) for state in ("plus5", SPECIAL)]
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
        for i, case in enumerate(("plus5", SPECIAL)):
            rows.append(dict(device=dev, mesh=m, scenario=case, step=step,
                             err_z=abs(fd[i]-dz[i]).max(), err_L=abs(dl[i]-dloss(z[i], dz[i])),
                             norm_z=abs(dz[i]).max(), dL=dloss(z[i], dz[i])))
    print(dev, m, rows[-1], flush=True)
    return rows, work, {f"{dev}__M{m}__{k}": v for k, v in out.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--fine", action="store_true")
    args = parser.parse_args()
    prefix = "balance_probe_fine" if args.fine else "balance_probe"
    tasks = [(args.root.resolve(), d, m, FINE if args.fine else STEPS) for d in PRIORITY for m in MESHES]
    with ProcessPoolExecutor(args.workers) as pool:
        reports = list(pool.map(probe, tasks))
    for name, j in (("", 0), ("_cost", 1)):
        write_table(DATA/f"{prefix}{name}.csv", [q for results in reports for q in results[j]])
    np.savez_compressed(DATA/f"{prefix}.npz", **{k: x for _, _, z in reports for k, x in z.items()})
