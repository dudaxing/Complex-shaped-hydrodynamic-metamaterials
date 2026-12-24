"""Reference Green blocks and frozen first-pair and six-change checks on the circular cloak."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
from scipy.linalg import block_diag
from . import bridge_local as bl
from .bridge_local import D, DATA, GOAL, STARTS, TRAIN, ARMS, SYSTEMS, GROUPS
from .bridge_model import write_table
from .fab_adjoint import assemble, describe, evaluate
from .reserve_block import _projection, _solve

GROUP = (*combinations(range(6), 1), *combinations(range(6), 2), *(tuple(range(k)) for k in range(3, 7)))
METHODS = ("green", "one", "two", "three", "separate")
PAIR = {"bridge": (0, 1), "plain": (2, 3), "zero": (4, 5)}


def history(v):
    # bridge and zero selected the same first pair at inc and alt.
    return {a: ((0, 1) if v != "repair" and a == "zero" else PAIR[a]) for a in ARMS}


def menu(base, runs, v):
    extra = runs["zero", v]["edits"]
    if v != "repair":
        path = bl.folder(base, "bridge")/f"run_{D}_{v}.json"
        extra = json.loads(path.read_text(encoding="utf8"))["rows"][6]["history"][2]
    edits = np.asarray(runs["bridge", v]["edits"]+runs["plain", v]["edits"]+extra)
    if len(set(edits[:, 0])) != 6:
        raise ValueError("Repeated cell")
    for a, g in history(v).items():
        np.testing.assert_array_equal(edits[list(g)], runs[a, v]["edits"])
    for i, j in combinations(range(6), 2):
        x, y = (np.array(divmod(int(p), 50)) for p in edits[[i, j], 0])
        if max(abs(x-y)) <= 1 and (i, j) != (2, 3):
            raise ValueError("Unexpected contact between independent groups")
    return edits


def green(lib, cur, edits, n=50, r=6):
    """Exact joint residual equation without an inverse of any tile difference."""
    S, d, B = (a[cur] for a in lib)
    ids, upper, f = assemble(S, d, n, r)
    sites, dest = edits.T
    rows = ids[sites]
    k, width = rows.shape
    ds, dd, db = [a[dest]-a[cur[sites]] for a in lib]

    def columns():
        yield f
        for loc in rows:
            q = np.zeros((len(f), width))
            q[loc] = np.eye(width)
            yield q
        yield None

    Z, F, AZ, residual = _solve(columns(), upper)
    y = Z[:, :2]
    root = B+d.transpose(0, 2, 1)@y[ids]
    P = Z[:, 2:]
    G = P[rows.ravel()]
    W = np.empty((len(cur), 2, k*width))
    for j in range(0, k*width, width):
        W[:, :, j:j+width] = np.einsum("nwi,nwj->nij", d, P[:, j:j+width][ids])
    q0 = dd-ds@y[rows]
    tokens = np.arange(k*width).reshape(k, width)
    single, forces = [], []
    for i, b in enumerate(tokens):
        forces.append(np.linalg.solve(np.eye(width)+ds[i]@G[np.ix_(b, b)], q0[i]))
    forces = np.stack(forces)

    def update(group):
        g = list(group)
        I = tokens[g].ravel()
        local = G[np.ix_(I, I)]
        T = np.eye(len(I))+block_diag(*ds[g])@local
        b = q0[g].reshape(-1, 2)
        x = np.linalg.solve(T, b)
        # Lift to fields, applying the changed readout at the affected sites.
        Yg = y[rows[g]]+(local@x).reshape(len(g), width, 2)
        obs = W[:, :, I]@x
        obs[sites[g]] += db[g]+dd[g].transpose(0, 2, 1)@Yg
        fp = f.copy()
        np.add.at(fp, rows[g], dd[g])
        err = fp-AZ[:, :2]-AZ[:, 2:][:, I]@x
        np.add.at(err, rows[g], -(ds[g]@Yg))
        rel = np.linalg.norm(err, axis=0)/np.linalg.norm(fp, axis=0)
        if not np.all(rel < 1.e-7):
            raise ArithmeticError("Invalid exact Green reconstruction")
        if len(g) == 1:
            if g[0] != len(single):
                raise ValueError("Order singles before combinations")
            single.append(obs)
        separate = np.sum([single[j] for j in g], axis=0)
        x0 = forces[g].reshape(-1, 2)
        wrong = T@x0-b
        beta = np.linalg.svd(T, compute_uv=False)[-1]
        a = W[:, :, I]
        a[sites[g]] += dd[g].transpose(0, 2, 1)@local.reshape(len(g), width, -1)
        mix = (local@x0).reshape(len(g), width, 2)
        for l in range(len(g)):
            block = slice(l*width, (l+1)*width)
            mix[l] -= local[block, block]@x0[block]
        direct = dd[g].transpose(0, 2, 1)@mix
        # A bound on the absolute error of summing separate raw-field increments.
        bound = np.linalg.norm(a)*np.linalg.norm(wrong)/beta+np.linalg.norm(direct)
        if not np.linalg.norm(obs-separate) <= bound+1.e-10:
            raise ArithmeticError("Invalid interaction envelope")
        return root+obs, root+separate, dict(sigma_min=beta, uncoupled_residual=np.linalg.norm(wrong),
                                           joint_residual=max(rel), raw_bound=bound,
                                           raw_difference=np.linalg.norm(obs-separate))

    return root, update, residual, F.shape[1]


def case(base, m, s):
    sid, params, _, options, sig = bl.domain(base.parent/"Joint1", D)
    runs = bl.proposals(base, sid, params, options, sig)
    key = bl.signature(sid, params)
    core, shell, outer = bl.masks(bl.geometry, D)
    obs = core.ravel(), outer.ravel(), GOAL
    lib = bl.library(base, D, m, s, sig, key)
    refs = bl.refs(bl.background(base.parent, D, m, s), s)
    old, *_ = bl.read_fields(base, m, s, sig, key, runs)
    index = [TRAIN.index((m, t)) for t in GROUPS[s]]
    pred, rows, costs, truth6 = {}, [], [], {}
    for v in STARTS:
        anchor = runs["bridge", v]["codes"][0]
        edits = menu(base, runs, v)
        if any(t not in options[:, p] or t == anchor[p] for p, t in edits):
            raise ValueError("Invalid change")
        cur = bl.ids_for(anchor, s, shell.ravel(), len(sid))
        both = cur.copy()
        both[edits[:, 0]] = edits[:, 1]
        k = bl.geometry_id(*bl.unpack(anchor, sid, params))
        truth = bl.field(bl.folder(base, "bridge"), D, v, bl.frozen()[D, v], m, s).reshape(-1, 2, 2)
        meta = dict(start=v, mesh=m, wall=s, key=k)
        stamp = perf_counter()
        root, exact, err, cols = green(lib, cur, edits)
        costs.append(dict(**meta, kind="green", seconds=perf_counter()-stamp, columns=cols, residual=err))
        stamp = perf_counter()
        z0, projected, err, cols = _projection(lib, cur, edits, 3, 50, 6)
        costs.append(dict(**meta, kind="krylov", seconds=perf_counter()-stamp, columns=cols, residual=err))
        np.testing.assert_allclose(root, z0, atol=1.e-10, rtol=0.)
        off = truth-root
        stamp = perf_counter()
        full, z, _, res = evaluate(lib, both, refs, obs, offset=off)
        costs.append(dict(**meta, kind="six", seconds=perf_counter()-stamp, columns=2, residual=res))
        truth6[v] = z
        truth_raw = {GROUP[-1]: full}
        for a, pair in history(v).items():
            j = list(runs).index((a, v))
            for offset, seq in enumerate(((pair[0],), (pair[1],), pair)):
                truth_raw[seq] = old[3*j+offset].reshape(-1, 2, 2)

        def observe(x):
            return np.stack([describe(x+off, bg, h, gap, *obs, False)[0] for h, gap, bg in refs])

        local = []
        for i, group in enumerate(GROUP):
            start = perf_counter()
            ref, separate, stats = exact(group)
            obs0 = observe(ref)
            diff = float(np.max(abs(ref-truth_raw[group]))) if group in truth_raw else ""
            if diff != "" and diff > 1.e-9:
                raise ArithmeticError("Mismatch with reassembled field")
            timing = perf_counter()-start
            one = [obs0]
            start = perf_counter()
            for j in range(1, 4):
                u, rel = projected(group, j)
                stats["residual"+str(j)] = rel
                stats["raw"+str(j)] = np.linalg.norm(u-ref)
                one.append(observe(u))
            stats["joint_seconds"] = timing
            stats["projection_seconds"] = perf_counter()-start
            one.append(observe(separate))
            local.append(np.stack(one))
            rows.append(dict(**meta, group=i, count=len(group), reassembled_max=diff, **stats))
        pred[v] = np.stack(local)
        print(v, m, s, *[round(t["seconds"], 3) for t in costs[-3:]], flush=True)
        del exact, projected
    return index, pred, truth6, costs, rows


def jobs(task):
    return case(*task)


def compute(base, workers):
    results = {v: np.empty((len(GROUP), len(METHODS), len(TRAIN), 7)) for v in STARTS}
    direct = {v: np.empty((len(TRAIN), 7)) for v in STARTS}
    costs, rows = [], []
    with ProcessPoolExecutor(workers) as pool:
        for index, pred, truth, c, r in pool.map(jobs, [(base, m, s) for m, s in SYSTEMS]):
            for v in STARTS:
                results[v][:, :, index] = pred[v]
                direct[v][index] = truth[v]
            costs.extend(c)
            rows.extend(r)
    if len(rows) != len(STARTS)*len(GROUP)*len(SYSTEMS):
        raise ArithmeticError("Missing Green record")
    sid, params, _, options, sig = bl.domain(base.parent/"Joint1", D)
    runs = bl.proposals(base, sid, params, options, sig)
    extras = {"direct_"+v: direct[v] for v in STARTS}
    extras.update({"edits_"+v: menu(base, runs, v) for v in STARTS})
    for v in STARTS:
        np.testing.assert_allclose(results[v][-1, 0], direct[v], atol=1.e-10, rtol=0.)
    write_table(DATA/"reserve_block_cost.csv", costs)
    write_table(DATA/"reserve_block_residual.csv", rows)
    np.savez_compressed(DATA/"reserve_block.npz", **results, **extras)


def export():
    from .reserve_block_report import render
    render()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=Path("output/Bridge1"), type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if not args.offline:
        compute(args.base.resolve(), args.workers)
    export()
