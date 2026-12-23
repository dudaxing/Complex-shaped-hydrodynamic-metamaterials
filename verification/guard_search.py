"""Three archived feasible geometries, six independent MAC anchors per start, two R6 updates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from reproduction import geometry
from .joint_catalog import domain, blocks
from .joint_select import direct_fields, PAIRED
from .joint_search import SYSTEMS, groups, apply_atom
from .fab_adjoint import describe, evaluate
from .fab_generate import Filter, load, tile
from .fab_panel import control, DATA
from .fab_search import reference as old_reference, moves_for, adjacency, unpack
from .neighbor_fields import masks, target, geometry_id, archived_workflow, persist
from .guard_model import (observed, assessment, reduce_cases, fit, PRIORITY, STARTS,
                          old_tag, history, from_logs)

RULES = ((("open", (12,)), ("risk", (4, 12, 32, 72)), ("margin", (12,)), ("nominal", (16,))),
         (("risk", (4, 16, 40)), ("margin", (8,)), ("nominal", (8,))))


def increments(moves, atoms, der):
    lengths = np.array([len(g) for g in atoms])
    if not len(lengths):
        raise ArithmeticError("No moves")
    ix = np.zeros((len(atoms), max(lengths)), np.int32)
    for i, a in enumerate(atoms):
        ix[i, :len(a)] = a
    valid = np.arange(ix.shape[1]) < lengths[:, None]
    cells = np.where(valid, moves[ix, 0], 2500)
    response = np.zeros((len(der), len(atoms), 7))
    for k in range(ix.shape[1]):
        ok = valid[:, k]
        response[:, ok] += der[:, ix[ok, k]]
    return lengths, cells, response


def path(dev, ids, moves, atoms, inc, z, goal, safe, rule, radii, protect=None):
    sizes, cells, delta = inc
    active = np.ones(len(atoms), bool)
    cur, u = ids.copy(), z.copy()
    busy = np.zeros(2501, bool)
    log, rejects, used = [], 0, 0
    # For one buffered path protect inner-ring first dimensions from local shortening.
    if protect is not None and rule == "margin":
        active &= protect
    for radius in radii:
        while used < radius:
            pool = np.flatnonzero(active & (sizes <= radius-used))
            if not pool.size:
                raise ArithmeticError("Infeasible radius")
            score = fit(dev, reduce_cases(*observed(dev, u[:, None]+delta[:, pool], goal)), rule)
            refresh = min(radius, used+(1 if dev.endswith("rot") else 3))
            for i in pool[np.argsort(score, kind="stable")]:
                if busy[cells[i]].any() or used+sizes[i] > radius:
                    continue
                if not apply_atom(cur, moves, atoms[i], safe):
                    active[i] = False
                    rejects += 1
                    continue
                busy[cells[i, :sizes[i]]] = True
                used += sizes[i]
                log.append(moves[list(atoms[i])].tolist())
                u += delta[:, i]
                if used >= refresh:
                    break
            active &= ~busy[cells].any(axis=1)
        yield cur.copy(), u.copy(), log.copy(), rejects


def protected(cur, moves, atoms, params):
    ij = np.array(divmod(moves[:, 0], 50))-24.5
    r = np.linalg.norm(ij, axis=0)
    blocked = ((r >= 7.) & (r < 7.+8/3)
               & (params[moves[:, 1], 0] < params[cur[moves[:, 0]], 0]))
    return np.array([not any(blocked[j] for j in a) for a in atoms])


def start_codes(dev, v, sid, params, menu, refinement=None):
    pair = (load(DATA/"joint_shortlist.npz")[dev, old_tag(dev, v)] if refinement is None
            else refinement[1])
    lut = {tile(k, p): j for j, (k, p) in enumerate(zip(sid, params, strict=True))}
    cur = np.array([lut[tile(k, p)] for k, p in zip(pair[0].flat, pair[1].reshape(-1, 9), strict=True)])
    if not (menu == cur).any(axis=0).all() or geometry_id(*pair) != (
            history(dev, v) if refinement is None else refinement[2])[0]["key"]:
        raise ValueError("Anchor mismatch")
    return cur, pair


LOCAL = ((("risk", (1, 2, 4, 8, 16, 32)), ("margin", (1, 3, 6, 12)), ("nominal", (4, 12))),)


def run(task, refinement=None):
    root, dev, v = task
    prefix = root/f"run_{dev}_{v}"
    base = root.parent/"Joint1"
    start = perf_counter()
    micro, _, cap = archived_workflow(root if refinement is None else root/"trials")
    core, shell, outer = masks(geometry, dev)
    goal = target(cap, dev)
    obs = core.ravel(), outer.ravel(), goal
    sid, params, _, menu, sig = domain(base, dev)
    cur, pair = start_codes(dev, v, sid, params, menu, refinement)
    if np.any(menu[:, ~shell.ravel()] != cur[~shell.ravel()]):
        raise ValueError("Changed immutable cells")
    gate = Filter(micro)
    safe = adjacency(gate, [gate.register(int(k), x) for k, x in zip(sid, params, strict=True)])
    libs, refs, old, offsets = {}, {}, {}, {}
    factors, rows, codes = [], [], []
    for m, s in SYSTEMS:
        src = PAIRED if s == "mix_minus_1640" else s
        source, tag = (base, old_tag(dev, v)) if refinement is None else (root, refinement[0])
        truth = direct_fields(source, dev, tag, pair, m, src)["fields"]
        bg = control(root.parent, m, src)
        old[m, s] = old_reference(root.parent, m, s)
        refs[m, s] = [(d, g, bg) for d, g, _ in old[m, s]]
        libs[m, s] = blocks(base, dev, m, s, sig)
        t = perf_counter()
        raw, _, _, res = evaluate(libs[m, s], cur, refs[m, s], obs)
        offsets[m, s] = truth.reshape(-1, 2, 2)-raw
        factors.append((-1, "anchor", m, s, res, perf_counter()-t))

    def score(x, rule, moves=None):
        values, grad, legacy = [], [], []
        for m, s in SYSTEMS:
            t = perf_counter()
            raw, a, b, res = evaluate(libs[m, s], x, refs[m, s], obs, moves=moves, offset=offsets[m, s])
            factors.append((len(rows), rule, m, s, res, perf_counter()-t))
            values.extend(a)
            grad.extend(b)
            for depth, gap, bg in old[m, s]:
                legacy.append(describe(raw+offsets[m, "nominal"], bg, depth, gap, *obs, False)[0])
        return np.stack(values), np.array(grad), np.stack(legacy)

    def append(x, vals, rule, radius, pred, trace, conflicts, legacy):
        measure = reduce_cases(*observed(dev, vals, goal))
        rows.append(dict(rule=rule, stage=level, radius=radius, key=geometry_id(*unpack(x, sid, params)),
                         **assessment(dev, measure), merit=float(fit(dev, measure)),
                         z=vals.tolist(), tangent=pred.tolist(), legacy=legacy.tolist(),
                         history=trace, rejected=conflicts))
        codes.append(x.copy())

    for level, rules in enumerate(RULES if refinement is None else LOCAL):
        first = len(rows)
        moves = moves_for(cur, menu)
        values, grad, legacy = score(cur, "center", moves)
        if level == 0:
            expected = from_logs(dev, history(dev, v) if refinement is None else refinement[2])
            for a, b in zip(observed(dev, values, goal), expected, strict=True):
                if b is not None:
                    np.testing.assert_allclose(a, b, atol=2.e-10, rtol=0.)
        append(cur, values, "center", 0, values, [], 0, legacy)
        atoms = groups(cur, menu, moves, "balance", sid, params)
        inc = increments(moves, atoms, grad)
        mask = protected(cur, moves, atoms, params) if dev == "circ_rot" else None
        for rule, radii in rules:
            trial = path(dev, cur, moves, atoms, inc, values, goal, safe, rule, radii, mask)
            for radius, (x, pred, trace, conflicts) in zip(radii, trial, strict=True):
                vals, _, legacy = score(x, rule)
                append(x, vals, rule, radius, pred, trace, conflicts, legacy)
        j = min(range(first, len(rows)), key=lambda i: (1-rows[i]["feasible"], rows[i]["merit"], i))
        cur = codes[j].copy()
        rows[j]["chosen"] = True
        print(dev, v, level, j, rows[j]["N"], rows[j]["W"], rows[j]["max_ratio"],
              round(perf_counter()-start, 2), flush=True)
    persist(prefix.with_suffix(".npz"), indices=np.array(codes))
    meta = dict(device=dev, variant=v, goal=goal.tolist(), rows=rows, factors=factors,
                seconds=perf_counter()-start, signatures=sig, anchor=tag)
    tmp = prefix.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, allow_nan=False), encoding="utf8")
    tmp.replace(prefix.with_suffix(".json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--devices", choices=PRIORITY, nargs="+", default=PRIORITY)
    p.add_argument("--starts", choices=STARTS, nargs="+", default=STARTS)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    folder = a.root.resolve()
    archived_workflow(folder)
    jobs = [(folder, d, v) for d in a.devices for v in a.starts]
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(run, jobs))
