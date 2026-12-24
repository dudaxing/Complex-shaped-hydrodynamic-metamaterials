"""Three calibrated geometries, six independent MAC anchors per start, two R6 updates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from reproduction import geometry
from .joint_catalog import domain, blocks
from .joint_select import PAIRED
from .joint_search import SYSTEMS, groups, apply_atom
from .fab_adjoint import describe, evaluate
from .fab_generate import Filter, tile
from .fab_panel import control
from .fab_search import reference as old_reference, moves_for, adjacency, unpack
from .neighbor_fields import masks, target, geometry_id, archived_workflow, persist
from .guard_search import increments, protected
from .balance_model import (observed, assess, reduce_cases, fit, PRIORITY, STARTS, field,
                            anchor, history, values as direct_values, historic)

RULES = ((("balance", (2, 6, 18, 44)), ("regret", (8,)), ("peak", (12,)),
          ("margin", (4,)), ("nominal", (4, 16))),
         (("balance", (1, 4, 12, 28)), ("margin", (3,)), ("peak", (6,)), ("nominal", (8,))))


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
            score = fit(dev, reduce_cases(dev, *observed(dev, u[:, None]+delta[:, pool], goal)), rule)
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


def start_codes(dev, sid, params, menu, pair, records):
    lut = {tile(k, p): j for j, (k, p) in enumerate(zip(sid, params, strict=True))}
    cur = np.array([lut[tile(k, p)] for k, p in zip(pair[0].flat, pair[1].reshape(-1, 9), strict=True)])
    if (not (menu == cur).any(axis=0).all()
            or geometry_id(*pair) != records[0]["key"]):
        raise ValueError("Anchor mismatch")
    return cur, pair


LOCAL = ((("balance", (1, 2, 4, 8, 16)), ("margin", (1, 3, 7)),
          ("regret", (2, 6)), ("peak", (4,)), ("nominal", (4,))),)


def run(task, feedback=None):
    root, dev, v = task
    if feedback is None:
        tag = anchor(dev, v)
        pair, records = historic()[dev, tag], history(dev, tag)
    else:
        tag, pair, records = feedback
    prefix = root/f"run_{dev}_{v}"
    base = root.parent/"Joint1"
    start = perf_counter()
    micro, _, cap = archived_workflow(root if feedback is None else root/"trials")
    core, shell, outer = masks(geometry, dev)
    goal = target(cap, dev)
    obs = core.ravel(), outer.ravel(), goal
    sid, params, _, menu, sig = domain(base, dev)
    cur, pair = start_codes(dev, sid, params, menu, pair, records)
    if np.any(menu[:, ~shell.ravel()] != cur[~shell.ravel()]):
        raise ValueError("Changed immutable cells")
    gate = Filter(micro)
    safe = adjacency(gate, [gate.register(int(k), x) for k, x in zip(sid, params, strict=True)])
    libs, refs, old, offsets = {}, {}, {}, {}
    factors, rows, codes = [], [], []
    for m, s in SYSTEMS:
        src = PAIRED if s == "mix_minus_1640" else s
        truth = field(root, dev, tag, pair, m, src)["fields"]
        bg = control(root.parent, m, src)
        old[m, s] = old_reference(root.parent, m, s)
        if s == "plus5":
            old[m, s].append((2., .2, old[m, s][0][2]))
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
        measure = reduce_cases(dev, *observed(dev, vals, goal))
        rows.append(dict(rule=rule, stage=level, radius=radius, key=geometry_id(*unpack(x, sid, params)),
                         **assess(dev, measure), merit=float(fit(dev, measure)),
                         z=vals.tolist(), tangent=pred.tolist(), legacy=legacy.tolist(),
                         history=trace, rejected=conflicts))
        codes.append(x.copy())

    for level, rules in enumerate(RULES if feedback is None else LOCAL):
        first = len(rows)
        moves = moves_for(cur, menu)
        values, grad, legacy = score(cur, "center", moves)
        if level == 0:
            expected = direct_values(dev, records)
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
        j = min(range(first, len(rows)), key=lambda i: (1-rows[i]["feasible"], 1-rows[i]["functional"],
                                                            rows[i]["merit"], i))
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
