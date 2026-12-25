"""Three matched centers, finite R6 updates and a measured feedback center."""
import argparse
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from reproduction import geometry
from .reserve_block import predict
from .joint_catalog import domain
from .reserve_fields import SYSTEMS, background, refs as scenarios, library, ids_for, signature
from .joint_search import groups, apply_atom
from .fab_adjoint import describe, evaluate
from .fab_generate import Filter
from .fab_search import moves_for, adjacency, unpack
from .neighbor_fields import masks, target, geometry_id, archived_workflow, persist
from .guard_search import increments, protected
from .balance_search import start_codes
from .reserve_search import cross_pairs
from .active_model import (ORDER, STARTS, RULES, LOCAL, BUDGET, frozen, field, history, values as direct_values,
                           order as key_rank, grade, observed, merit)


def path(dev, ids, moves, atoms, inc, z, goal, safe, rule, radii, protect=None):
    sizes, cells, delta = inc
    active = np.ones(len(atoms), bool)
    cur, u = ids.copy(), z.copy()
    busy = np.zeros(2501, bool)
    log, rejects, used = [], 0, 0
    if protect is not None and rule == "margin":
        active &= protect
    for radius in radii:
        while used < radius:
            pool = np.flatnonzero(active & (sizes <= radius-used))
            if not pool.size:
                raise ArithmeticError("Infeasible radius")
            score = merit(dev, u[:, None]+delta[:, pool], goal, rule)
            refresh = min(radius, used+(1 if dev.endswith("rot") or rule == "pair" else 3))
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


def run(task, feedback=None):
    root, dev, v = task
    if feedback is None:
        tag = v
        pair, records = frozen()[dev, tag], history(dev, tag)
    else:
        tag, pair, records = feedback
    prefix = root/f"run_{dev}_{v}"
    base = root.parent/"Joint1"
    start = perf_counter()
    micro, _, cap = archived_workflow(root)
    core, shell, outer = masks(geometry, dev)
    goal = target(cap, dev)
    obs = core.ravel(), outer.ravel(), goal
    sid, params, _, menu, sig = domain(base, dev)
    cur, pair = start_codes(dev, sid, params, menu, pair, records)
    if np.any(menu[:, ~shell.ravel()] != cur[~shell.ravel()]):
        raise ValueError("Changed immutable cells")
    gate = Filter(micro)
    safe = adjacency(gate, [gate.register(int(k), x) for k, x in zip(sid, params, strict=True)])
    libs, refs, offsets = {}, {}, {}
    factors, rows, codes = [], [], []
    catalog = root.parent/"Bridge1"
    key = signature(sid, params)
    for m, s in SYSTEMS:
        truth = field(root, dev, tag, pair, m, s)
        bg = background(root.parent, dev, m, s)
        refs[m, s] = scenarios(bg, s)
        libs[m, s] = library(catalog, dev, m, s, sig, key, libs.get((m, "nominal")))
        start_ids = ids_for(cur, s, shell.ravel(), len(sid))
        t = perf_counter()
        raw, _, _, res = evaluate(libs[m, s], start_ids, refs[m, s], obs)
        offsets[m, s] = truth.reshape(-1, 2, 2)-raw
        factors.append((-1, "anchor", m, s, res, perf_counter()-t))

    def score(x, rule, moves=None):
        values, grad, legacy = [], [], []
        for m, s in SYSTEMS:
            active_ids = ids_for(x, s, shell.ravel(), len(sid))
            t = perf_counter()
            raw, a, b, res = evaluate(libs[m, s], active_ids, refs[m, s], obs, moves=moves, offset=offsets[m, s])
            factors.append((len(rows), rule, m, s, res, perf_counter()-t))
            values.extend(a)
            grad.extend(b)
            for depth, gap, bg in refs[m, s]:
                legacy.append(describe(raw+offsets[m, "nominal"], bg, depth, gap, *obs, False)[0])
        return np.stack(values), np.array(grad), np.stack(legacy)

    def append(x, vals, rule, radius, pred, trace, conflicts, legacy):
        measure = grade(dev, vals, goal)
        rows.append(dict(rule=rule, stage=level, radius=radius, key=geometry_id(*unpack(x, sid, params)),
                         **measure,
                         z=vals.tolist(), tangent=pred.tolist(), legacy=legacy.tolist(),
                         history=trace, rejected=conflicts))
        codes.append(x.copy())

    rules = RULES if feedback is None else LOCAL
    level = int(feedback is not None)
    first = len(rows)
    moves = moves_for(cur, menu)
    values, grad, legacy = score(cur, "center", moves)
    expected = direct_values(dev, records)
    for a, b in zip(observed(dev, values, goal), expected, strict=True):
        if b is not None:
            np.testing.assert_allclose(a[:len(b)], b, atol=2.e-10, rtol=0.)
    append(cur, values, "center", 0, values, [], 0, legacy)
    atoms = groups(cur, menu, moves, "balance", sid, params)
    inc = increments(moves, atoms, grad)
    mask = protected(cur, moves, atoms, params) if dev == "circ_rot" else None
    for rule, radii in rules:
        if rule == "pair":
            pairs = cross_pairs(dev, "common", moves, menu, values, grad, goal)
            step = increments(moves, pairs, grad)
            price = merit(dev, values[:, None]+step[2], goal, "pair")
            path_pairs = [pairs[i] for i in np.argsort(price, kind="stable")]
            trial = path(dev, cur, moves, pairs, step, values, goal, safe, rule, radii)
        else:
            trial = path(dev, cur, moves, atoms, inc, values, goal, safe, rule, radii, mask)
        for radius, (x, pred, trace, conflicts) in zip(radii, trial, strict=True):
            vals, _, legacy = score(x, rule)
            append(x, vals, rule, radius, pred, trace, conflicts, legacy)
    # Six distinct, individually safe cells, selected in pairs by the common tangent screen.
    pool = []
    for atom in path_pairs:
        for i in atom:
            if (moves[i, 0] not in {moves[j, 0] for j in pool}
                    and apply_atom(cur.copy(), moves, (i,), safe)):
                pool.append(int(i))
            if len(pool) == 6:
                break
        if len(pool) == 6:
            break
    if len(pool) != 6:
        raise ValueError("Insufficient admissible edits")
    edits = moves[pool]
    subsets = [(i,) for i in range(6)]+list(combinations(range(6), 2))
    linear = np.array([values+grad[:, [pool[i] for i in g]].sum(axis=1) for g in subsets])
    finite, ledger = [], []
    for m, s in SYSTEMS:
        y, info = predict(libs[m, s], ids_for(cur, s, shell.ravel(), len(sid)),
                          refs[m, s], obs, edits, subsets, offsets[m, s])
        if int(info["columns"]) != 38 or not 0. <= info["residual"] < 1.e-7:
            raise ArithmeticError("Reduced update budget")
        factors.append((-2, "finite", m, s, float(info["residual"]), float(info["seconds"])))
        ledger.append([m, s, float(info["projected"]), int(info["columns"])])
        finite.append(y)
    finite = np.concatenate(finite, axis=1)
    forecast = finite
    options, picked = [], []
    for g in subsets:
        x = cur.copy()
        ok = apply_atom(x, edits, g, safe)
        options.append(x if ok else None)
    for count in (1, 2):
        price = merit(dev, np.swapaxes(forecast, 0, 1), goal, "risk")
        eligible = [i for i, g in enumerate(subsets) if len(g) == count and options[i] is not None]
        j = min(eligible, key=lambda i: (any(np.array_equal(options[i], u) for u in codes), price[i]))
        picked.append(j)
        rule = "single_update" if count == 1 else "pair_update"
        x = options[j]
        vals, _, legacy = score(x, rule)
        append(x, vals, rule, count, linear[j], [edits[list(subsets[j])].tolist()], 0, legacy)
    batch = dict(edits=edits.tolist(), linear=linear.tolist(), finite=finite.tolist(),
                 picked=picked, admissible=[int(u is not None) for u in options], ledger=ledger)
    j = min(range(first, len(rows)), key=lambda i: key_rank(rows[i]))
    rows[j]["chosen"] = True
    print(dev, v, level, j, rows[j]["N"], rows[j]["W"], rows[j]["gate"],
          round(perf_counter()-start, 2), flush=True)
    persist(prefix.with_suffix(".npz"), indices=np.array(codes))
    meta = dict(device=dev, variant=v, goal=goal.tolist(), rows=rows, factors=factors, batch=batch,
                seconds=perf_counter()-start, signatures=sig, anchor=tag)
    tmp = prefix.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, allow_nan=False), encoding="utf8")
    tmp.replace(prefix.with_suffix(".json"))


def initial(task):
    root,d,v = task
    path = root/f"run_{d}_{v}.json"
    if not path.exists():
        run(task)
    rec = json.loads(path.read_text(encoding="utf8"))
    if (len(rec["rows"])!=BUDGET or len(rec["factors"])!=120 or rec["variant"]!=v or rec["device"]!=d
            or not path.with_suffix(".npz").exists()):
        raise ValueError("Incomplete trace")


def prepare(root):
    archived_workflow(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("--devices",choices=ORDER,nargs="+",default=ORDER)
    p.add_argument("--workers",type=int,default=4)
    args = p.parse_args()
    root = args.base.resolve()
    root.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        pool.submit(prepare,root).result()
        list(pool.map(initial, [(root,d,v) for d in args.devices for v in STARTS]))
