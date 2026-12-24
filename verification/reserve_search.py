"""R6 candidate generation and one measured recentering for each independent arm."""
import argparse
from itertools import combinations
import time
from .reserve_block import predict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from reproduction import geometry
from .joint_catalog import domain
from .reserve_fields import SYSTEMS, background, field, refs as scenarios, library, ids_for, signature
from .joint_search import groups, apply_atom
from .fab_adjoint import describe, evaluate
from .fab_generate import Filter
from .fab_search import moves_for, adjacency, unpack
from .neighbor_fields import masks, target, geometry_id, archived_workflow, persist
from .guard_search import increments, protected
from .balance_search import start_codes
from .reserve_model import (ORDER, STARTS, ARMS, RULES, LOCAL, BUDGET, frozen, folder,
                         history, values as direct_values, key_rank, grade, observed,
                         merit)


def cross_pairs(dev, arm, moves, menu, z, grad, goal):
    """Inverse-position pairs and distant combinations of complementary single actions."""
    rank = merit(dev, arm, z[:, None]+grad, goal, "pair")
    order = np.argsort(rank, kind="stable")
    pos, dst = moves.T
    lookup = {(int(p), int(t)): j for j, (p, t) in enumerate(moves)}
    pairs = {}
    # For each active cell, the best local actions at opposite sites can differ.
    by_pos = {}
    for i in order:
        by_pos.setdefault(int(pos[i]), []).append(int(i))
    for p, ii in by_pos.items():
        q = 2499-p
        if p >= q or q not in by_pos:
            continue
        for i in ii[:3]:
            for j in by_pos[q][:3]:
                pairs[i, j] = None
        for row in menu:
            a = lookup.get((p, int(row[p])))
            b = lookup.get((q, int(row[q])))
            if a is not None and b is not None:
                pairs[a, b] = None
    # Also allow motion between non-opposite positions and across radial bands.
    loss, f, _ = observed(dev, z[:, None]+grad, goal)
    selected = dict.fromkeys(map(int, order[:48]))
    for j in (0, 1, 4, 5, 6, 7, 10, 11, 12, 15, 14, 17):
        for score in (loss[j], f[j]):
            for i in np.argsort(score, kind="stable")[:6]:
                selected[int(i)] = None
    for i in selected:
        p = pos[i]
        for j in selected:
            q = pos[j]
            if p < q and (p//50-q//50)**2+(p%50-q%50)**2 >= 100:
                pairs[i, j] = None
    return list(pairs)


def path(dev, arm, ids, moves, atoms, inc, z, goal, safe, rule, radii, protect=None):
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
            score = merit(dev, arm, u[:, None]+delta[:, pool], goal, rule)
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
    root, dev, arm, v = task
    if feedback is None:
        tag = v
        pair, records = frozen()[dev, tag], history(dev, tag)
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
        measure = grade(dev, arm, vals, goal)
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
            pairs = cross_pairs(dev, arm, moves, menu, values, grad, goal)
            step = increments(moves, pairs, grad)
            price = merit(dev, arm, values[:, None]+step[2], goal, "pair")
            path_pairs = [pairs[i] for i in np.argsort(price, kind="stable")]
            trial = path(dev, arm, cur, moves, pairs, step, values, goal, safe, rule, radii)
        else:
            trial = path(dev, arm, cur, moves, atoms, inc, values, goal, safe, rule, radii, mask)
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
    forecast = linear if arm == "tangent" else finite
    options, picked = [], []
    for g in subsets:
        x = cur.copy()
        ok = apply_atom(x, edits, g, safe)
        options.append(x if ok else None)
    for count in (1, 2):
        price = merit(dev, arm, np.swapaxes(forecast, 0, 1), goal, "risk")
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
    print(dev, arm, v, level, j, rows[j]["N"], rows[j]["W"], rows[j]["gate"],
          round(perf_counter()-start, 2), flush=True)
    persist(prefix.with_suffix(".npz"), indices=np.array(codes))
    meta = dict(device=dev, variant=v, arm=arm, goal=goal.tolist(), rows=rows, factors=factors, batch=batch,
                seconds=perf_counter()-start, signatures=sig, anchor=tag)
    tmp = prefix.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, allow_nan=False), encoding="utf8")
    tmp.replace(prefix.with_suffix(".json"))


def initial(task):
    root, dev, arm, name = task
    path = root/f"run_{dev}_{name}.json"
    if not path.exists():
        run(task)
    q = json.loads(path.read_text(encoding="utf8"))
    if ((q["device"], q["arm"], q["variant"]) != (dev, arm, name) or len(q["rows"]) != BUDGET
            or len(q["factors"]) != (BUDGET+2)*10 or not path.with_suffix(".npz").is_file()):
        raise ValueError("Incomplete search")


def prepare(root):
    archived_workflow(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--devices", choices=ORDER, nargs="+", default=ORDER)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--starts", choices=STARTS, nargs="+", default=STARTS)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    roots = {arm: folder(a.base.resolve(), arm) for arm in a.arms}
    for path_root in roots.values():
        path_root.mkdir(exist_ok=True, parents=True)
    jobs = [(roots[arm], d, arm, name) for d in a.devices for arm in a.arms for name in a.starts]
    if len(jobs) != len(set(jobs)):
        raise ValueError("Duplicated tasks")
    # The pinned V6 modules cannot change directories in a live interpreter.
    for arm, root in roots.items():
        with ProcessPoolExecutor(a.workers) as pool:
            pool.submit(prepare, root).result()
            from .fab_catalog import blockfile
            futures = []
            for d in a.devices:
                files = [blockfile(a.base.resolve().parent/"Bridge1", d, mesh, state) for mesh in (30, 40)
                         for state in ("mix_plus_1640", "plus2")]
                while not all(p.is_file() for p in files):
                    if not a.wait:
                        raise FileNotFoundError(d)
                    time.sleep(6)
                futures.extend(pool.submit(initial, j) for j in jobs if j[1:3] == (d, arm))
                for f in futures:
                    if f.done():
                        f.result()
            for f in futures:
                f.result()
