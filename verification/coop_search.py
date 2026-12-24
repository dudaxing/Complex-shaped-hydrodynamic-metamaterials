"""R6 candidate generation and one measured recentering for each independent arm."""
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
from .balance_search import start_codes
from .coop_model import (ORDER, STARTS, ARMS, RULES, LOCAL, BUDGET, frozen, folder, source,
                         history, values as direct_values, key_rank, grade, observed,
                         merit, SEEDS, STRIP)


def additions(moves):
    # Exact adjacent seed / one-ring pairs, including different actions on the two cells.
    for i in np.flatnonzero(np.isin(moves[:, 0], SEEDS)):
        c = moves[i, 0]
        other = moves[:, 0]
        near = np.maximum(abs(other//50-c//50), abs(other%50-c%50)) == 1
        for j in np.flatnonzero(near & (STRIP[other] == 1)):
            yield int(i), int(j)


def path(dev, arm, ids, moves, atoms, inc, z, goal, safe, rule, radii, protect=None):
    sizes, cells, delta = inc
    active = np.ones(len(atoms), bool)
    cur, u = ids.copy(), z.copy()
    busy = np.zeros(2501, bool)
    log, rejects, used = [], 0, 0
    zone = dev == "circ_cloak" and arm != "fixed" and rule == "couple"
    if zone:
        active &= (STRIP[cells] <= 2).all(axis=1)
        paired = ((sizes == 2) & np.isin(cells[:, 0], SEEDS) & (STRIP[cells[:, 1]] == 1) &
                  (np.maximum(abs(cells[:, 0]//50-cells[:, 1]//50),
                              abs(cells[:, 0]%50-cells[:, 1]%50)) == 1))
    # For one buffered path protect inner-ring first dimensions from local shortening.
    if protect is not None and rule == "margin":
        active &= protect
    for radius in radii:
        while used < radius:
            pool = np.flatnonzero(active & (sizes <= radius-used))
            if zone and not used:
                pool = pool[paired[pool]]
            if not pool.size:
                raise ArithmeticError("Infeasible radius")
            score = merit(dev, arm, u[:, None]+delta[:, pool], goal, rule)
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
    libs, refs, old, offsets = {}, {}, {}, {}
    factors, rows, codes = [], [], []
    for m, s in SYSTEMS:
        src = PAIRED if s == "mix_minus_1640" else s
        truth = source(root, dev, tag, pair, m, src)["fields"]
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
        measure = grade(dev, arm, vals, goal)
        rows.append(dict(rule=rule, stage=level, radius=radius, key=geometry_id(*unpack(x, sid, params)),
                         **measure,
                         z=vals.tolist(), tangent=pred.tolist(), legacy=legacy.tolist(),
                         history=trace, rejected=conflicts))
        codes.append(x.copy())

    for level, rules in enumerate((RULES if feedback is None else LOCAL,)):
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
        if dev == "circ_cloak" and arm != "fixed":
            atoms = list(dict.fromkeys([*atoms, *additions(moves)]))
        inc = increments(moves, atoms, grad)
        mask = protected(cur, moves, atoms, params) if dev == "circ_rot" else None
        for rule, radii in rules:
            trial = path(dev, arm, cur, moves, atoms, inc, values, goal, safe, rule, radii, mask)
            for radius, (x, pred, trace, conflicts) in zip(radii, trial, strict=True):
                vals, _, legacy = score(x, rule)
                append(x, vals, rule, radius, pred, trace, conflicts, legacy)
        j = min(range(first, len(rows)), key=lambda i: key_rank(rows[i]))
        rows[j]["chosen"] = True
        print(dev, arm, v, level, j, rows[j]["N"], rows[j]["W"], rows[j]["gate"],
              round(perf_counter()-start, 2), flush=True)
    persist(prefix.with_suffix(".npz"), indices=np.array(codes))
    meta = dict(device=dev, variant=v, arm=arm, goal=goal.tolist(), rows=rows, factors=factors,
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
            or len(q["factors"]) != (BUDGET+1)*6 or not path.with_suffix(".npz").is_file()):
        raise ValueError("Incomplete search")


def prepare(root):
    archived_workflow(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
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
            list(pool.map(initial, [job for job in jobs if job[2] == arm]))
