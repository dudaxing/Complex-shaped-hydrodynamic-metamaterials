"""Three-start constrained R6 search, with grouped and one-cell controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from reproduction import geometry
from .joint_catalog import domain, blocks, previous, TRAIN, MESHES, ORDER, VARIANTS
from .fab_adjoint import evaluate, loss2
from .fab_generate import Filter
from .fab_search import LABELS, moves_for, reference, adjacency, unpack
from .fab_mac import pending
from .fab_panel import DATA, read, location
from .neighbor_fields import masks, geometry_id, target, archived_workflow, persist

SYSTEMS = [(m, s) for m in MESHES for s in TRAIN]
CASES = [(m, name) for m, s in SYSTEMS for name in LABELS[s]]
NOM = [j for j, (_, s) in enumerate(CASES) if s == "nominal"]
PATHS = ((("size", (32,)), ("angle", (32,)), ("single", (32,)),
          ("balance", (8, 32, 96, 224)), ("nominal", (32,)), ("worst", (32,))),
         (("balance", (12, 64)), ("nominal", (24,)), ("worst", (24,))))


def limits(dev):
    data = [x for x in read(DATA/"fab_panel.csv") if x["device"] == dev and
            x["scenario"] == "nominal" and x["variant"] == "robust"]
    ref, = [x for x in read(DATA/"fab_cost.csv") if x["device"] == dev]
    if len(data) != 2:
        raise ValueError("Incomplete nominal panel")
    return max(float(x["L"]) for x in data), float(ref["winning_score"])


def objectives(y):
    return np.stack((np.max(y[NOM], axis=0), np.max(y, axis=0)), axis=-1)


def merit(obj, caps, rule):
    n, w = np.moveaxis(obj/np.asarray(caps), -1, 0)
    if rule == "nominal":
        return n+.025*w
    if rule == "worst":
        return w+.025*n
    return w+.35*n+2*np.maximum(n-1., 0.)


def groups(cur, menu, moves, rule, sid, params):
    """Generate atom indices. Each atom is a set of compatible replacements."""
    pos, to = moves.T
    src = cur[pos]
    if rule == "size":
        keep = ((sid[src] == sid[to]) & (params[src, 2:] == params[to, 2:]).all(axis=1))
        return [(int(i),) for i in np.flatnonzero(keep)]
    if rule == "angle":
        keep = ((sid[src] == sid[to]) & (params[src, :2] == params[to, :2]).all(axis=1)
                & (params[src, 3:] == params[to, 3:]).all(axis=1))
        return [(int(i),) for i in np.flatnonzero(keep)]
    atoms = [(i,) for i in range(len(pos))]
    if rule == "single":
        return atoms
    loc = {(int(p), int(t)): j for j, (p, t) in enumerate(moves)}
    # New angles relative to the same starting family on each equal-action orbit.
    active = np.unique(pos)
    patches = {}
    for p in active:
        x, y = divmod(int(p), 50)
        orbit = min((x, y), (49-y, x), (49-x, 49-y), (y, 49-x))
        for key in (("q", *orbit), ("p", x//2, y//2)):
            patches.setdefault(key, []).append(int(p))
    seen = set()
    for patch in patches.values():
        if len(patch) < 2:
            continue
        for row in menu:
            item = tuple(loc[p, int(row[p])] for p in patch if cur[p] != row[p])
            if len(item) > 1 and item not in seen:
                atoms.append(item)
                seen.add(item)
    return atoms


def apply_atom(ids, moves, indices, safe):
    """Tentative simultaneous update. Check internal and exterior edges, then commit."""
    cells, dest = moves[list(indices)].T
    before = ids[cells].copy()
    ids[cells] = dest
    if all(safe(ids, c, d) for c, d in zip(cells, dest, strict=True)):
        return True
    ids[cells] = before
    return False


def path(cur, moves, atoms, values, der, rule, radii, safe, caps):
    lengths = np.array([len(g) for g in atoms])
    if not len(lengths):
        raise ArithmeticError("Empty move set")
    indices = np.zeros((len(atoms), max(lengths)), np.int32)
    for i, a in enumerate(atoms):
        indices[i, :len(a)] = a
    valid = np.arange(indices.shape[1]) < lengths[:, None]
    cells = np.where(valid, moves[indices, 0], len(cur))
    response = np.zeros((len(der), len(atoms), 7))
    for k in range(indices.shape[1]):
        ok = valid[:, k]
        response[:, ok] += der[:, indices[ok, k]]
    chosen = cur.copy()
    alive = np.ones(len(atoms), bool)
    busy = np.zeros(len(cur)+1, bool)
    model = values.copy()
    log, rejected = [], 0
    for radius in radii:
        while busy.sum() < radius:
            subset = np.flatnonzero(alive & (lengths <= radius-busy.sum()))
            if not len(subset):
                raise ArithmeticError(f"No feasible subset for {rule} {radius}")
            obj = objectives(np.sqrt(loss2(model[:, None]+response[:, subset])))
            cost = merit(obj, caps, rule)
            threshold = min(radius, busy.sum()+6)
            for i in subset[np.argsort(cost, kind="stable")]:
                if busy[cells[i]].any() or busy.sum()+lengths[i] > radius:
                    continue
                if not apply_atom(chosen, moves, atoms[i], safe):
                    alive[i] = False
                    rejected += 1
                    continue
                log.append(moves[list(atoms[i])].tolist())
                busy[cells[i, :lengths[i]]] = True
                model += response[:, i]
                if busy.sum() >= threshold:
                    break
            alive &= ~busy[cells].any(axis=1)
        yield chosen.copy(), np.sqrt(loss2(model)), log.copy(), rejected


def prepare(root, dev):
    _, _, cap = archived_workflow(root)
    core, shell, outer = masks(geometry, dev)
    obs = core.ravel(), outer.ravel(), target(cap, dev)
    sid, params, starts, menu, sig = domain(root, dev)
    if np.any(menu[:, ~shell.ravel()] != starts[0, 0]):
        raise ValueError("Immutable region changed")
    libs = {(m, s): blocks(root, dev, m, s, sig) for m, s in SYSTEMS}
    refs = {(m, s): reference(root.parent, m, s) for m, s in SYSTEMS}
    return sid, params, starts, menu, libs, refs, obs


def run(task):
    root, dev, v = task
    begin = perf_counter()
    sid, params, starts, menu, libs, refs, obs = prepare(root, dev)
    gate = Filter(archived_workflow(root)[0])
    safe = adjacency(gate, [gate.register(int(k), x) for k, x in zip(sid, params, strict=True)])
    cur = starts[VARIANTS.index(v)].copy()
    base = previous(root)/"trials"
    if pending(base, {(dev, v): unpack(cur, sid, params)}, MESHES, ("nominal",)):
        raise ValueError("Missing starting anchors")
    offsets, factors = {}, []
    caps = limits(dev)
    for m in MESHES:
        t = perf_counter()
        with np.load(location(base, m, "nominal", (dev, v))) as f:
            truth = f["fields"].reshape(-1, 2, 2)
        source = (m, "nominal")
        y, _, _, res = evaluate(libs[source], cur, refs[source], obs)
        offsets[m] = truth-y
        factors.append((-1, "offset", m, "nominal", res, perf_counter()-t))
    rows, codes = [], []

    def score(x, tag, moves=None):
        values, grad = [], []
        for m, s in SYSTEMS:
            t = perf_counter()
            _, values_s, grad_s, res = evaluate(libs[m, s], x, refs[m, s], obs,
                                                  moves=moves, offset=offsets[m])
            values.extend(values_s)
            grad.extend(grad_s)
            factors.append((len(rows), tag, m, s, res, perf_counter()-t))
        return np.stack(values), np.array(grad)

    def append(x, vals, tag, radius, pred, history, rejected):
        y = np.sqrt(loss2(vals))
        f = objectives(y)
        rows.append(dict(tag=tag, level=level, radius=radius, key=geometry_id(*unpack(x, sid, params)),
                         L=y.tolist(), nominal=f[0], worst=f[1], merit=float(merit(f, caps, "balance")),
                         prediction=pred.tolist(), history=history, rejected=rejected))
        codes.append(x.copy())

    for level, rules in enumerate(PATHS):
        start = len(rows)
        moves = moves_for(cur, menu)
        values, grad = score(cur, "center", moves)
        append(cur, values, "center", 0, np.sqrt(loss2(values)), [], 0)
        bank = None
        for name, radii in rules:
            if name in ("balance", "nominal", "worst"):
                if bank is None:
                    bank = groups(cur, menu, moves, name, sid, params)
                g = bank
            else:
                g = groups(cur, menu, moves, name, sid, params)
            trials = path(cur, moves, g, values, grad, name, radii, safe, caps)
            for radius, (candidate, pred, log, conflicts) in zip(radii, trials, strict=True):
                vals, _ = score(candidate, name)
                append(candidate, vals, name, radius, pred, log, conflicts)
        j = min(range(start, len(rows)), key=lambda i: (rows[i]["merit"], i))
        cur = codes[j].copy()
        rows[j]["chosen"] = True
        print(dev, v, level, j, rows[j]["nominal"], rows[j]["worst"], perf_counter()-begin, flush=True)
    prefix = root/f"run_{dev}_{v}"
    persist(prefix.with_suffix(".npz"), indices=np.array(codes))
    meta = dict(device=dev, variant=v, rows=rows, factors=factors, caps=caps, seconds=perf_counter()-begin)
    prefix.with_suffix(".json").write_text(json.dumps(meta, allow_nan=False), encoding="utf8")
    return dev, v


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--devices", choices=ORDER, nargs="+", default=ORDER)
    parser.add_argument("--starts", choices=VARIANTS, nargs="+", default=VARIANTS)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        tasks = [(args.root.resolve(), d, v) for d in args.devices for v in args.starts]
        list(pool.map(run, tasks))
