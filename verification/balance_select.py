"""Frozen new geometry slots, exact MAC decisions and non-dominated designs."""
import json
import numpy as np
from .balance_model import (STARTS, SLOTS, TOL, observed, values, reduce_cases, assess, PRIORITY,
                            names, history, limits, historic, HISTORY, anchor, field, direct)
from .joint_catalog import domain
from .fab_search import unpack
from .fab_generate import save, load
from .fab_panel import DATA, read, location
from .fab_mac import pending, validate, specification, fingerprint
from .joint_select import SOURCES, MESHES
from .tol_response import write_table
from .neighbor_fields import geometry_id, archived_workflow, target, persist


def rank(d, q, slot):
    _, n0, w0, *_ = limits(d)
    n, w, r = [float(q[k]) for k in ("N", "W", "R")]
    u = float(q["max_ratio"])
    z = float(q["score"])
    joint = max(0., u-1-TOL, n/n0-1-TOL)
    if slot == "nom":
        return (max(0., u-.998), n, z)
    if slot == "peak":
        return (joint, w, z)
    if slot == "local":
        return (max(0., u-.999, n/n0-.999), max(0., w/w0-1), z)
    return (joint, max(0., w/w0-1-TOL), z)


def excluded(dev):
    return ({q["key"] for q in read(DATA/"joint_shortlist.csv") if q["device"] == dev} |
            {history(dev, t)[0]["key"] for t in HISTORY})


def screen(dev, rows, extra=()):
    seen = excluded(dev).union(extra)
    pool = []
    for i, r in enumerate(rows):
        if r["key"] not in seen:
            pool.append(i)
            seen.add(r["key"])
    result = {}
    for slot in (("local",) if extra else SLOTS):
        j = min(pool, key=lambda i: rank(dev, rows[i], slot))
        pool.remove(j)
        result[slot] = j
    return result


def predictions(root, dev, refine=False):
    sid, params, _, _, sig = domain(root.parent/"Joint1", dev)
    layouts, rows, factors, steps, obs = {}, [], [], [], {}
    for v in (("local",) if refine else STARTS):
        path = root/f"run_{dev}_{v}"
        rec = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        if (rec["device"], rec["variant"], tuple(rec["signatures"])) != (dev, v, sig):
            raise ValueError("Stale trace")
        goal = np.array(rec["goal"])
        with np.load(path.with_suffix(".npz")) as f:
            codes = f["indices"]
        if (len(codes), len(rec["factors"])) != ((13, 84) if refine else (18, 114)):
            raise ValueError("Unexpected search budget")
        for j, (q, ids) in enumerate(zip(rec["rows"], codes, strict=True)):
            label = f"{v}_{j:02d}"
            pair = unpack(ids, sid, params)
            if geometry_id(*pair) != q["key"]:
                raise ValueError("Trace geometry mismatch")
            layouts[dev, label] = pair
            p = dict(device=dev, start=v, label=label, record=j, seconds=rec["seconds"] if j == 0 else 0.,
                     chosen=int(q.get("chosen", False)),
                     **{k: q[k] for k in ("stage", "rule", "radius", "key", "merit", "rejected")})
            for mode in ("z", "tangent", "legacy"):
                z = np.array(q[mode])
                measure = assess(dev, reduce_cases(dev, *observed(dev, z, goal)))
                if mode == "z" and any(q[k] != value for k, value in measure.items()):
                    raise ValueError("Trace observations changed")
                p.update({("" if mode == "z" else mode+"_")+k: x for k, x in measure.items()})
                obs[dev+"__"+label+"__"+mode] = z
            p["atoms"] = len(q["history"])
            rows.append(p)
            for a, atom in enumerate(q["history"]):
                for c, dest in atom:
                    steps.append(dict(device=dev, label=label, atom=a, cell=c, dest=dest))
        for i, rule, m, s, residual, seconds in rec["factors"]:
            if not 0 <= residual < 1.e-7 or not seconds > 0:
                raise ArithmeticError("Invalid R6 solve")
            factors.append(dict(device=dev, start=v, record=i, rule=rule, mesh=m, state=s,
                                residual=residual, seconds=seconds))
        obs[dev+"__goal"] = goal
    keys = [geometry_id(*p) for p in load(root/f"short_{dev}.npz").values()] if refine else []
    reserve = screen(dev, rows, keys)
    for i, q in enumerate(rows):
        q["slot"] = next((a for a, j in reserve.items() if i == j), "")
    return layouts, rows, factors, steps, obs


def fronts(rows):
    for q in rows:
        for flag, cols in [("front", ("N", "W", "R")), ("nw", ("N", "W"))]:
            q[flag] = int(q["functional"] and not any(
                b["functional"] and all(b[k] <= q[k] for k in cols)
                and any(b[k] < q[k] for k in cols) for b in rows))


def select(rows):
    fronts(rows)
    valid = [q for q in rows if q["feasible"]]
    if not valid:
        return None
    return min(valid, key=lambda q: (-q["protected"], q["score"], q["N"], q["W"], q["R"]))


def pack(root, dev):
    layouts, rows, *_ = predictions(root, dev)
    selected = {q["slot"]: q for q in rows if q["slot"]}
    path = root/f"short_{dev}.npz"
    save(path, {(dev, s): layouts[dev, selected[s]["label"]] for s in SLOTS})
    print("slots", dev, [(s, x["label"], x["N"], x["W"], x["max_ratio"])
                         for s, x in selected.items()], flush=True)
    return load(path)


def measure(root, dev, refine=True):
    pairs = {(dev, t): historic()[dev, t] for t in HISTORY}
    short = load(root/f"short_{dev}.npz")
    lookup = {}
    for local in ([False, True] if refine else [False]):
        layouts, rows, *_ = predictions(root, dev, local)
        for r in rows:
            t = r["slot"]
            if t:
                pairs[dev, t] = layouts[dev, r["label"]]
                lookup[t] = r
                if t == "local":
                    short.update(load(root/f"update_{dev}.npz"))
                if geometry_id(*short[dev, t]) != r["key"]:
                    raise ValueError("Frozen selection mismatch")
    goal = target(archived_workflow(root/"trials")[2], dev)
    samples, front = [], []
    for t in (*HISTORY, *SLOTS, *(("local",) if refine else ())):
        pair = pairs[dev, t]
        key = geometry_id(*pair)
        frozen = history(dev, t) if t in HISTORY else direct(root, dev, t, pair, goal)
        if len(frozen) != 12 or any(r["key"] != key for r in frozen):
            raise ValueError("Missing measurements")
        row = assess(dev, reduce_cases(dev, *values(dev, frozen)))
        pred = lookup.get(t, row)
        label = pred.get("label", "old_"+t)
        samples.extend(dict(q, label=label) for q in frozen)
        front.append(dict(device=dev, tag=t, key=key, label=label, **row,
                          **{"pred_"+k: pred[k] for k in ("N", "W", "R", "score", "feasible", "max_ratio")}))
    winner = select(front)
    for q in front:
        q["chosen"] = int(q is winner)
    return pairs, samples, front


def decide(root, dev):
    short, samples, front = measure(root, dev)
    write_table(root/f"front_{dev}.csv", front)
    write_table(root/f"direct_{dev}.csv", samples)
    if not any(q["chosen"] for q in front):
        raise ValueError("No nominal-feasible point, retain infeasibility report")
    tag, = [q["tag"] for q in front if q["chosen"]]
    pair = short[dev, tag]
    (root/"checks").mkdir(exist_ok=True)
    for m in MESHES:
        for s in SOURCES:
            data = field(root, dev, tag, pair, m, s)
            dest = root/("trials" if s == "nominal" else "checks")
            data["tag"] = "robust"
            meta = dict(device=dev, tag="robust", key=geometry_id(*pair), mesh=m, state=s,
                        identity=fingerprint(), **specification(s))
            validate(data, meta)
            persist(location(dest, m, s, (dev, "robust")), **data)
    write_table(root/f"rank_{dev}.csv", [dict(selected_phase="trial", selected_variant="robust", source=tag)])
    save(root/f"best_{dev}.npz", {(dev, "robust"): pair})
    print("selected", dev, tag, [(q["tag"], q["feasible"], q["W"]) for q in front], flush=True)
