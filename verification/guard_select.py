"""Screen three new layouts and compute the direct functional Pareto front."""
import json
from pathlib import Path
import numpy as np
from reproduction import geometry
from .guard_model import (STARTS, SLOTS, TOL, observed, from_logs, reduce_cases,
                          assessment, history, old_tag, names)
from .guard_search import domain, unpack
from .fab_generate import save, load
from .fab_panel import control, DATA, read, MODEL_DATA
from .fab_mac import pending, validate, specification, fingerprint
from .joint_search import CASES, MESHES
from .joint_select import SOURCES, PAIRED, direct_fields
from .joint_front import pareto
from .tol_response import metrics, couple, SCENARIOS, write_table
from .tol_direct import location
from .neighbor_fields import geometry_id, archived_workflow, masks, target, persist


def screen(rows, skip):
    """Freeze slots without any new direct solve. Prefer a 1% buffer on the last slot."""
    seen = set(skip)
    pool = []
    for i, r in enumerate(rows):
        if r["key"] not in seen:
            pool.append(i)
            seen.add(r["key"])
    if len(pool) < 3:
        raise ValueError("Insufficient new candidates")

    def rank(i, slot):
        q = rows[i]
        n, w, u = (float(q[k]) for k in ("N", "W", "max_ratio"))
        if slot == "nominal":
            return (max(0., u-1.-TOL), n, w, i)
        if slot == "margin":
            return (max(0., u-.99), w, n, i)
        return (max(0., u-1.-TOL), w, n, i)

    result = {}
    for slot in SLOTS:
        j = min(pool, key=lambda i: rank(i, slot))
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
        if (len(codes), len(rec["factors"])) != ((13, 84) if refine else (14, 90)):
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
                measure = assessment(dev, reduce_cases(*observed(dev, z, goal)))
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
    if refine:
        return layouts, rows, factors, steps, obs
    excluded = [x["key"] for x in read(DATA/"joint_shortlist.csv") if x["device"] == dev]
    reserve = screen(rows, excluded)
    frontier(rows)
    for i, q in enumerate(rows):
        q["slot"] = next((a for a, j in reserve.items() if i == j), "")
    return layouts, rows, factors, steps, obs


def frontier(rows):
    for r in rows:
        r["front"] = 0
    valid = [q for q in rows if int(q["feasible"])]
    points = [[float(q["N"]), float(q["W"])] for q in valid]
    for r, flag in zip(valid, pareto(points), strict=True):
        r["front"] = int(flag)
    if not valid:
        raise ValueError("No feasible candidate, check the archived fallback")
    return min(valid, key=lambda q: (float(q["W"]), float(q["N"])))


def pack(root, dev):
    layouts, rows, *_ = predictions(root, dev)
    selected = {q["slot"]: q for q in rows if q["slot"]}
    path = root/f"short_{dev}.npz"
    save(path, {(dev, s): layouts[dev, selected[s]["label"]] for s in SLOTS})
    print("slots", dev, [(s, x["label"], x["N"], x["W"], x["max_ratio"])
                         for s, x in selected.items()], flush=True)
    return load(path)


def raw(root, dev, tag, pair, m, src):
    if tag in STARTS:
        return direct_fields(root.parent/"Joint1", dev, old_tag(dev, tag), pair, m, src)
    return direct_fields(root, dev, tag, pair, m, src)


def measure(root, dev, refinement=None):
    layouts, rows, *_ = predictions(root, dev)
    lookup = {r["slot"]: r for r in rows if r["slot"]}
    lookup.update({r["start"]: r for r in rows if r["record"] == 0})
    short = load(root/f"short_{dev}.npz")
    tags = (*STARTS, *SLOTS)
    if refinement is not None:
        refined, row = refinement
        short[dev, "update"] = refined
        layouts[dev, row["label"]] = refined
        lookup["update"] = row
        tags = (*tags, "update")
    core, _, outer = masks(geometry, dev)
    goal = target(archived_workflow(root/"trials")[2], dev)
    bg = {(m, s): control(root.parent, m, s) for m in MESHES for s in SOURCES}
    samples, front = [], []
    for tag in tags:
        pred = lookup[tag]
        pair = layouts[dev, pred["label"]]
        key = geometry_id(*pair)
        if tag in STARTS:
            short[dev, tag] = pair
        if geometry_id(*short[dev, tag]) != key:
            raise ValueError("Shortlist changed after freezing")
        fields = {(m, s): raw(root, dev, tag, pair, m, s)["fields"] for m in MESHES for s in SOURCES}
        measurements = []
        for m, name in CASES:
            _, src, h, g, _ = SCENARIOS[name]
            s = PAIRED if src == "mix_minus_1640" else src
            if SCENARIOS[s][1] != src or sum(SCENARIOS[s][2:4]) != h+g:
                raise ValueError("Wrong channel alias")
            u, b = (couple(x, (h+g)/800, g/800) for x in (fields[m, s], bg[m, s]))
            item = metrics(u, b, 2*bg[m, "nominal"], core, outer, goal)
            measurements.append(dict(device=dev, tag=tag, key=key, label=pred["label"], mesh=m,
                                     scenario=name, source=s,
                                     **{k: item[k] for k in (*MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")}))
        values = from_logs(dev, measurements)
        if tag in STARTS:
            old = {(int(r["mesh"]), r["scenario"]): r for r in history(dev, tag)}
            for r in measurements:
                if any(abs(float(old[r["mesh"], r["scenario"]][k])-r[k]) > 1.e-10 for k in MODEL_DATA):
                    raise ValueError("Inconsistent direct history")
        for i, r in enumerate(measurements):
            r["F"] = values[1][i]
            r["b"] = .5*np.hypot(r["Cxx"]-r["Cyy"], r["Cxy"]+r["Cyx"])
            if dev.endswith("rot") and abs(r["b"]-values[2][i]) > 1.e-10:
                raise ArithmeticError("Polar reconstruction mismatch")
        samples.extend(measurements)
        front.append(dict(device=dev, tag=tag, key=key, label=pred["label"],
                          **assessment(dev, reduce_cases(*values)),
                          **{"pred_"+k: pred[k] for k in ("N", "W", "feasible", "max_ratio")}))
    winner = frontier(front)
    for q in front:
        q["chosen"] = int(q is winner)
    return short, samples, front


def decide(root, dev, refinement=None):
    short, samples, front = measure(root, dev, refinement)
    tag, = [q["tag"] for q in front if q["chosen"]]
    pair = short[dev, tag]
    (root/"checks").mkdir(exist_ok=True)
    for m in MESHES:
        for s in SOURCES:
            field = raw(root, dev, tag, pair, m, s)
            dest = root/("trials" if s == "nominal" else "checks")
            field["tag"] = "robust"
            meta = dict(device=dev, tag="robust", key=geometry_id(*pair), mesh=m, state=s,
                        identity=fingerprint(), **specification(s))
            validate(field, meta)
            persist(location(dest, m, s, (dev, "robust")), **field)
    if refinement is None:
        write_table(root/f"screened_{dev}.csv", front)
    write_table(root/f"front_{dev}.csv", front)
    write_table(root/f"direct_{dev}.csv", samples)
    write_table(root/f"rank_{dev}.csv", [dict(selected_phase="trial", selected_variant="robust", source=tag)])
    save(root/f"best_{dev}.npz", {(dev, "robust"): pair})
    print("selected", dev, tag, [(q["tag"], q["feasible"], q["W"]) for q in front], flush=True)
