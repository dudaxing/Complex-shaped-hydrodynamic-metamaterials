"""Reconstruct each arm's R6 trace, freeze its two nominations, and adjudicate blindly."""
import json
import numpy as np
from .floor_model import (SLOTS, OLD, STARTS, DIMS, BUDGET, TOL, DATA, MESHES, key_rank,
                          history, source, grade, report, frozen, reduce, values)
from .balance_model import anchor, direct
from .balance_select import (domain, unpack, geometry_id, load, save, write_table, target, archived_workflow,
                             validate, specification, fingerprint, persist, location, SOURCES)


def trace(root, d, arm, second):
    sid, params, _, _, sig = domain(root.parent/"Joint1", d)
    pairs, log, steps, factors, data = {}, [], [], [], {}
    for name in (("feedback",) if second else STARTS):
        path = root/f"run_{d}_{name}"
        rec = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        if ((rec["arm"], rec["device"], rec["variant"], tuple(rec["signatures"])) != (arm, d, name, sig)
                or len(rec["rows"]) != BUDGET or len(rec["factors"]) != 6*(BUDGET+1)):
            raise ValueError("Stale R6 trace")
        goal = np.array(rec["goal"])
        if d+"__goal" in data:
            np.testing.assert_array_equal(goal, data[d+"__goal"])
        tag = "trial" if second else anchor(d, name)
        expected = load(root/f"trial_{d}.npz")[d, tag] if second else frozen()[d, tag]
        if rec["anchor"] != tag or rec["rows"][0]["key"] != geometry_id(*expected):
            raise ValueError("Stale or substituted R6 center")
        data[d+"__goal"] = goal
        with np.load(path.with_suffix(".npz")) as f:
            for j, (q, ids) in enumerate(zip(rec["rows"], f["indices"], strict=True)):
                label = f"{name}_{j:02d}"
                pair = unpack(ids, sid, params)
                if geometry_id(*pair) != q["key"]:
                    raise ValueError("Geometry mismatch")
                case = arm+"_"+label
                pairs[d, case] = pair
                base = dict(arm=arm, device=d, label=label)
                r = dict(**base, start=name, record=j, seconds=rec["seconds"] if j == 0 else 0.,
                         **{k: q[k] for k in ("rule", "radius", "key", "rejected")})
                for mode in ("z", "tangent", "legacy"):
                    z = np.array(q[mode])
                    data[d+"__"+case+"__"+mode] = z
                    current = grade(d, arm, z, goal)
                    if mode == "z" and any(q[k] != u for k, u in current.items()):
                        raise ValueError("Trace changed")
                    r.update({("" if mode == "z" else mode+"_")+k: u for k, u in current.items()})
                r.update({"common_"+k: v for k, v in grade(d, "full", np.array(q["z"]), goal).items()})
                log.append(r)
                for i, group in enumerate(q["history"]):
                    for c, dest in group:
                        steps.append(dict(**base, atom=i, cell=c, dest=dest))
        for i, rule, m, s, residual, elapsed in rec["factors"]:
            if not (0 <= residual < 1.e-7 and elapsed > 0):
                raise ArithmeticError("Invalid R6 record")
            factors.append(dict(arm=arm, device=d, start=name, record=i, rule=rule, mesh=m,
                                state=s, residual=residual, seconds=elapsed))
    known = {history(d, t)[0]["key"] for t in OLD}
    if second:
        known.add(geometry_id(*load(root/f"trial_{d}.npz")[d, "trial"]))
    eligible = []
    for r in log:
        if r["key"] not in known:
            eligible.append(r)
            known.add(r["key"])
    chosen = min(eligible, key=key_rank)
    for r in log:
        r["slot"] = SLOTS[int(second)] if r is chosen else ""
    return pairs, log, steps, factors, data


def nominee(root, d, arm, second):
    pairs, log, *_ = trace(root, d, arm, second)
    r, = [row for row in log if row["slot"]]
    return r, {(d, r["slot"]): pairs[d, arm+"_"+r["label"]]}


def freeze(root, d, arm, second):
    r, designs = nominee(root, d, arm, second)
    path = root/f"{r['slot']}_{d}.npz"
    if not path.exists():
        save(path, designs)
    else:
        pair = load(path)[d, r["slot"]]
        if geometry_id(*pair) != r["key"]:
            raise ValueError("Frozen proposal changed")
    print("frozen", d, arm, r["slot"], r["label"], r["gate"], r["W"], flush=True)
    return designs


def fronts(rows):
    for name, cols in (("front", DIMS), ("nw", DIMS[:2])):
        for q in rows:
            q[name] = int(q["functional"] and not any(
                r["functional"] and all(r[k] <= q[k] for k in cols)
                and any(r[k] < q[k] for k in cols) for r in rows))


def pick(rows):
    return min((q for q in rows if int(q["feasible"])),
               key=lambda q: (-int(q["protected"]), float(q["score"]),
                              *(float(q[k]) for k in DIMS)), default=None)


def measure(root, d, arm):
    records, front = [], []
    pairs = {(d, t): frozen()[d, t] for t in OLD}
    goal = target(archived_workflow(root/"trials")[2], d)
    for tag in (*OLD, *SLOTS):
        if tag in OLD:
            label = "old_"+tag
            samples = history(d, tag)
        else:
            r, designs = nominee(root, d, arm, tag == "refine")
            pairs.update(designs)
            label = r["label"]
            if geometry_id(*load(root/f"{tag}_{d}.npz")[d, tag]) != r["key"]:
                raise ValueError("Nomination changed")
            samples = direct(root, d, tag, pairs[d, tag], goal)
        key = geometry_id(*pairs[d, tag])
        if any(q["key"] != key for q in samples):
            raise ValueError("Wrong direct key")
        vals = values(d, samples)
        actual = report(d, "full", reduce(d, "full", *vals))
        native = report(d, arm, reduce(d, arm, *vals))
        front.append(dict(arm=arm, device=d, tag=tag, key=key, label=label, **actual,
                          **{"native_"+k: v for k, v in native.items()}))
        records.extend(dict(x, arm=arm, label=label) for x in samples)
    if len({r["key"] for r in front}) != len(front):
        raise ValueError("Repeated direct geometry within arm")
    fronts(front)
    win = pick(front)
    for r in front:
        r["chosen"] = int(r is win)
    return pairs, records, front


def decide(root, d, arm):
    pairs, records, front = measure(root, d, arm)
    write_table(root/f"front_{d}.csv", front)
    write_table(root/f"direct_{d}.csv", records)
    winner, = [q for q in front if q["chosen"]]
    tag = winner["tag"]
    pair = pairs[d, tag]
    (root/"checks").mkdir(exist_ok=True)
    for m in MESHES:
        for s in SOURCES:
            arr = source(root, d, tag, pair, m, s)
            dest = root/("trials" if s == "nominal" else "checks")
            arr["tag"] = "robust"
            meta = dict(device=d, tag="robust", key=winner["key"], mesh=m, state=s,
                        identity=fingerprint(), **specification(s))
            validate(arr, meta)
            persist(location(dest, m, s, (d, "robust")), **arr)
    write_table(root/f"rank_{d}.csv", [dict(selected_phase="trial", selected_variant="robust", source=tag)])
    save(root/f"best_{d}.npz", {(d, "robust"): pair})
    print("decision", d, arm, tag, *(winner[k] for k in DIMS), flush=True)
