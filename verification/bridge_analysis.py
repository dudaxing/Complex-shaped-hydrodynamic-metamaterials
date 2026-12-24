"""Replay the locked decisions, then unblind the 1600 um compound wall challenge."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .bridge_model import (ORDER, ARMS, STARTS, SLOTS, DATA, MESHES, DIMS, EPS, TOL, COSTS,
                           grade, frozen, load, read, values, criterion, report, history, scale,
                           LEVELS, TRAIN, function, equiv, write_table, origin)
from .bridge_select import fronts, pick, geometry_id
from .bridge_holdout import STATE
from .balance_archive import harmonize
from .fab_archive import write_npz
from .guard_error import compare
from .joint_select import EXTRA

BASE = "59778cf7556971378c9140bb0b49e8ffc6ce07e0"
SOURCES = tuple(a+"_"+t for a in ARMS for t in SLOTS)
VARIANTS = STARTS+SOURCES
STAGES = dict(train=TRAIN, supported=LEVELS["direct"], pilot=LEVELS["panel"],
              expanded=LEVELS["direct"]+tuple((m, STATE) for m in MESHES), panel=LEVELS["panel"])
METRICS = ("E", "J", "L", "F", "angle_deg", "dP_Pa", "gain")


def records(k, dest=DATA):
    return read(dest/f"bridge_{k}.csv")


def check(d, q):
    if (not np.isfinite([q[k] for k in METRICS]).all() or not min(q["F"], q["L"]) > 0.
            or abs(q["L"]-np.hypot(q["E"], q["J"])) > 1.e-10
            or abs(q["F"]-function(d, q["E"], q["angle_deg"], q["gain"])) > 1.e-10):
        raise ArithmeticError("Inconsistent metrics")


def gather(dest=DATA):
    data, change = {}, {}
    def insert(d, v, q):
        m, s = int(q["mesh"]), q["scenario"]
        k = d, v, m, s
        if k in data or ((q["method"] == "prediction") == ((m, s) in LEVELS["direct"])):
            raise ValueError("Unexpected support")
        r = dict(device=d, variant=v, mesh=m, scenario=s, method=q["method"], key=q["key"],
                 **{name: float(q[name]) for name in METRICS})
        if "b" in q:
            r.update(b=float(q["b"]))
        check(d, r)
        data[k] = r

    for d in ORDER:
        for v in STARTS:
            for q in history(d, v, "panel"):
                insert(d, v, q)
    for q in records("panel", dest):
        insert(q["device"], q["variant"], q)
    if set(data) != {(d, v, m, s) for d in ORDER for v in VARIANTS for m, s in LEVELS["panel"]}:
        raise ValueError("Panel completeness")
    for q in records("holdout", dest):
        k = q["device"], q["variant"], int(q["mesh"]), q["scenario"]
        x = data[k]
        if x["key"] != q["key"] or k[-1] != STATE or k in change or x["method"] != "prediction":
            raise ValueError("Holdout geometry")
        r = change[k] = dict(x, method="MAC", b=float(q["b"]), **{name: float(q[name]) for name in METRICS})
        check(k[0], r)
    if len(change) != len(ORDER)*len(VARIANTS)*2:
        raise ValueError("Holdout incomplete")
    return data, {**data, **change}


def increment(d, m, s, x, y):
    return (x["L"]-y["L"])*scale(s), (equiv(d, x["F"])-equiv(d, y["F"]))*scale(s)


def matching(data):
    for (d, v, m, s), r in data.items():
        ref = data[d, "inc", m, s]
        if r["method"] != ref["method"]:
            raise ValueError("Unmatched channel")
        dl, df = increment(d, m, s, r, ref)
        yield dict(r, source=origin(d, v) if v in STARTS else v, L_ratio=r["L"]/ref["L"],
                   F_ratio=r["F"]/ref["F"], speed=scale(s), DL=dl, DF=df,
                   passed=int(max(dl, df) <= EPS+10*TOL))


def validation(pilot, data, dest):
    for q in records("panel", dest):
        d, v, m, s = q["device"], q["variant"], int(q["mesh"]), q["scenario"]
        if s not in (*EXTRA, STATE):
            continue
        actual = data[d, v, m, s]
        e, g, t = (float(q["estimate_"+k]) for k in ("E", "gain", "angle_deg"))
        est = dict(L=float(q["estimate_L"]), F=function(d, e, t, g))
        yield dict(device=d, variant=v, mesh=m, scenario=s, key=q["key"],
                   **{"err_"+k: abs(est[k]-actual[k]) for k in ("L", "F")})
    # Paired changes are tested separately, including the three historical designs.


def held(pilot, data):
    for d in ORDER:
        for m in MESHES:
            for v in VARIANTS:
                k = d, v, m, STATE
                b = d, "inc", m, STATE
                for i, name in enumerate(("L", "F")):
                    p, q = [increment(d, m, STATE, a[k], a[b])[i] for a in (pilot, data)]
                    yield dict(device=d, variant=v, mesh=m, metric=name, key=data[k]["key"],
                               predicted=pilot[k][name], actual=data[k][name], error=abs(pilot[k][name]-data[k][name]),
                               est_delta=p, delta=q, err_delta=abs(p-q), est_pass=int(p <= EPS+10*TOL),
                               passed=int(q <= EPS+10*TOL))


def evaluate(d, v, pilot, data, levels=STAGES):
    prior = {}
    for stage, cases in levels.items():
        table = pilot if stage == "pilot" else data
        q = [table[d, v, m, s] for m, s in cases]
        ref = [table[d, "inc", m, s] for m, s in cases]
        if len({r["key"] for r in q}) != 1:
            raise ValueError("Layout drift")
        l0, f0, _ = values(d, ref)
        speed = np.array([scale(s) for m, s in cases])
        L, F, b = values(d, q)
        parent = dict(supported="train", pilot="supported", expanded="supported", panel="expanded",
                      audit19="expanded", recheck="audit19")
        old = prior[parent[stage]] if stage != "train" else 0.
        r = report(criterion(d, L, F, b, inherited=old, reference=(l0, f0, speed)))
        prior[stage] = r["hard"]
        dl, df = speed*(L-l0), speed*(equiv(d, F)-equiv(d, f0))
        worst = lambda x: "%d_%s" % cases[np.argmax(x)]
        yield dict(device=d, variant=v, stage=stage, key=q[0]["key"], **r,
                   eps_min=max(0., r["DL"], r["DF"]), active_L=worst(dl), active_F=worst(df),
                   peak=worst(L), L_failed=np.count_nonzero(dl > EPS+10*TOL),
                   F_failed=np.count_nonzero(df > EPS+10*TOL), maxF=F.max(), maxL0=l0.max(),
                   maxF0=f0.max(), avg_dP=np.mean([x["dP_Pa"] for x in q]))


def decide(pool, mode, eps=EPS):
    def ok(q):
        if mode == "pre" and q["variant"].endswith("_refine"):
            return False
        if mode == "no_point":
            return True
        s = q["DL"] if mode == "loss" else max(q["DL"], q["DF"])
        return s <= eps+10*TOL

    return pick([dict(q, feasible=int(q["hard"] <= 1+TOL and ok(q))) for q in pool])


def adjudicate(d, scores, results, levels=STAGES):
    for stage in levels:
        for a in (*ARMS, "union"):
            names = VARIANTS if a == "union" else (*STARTS, *(a+"_"+t for t in SLOTS))
            pool = [dict(scores[d, v, stage], arm=a) for v in names]
            fronts(pool)
            win = pick(pool)
            if win["variant"] != decide(pool, "both")["variant"]:
                raise ArithmeticError("Inconsistent tolerance")
            for q in pool:
                q["chosen"] = int(q is win)
            results["profiles"].extend(pool)
            base = pool[0]
            frozen_winner = pick([scores[d, v, "train"] for v in names])
            fixed = scores[d, frozen_winner["variant"], stage]
            results["outcomes"].append(dict(win, delta_N=win["N"]-base["N"], delta_W=win["W"]-base["W"],
                feasible_count=sum(x["feasible"] for x in pool), pareto_count=sum(x["front"] for x in pool),
                locked=fixed["variant"], locked_ok=fixed["feasible"],
                regret=fixed["score"]-win["score"] if fixed["feasible"] else "",
                strict=decide(pool, "both", 0.)["variant"], no_point=decide(pool, "no_point")["variant"],
                loss=decide(pool, "loss")["variant"], pre=decide(pool, "pre")["variant"]))
            for kind, grid in [("grid", COSTS), ("break", sorted({0., *(q["eps_min"] for q in pool
                                                                   if q["hard"] <= 1+TOL)}))]:
                for eps in grid:
                    w = decide(pool, "both", eps)
                    results["sensitivity"].append(dict(arm=a, device=d, stage=stage, kind=kind, eps=eps,
                        variant=w["variant"], key=w["key"], **{k: w[k] for k in (*DIMS, "score")}))


def usage(d, a, factors, mac, search, replay):
    def group(table):
        return [q for q in table if q["device"] == d and q["arm"] == a]
    r6, calls, pool = map(group, (factors, mac, search))
    play = [q for q in replay if q["device"] == d and q["arm"].startswith(a+"_")]
    if [len(r) for r in (r6, calls, pool, play)] != [400, 28, 36, 176]:
        raise ValueError("Unmatched study budget")
    return dict(device=d, arm=a, records=len(pool), distinct=len({r["key"] for r in pool}), R6=len(r6),
                adjoint=4*18*7*2, MAC=len(calls), replay=len(play), peak_mib=max(float(q["peak_mib"]) for q in calls),
                search_s=sum(float(q["seconds"]) for q in pool), R6_s=sum(float(q["seconds"]) for q in r6),
                MAC_s=sum(float(q["seconds"]) for q in calls), max_R6=max(float(q["residual"]) for q in r6),
                max_MAC=max(float(q["residual_"+k]) for q in calls for k in "xy"),
                median_R6=np.median([float(q["seconds"]) for q in r6]), **{
                    "median_MAC"+m: np.median([float(q["seconds"]) for q in calls if q["mesh"] == m])
                    for m in ("30", "40")})


def errors(dest, search, shots, front):
    out, proposals = [], []
    with np.load(dest/"bridge_observations.npz", allow_pickle=False) as file:
        for q in search:
            d, a, t = q["device"], q["arm"], q["slot"]
            if not t:
                continue
            label = q["label"]
            true, = [r for r in front if (r["device"], r["arm"], r["tag"]) == (d, a, t)]
            if q["key"] != true["key"]:
                raise ValueError("Proposal mismatch")
            goal = file[d+"__goal"]
            for mode in ("z", "legacy", "tangent"):
                z = file[d+"__"+a+"_"+label+"__"+mode]
                pred = grade(d, "bridge", z, goal)
                meta = dict(device=d, arm=a, tag=t, key=q["key"], label=label, method=mode)
                proposals.append(dict(**meta, predicted=pred["feasible"], actual=true["feasible"],
                                      **{"pred_"+k: pred[k] for k in (*DIMS, "gate", "score")},
                                      **{k: true[k] for k in (*DIMS, "gate", "score")}))
                for v, (m, s) in zip(z, TRAIN, strict=True):
                    actual = shots[d, a, t, m, s]
                    out.append(dict(**meta, mesh=m, scenario=s, **compare(d, v, goal, actual)))
    return out, proposals


def generate(dest=DATA):
    pilot, data = gather(dest)
    tables = dict(profiles=[], outcomes=[], sensitivity=[], timing=[], matched=list(matching(data)),
                  held=list(held(pilot, data)), validation=list(validation(pilot, data, dest)))
    factors, mac, search, replay, front, holdout = [records(k, dest) for k in (
        "factors", "mac", "search", "replay", "front", "holdout_mac")]
    samples = {(q["device"], q["arm"], q["tag"], int(q["mesh"]), q["scenario"]): q
               for q in records("direct", dest)}
    tables["errors"], tables["proposals"] = errors(dest, search, samples, front)
    scores = {}
    for d in ORDER:
        for v in VARIANTS:
            for q in evaluate(d, v, pilot, data):
                scores[d, v, q["stage"]] = q
        adjudicate(d, scores, tables)
        for a in ARMS:
            r = usage(d, a, factors, mac, search, replay)
            extra = [q for q in holdout if q["device"] == d and q["variant"].startswith(a+"_")]
            if len(extra) != 4:
                raise ArithmeticError("Unmatched holdout cost")
            tables["timing"].append(dict(r, supplementary=len(extra),
                                          supplementary_s=sum(float(q["seconds"]) for q in extra)))
    for q in front:
        d, a, t = q["device"], q["arm"], q["tag"]
        v = t if t in STARTS else a+"_"+t
        r, = [x for x in tables["profiles"] if (x["device"], x["arm"], x["variant"], x["stage"]) ==
               (d, a, v, "train")]
        if r["key"] != q["key"] or any(abs(r[k]-float(q[k])) > 2.e-10 for k in (
                *DIMS, "score", "hard", "gate", "front", "feasible", "chosen", "nw")):
            raise ValueError("Frozen decision drift")
    return tables


def release(outcomes, dest=DATA):
    pool = {**frozen(), **load(dest/"bridge_shortlist.npz")}
    for name, label, level in [("accepted", "variant", "panel"), ("strict", "strict", "panel"),
                               ("supported", "variant", "expanded")]:
        pairs = {}
        for q in outcomes:
            if q["stage"] != level:
                continue
            key = q["device"], q["arm"]
            pairs[key] = pool[q["device"], q[label]]
            if label == "variant" and geometry_id(*pairs[key]) != q["key"]:
                raise ValueError("Wrong release")
        if len(pairs) != len(ORDER)*(len(ARMS)+1):
            raise ArithmeticError("Incomplete release")
        write_npz(dest/f"bridge_{name}.npz", pairs)


def evidence(dest=DATA):
    def digest(p):
        b = p.read_bytes()
        if p.suffix in (".py", ".json"):
            b = b.replace(b"\r\n", b"\n")
        return hashlib.sha256(b).hexdigest()
    data = sorted(p for glob in ("bridge_*", "coop_*", "floor_*", "balance_*", "guard_*", "joint_*", "fab_*")
                  for p in dest.glob(glob) if p.suffix in (".csv", ".npz"))
    return dict(base=BASE, data={p.name: digest(p) for p in data}, code={
        p.name: digest(p) for p in sorted(Path(__file__).parent.glob("bridge_*.py"))})


if __name__ == "__main__":
    tables = generate()
    for k, rows in tables.items():
        write_table(DATA/f"bridge_{k}.csv", harmonize(rows))
    release(tables["outcomes"])
    (DATA/"bridge_evidence.json").write_text(json.dumps(evidence(), indent=2)+"\n", encoding="utf8")
    print({k: len(rows) for k, rows in tables.items()})
