"""Paired decision replay before and after the six locked MAC challenges."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .reserve_model import (ORDER, ARMS, STARTS, SLOTS, DATA, MESHES, DIMS, EPS, TOL, COSTS, old,
                            grade, frozen, load, read, values, criterion, report, history, scale, equiv,
                            LEVELS, TRAIN, write_table, origin, allowance, calibration, FULL, OUT)
from .reserve_select import fronts, pick, geometry_id
from .reserve_critical import LOCK
from .balance_archive import harmonize
from .fab_archive import write_npz
from .bridge_analysis import METRICS, check, increment
from .guard_error import compare

BASE = "7fe305b5f5a1fa09e5b1914379eb2cbc41764662"
SOURCES = tuple(a+"_"+t for a in ARMS for t in SLOTS)
VARIANTS = STARTS+SOURCES
STAGES = ("train", "direct", "extended", "pilot", "verified", "panel")


def records(k, dest=DATA):
    return read(dest/f"reserve_{k}.csv")


def cases(d, stage):
    if stage == "verified":
        return LEVELS["extended"]+tuple((m, LOCK[d]) for m in MESHES)
    return LEVELS["panel" if stage == "pilot" else stage]


def gather(dest=DATA, devices=ORDER):
    data = {}

    def insert(d, v, q, kind=None):
        m, s = int(q["mesh"]), q["scenario"]
        k = d, v, m, s
        if kind is None:
            if k in data:
                raise ValueError("Repeated record")
        elif (data[k]["key"] != q["key"] or data[k]["method"] != "prediction" or
              (s not in (FULL, OUT) if kind == "extra" else s != LOCK[d])):
            raise ValueError("Holdout geometry or support")
        r = dict(device=d, variant=v, mesh=m, scenario=s, method="MAC" if kind else q["method"], key=q["key"],
                 **{name: float(q[name]) for name in METRICS})
        if q.get("b", "") != "":
            r.update(b=float(q["b"]))
        check(d, r)
        data[k] = r

    for d in devices:
        for v in STARTS:
            for q in history(d, v, "panel"):
                insert(d, v, q)
    for q in records("panel", dest):
        insert(q["device"], q["variant"], q)
    initial = data.copy()
    for q in records("extra", dest):
        insert(q["device"], q["variant"], q, "extra")
    pilot = data.copy()
    for q in records("critical", dest):
        insert(q["device"], q["variant"], q, "critical")
    if set(data) != {(d, v, m, s) for d in devices for v in VARIANTS for m, s in LEVELS["panel"]}:
        raise ValueError("Panel completeness")
    for table, phase in ((pilot, "extended"), (data, "verified")):
        for (d, v, m, s), q in table.items():
            if (q["method"] == "prediction") == ((m, s) in cases(d, phase)):
                raise ValueError("Wrong direct support")
    return initial, pilot, data


def matching(data):
    for (d, v, m, s), r in data.items():
        ref = data[d, "inc", m, s]
        if r["method"] != ref["method"]:
            raise ValueError("Unmatched channel")
        dl, df = increment(d, m, s, r, ref)
        h = calibration(d)[0] if v != "inc" and r["method"] == "prediction" else (0., 0.)
        yield dict(r, source=origin(d, v) if v in STARTS else v, L_ratio=r["L"]/ref["L"],
                   F_ratio=r["F"]/ref["F"], speed=scale(s), DL=dl, DF=df, upper_L=dl+h[0], upper_F=df+h[1],
                   passed=int(max(dl, df) <= EPS+10*TOL), reserved=int(max(dl+h[0], df+h[1]) <= EPS+10*TOL))


def paired(pilot, data, devices=ORDER):
    for d in devices:
        s = LOCK[d]
        for m in MESHES:
            for v in VARIANTS:
                k = d, v, m, s
                b = d, "inc", m, s
                for i, name in enumerate(("L", "F")):
                    p, q = [increment(d, m, s, a[k], a[b])[i] for a in (pilot, data)]
                    r = 0. if v == "inc" else calibration(d)[0][i]
                    yield dict(device=d, variant=v, mesh=m, metric=name, key=data[k]["key"], scenario=s,
                               predicted=pilot[k][name], actual=data[k][name], error=abs(pilot[k][name]-data[k][name]),
                               est_delta=p, delta=q, err_delta=abs(p-q), est_pass=int(p <= EPS+10*TOL),
                               reserve=r, covered=int(q <= p+r+10*TOL), guarded=int(p+r <= EPS+10*TOL),
                               passed=int(q <= EPS+10*TOL))


def evaluate(d, v, pilot, data):
    prior = {}
    for stage in STAGES:
        points = cases(d, stage)
        table = data if stage in ("verified", "panel") else pilot
        q = [table[d, v, m, s] for m, s in points]
        ref = [table[d, "inc", m, s] for m, s in points]
        if len({r["key"] for r in q}) != 1:
            raise ValueError("Layout drift")
        l0, f0, _ = values(d, ref)
        speed = np.array([scale(s) for m, s in points])
        L, F, b = values(d, q)
        parent = dict(direct="train", extended="direct", pilot="extended", verified="extended", panel="verified")
        previous = prior[parent[stage]] if stage != "train" else 0.
        r = report(criterion(d, L, F, b, inherited=previous, reference=(l0, f0, speed)))
        prior[stage] = r["hard"]
        dl, df = speed*(L-l0), speed*(equiv(d, F)-equiv(d, f0))
        unknown = np.array([row["method"] == "prediction" and v != "inc" for row in q])
        rl, rf = calibration(d)[0]
        ul, uf = dl+rl*unknown, df+rf*unknown
        worst = lambda x: "%d_%s" % points[np.argmax(x)]
        guarded = max(ul.max(), uf.max())
        yield dict(device=d, variant=v, stage=stage, key=q[0]["key"], **r,
                   upper_L=ul.max(), upper_F=uf.max(), eps_min=max(0., guarded),
                   guarded=int(r["hard"] <= 1+TOL and guarded <= EPS+10*TOL),
                   active_L=worst(dl), active_F=worst(df), limit_L=worst(ul), limit_F=worst(uf),
                   peak=worst(L), L_failed=np.count_nonzero(ul > EPS+10*TOL),
                   F_failed=np.count_nonzero(uf > EPS+10*TOL), maxF=F.max(), maxL0=l0.max(),
                   maxF0=f0.max(), avg_dP=np.mean([x["dP_Pa"] for x in q]))


def choose(pool, mode="guarded", eps=EPS):
    def ok(q):
        if q["hard"] > 1+TOL or (mode == "pre" and q["variant"].endswith("_refine")):
            return False
        if mode == "no_point":
            return True
        if mode == "raw":
            x = max(q["DL"], q["DF"])
        elif mode == "loss":
            x = q["upper_L"]
        else:
            x = max(q["upper_L"], q["upper_F"])
        return x <= eps+10*TOL

    return pick([dict(q, feasible=int(ok(q))) for q in pool])


def adjudicate(d, scores, results, frozen_choice):
    for a in (*ARMS, "union"):
        names = VARIANTS if a == "union" else (*STARTS, *(a+"_"+t for t in SLOTS))
        for stage in STAGES:
            pool = [dict(scores[d, v, stage], arm=a) for v in names]
            # Preserve raw gate fields and publish a separate guarded front.
            fronts(pool)
            guarded = [dict(x, feasible=x["guarded"]) for x in pool]
            fronts(guarded)
            win = choose(pool)["variant"]
            for x, g in zip(pool, guarded, strict=True):
                x.update(chosen=int(x["variant"] == win), safe_front=g["front"], safe_nw=g["nw"])
            results["profiles"].extend(pool)
            chosen, = [q for q in pool if q["chosen"]]
            if not chosen["safe_front"]:
                raise ArithmeticError("Dominated choice")
            if stage == "train":
                locked = frozen_choice[d, a] if a in ARMS else win
            if stage == "pilot":
                pilot = win
            fixed = scores[d, locked, stage]
            results["outcomes"].append(dict(chosen, delta_N=chosen["N"]-pool[0]["N"],
                delta_W=chosen["W"]-pool[0]["W"], guard_count=sum(x["guarded"] for x in pool),
                pareto_count=sum(x["safe_front"] for x in pool), locked=locked, locked_ok=fixed["guarded"],
                pilot=pilot if stage == "panel" else "",
                pilot_ok=scores[d, pilot, stage]["guarded"] if stage == "panel" else "",
                regret=fixed["score"]-chosen["score"] if fixed["guarded"] else "",
                strict=choose(pool, "guarded", 0.)["variant"], raw=choose(pool, "raw")["variant"],
                no_point=choose(pool, "no_point")["variant"], loss=choose(pool, "loss")["variant"],
                pre=choose(pool, "pre")["variant"]))
            for kind, grid in [("grid", COSTS), ("break", sorted({0., *(q["eps_min"] for q in pool
                                                                   if q["hard"] <= 1+TOL)}))]:
                for eps in grid:
                    w = choose(pool, eps=eps)
                    results["sensitivity"].append(dict(arm=a, device=d, stage=stage, kind=kind, eps=eps,
                        variant=w["variant"], key=w["key"], **{k: w[k] for k in (*DIMS, "score")}))


def usage(d, a, factors, mac, search, replay):
    def group(table):
        return [q for q in table if q["device"] == d and q["arm"] == a]
    r6, calls, pool = map(group, (factors, mac, search))
    play = [q for q in replay if q["device"] == d and q["arm"].startswith(a+"_")]
    if [len(r) for r in (r6, calls, pool, play)] != [480, 28, 40, 176]:
        raise ValueError("Unmatched study budget")
    return dict(device=d, arm=a, records=len(pool), distinct=len({r["key"] for r in pool}), R6=len(r6),
                adjoint=4*18*7*2, update_columns=4*10*36, MAC=len(calls), replay=len(play), peak_mib=max(float(q["peak_mib"]) for q in calls),
                search_s=sum(float(q["seconds"]) for q in pool), R6_s=sum(float(q["seconds"]) for q in r6),
                MAC_s=sum(float(q["seconds"]) for q in calls), max_R6=max(float(q["residual"]) for q in r6),
                max_MAC=max(float(q["residual_"+k]) for q in calls for k in "xy"),
                median_R6=np.median([float(q["seconds"]) for q in r6]), **{
                    "median_MAC"+m: np.median([float(q["seconds"]) for q in calls if q["mesh"] == m])
                    for m in ("30", "40")})


def errors(dest, search, shots, front):
    out, proposals = [], []
    with np.load(dest/"reserve_observations.npz", allow_pickle=False) as file:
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
                pred = grade(d, "common", z, goal)
                meta = dict(device=d, arm=a, tag=t, key=q["key"], label=label, method=mode)
                proposals.append(dict(**meta, predicted=pred["feasible"], actual=true["feasible"],
                                      **{"pred_"+k: pred[k] for k in (*DIMS, "gate", "score")},
                                      **{k: true[k] for k in (*DIMS, "gate", "score")}))
                for v, (m, s) in zip(z, TRAIN, strict=True):
                    actual = shots[d, a, t, m, s]
                    out.append(dict(**meta, mesh=m, scenario=s, **compare(d, v, goal, actual)))
    return out, proposals


def generate(dest=DATA):
    initial, pilot, data = gather(dest)
    tables = dict(profiles=[], outcomes=[], sensitivity=[], timing=[], matched=list(matching(pilot)),
                  checked=list(matching(data)), paired=list(paired(pilot, data)), calibration=[], transfer=[])
    factors, mac, search, replay, front, extra, critical = [records(k, dest) for k in (
        "factors", "mac", "search", "replay", "front", "extra_mac", "critical_mac")]
    samples = {(q["device"], q["arm"], q["tag"], int(q["mesh"]), q["scenario"]): q
               for q in records("direct", dest)}
    tables["errors"], tables["proposals"] = errors(dest, search, samples, front)
    scores, first = {}, {}
    for q in front:
        if int(q["chosen"]):
            t = q["tag"]
            first[q["device"], q["arm"]] = t if t in STARTS else q["arm"]+"_"+t
    for d in ORDER:
        e, train, post, _ = calibration(d)
        for i, name in enumerate(("L", "F")):
            for j, v in enumerate([q["arm"]+"_"+q["tag"] for q in read(DATA/"bridge_proposals.csv")
                                   if q["device"] == d and q["method"] == "z"]):
                tables["calibration"].append(dict(device=d, metric=name, source=v, discrepancy=e[i],
                    train_gap=train[j,i], post_gap=post[j,i], train_budget=allowance(d, "adaptive")[i],
                    post_budget=allowance(d, "adaptive", True)[i],
                    loo_train=max(0., np.delete(train[:,i], j).max()),
                    loo_post=max(0., np.delete(post[:,i], j).max())))
        for v in VARIANTS:
            for q in evaluate(d, v, pilot, data):
                scores[d, v, q["stage"]] = q
        adjudicate(d, scores, tables, first)
        for a in ARMS:
            r = usage(d, a, factors, mac, search, replay)
            def added(table):
                return [q for q in table if q["device"] == d and q["variant"].startswith(a+"_")]
            x, y = added(extra), added(critical)
            if (len(x), len(y)) != (8, 4):
                raise ArithmeticError("Unmatched supplemental cost")
            tables["timing"].append(dict(r, supplementary=len(x), critical=len(y),
                                          supplementary_s=sum(float(q["seconds"]) for q in x),
                                          critical_s=sum(float(q["seconds"]) for q in y)))
    for q in front:
        d, a, t = q["device"], q["arm"], q["tag"]
        v = t if t in STARTS else a+"_"+t
        r, = [x for x in tables["profiles"] if (x["device"], x["arm"], x["variant"], x["stage"]) ==
               (d, a, v, "train")]
        if r["key"] != q["key"] or any(abs(r[k]-float(q[k])) > 2.e-10 for k in (
                *DIMS, "score", "hard", "gate", "front", "feasible", "nw")):
            raise ValueError("Direct decision drift")
        if t in SLOTS:
            pred, = [x for x in search if (x["device"], x["arm"], x["slot"]) == (d, a, t)]
            for j, k in enumerate(("DL","DF")):
                goal = scores[d,v,"panel"]["upper_"+k[-1]]
                p, z = float(pred[k]), float(q[k])
                rp, rz = [EPS-allowance(d, "adaptive", flag)[j] for flag in (False, True)]
                tables["transfer"].append(dict(device=d, arm=a, variant=v, metric=k, key=q["key"],
                    pred=p, direct=z, extended=scores[d,v,"extended"][k], pilot=scores[d,v,"pilot"][k],
                    verified=scores[d,v,"verified"][k], panel=scores[d,v,"panel"][k], upper=goal,
                    pred_reserve=rp, post_reserve=rz, pred_ok=int(goal<=p+rp+10*TOL),
                    post_ok=int(goal<=z+rz+10*TOL), pred_gap=goal-p, post_gap=goal-z))
    return tables


def release(outcomes, dest=DATA):
    pool = {**frozen(), **load(dest/"reserve_shortlist.npz")}
    for name, label, level in [("accepted", "variant", "panel"), ("strict", "strict", "panel"),
                               ("supported", "variant", "verified"), ("raw", "raw", "panel"),
                               ("pilot", "variant", "pilot")]:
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
        write_npz(dest/f"reserve_{name}.npz", pairs)


def evidence(dest=DATA):
    def digest(p):
        b = p.read_bytes()
        if p.suffix in (".py", ".json"):
            b = b.replace(b"\r\n", b"\n")
        return hashlib.sha256(b).hexdigest()
    data = sorted(p for glob in ("reserve_*", "bridge_*", "coop_*", "floor_*", "balance_*", "guard_*", "joint_*", "fab_*")
                  for p in dest.glob(glob) if p.suffix in (".csv", ".npz"))
    return dict(base=BASE, data={p.name: digest(p) for p in data}, code={
        p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*reserve*.py"))})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="store_true", help="Only refresh digests after independent diagnostics")
    if not parser.parse_args().manifest:
        tables = generate()
        for k, rows in tables.items():
            write_table(DATA/f"reserve_{k}.csv", harmonize(rows))
        release(tables["outcomes"])
        print({k: len(rows) for k, rows in tables.items()})
    (DATA/"reserve_evidence.json").write_text(json.dumps(evidence(), indent=2)+"\n", encoding="utf8")
