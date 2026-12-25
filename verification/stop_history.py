"""Offline saturation analysis using only the ac811e7 acquisition paths.

There is no candidate search, new MAC solve or access to this study's hold-outs.
The historical common support is a selected, post-hoc comparator.
"""
from collections import defaultdict
from hashlib import sha256
import json
from math import fsum

from .active_campaign import apply
from .active_decision import MODES, JOBS, base_panel, indexes, results, rounds
from .active_mac import BG, siblings
from .active_model import ALL, DATA, DIMS, EPS, MESHES, ORDER, TOL, rows, write_table
from .active_protocol import AVAILABLE
from .active_review import audits

LABELS = ("threshold", "excess", "spread")
LIMIT = .20
GOAL = EPS + 10 * TOL
FLAGS = ("feasible", "front", "nw")
SLUGS = ("elig", "front", "nw")


def clipped(q, mode="guarded"):
    cols = ("DL", "DF") if mode == "point" else ("upper_L", "upper_F")
    return round(max(float(q[k]) for k in cols) - 10*TOL, 12)


def rank(q):
    return tuple(float(q[k]) for k in ("score", *DIMS))


def signed_risk(lo, hi):
    """Half-ranges of the three terms of the previous monotone loss."""
    if lo > hi:
        raise ArithmeticError("Inverted interval")
    return (.5 * (lo <= GOAL < hi),
            (max(hi-EPS, 0.) - max(lo-EPS, 0.)) / (2*EPS),
            .01 * (hi-lo) / EPS)


def quote(action, before, after, index):
    """Audit a frozen packet, including the change after measured recentering."""
    d, m, src = action["device"], action["mesh"], action["source"]
    buy = action["buy"].split()
    pool, old = before
    _, new = after
    win, = [x for x in pool if x["chosen"]]
    if action["before"] != win["variant"] or abs(float(action["score"])-win["score"]) > 1.e-9:
        raise ValueError("Historical proposal changed")
    weights = {}
    for row in pool:
        t = (win["score"]-row["score"])/.01
        weights[row["variant"]] = .02+row["possible"]*(1+max(t, 0.))/(1+max(-t, 0.))
    before_total = realised = floor = 0.
    parts = [0., 0., 0.]
    switches = 0
    identities = set()
    for u, v in zip(old, new, strict=True):
        x = u["variant"]
        if x == "inc" or (u["mesh"], u["source"]) != (m, src) or u["method"] == "direct":
            continue
        if (v["key"], v["mesh"], v["scenario"]) != (u["key"], m, u["scenario"]):
            raise ArithmeticError("Unmatched measurement")
        for j in JOBS:
            a, b = u["lower_"+j], u["upper_"+j]
            p = u["D"+j]
            c = index[d, x, m, j][2]
            r = signed_risk(a, b)
            if x in buy:
                h = (0., 0., 0.)
            else:
                if BG not in buy or v["method"] != "anchor":
                    raise ArithmeticError("A pending layout requires two controls")
                h = signed_risk(max(a, p-c), min(b, p+c))
            actual = signed_risk(v["lower_"+j], v["upper_"+j])
            before_total += weights[x]*sum(r)
            realised += weights[x]*(sum(r)-sum(actual))
            switches += int(r[0] != 0.)
            identities.add((x, u["scenario"], j))
            for k in range(3):
                parts[k] += weights[x]*(r[k]-h[k])
                floor += .02*(r[k]-h[k])
    price = sum(parts)
    n = len(siblings(src))
    if len(identities) != n*len(JOBS)*(4 if action["kind"] == "complete" else 6):
        raise ArithmeticError("Incomplete action support")
    if abs(before_total-float(action["debt"])) > 1.e-9:
        raise ArithmeticError("Drift in historical uncertainty")
    if action["strategy"] in ("balanced", "active", "full"):
        if abs(price-float(action["weight"])*action["cost"]) > 1.e-9:
            raise ArithmeticError("Drift in historical quotation")
    return dict(strategy=action["strategy"], wave=action["wave"], device=d, mesh=m,
                source=src, kind=action["kind"], cost=action["cost"], scenarios=n,
                current=win["variant"], switches=switches, prior=before_total, proxy=price,
                threshold=parts[0], excess=parts[1], spread=parts[2], floor=floor,
                realised=realised, forecast_gap=price-realised)


def check_files():
    ledger = json.loads((DATA/"active_evidence.json").read_text(encoding="utf8"))
    for key in ("actions", "acquired", "panel", "radii", "profiles", "curves", "sequence"):
        p = DATA/f"active_{key}.csv"
        if ledger["data"][p.name] != sha256(p.read_bytes()).hexdigest():
            raise ValueError("Published historical table changed: "+key)


def reference():
    """Same direct-support eligibility and scores as the original common evaluation."""
    ref = {d: {} for d in ORDER}
    for q in rows("profiles"):
        if q["stage"] == "common":
            ref[q["device"]][q["variant"]] = q
    if any(tuple(group) != ALL for group in ref.values()):
        raise ArithmeticError("Geometry pool changed")
    return ref


def changes(first, second, key):
    return sum(bool(int(x[key])) != bool(int(second[x["variant"]][key])) for x in first)


def metrics(pool, ref):
    win, = [x for x in pool if x["chosen"]]
    gold, = [x for x in ref.values() if int(x["chosen"])]
    truth = ref[win["variant"]]
    if any(x["key"] != ref[x["variant"]]["key"] for x in pool):
        raise ArithmeticError("Mismatched layouts")
    challengers = [x for x in pool if x["possible"] and rank(x) < rank(win)]
    safe = int(truth["feasible"])
    out = dict(variant=win["variant"], optimum=gold["variant"],
               hit=int(truth["key"] == gold["key"]), admitted=safe, score=win["score"],
               regret=float(truth["score"])-float(gold["score"]) if safe else "",
               possible=sum(x["possible"] for x in pool), better_possible=len(challengers),
               potential=max((win["score"]-x["score"] for x in challengers), default=0.))
    for k, name in zip(FLAGS, SLUGS, strict=True):
        out[name] = sum(x[k] for x in pool)
        out[name+"_fp"] = sum(x[k] > int(ref[x["variant"]][k]) for x in pool)
        out[name+"_fn"] = sum(x[k] < int(ref[x["variant"]][k]) for x in pool)
    return out


def trace():
    check_files()
    ref = reference()
    exact, partial = audits(DATA)
    initial = base_panel()
    actions = defaultdict(list)
    for z in rows("actions"):
        d, m = z["device"], int(z["mesh"])
        if z["source"] not in AVAILABLE[d]:
            raise ValueError("Unexpected source")
        actions[z["strategy"], int(z["wave"])].append(dict(z, mesh=m, cost=int(z["cost"]),
                                                          wave=int(z["wave"])))
    steps, ledger, pools, attributions = [], [], {}, []
    for policy in MODES:
        state, idx = indexes(initial, rows("radii"))
        totals = {(d, m): 0 for d in ORDER for m in MESHES}
        last = {}
        for wave in range(-1, rounds(policy)):
            packet = actions[policy, wave]
            old = {d: state[d].copy() for d in ORDER}
            for q in packet:
                apply(state, q, exact, partial)
                totals[q["device"], q["mesh"]] += q["cost"]
            if sum(z if m == 30 else -z for (_, m), z in totals.items()) != 0:
                raise ValueError("Unbalanced mesh budgets")
            for d in ORDER:
                offers = [q for q in packet if q["device"] == d]
                now = results(d, state[d], idx)
                profile = now[0]
                pools[policy, wave, d] = profile
                summary = metrics(profile, ref[d])
                prev = last.get(d, now)
                previous = {q["variant"]: q for q in prev[0]}
                before = metrics(prev[0], ref[d])
                for q in offers:
                    ledger.append(quote(q, prev, now, idx))
                delta = {name+"_flips": changes(profile, previous, key)
                         for name, key in zip(SLUGS, FLAGS, strict=True)}
                steps.append(dict(strategy=policy, wave=wave, spent=sum(totals.values()), device=d,
                                  n30=totals[d, 30], n40=totals[d, 40], buys=len(offers),
                                  **summary, winner_flip=int(before["variant"] != summary["variant"]),
                                  **delta))
                if policy == "active" and offers:
                    # Each device has either one mesh or both. Split the realised
                    # decision improvements by averaging the two possible orders.
                    solo = []
                    for q in offers:
                        view = {d: old[d].copy()}
                        apply(view, q, exact, partial)
                        solo.append(metrics(results(d, view[d], idx)[0], ref[d]))
                    for i, q in enumerate(offers):
                        a = dict(wave=wave, device=d, mesh=q["mesh"], source=q["source"],
                                 cost=q["cost"], meshes=len(offers))
                        for field in ("hit", "elig_fn", "front_fn", "nw_fn", "regret"):
                            sign = 1 if field == "hit" else -1
                            if any(r[field] == "" for r in (before, summary, *solo)):
                                raise ArithmeticError("Undefined common regret")
                            first = sign*(solo[i][field]-before[field])
                            second = sign*(summary[field]-(solo[1-i] if len(offers) == 2 else before)[field])
                            a.update({field+"_first": first, field+"_last": second,
                                      field+"_share": (first+second)/2})
                        attributions.append(a)
                last[d] = now
        if sum(totals.values()) != 192:
            raise ValueError("Unexpected budget")
    return steps, ledger, pools, attributions, ref

def breakpoints(table):
    """Put both model and direct thresholds on the same numerical grid."""
    order = sorted(table, key=rank)
    return [(x["variant"], float(x["hard"]) <= 1+TOL, clipped(x),
             clipped(x, "point"), round(max(float(x[k]) for k in ("lower_L", "lower_F"))-10*TOL, 12))
            for x in order]


def decision(order, tau, point=False):
    admissible, ambiguous = [], []
    for v, hard, high, raw, low in order:
        if hard and (raw if point else high) <= tau:
            admissible.append(v)
        if hard and low <= tau and not admissible:
            ambiguous.append(v)
    if not admissible:
        raise ArithmeticError("H must remain eligible")
    return admissible[0], frozenset(admissible), len(ambiguous)


def paths(pools, ref, steps):
    """Frozen acquisition paths under alternative eligibility lines.

    Interval weights describe the physical-line sensitivity, not a probability law.
    """
    prepared = {k: breakpoints(pool) for k, pool in pools.items()}
    target = {d: breakpoints(ref[d].values()) for d in ORDER}
    amount = {(q["strategy"], q["wave"]): q["spent"] for q in steps}
    for a in MODES:
        waves = range(-1, rounds(a))
        points = {0., EPS, LIMIT}
        for table in (*target.values(), *(prepared[a, t, d] for t in waves for d in ORDER)):
            for _, hard, high, raw, low in table:
                if hard:
                    points.update(x for x in (high, raw, low) if 0 < x < LIMIT)
        knots = sorted(points)
        for tau, end in zip(knots, knots[1:]):
            truth = [decision(target[d], tau) for d in ORDER]
            optimal = [x[0] for x in truth]
            for point in (False, True):
                wave_states = [[decision(prepared[a, t, d], tau, point) for d in ORDER]
                               for t in waves]
                wins = [[x[0] for x in stage] for stage in wave_states]
                timeline = range(len(wins))
                stops = {"start": 0, "cap": len(wins)-1}
                for h in (1, 2):
                    stops[f"quiet{h}"] = next((i for i in timeline if i >= h and
                                                 all(wins[k] == wins[i] for k in range(i-h, i))),
                                                len(wins)-1)
                if not point:
                    stops["frozen"] = next((i for i in timeline
                                             if not any(x[2] for x in wave_states[i])), len(wins)-1)
                for rule, i in stops.items():
                    err = [wins[i][k] != v for k, v in enumerate(optimal)]
                    cured = [e and wins[-1][k] == optimal[k] for k, e in enumerate(err)]
                    unstable = [wins[i][k] != wins[-1][k] for k in range(len(ORDER))]
                    bad = [x[0] not in y[1] for x, y in zip(wave_states[i], truth, strict=True)]
                    regret = sum(float(ref[d][wins[i][k]]["score"])-float(ref[d][optimal[k]]["score"])
                                 for k, d in enumerate(ORDER) if not bad[k])
                    yield dict(strategy=a, mode="point" if point else "guarded", rule=rule, left=tau,
                               right=end, mass=(end-tau)/LIMIT, wave=i-1, spent=amount[a, i-1],
                               wrong=sum(err), unsafe=sum(bad), regret_safe=regret, changed_at_cap=sum(unstable),
                               cured_at_cap=sum(cured), early_miss=int(any(cured)), challengers=sum(
                                   x[2] for x in wave_states[i]) if not point else "",
                               chosen=" ".join(wins[i]), target=" ".join(optimal))


def aggregate(steps, ledger):
    for a in MODES:
        for t in range(-1, rounds(a)):
            group = [z for z in steps if z["strategy"] == a and z["wave"] == t]
            offers = [z for z in ledger if z["strategy"] == a and z["wave"] == t]
            if len(group) != len(ORDER):
                raise ValueError("Incomplete wave")
            score = {k: sum(q[k] for q in group) for k in
                     ("hit", "admitted", "regret", "possible", "better_possible", "potential",
                      "elig", "elig_fn", "elig_fp", "front", "front_fn", "front_fp",
                      "nw", "nw_fn", "nw_fp", "winner_flip", "elig_flips", "front_flips", "nw_flips")}
            gains = {k: fsum(q[k] for q in offers) for k in
                     ("cost", "switches", "proxy", *LABELS, "floor", "realised")}
            yield dict(strategy=a, wave=t, spent=group[0]["spent"], **score, **gains)



def witnesses(pools, ref):
    """Smallest hindsight subsets of recorded legal active packets.

    Costs add across devices. Earlier observations are required if a packet
    completes a purchase. No alternative queries are generated or repriced.
    """
    from itertools import combinations
    tape = defaultdict(list)
    for action in rows("actions"):
        if action["strategy"] == "active":
            tape[action["device"]].append(dict(action, mesh=int(action["mesh"]), cost=int(action["cost"])))
    exact, partial = audits(DATA)
    base, idx = indexes(base_panel(), rows("radii"))
    targets = {"winner": ("chosen",), "winner_and_front": ("chosen", "front"), "all": ("chosen", *FLAGS)}
    witness = {}
    records = {}
    checked = {}
    memo = {}

    def evaluate(d, items):
        k = (d, items)
        if k in memo:
            return memo[k]
        snapshot = {d: base[d].copy()}
        for i in items:
            apply(snapshot, tape[d][i], exact, partial)
        pool = results(d, snapshot[d], idx)[0]
        cap = pools["active", rounds("active")-1, d]
        matched = {name for name, keys in targets.items()
                   if all(x[k] == y[k] for x, y in zip(pool, cap, strict=True) for k in keys)}
        memo[k] = matched, metrics(pool, ref[d])
        return memo[k]

    for d in ORDER:
        seq = tape[d]
        if not all(x["cost"] == 4 for x in seq):
            raise ValueError("Unexpected packet size")
        starts = {(q["mesh"], q["source"]): i for i, q in enumerate(seq) if q["kind"] == "anchor"}
        needed = {i: starts[q["mesh"], q["source"]] for i, q in enumerate(seq) if q["kind"] == "complete"}
        candidates = []
        for n in range(len(seq)+1):
            for items in combinations(range(len(seq)), n):
                if all(i not in items or j in items for i, j in needed.items()):
                    candidates.append(items)
        for resource in ("total", "mesh30"):
            def charges(items):
                return len(items) if resource == "total" else sum(seq[i]["mesh"] == 30 for i in items)
            remaining = set(targets)
            ordered = sorted(candidates, key=charges)
            prev, cheaper = -1, 0
            for t, items in enumerate(ordered):
                n = charges(items)
                if n != prev:
                    prev, cheaper = n, t
                matched, _ = evaluate(d, items)
                for obj in targets:
                    if obj in remaining and obj in matched:
                        records[d, resource, obj] = items
                        checked[d, resource, obj] = cheaper
                        remaining.remove(obj)
                if not remaining:
                    break
            if remaining:
                raise ArithmeticError("No match for historical picks")

    for obj in targets:
        witness = {d: records[d, "total", obj] for d in ORDER}
        minimum = sum(map(len, witness.values()))
        min30 = sum(tape[d][i]["mesh"] == 30 for d in ORDER for i in records[d, "mesh30", obj])
        bound = max((minimum+1)//2, min30)
        for constraint in ("free", "matched"):
            if constraint == "matched":
                # Pad only with observed, legal first packets. Verify the lower
                # bound actually closes; otherwise a separate search is needed.
                for m in MESHES:
                    count = sum(tape[d][i]["mesh"] == m for d in ORDER for i in witness[d])
                    for d in ORDER:
                        for i, q in enumerate(tape[d]):
                            if count >= bound:
                                break
                            if q["mesh"] != m or i in witness[d] or q["kind"] == "complete":
                                continue
                            extended = tuple(sorted((*witness[d], i)))
                            if obj in evaluate(d, extended)[0]:
                                witness[d] = extended
                                count += 1
                    if count != bound:
                        raise ArithmeticError("No tight witness for the matched-grid bound")
            for d in ORDER:
                items, seq = witness[d], tape[d]
                matches, summary = evaluate(d, items)
                if obj not in matches or not summary["hit"]:
                    raise ArithmeticError("Historical active cap lost a choice")
                lower = records[d, "mesh30", obj]
                yield dict(constraint=constraint, device=d, objective=obj, packets=len(items),
                           spent=4*len(items), n30=4*sum(seq[i]["mesh"] == 30 for i in items),
                           n40=4*sum(seq[i]["mesh"] == 40 for i in items),
                           min_total=4*len(records[d, "total", obj]),
                           min30=4*sum(seq[i]["mesh"] == 30 for i in lower),
                           cheaper=checked[d, "total", obj], fewer30=checked[d, "mesh30", obj],
                           first=summary["variant"], missed=summary["elig_fn"],
                           front_missed=summary["front_fn"],
                           witness=" ".join(seq[i]["wave"]+"@"+str(seq[i]["mesh"]) for i in items))


def generate():
    steps, ledger, pools, credits, ref = trace()
    return dict(devices=steps, quotes=ledger, credit=credits, witness=list(witnesses(pools, ref)),
                waves=list(aggregate(steps, ledger)), stress=list(paths(pools, ref, steps)))


if __name__ == "__main__":
    for label, items in generate().items():
        write_table(DATA/f"stop_history_{label}.csv", items)
        print(label, len(items))
