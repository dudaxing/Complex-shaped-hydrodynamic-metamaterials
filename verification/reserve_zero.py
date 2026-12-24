"""Explain the Bridge zero-allowance result on its frozen proposal pairs.

The 19-state support includes the independent non-shell wall challenge.
A new, targeted direct falsification is kept separate from both analyses.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product
import hashlib
import json
import math
import numpy as np

from .bridge_analysis import (ORDER, ARMS, DATA, MESHES, SLOTS, TRAIN, VARIANTS, STAGES, EPS,
                              TOL, read, function, write_table)
from .bridge_scrutiny import AUDIT
from .bridge_tol import equivalent, velocity
from .reserve_zero_mac import PLAN

LIMIT = EPS+10*TOL
AXES = ("prediction", "calibration", "support", "extension", "hard")
LAYERS = dict(train=TRAIN, supported=STAGES["supported"], expanded=STAGES["expanded"],
              audit19=AUDIT["audit19"], recheck=AUDIT["recheck"])
UNKNOWN = tuple(i for i in LAYERS["recheck"] if i not in LAYERS["audit19"])
KEYS = tuple(product(ORDER, ARMS, SLOTS))
WIDTHS = (0., .002, .005, .01, .015, .02, .025, .03, .05, .08, .10)


@lru_cache(None)
def prior(name):
    path = DATA/(name+".csv")
    digest = json.loads((DATA/"bridge_evidence.json").read_text(encoding="utf8"))["data"][path.name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected source table {name}")
    return read(path)


def records(name):
    return prior("bridge_"+name)


def max_delta(q):
    return max(float(q["DL"]), float(q["DF"]))


def response(d, q):
    e, j, k, theta, l, f = (float(q[a]) for a in ("E", "J", "gain", "angle_deg", "L", "F"))
    if (not np.isfinite([e, j, k, theta, l, f]).all() or abs(math.hypot(e, j)-l) > 1.e-10
            or abs(function(d, e, theta, k)-f) > 1.e-10):
        raise ArithmeticError("Bridge metrics inconsistent")
    return l, f


def index(q):
    return q["device"], q["variant"], int(q["mesh"]), q["scenario"]


def inputs():
    q = records("matched")
    bank = {index(r): r for r in q}
    if (set(bank) != {(d, v, *i) for d, v in product(ORDER, VARIANTS) for i in LAYERS["recheck"]}
            or len(q) != len(bank)):
        raise ValueError("Incomplete record")
    for r in records("outside"):
        k = index(r)
        if bank[k]["key"] != r["key"] or bank[k]["method"] != "prediction":
            raise ValueError("Unexpected diagnostic channel")
        bank[k] = dict(r, method="MAC")
    pairs = {}
    profiles = {(r["device"], r["variant"], r["stage"]): r
                for name in ("profiles", "outside_profiles") for r in records(name) if r["arm"] == "union"}
    for (d, v, m, s), row in bank.items():
        ref = bank[d, "inc", m, s]
        if (row["key"] != profiles[d, v, "recheck"]["key"] or row["method"] != ref["method"]
                or (row["method"] == "prediction") != ((m, s) in UNKNOWN)):
            raise ValueError("Inconsistent paired geometry or support")
        l, f = response(d, row)
        l0, f0 = response(d, ref)
        u = velocity(s)
        dl, df = u*(l-l0), u*(equivalent(d, "F", f)-equivalent(d, "F", f0))
        if "DL" in row and max(abs(float(row[k])-x) for k, x in (("DL", dl), ("DF", df))) > 1.e-10:
            raise ArithmeticError("Velocity conversion changed")
        pairs[d, v, m, s] = dict(L=l, F=f, DL=dl, DF=df, method=row["method"], key=row["key"])
    return pairs, profiles


def transfer_row(d, a, slot, r, table, pairs):
    """Every expansion intersects the earlier gate. Newly hidden branches are identifiable."""
    v = a+"_"+slot
    p = max_delta(r)
    out = dict(device=d, arm=a, slot=slot, variant=v, key=r["key"], label=r["label"],
               rule=r["rule"], radius=int(r["radius"]), P=p, predicted_hard=r["hard"],
               predicted_score=r["score"], native=int(r["feasible"]), common=int(r["common_feasible"]))
    scores = {}
    for stage, cases in LAYERS.items():
        q = table[d, v, stage]
        block = [pairs[d, v, *i] for i in cases]
        ref = [pairs[d, "inc", *i] for i in cases]
        if {z["key"] for z in block} != {out["key"]}:
            raise ValueError("Nomination drift")
        if stage == "train":
            hard = float(q["hard"])  # Audited by test_bridge_search; retain every inherited cap.
        for metric in ("L", "F"):
            peak = max(z[metric] for z in block)
            hard = max(hard, peak/max(z[metric] for z in ref))
        dl, df = (max(z[k] for z in block) for k in ("DL", "DF"))
        if max(abs(x-float(q[k])) for k, x in (("DL", dl), ("DF", df), ("hard", hard))) > 1.e-10:
            raise ArithmeticError(f"Stage discrepancy: {d} {v} {stage}")
        if stage in ("train", "audit19"):
            metric = "F" if df >= dl else "L"
            out[stage+"_metric"] = metric
            out[stage+"_point"] = q["active_"+metric]
        scores[stage] = max(dl, df)
        passed = hard <= 1+TOL and max(dl, df) <= LIMIT
        if int(passed) != int(q["feasible"]):
            raise ArithmeticError("Gate drift")
        out[stage+"_ok"] = int(passed)
        out[stage+"_zero"] = int(hard <= 1+TOL and max(dl, df) <= 10*TOL)
    t, c, b = (scores[k] for k in ("train", "audit19", "recheck"))
    if min(c-t, b-c) < -1.e-12:
        raise ArithmeticError("Nested peak decreased")
    return dict(out, T=t, C=c, D=b, prediction=p, calibration=t-p, support=c-t, extension=b-c,
                hard=hard, training_margin=EPS-t, expansion=b-t, final_margin=EPS-b, DL=dl, DF=df,
                active_metric="F" if df >= dl else "L", active_point=q["active_F" if df >= dl else "active_L"],
                score=q["score"])


def threshold(parts):
    return int(math.fsum(parts[:4]) <= LIMIT and parts[4] <= 1+TOL)


def allocate(left, right):
    """Exact average marginal contribution over all orders, including hard-cap interactions."""
    if len(left) != len(right) or len(left) != len(AXES):
        raise ValueError("Invalid switch dimensions")
    n = len(AXES)
    result = np.zeros(n)
    for mask in product((False, True), repeat=n):
        y = threshold(tuple(v if k else u for k, u, v in zip(mask, left, right, strict=True)))
        m = sum(mask)
        for i, yes in enumerate(mask):
            result[i] += (y/m if yes else -y/(n-m))/math.comb(n, m)
    delta = threshold(right)-threshold(left)
    if abs(sum(result)-delta) > 1.e-12:
        raise ArithmeticError("Allocation drift")
    return dict(zip(AXES, result, strict=True))


def shares(transfers):
    profiles = {(x["device"], x["arm"], x["slot"]): x for x in transfers}
    for d, a, t in product(ORDER, ("bridge", "plain"), SLOTS):
        u, v = profiles[d, a, t], profiles[d, "zero", t]
        vectors = [tuple(x[k] for k in AXES) for x in (u, v)]
        yield dict(device=d, base=a, slot=t, initial=u["recheck_ok"], final=v["recheck_ok"],
                   difference=v["recheck_ok"]-u["recheck_ok"], **allocate(*vectors))


def rerank(nominated):
    """Hold each realized path fixed. Rerank without inferring unobserved direct fields."""
    history = defaultdict(set)
    for name in ("floor_front", "coop_front"):
        for r in prior(name):
            history[r["device"]].add(r["key"])
    for d, a, slot in KEYS:
        known = history[d].copy()
        if slot == "refine":
            known.add(nominated[d, a, "trial"]["key"])
        pool = []
        for q in records("search"):
            if (q["device"], q["arm"], q["start"] == "feedback") != (d, a, slot == "refine"):
                continue
            if d == "circ_cloak" and a != "plain" and slot == "trial" and q["rule"] != "pair":
                continue
            if q["key"] in known:
                continue
            known.add(q["key"])
            pool.append(q)
        for eps in (EPS, 0.):
            def rank(x):
                gate = max(float(x["hard"]), 1+(max_delta(x)-eps)/10.)
                return max(0., gate-1.-TOL), float(x["score"])
            w = min(pool, key=rank)
            native = (eps == 0.) == (a == "zero")
            if native and w["label"] != nominated[d, a, slot]["label"]:
                raise ValueError("Unexpected nomination")
            observed = [b+"_"+t for (dev, b, t), r in nominated.items()
                        if d == dev and w["key"] == r["key"]]
            yield dict(device=d, arm=a, slot=slot, eps=eps, native=int(native), candidates=len(pool),
                       key=w["key"], label=w["label"], observed="|".join(observed), P=max_delta(w),
                       score=w["score"], hard=w["hard"], feasible=int(rank(w)[0] == 0.))


def path_effects(results):
    matrix = {(r["device"], r["slot"], r["arm"], r["eps"]): r for r in results}
    for d, t in product(ORDER, SLOTS):
        rows = [matrix[d, t, a, e] for a, e in product(("bridge", "zero"), (EPS, 0.))]
        r = dict(device=d, slot=t, same_bridge=int(rows[0]["key"] == rows[1]["key"]),
                 same_zero=int(rows[2]["key"] == rows[3]["key"]))
        for name in ("P", "score", "feasible"):
            x, y, z, w = (float(q[name]) for q in rows)
            r[name+"_path"] = .5*(z-x+w-y)
            r[name+"_rank"] = .5*(y-x+w-z)
            r[name+"_total"] = w-x
        yield r


def slack_table(transfers, table, pairs):
    """Supported points fixed. Worst signed paired error increment on the 38 forecasts."""
    for r in transfers:
        if not r["audit19_ok"]:
            continue
        d, v = r["device"], r["variant"]
        ref = table[d, "inc", "recheck"]
        for m, s in UNKNOWN:
            x, y = pairs[d, v, m, s], pairs[d, "inc", m, s]
            for metric, peak in (("L", "W"), ("F", "maxF")):
                upper = float(ref[peak])*(1+TOL)
                cap = velocity(s)*(equivalent(d, metric, upper)-equivalent(d, metric, y[metric]))
                gap = min(LIMIT, cap)-x["D"+metric]
                yield dict(device=d, variant=v, arm=r["arm"], slot=r["slot"], mesh=m, scenario=s,
                           metric=metric, key=x["key"], delta=x["D"+metric], limit=min(LIMIT, cap),
                           slack=gap, passed=int(gap >= 0.))


def minimum(plans):
    """All minimum block covers for the residual failures, deterministic tie order."""
    if not plans:
        return [()]
    union = set.union(*plans.values())
    if not union:
        return [()]
    labels = sorted(plans)
    for k in range(1, len(labels)+1):
        good = [idx for idx in combinations(labels, k) if set.union(*(plans[i] for i in idx)) == union]
        if good:
            return good
    raise ValueError("Uncovered screen reversals")


def covers(rows):
    by_device = defaultdict(lambda: defaultdict(set))
    for q in rows:
        if not q["passed"]:
            by_device[q["device"]][q["scenario"]].add(q["variant"])
    for d in sorted(by_device):
        pools = by_device[d]
        solutions = minimum(pools)
        if tuple(sorted(set(PLAN[d]))) not in solutions:
            raise ValueError("Historical checks do not use a minimal cover")
        for s in sorted(pools):
            hits = sum(s in c for c in solutions)
            yield dict(device=d, scenario=s, covered="|".join(sorted(pools[s])), covers=hits,
                       solutions=len(solutions), size=len(solutions[0]), required=int(hits == len(solutions)),
                       scheduled=int(s in PLAN[d]))


def stress(slacks, transfers):
    bounds = {}
    for r in slacks:
        i = r["device"], r["variant"]
        bounds[i] = min(bounds.get(i, math.inf), r["slack"])
    for q in transfers:
        i = q["device"], q["variant"]
        if int(bounds.get(i, -math.inf) >= 0.) != q["recheck_ok"]:
            raise ArithmeticError("Inconsistent robust margin")
    projections = sorted({*WIDTHS, *(abs(x) for x in bounds.values())})
    for a, eta in product(ARMS, projections):
        v = [m for (d, k), m in bounds.items() if k.startswith(a+"_")]
        yield dict(arm=a, eta=eta, eligible=len(v), guaranteed=sum(x >= eta for x in v),
                   possible=sum(x >= -eta for x in v))


def endpoint(d, metric, raw, signed):
    """Perturb the dimensionless equivalent error and invert the chord if needed."""
    y = max(0., equivalent(d, metric, raw)+signed)
    if metric == "F" and d.endswith("rot"):
        return 2.*math.degrees(math.asin(min(1., .5*y)))
    return y


def absolute(pairs, transfers):
    """Recompute the incumbent envelope too. Half the width on each absolute response."""
    def valid(row, eta):
        d, v = row["device"], row["variant"]
        for k in ("L", "F"):
            a, b = [], []
            for m, s in LAYERS["recheck"]:
                u = velocity(s)
                shift = .5*eta/u if (m, s) in unseen else 0.
                x = endpoint(d, k, pairs[d, v, m, s][k], shift)
                h = endpoint(d, k, pairs[d, "inc", m, s][k], -shift)
                delta = u*(equivalent(d, k, x)-equivalent(d, k, h))
                if delta > LIMIT:
                    return False
                a.append(x)
                b.append(h)
            if max(a) > (1.+TOL)*max(b):
                return False
        return True

    unseen = set(UNKNOWN)
    for arm, eta in product(ARMS, WIDTHS):
        group = [q for q in transfers if q["audit19_ok"] and q["arm"] == arm]
        lower, upper = [sum(valid(q, x) for q in group) for x in (eta, -eta)]
        if eta == 0 and not lower == upper == sum(q["recheck_ok"] for q in group):
            raise ArithmeticError("Absolute perturbation did not reproduce the baseline")
        yield dict(arm=arm, eta=eta, per_response=eta/2., eligible=len(group),
                   guaranteed=lower, possible=upper)


def matched_checks(pairs, transfers):
    bank = {}
    for q in read(DATA/"reserve_zero_direct.csv"):
        k = index(q)
        if k in bank or q["key"] != pairs[k]["key"] or pairs[k]["method"] != "prediction":
            raise ValueError("Unexpected diagnostic record")
        bank[k] = q
    if len(bank) != 44:
        raise ValueError("Incomplete diagnostic archive")
    for r in transfers:
        d, v, t = r["device"], r["variant"], r["slot"]
        if d not in PLAN:
            continue
        s = PLAN[d][SLOTS.index(t)]
        for m in MESHES:
            candidate = response(d, bank[d, v, m, s])
            reference = response(d, bank[d, "inc", m, s])
            pred = pairs[d, v, m, s]
            for j, metric in enumerate(("L", "F")):
                x = velocity(s)*(equivalent(d, metric, candidate[j])-equivalent(d, metric, reference[j]))
                est = pred["D"+metric]
                yield dict(device=d, arm=r["arm"], slot=t, variant=v, scenario=s, mesh=m,
                           metric=metric, key=r["key"], predicted=est, actual=x, error=x-est,
                           predicted_pass=int(est <= LIMIT), direct_pass=int(x <= LIMIT),
                           audit19_ok=r["audit19_ok"], recheck_ok=r["recheck_ok"])


def classify(transfers, checks):
    """A measured violation suffices for rejection. Lack of one never proves acceptance."""
    for r in transfers:
        d, v = r["device"], r["variant"]
        matched = [x for x in checks if x["device"] == d and x["variant"] == v]
        if matched:
            peak = max(matched, key=lambda x: x["actual"])
            sample = peak["actual"]
            fail = int(sample > LIMIT)
        else:
            sample, fail = "", 0
        reversal = r["audit19_ok"] and not r["recheck_ok"]
        if reversal and (not matched or min(x["predicted_pass"] for x in matched)):
            raise ValueError("Missing direct falsification")
        yield dict(device=d, arm=r["arm"], slot=r["slot"], variant=v, key=r["key"], reversal=int(reversal),
                   matched=int(bool(matched)), state=matched[0]["scenario"] if matched else "",
                   max_direct=sample, direct_fail=fail, direct_eliminated=int(not r["audit19_ok"] or fail),
                   confirmed=int(reversal and fail), unresolved=int(reversal and not fail))


def retest(pairs, original):
    """Additional plus2 trial checks, kept separate because they followed unblinding."""
    direct = read(DATA/"reserve_zero_plus_direct.csv")
    refs = {index(q): response(q["device"], q) for q in read(DATA/"reserve_zero_direct.csv")
            if q["variant"] == "inc"}
    required = {("comp_cloak", a+"_trial", m, "plus2") for a, m in product(ARMS, MESHES)}
    tested = defaultdict(list)
    for q in direct:
        d, v, m, s = index(q)
        required.remove((d, v, m, s))
        pred = pairs[d, v, m, s]
        if pred["method"] != "prediction" or q["key"] != pred["key"]:
            raise ValueError("Unexpected supplementary channel")
        ref, trial = refs[d, "inc", m, s], response(d, q)
        for j, k in enumerate(("L", "F")):
            point = velocity(s)*(trial[j]-ref[j])  # Complex cloak, identity map on both metrics.
            if max(abs(point-float(q["actual_"+k])),
                   abs(pred["D"+k]-float(q["predicted_"+k]))) > 1.e-10:
                raise ArithmeticError("Supplementary comparison differs")
            tested[d, v].append(point)
    if required:
        raise ValueError("Incomplete supplementary panel")
    for q in original:
        x = tested.get((q["device"], q["variant"]), [])
        exceed = int(any(y > LIMIT for y in x))
        fail = int(q["direct_fail"] or exceed)
        yield dict(device=q["device"], variant=q["variant"], arm=q["arm"], slot=q["slot"], key=q["key"],
                   reversal=q["reversal"], primary=q["max_direct"], posthoc=max(x, default=""),
                   confirmed_primary=q["confirmed"], confirmed_any=int(q["reversal"] and fail),
                   unresolved=int(q["reversal"] and not fail), eliminated_any=int(q["direct_eliminated"] or fail))


def summaries():
    pairs, profiles = inputs()
    nominated = {(q["device"], q["arm"], q["slot"]): q for q in records("search") if q["slot"]}
    if len(nominated) != len(KEYS) or len({q["key"] for q in nominated.values()}) != len(KEYS):
        raise ValueError("Changed nomination bank")
    transfers = [transfer_row(*idx, nominated[idx], profiles, pairs) for idx in KEYS]
    ranks = list(rerank(nominated))
    slacks = list(slack_table(transfers, profiles, pairs))
    return pairs, dict(transfer=transfers, rank=ranks, effects=list(path_effects(ranks)),
                       allocation=list(shares(transfers)), margins=slacks, cover=list(covers(slacks)),
                       stress=list(stress(slacks, transfers)), absolute=list(absolute(pairs, transfers)))


def tables():
    pairs, out = summaries()
    out["checks"] = list(matched_checks(pairs, out["transfer"]))
    out["falsification"] = list(classify(out["transfer"], out["checks"]))
    out["retest"] = list(retest(pairs, out["falsification"]))
    return out


if __name__ == "__main__":
    for name, rows in tables().items():
        write_table(DATA/f"reserve_zero_{name}.csv", rows)
        print(name, len(rows))
