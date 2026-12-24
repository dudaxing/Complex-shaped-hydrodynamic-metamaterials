"""Reconcile new MAC, R6 and historical panels and apply nested pointwise selection."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .coop_model import (ORDER, ARMS, STARTS, SLOTS, DATA, CASES, MESHES, DIMS, TOL,
                         constants, grade, frozen, load, read, values, risks, report, objective)
from .coop_select import fronts, pick, geometry_id
from .floor_analysis import panel as reference, ALL, SETS, pct
from .balance_model import STATES, write_table, function
from .balance_archive import harmonize
from .fab_archive import write_npz
from .guard_error import compare
from .joint_select import EXTRA

BASE = "7bcc3c1bd9308da94985325daf17c6ffdf35cf5b"
STAGES = dict(train=STATES, supported=SETS["fourteen"], panel=ALL)
SOURCES = tuple(a+"_"+t for a in ARMS for t in SLOTS)


def records(k, dest=DATA):
    return read(dest/f"coop_{k}.csv")


def gather(dest=DATA, devices=ORDER):
    ref = reference()
    data = {i: r for i, r in ref.items() if i[0] in devices and i[1] in STARTS}
    for q in records("panel", dest):
        d, v, m, s = q["device"], q["variant"], int(q["mesh"]), q["scenario"]
        if (d, v, m, s) in data or v not in SOURCES:
            raise ValueError("Unexpected paired layout")
        for k in ("E", "J", "L", "F", "angle_deg", "dP_Pa", "gain", "clearance_um", "width_um"):
            q[k] = float(q[k])
        x = ref[d, "full", m, s]
        if (any(q[k] != x[k] for k in ("geometry", "method", "height_um", "group", "gap_um"))
                or not abs(q["L"]-np.hypot(q["E"], q["J"])) < 1.e-10
                or not abs(q["F"]-function(d, q["E"], q["angle_deg"], q["gain"])) < 1.e-10):
            raise ValueError("Unmatched scoring")
        data[d, v, m, s] = q
    if set(data) != {(d, v, m, s) for d in devices for v in (*STARTS, *SOURCES) for m in MESHES for s in ALL}:
        raise ValueError("Incomplete panel")
    return data


def evaluate(d, a, tag, direct, data, layers=STAGES):
    name = tag if tag in STARTS else a+"_"+tag
    q = lambda m, s: data[d, name, m, s]
    samples = [direct[d, a, tag, m, s] for m, s in CASES]
    stats = risks(d, *values(d, samples))
    terms, hard, _, rho = stats
    rows = []
    for stage, subset in layers.items():
        cases = [(m, s) for m in MESHES for s in subset]
        fields = [q(*i) for i in cases]
        baseline = [data[d, "full", *i] for i in cases]
        if any(r["key"] != samples[0]["key"] for r in fields):
            raise ValueError("Layout drift")
        def vector(records, k):
            return np.array([float(r[k]) for r in records])
        L, F = (vector(fields, k) for k in ("L", "F"))
        l0, f0 = (vector(baseline, k) for k in ("L", "F"))
        if min(l0.min(), f0.min()) <= 1.e-12:
            raise ValueError("Near-zero paired denominator")
        N, _, S, X, *_ = terms
        P, A, Z = (L/l0).max(), (L/l0).mean(), (F/f0).max()
        Q = (F.reshape(2, -1).max(axis=1)/f0.reshape(2, -1).max(axis=1)).max()
        # Preserve every previously enforced functional envelope.
        hard = max(hard, Q)
        metrics = (N, L.max(), S, X, P, A, Q)
        if stage == "train":
            np.testing.assert_allclose(metrics, terms, atol=1.e-10, rtol=0.)
        row = report(d, "coop", (metrics, hard, Z, rho))
        row.update(device=d, arm=a, tag=tag, stage=stage, name=name, key=fields[0]["key"],
                   relaxed=objective(d, metrics, True), maxF=F.max(), maxP=max(x["dP_Pa"] for x in fields),
                   grid=max(abs(q(30, s)["L"]-q(40, s)["L"]) for s in subset),
                   betterL=int((L < l0*(1-TOL)).sum()), worseL=int((L > l0*(1+TOL)).sum()),
                   betterF=int((F < f0*(1-TOL)).sum()), worseF=int((F > f0*(1+TOL)).sum()),
                   max_dL=max(L-l0), max_dF=max(F-f0))
        for k, v in (("W", L), ("F", F), ("P", L/l0), ("Z", F/f0)):
            pair = cases[v.argmax()]
            row[k+"_case"] = "M%d/%s" % pair
            row[k+"_method"] = q(*pair)["method"]
        for m in MESHES:
            for prefix, s in zip(("N", "D", "U", "X"), (STATES[j] for j in (0, 1, 4, 5)), strict=True):
                for k in ("E", "J", "L", "F", "gain", "angle_deg"):
                    row[prefix+"_"+k+str(m)] = q(m, s)[k]
            row["worst_L"+str(m)] = max(q(m, s)["L"] for s in subset)
            row["worst_F"+str(m)] = max(q(m, s)["F"] for s in subset)
        rows.append(row)
    return rows


def policy(pool, mode="standard", slack=0.):
    # Drop only the indicated term(s) on exactly the same candidate pool.
    eligible = [r for r in pool if r["hard"] <= 1+TOL and
                (mode in ("nogate", "peak") or r["P"] <= 1+slack+TOL) and
                (mode != "strict" or r["Z"] <= 1+TOL)]
    score = "relaxed" if mode in ("noscore", "peak") else "score"
    dims = tuple(k for k in DIMS if score == "score" or k not in ("A", "P"))
    return min(eligible, key=lambda r: (r[score], *(r[k] for k in dims)), default=None)


def adjudicate(d, a, direct, data, pilot, layers=STAGES):
    allrows = [q for tag in (*STARTS, *SLOTS) for q in evaluate(d, a, tag, direct, data, layers)]
    decisions = []
    for stage in layers:
        rows = [r for r in allrows if r["stage"] == stage]
        fronts(rows)
        selected = policy(rows)
        if not selected["front"] or pick(rows) != selected:
            raise AssertionError("Dominated choice")
        for r in rows:
            r["chosen"] = int(r is selected)
            r["dual"] = int(r is policy(rows, "strict"))
            if stage == "train":
                old = pilot[d, a, r["tag"]]
                if int(old["chosen"]) != r["chosen"] or any(
                        abs(float(old[k])-r[k]) > 1.e-9 for k in (*DIMS, "gate", "Z", "score")):
                    raise ValueError("Training decision changed")
        base = rows[0]
        new = [q for q in rows if q["tag"] in SLOTS]
        for mode in ("standard", "strict", "peak", "nogate", "noscore"):
            winner = policy(rows, mode)
            first = policy(rows[:-1], mode)
            best = policy(new, mode)
            decisions.append(dict(device=d, arm=a, stage=stage, mode=mode, tag=winner["tag"], key=winner["key"],
                                  name=winner["name"], only_first=first["tag"], fresh=int(winner in new),
                                  new_pass=sum(r["feasible"] for r in new), new_strict=sum(r["strict"] for r in new),
                                  chosen_new=best["tag"] if best else "",
                                  **{k: winner[k] for k in (*DIMS, "Z", "rho", "score", "maxF", "maxP", "grid",
                                                             "feasible", "strict", "betterL", "betterF", "worseL",
                                                             "worseF", "max_dL", "max_dF", "P_case", "W_case")},
                                  **{"pct_"+k: pct(winner[k], base[k]) for k in (*DIMS, "maxF", "maxP", "score")}))
    return allrows, decisions

def pool_sensitivity(d, screens, layers=STAGES):
    rows, levels = [], []
    for stage in layers:
        items = {}
        for r in screens:
            if r["device"] != d or r["stage"] != stage:
                continue
            if r["key"] in items:
                x = items[r["key"]]
                if max(abs(x[k]-r[k]) for k in (*DIMS, "Z")) > 1.e-8:
                    raise ArithmeticError("Inconsistent repeated result")
                if r["tag"] in SLOTS:
                    x["name"] += "/"+r["name"]
            else:
                items[r["key"]] = {k: r[k] for k in ("device", "stage", "key", "name", *DIMS, "Z", "maxF",
                                                     "score", "hard", "strict", "feasible", "P_case", "W_case")}
        group = list(items.values())
        fronts(group)
        rows.extend(group)
        for arm in (*ARMS, "union"):
            points = group if arm == "union" else [r for r in screens if r["arm"] == arm and r["stage"] == stage]
            pts = [r for r in points if r["hard"] <= 1+TOL]
            for eps in sorted({0., .0005, .001, .0025, .005, .01, .02, *(max(0., r["P"]-1) for r in pts)}):
                ok = [r for r in pts if r["P"] <= 1+eps+TOL]
                for k in ("W", "N", "S", "score"):
                    q = min(ok, key=lambda x: (x[k], x["score"]))
                    levels.append(dict(device=d, arm=arm, stage=stage, epsilon=eps, criterion=k, count=len(ok),
                                       **{n: q[n] for n in ("name", *DIMS, "Z", "score", "hard")}))
    return rows, levels


def pairs_and_transfer(data, devices):
    pairs, transfer = [], []
    for d in devices:
        for v in SOURCES:
            q = [(m, s, data[d, v, m, s], data[d, "full", m, s]) for m in MESHES for s in ALL]
            for m, s, r, ref in q:
                arm, tag = v.split("_")
                row = dict(device=d, arm=arm, tag=tag, key=r["key"], mesh=m, scenario=s, method=r["method"])
                pairs.append(dict(**row, **{"ref_"+k: ref[k] for k in ("L", "F")},
                                  **{k: r[k] for k in ("L", "F")},
                                  **{"pct_"+k: pct(r[k], ref[k]) for k in ("L", "F")}))
                if s not in EXTRA:
                    continue
                def predict(x):
                    return float(x["estimate_L"]), function(d, *[float(x["estimate_"+k]) for k in
                                                                  ("E", "angle_deg", "gain")])
                for k, estimate, reference_hat in zip(("L", "F"), predict(r), predict(ref), strict=True):
                    delta = r[k]-ref[k]
                    diff = estimate-reference_hat
                    transfer.append(dict(**row, metric=k, actual=r[k], predicted=estimate, observed_change=delta,
                                         paired_change=diff, absolute_error=abs(estimate-r[k]),
                                         paired_error=abs(delta-diff), actual_pass=int(r[k] <= ref[k]*(1+TOL)),
                                         paired_pass=int(estimate <= reference_hat*(1+TOL)),
                                         raw_pass=int(estimate <= ref[k]*(1+TOL))))
    return pairs, transfer


def stability(data, devices):
    """Distance to the first paired sign reversal on the 43 prediction-only states."""
    for d in devices:
        for v in (*STARTS, *SOURCES):
            for m in MESHES:
                q = lambda s: data[d, v, m, s]
                base = lambda s: data[d, "full", m, s]
                for k in ("L", "F"):
                    def predict(row):
                        if k == "L":
                            return float(row["estimate_L"])
                        return function(d, *[float(row["estimate_"+u]) for u in ("E", "angle_deg", "gain")])
                    def delta(s):
                        return q(s)[k]-base(s)[k]
                    def predicted(s):
                        return predict(q(s))-predict(base(s))
                    budget = max(abs(delta(s)-predicted(s)) for s in EXTRA)
                    unknown = [s for s in ALL if q(s)["method"] == "prediction"]
                    if len(unknown) != 43 or max(abs(delta(s)-predicted(s)) for s in unknown) > 1.e-9:
                        raise ValueError("Changed paired prediction")
                    worst = max(unknown, key=delta)
                    yield dict(device=d, variant=v, mesh=m, metric=k, worst=worst,
                               reserve=-delta(worst), empirical=budget,
                               stable=int(delta(worst)+budget <= 0.),
                               ratio=-delta(worst)/budget if budget else "")


def gaps(d, screens):
    if d != "comp_conc":
        return []
    from .coop_model import old
    p = old.history(d, "local")
    j = old.history(d, "joint")
    out = []
    for r in screens:
        if r["stage"] != "panel":
            continue
        terms = []
        for m, i in zip(MESHES, (1, 7), strict=True):
            y, f = float(p[i]["F"]), float(j[i]["F"])
            s = r["D_F"+str(m)]
            terms.append((y-s)/(y-f))
        out.append({k: r[k] for k in ("device", "arm", "tag", "name", "key", "P", "Q", "Z", "hard",
                                      "feasible", "strict", "chosen", "D_F30", "D_F40", "U_E30", "U_E40")} |
                   dict(recovery=min(terms), recovery30=terms[0], recovery40=terms[1]))
    return out


def usage(d, a, factors, mac, search, replay):
    def group(table):
        return [q for q in table if q["device"] == d and q["arm"] == a]
    r6, calls, pool = map(group, (factors, mac, search))
    play = [q for q in replay if q["device"] == d and q["arm"].startswith(a+"_")]
    if [len(r) for r in (r6, calls, pool, play)] != [264, 20, 40, 176]:
        raise ValueError("Unmatched study budget")
    return dict(device=d, arm=a, records=len(pool), distinct=len({r["key"] for r in pool}), R6=len(r6),
                adjoint=4*12*7*2, MAC=len(calls), replay=len(play), peak_mib=max(float(q["peak_mib"]) for q in calls),
                search_s=sum(float(q["seconds"]) for q in pool), R6_s=sum(float(q["seconds"]) for q in r6),
                MAC_s=sum(float(q["seconds"]) for q in calls), max_R6=max(float(q["residual"]) for q in r6),
                max_MAC=max(float(q["residual_"+k]) for q in calls for k in "xy"),
                median_R6=np.median([float(q["seconds"]) for q in r6]), **{
                    "median_MAC"+m: np.median([float(q["seconds"]) for q in calls if q["mesh"] == m])
                    for m in ("30", "40")})

def errors(dest, search, shots, front):
    out, proposals = [], []
    with np.load(dest/"coop_observations.npz", allow_pickle=False) as file:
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
                pred = grade(d, "coop", z, goal)
                meta = dict(device=d, arm=a, tag=t, key=q["key"], label=label, method=mode)
                proposals.append(dict(**meta, predicted=pred["feasible"], actual=true["feasible"],
                                      **{"pred_"+k: pred[k] for k in (*DIMS, "gate", "score")},
                                      **{k: true[k] for k in (*DIMS, "gate", "score")}))
                for v, (m, s) in zip(z, ((m, s) for m in MESHES for s in STATES), strict=True):
                    actual = shots[d, a, t, m, s]
                    out.append(dict(**meta, mesh=m, scenario=s, **compare(d, v, goal, actual)))
    return out, proposals


def generate(dest=DATA, devices=ORDER):
    data = gather(dest, devices)
    logs, front, search, mac, factors, replay = (records(k, dest) for k in
                                                ("direct", "front", "search", "mac", "factors", "replay"))
    pilot = {(q["device"], q["arm"], q["tag"]): q for q in front}
    shots = {(q["device"], q["arm"], q["tag"], int(q["mesh"]), q["scenario"]): q for q in logs}
    if len(shots) != 180*len(devices) or len(logs) != len(shots) or len(front) != len(pilot):
        raise ValueError("Incomplete MAC observations")
    allrows, outcomes, union, paths, timing, progress = [], [], [], [], [], []
    for d in devices:
        pool = []
        for a in ARMS:
            scores, decisions = adjudicate(d, a, shots, data, pilot)
            pool.extend(scores)
            outcomes.extend(decisions)
            timing.append(usage(d, a, factors, mac, search, replay))
        allrows.extend(pool)
        items, series = pool_sensitivity(d, pool)
        union.extend(items)
        paths.extend(series)
        progress.extend(gaps(d, pool))
    paired, transfer = pairs_and_transfer(data, devices)
    err, proposals = errors(dest, search, shots, front)
    return dict(screen=allrows, outcomes=outcomes, union=union, paths=paths, cost=timing, recovery=progress,
                pairs=paired, transfer=transfer, errors=err, proposals=proposals,
                stability=list(stability(data, devices)))


def release(outcomes, dest=DATA):
    proposals = load(dest/"coop_shortlist.npz")
    for label, stage, mode in (("accepted", "panel", "standard"), ("strict", "panel", "strict"),
                               ("verified", "supported", "standard")):
        layouts = {}
        for r in outcomes:
            if r["stage"] != stage or r["mode"] != mode:
                continue
            d, a, t = r["device"], r["arm"], r["tag"]
            pair = proposals[d, r["name"]] if t in SLOTS else frozen()[d, t]
            if geometry_id(*pair) != r["key"]:
                raise ValueError("Mismatched released layout")
            layouts[d, a] = pair
        write_npz(dest/f"coop_{label}.npz", layouts)


def evidence(dest=DATA):
    def digest(p):
        b = p.read_bytes()
        if p.suffix in (".py", ".json"):
            b = b.replace(b"\r\n", b"\n")
        return hashlib.sha256(b).hexdigest()
    data = sorted(p for glob in ("coop_*", "floor_*", "balance_*", "guard_*", "joint_*", "fab_*")
                  for p in dest.glob(glob) if p.suffix in (".csv", ".npz"))
    return dict(base=BASE, data={p.name: digest(p) for p in data}, code={
        p.name: digest(p) for p in sorted(Path(__file__).parent.glob("coop_*.py"))})


if __name__ == "__main__":
    from .coop_derivative import differences, estimates
    tables = generate()
    tables.update(virtual_fd=differences(), virtual_prediction=estimates())
    for k, rows in tables.items():
        write_table(DATA/f"coop_{k}.csv", harmonize(rows))
    release(tables["outcomes"])
    (DATA/"coop_evidence.json").write_text(json.dumps(evidence(), indent=2)+"\n", encoding="utf8")
