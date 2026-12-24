"""Audit the active constraints after release, retaining the original locked choices."""
import numpy as np
from .reserve_analysis import (ORDER, DATA, ARMS, STARTS, MESHES, SLOTS, VARIANTS, METRICS,
                               TOL, EPS, records, cases, criterion, report, values, scale,
                               equiv, calibration, pick, fronts, write_table, increment, check)
from .reserve_stress import ACTIVE, check_active


def evaluate(d, v, stage, evidence, parent):
    current = cases(d, "verified")+tuple((m, s) for m in MESHES for s in ACTIVE[d])
    if stage == "updated":
        current = cases(d, "panel")
    control, group = [[evidence[d, name, m, s] for m, s in current] for name in ("inc", v)]
    ref, func, _ = values(d, control)
    speed = np.array([scale(s) for m, s in current])
    L, F, b = values(d, group)
    stats = report(criterion(d, L, F, b, inherited=parent, reference=(ref, func, speed)))
    pred = np.array([q["method"] == "prediction" and v != "inc" for q in group])
    if pred.sum() != (70 if stage == "updated" and v != "inc" else 0):
        raise ArithmeticError("Support mismatch")
    l, f = calibration(d)[0]
    upper = speed*(L-ref)+l*pred, speed*(equiv(d, F)-equiv(d, func))+f*pred
    passed = stats["hard"] <= 1+TOL and max(x.max() for x in upper) <= EPS+10*TOL
    return dict(device=d, variant=v, key=group[0]["key"], stage=stage, **stats, guarded=int(passed),
                upper_L=upper[0].max(), upper_F=upper[1].max(),
                limit_L="%d_%s" % current[np.argmax(upper[0])],
                limit_F="%d_%s" % current[np.argmax(upper[1])])


def tables():
    check_active()
    def index(rows):
        return {(r["device"], r["variant"], int(r["mesh"]), r["scenario"]):
                dict(r, **{k: float(r[k]) for k in (*METRICS, "b") if r.get(k, "") != ""}) for r in rows}

    old = index(records("checked"))
    observations = index(records("stress"))
    evidence = old.copy()
    comparisons = []
    if len(observations) != 230:
        raise ValueError("Incomplete challenge")
    for i, q in observations.items():
        d, v, m, s = i
        check(d, q)
        if old[i]["method"] != "prediction" or q["key"] != old[i]["key"]:
            raise ValueError("Wrong prior or mismatched geometry")
        if s in ACTIVE[d]:
            evidence[i] = dict(q, method="MAC")
        elif s != "expand50":
            raise ValueError("Unregistered scenario")
        for j, k in enumerate(("L", "F")):
            p, a = [increment(d, m, s, table[i], table[d, "inc", m, s])[j] for table in (old, observations)]
            b = calibration(d)[0][j] if v != "inc" else 0.
            comparisons.append(dict(device=d, variant=v, mesh=m, scenario=s, key=q["key"], metric=k,
                                    kind="active" if s in ACTIVE[d] else "supplement", prediction=old[i][k],
                                    actual=q[k], est_delta=p, delta=a, reserve=b, err_delta=abs(p-a),
                                    upper=p+b, covered=int(a <= p+b+10*TOL), guarded=int(p+b <= EPS+10*TOL),
                                    passed=int(a <= EPS+10*TOL), raw=int(p <= EPS+10*TOL)))
    before = {(q["device"],q["arm"]): q for q in records("outcomes") if q["stage"] == "panel"}
    limits = {(q["device"],q["variant"]): float(q["hard"]) for q in records("profiles")
              if q["stage"] == "verified" and q["arm"] == "union"}
    profiles, results = [], []
    for d in ORDER:
        for stage in ("supported22", "updated"):
            scores = {}
            for v in VARIANTS:
                scores[v] = evaluate(d, v, stage, evidence, limits[d,v])
                limits[d,v] = scores[v]["hard"]
            for a in (*ARMS,"union"):
                pool = VARIANTS if a == "union" else (*STARTS, *(a+"_"+t for t in SLOTS))
                options = [dict(scores[v], arm=a, feasible=scores[v]["guarded"],
                                raw=scores[v]["feasible"]) for v in pool]
                fronts(options)
                x = pick(options)
                prev = before[d,a]
                fixed = scores[prev["variant"]]
                if fixed["key"] != prev["key"]:
                    raise ValueError("Previous choice changed")
                for y in options:
                    profiles.append(dict(y, chosen=int(y is x)))
                results.append(dict(x, previous=prev["variant"], retained=int(x["key"] == prev["key"]),
                                    previous_pass=fixed["guarded"], previous_score=fixed["score"],
                                    guard_count=sum(y["guarded"] for y in options),
                                    pareto_count=sum(y["front"] for y in options)))
    return dict(stress_pairs=comparisons, stress_profiles=profiles, stress_outcomes=results)


if __name__ == "__main__":
    for name, rows in tables().items():
        write_table(DATA/f"reserve_{name}.csv", rows)
        print(name, len(rows))
