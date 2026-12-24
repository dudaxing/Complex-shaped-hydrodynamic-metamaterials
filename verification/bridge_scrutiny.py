"""Check the spatial failure hypothesis without changing frozen predictions or appointments."""
import json
from .bridge_analysis import (DATA, ORDER, MESHES, VARIANTS, STAGES, METRICS, EPS, TOL, check, increment,
                              gather, evaluate, adjudicate, records, write_table, harmonize, evidence)
from .bridge_outside import STATE

AUDIT = dict(train=STAGES["train"], supported=STAGES["supported"], expanded=STAGES["expanded"],
             audit19=STAGES["expanded"]+tuple((m, STATE) for m in MESHES), recheck=STAGES["panel"])


def revise(dest=DATA):
    base = gather(dest)[1]
    data = dict(base)
    residuals = []
    changed = set()
    for q in records("outside", dest):
        d, v, m, s = index = q["device"], q["variant"], int(q["mesh"]), q["scenario"]
        r = base[index]
        if r["method"] != "prediction" or s != STATE or index in changed or q["key"] != r["key"]:
            raise ValueError("Wrong spatial test")
        changed.add(index)
        data[index] = dict(r, method="MAC", b=float(q["b"]), **{k: float(q[k]) for k in METRICS})
        check(d, data[index])
    if changed != {(d, v, m, STATE) for d in ORDER for v in VARIANTS for m in MESHES}:
        raise ArithmeticError("Incomplete spatial test")
    for index in sorted(changed):
        d, v, m, s = index
        k = d, "inc", m, s
        for j, name in enumerate(("L", "F")):
            x, y = [increment(d, m, s, a[index], a[k])[j] for a in (base, data)]
            residuals.append(dict(device=d, variant=v, mesh=m, metric=name, key=data[index]["key"],
                                  predicted=base[index][name], actual=data[index][name],
                                  error=abs(base[index][name]-data[index][name]), est_delta=x, delta=y,
                                  err_delta=abs(x-y), est_pass=int(x <= EPS+10*TOL), passed=int(y <= EPS+10*TOL)))
    scores = {}
    results = dict(profiles=[], outcomes=[], sensitivity=[])
    for d in ORDER:
        for v in VARIANTS:
            for q in evaluate(d, v, base, data, AUDIT):
                scores[d, v, q["stage"]] = q
        adjudicate(d, scores, results, ("audit19", "recheck"))
    old = {(r["device"], r["arm"], r["stage"]): r for r in records("outcomes", dest)}
    for q in results["outcomes"]:
        prev = old[q["device"], q["arm"], "expanded" if q["stage"] == "audit19" else "panel"]
        selected = scores[q["device"], prev["variant"], q["stage"]]
        q.update(original=prev["variant"], original_ok=selected["feasible"],
                 original_key=prev["key"], same=int(q["key"] == prev["key"]))
    return dict(errors=residuals, **results)


if __name__ == "__main__":
    for k, rows in revise().items():
        write_table(DATA/f"bridge_outside_{k}.csv", harmonize(rows))
    (DATA/"bridge_evidence.json").write_text(json.dumps(evidence(), indent=2)+"\n", encoding="utf8")
