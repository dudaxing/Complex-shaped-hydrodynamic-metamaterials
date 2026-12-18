"""Paired comparisons with a common candidate set, plus a separate finalist analysis."""
import csv
import json

import numpy as np

from .limit_work import DATA


def records(name):
    with (DATA/f"tangent_{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def average(rows, *names):
    return {k: float(np.mean([float(r[k]) for r in rows])) for k in names}


def comparison(x, y):
    dev = sorted({k.rsplit("_", 1)[0] for k in x})
    d = {k: float(x[k])-float(y[k]) for k in x}
    v = np.array(list(d.values()))
    omit = {device: float(np.mean([z for k, z in d.items() if not k.startswith(device+"_")]))
            for device in dev}
    return dict(delta=d, win=int(sum(v < -1.e-12)), loss=int(sum(v > 1.e-12)),
                mean=float(v.mean()), median=float(np.median(v)), omit=omit)


def summary():
    archive = json.loads((DATA/"tangent_results.json").read_text(encoding="utf8"))["cases"]
    dec = records("decisions")
    work, pred, gen = records("work"), records("prediction"), records("generation")
    for name, c in archive.items():
        scores = {(int(m), q["i"]): q["L"] for m, rows in c["metrics"].items() for q in rows}
        pool = c["external"]
        grids = (20, 25, 30, 35, 40)
        base = {m: min(scores[m, i] for i in pool) for m in grids}
        for r in dec:
            if r["arm"] != name:
                continue
            gap = [scores[m, int(r["selected"])]-base[m] for m in grids]
            r.update(finalist_R5=max(gap), finalist_external=max(gap[-2:]))
    names = list(dict.fromkeys((r["stage"], r["policy"]) for r in dec))
    methods, paired = {}, {}
    scores = {k: {} for k in ("R", "excess", "floor", "selection", "mean", "L35", "L40", "finalist_R5")}
    for stage, policy in names:
        tag = stage+"_"+policy

        def take(rows):
            return [r for r in rows if (r["stage"], r["policy"]) == (stage, policy)]

        selected = take(dec)
        assert len(selected) == 12
        step = methods[tag] = average(selected, "R", "R4", "excess", "floor", "selection", "pair_floor",
            "pair_cost", "mean", "worst", "proxy", "L20", "L25", "L30", "L35", "L40",
            "finalist_R5", "finalist_external")
        for k in ("optimal", "resolved", "correct"):
            step[k] = sum(int(r[k]) for r in selected)
        step["flips"] = sum(r["unlifted"] != r["selected"] for r in selected)
        step["unlifted_correct"] = sum((int(r["unlifted"]) != 0) == (float(r["margin"]) <= 0)
                                       for r in selected)
        step["prediction"] = average([r for r in take(pred) if r["mesh"] != "proxy"],
                                     "field", "before", "MAE", "pairs")
        step["work"] = average(take(work), "port_blocks", "lift_blocks", "darcy",
                               "search_sec", "mac_proxy_sec", "lift_proxy_sec",
                               "port_proxy_sec", "total_proxy_sec")
        for k in scores:
            scores[k][tag] = {r["arm"]: float(r[k]) for r in selected}
    for test, baseline in (("mixed_active", "early_active"), ("mixed_active", "plain_active"),
                           ("mixed_active", "split_active"), ("mixed_active", "integral_active"),
                           ("mixed_active", "mixed_flat"), ("mixed_active", "mixed_secant"),
                           ("mixed_active", "early_flat"), ("mixed_active", "plain_flat")):
        paired[test+"-vs-"+baseline] = {k: comparison(m[test], m[baseline]) for k, m in scores.items()}
    generation = {}
    for model in ("shared", "integral", "all_R6"):
        rows = [r for r in gen if r["model"] == model and r["mesh"] != "proxy"]
        stage = generation[model] = average(rows, "field", "MAE", "pairs", "projection")
        for mesh in ("25", "30"):
            for k in ("mixed_mac", "mixed_r6"):
                def total(m):
                    return sum(float(r[k]) for r in gen if r["model"] == m and r["mesh"] == mesh)
                stage[mesh+"_"+k] = 1.-total(model)/total("shared")
    return dict(layouts=sum(len(c["keys"]) for c in archive.values()),
                finalists=sum(len(c["external"]) for c in archive.values()),
                generation=generation, methods=methods, paired=paired, scores=scores)


if __name__ == "__main__":
    data = summary()
    (DATA/"tangent_summary.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(data["layouts"], data["finalists"])
    for k, row in data["methods"].items():
        print(k, *(round(row[m], 7) for m in ("R", "excess", "finalist_R5", "L35", "L40")))
