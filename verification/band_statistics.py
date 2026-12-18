"""Compare the frozen designs. No geometry selection or optimizer calls here."""
import csv
from itertools import product

import numpy as np

from .band_study import predict
from .collect_band import old_metrics, read
from .collect_ports import assess
from .neighbor_fields import DATA, DEVICES, norms
from .neighbor_mfdco import field_error
from .port_search import label
from .study_lattice_mfdco import dump

RULES = ("center", "band", "conserve")
STEMS = dict(center="port_mfdco", band="band_mfdco", conserve="band_extra")
GRIDS = (20, 25, 30)
METRICS = ("E", "J", "L", "cv", "polar_iso_gain", "polar_rot_deg", "Ep_worst_mPa",
           "alpha_worst_deg", "ndof", "res")
METHODS = ("field", "raw6", "port6")


def mean_table(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def prediction(stem, cases):
    """Full candidate panel versus the subset actually tried by the six-mode rule."""
    panel, trial = {k: [] for k in METHODS}, {k: [] for k in METHODS}
    extra = stem == "band_extra"
    audits = read("band_extra_audit")["cases"] if extra else None
    src = "band_extra_audit" if extra else stem+"_fields"
    with np.load(DATA/(stem+"_fields.npz")) as a, np.load(DATA/(src+".npz")) as full:
        for name, c in cases.items():
            v = audits[name] if extra else c["validation"]
            j = c["decision"]["proposal"]["port6"]
            goal = a[name+"_goal"]
            h = full[name+"_H"]
            if extra:
                assert v["keys"] == [row["key"] for row in c["search"]["rows"]]
                assert v["sha256"] == c["decision"]["sha256"]
                np.testing.assert_allclose(h[0], a[name+"_anchor"], atol=1.e-12)
                np.testing.assert_allclose(h[j], a[name+"_trial"], atol=1.e-12)
            loss = np.array([r["L"] for r in v["M20"]])
            np.testing.assert_allclose(loss, [norms(f, goal)["L"] for f in h], atol=1.e-12)
            for method, values in predict(a[name+"_D"], a[name+"_Z6"], h[0]).items():
                trial[method].append(field_error(values[j], h[j], goal))
                ix = 1+int(np.argmin([norms(f, goal)["L"] for f in values[1:]]))
                audit = assess(values, h, goal, loss, ix)
                if method == "port6":
                    previous = v["evaluation"] if extra else c["evaluation"]
                    assert previous["port6"]["accepted"] == audit["accepted"]
                    assert j == ix
                panel[method].append(dict(**audit["mean"], pair_accuracy=audit["pair_accuracy"],
                                           top1=audit["top1"], regret=audit["regret"]))
    return dict(panel={k: mean_table(t) for k, t in panel.items()},
                trial={k: mean_table(t) for k, t in trial.items()})


def budget(cases, original):
    data = []
    for c in cases.values():
        d, v, s = c["decision"], c["validation"], c["search"]
        j = d["proposal"]["port6"]
        flag = "6" if original else ""
        ops = [d["background"+flag], *d["diagnostics"+flag]]
        runs = s["runs"]
        n = sum(len(r["trace"]) for r in runs)
        invalid = sum(x is None for r in runs for x in r["trace"])
        unique = sum(r["solves"] for r in runs)
        assert unique == s["unique"]
        trial = (v["seconds"][str(j)] if original else
                 v["seconds20"][str(j)] if "seconds20" in v else v["trial_sec"])
        interface = sum(r["sec"] for r in ops)
        total = s["timing"]["search"]+interface+trial
        if not original:
            np.testing.assert_allclose(total, c["pipeline_sec"])
        data.append(dict(attempts=n, invalid=invalid, duplicate=n-invalid-unique,
                         unique=unique, anchor_sec=s["timing"]["anchor"], trial_sec=trial,
                         search_sec=s["timing"]["search"], interface_sec=interface, total_sec=total,
                         local_updates=sum(r["cache_misses"] for r in ops),
                         max_r6_res=max(r["rel_res"] for r in ops),
                         min_gap=min(r["clearance"]["min_gap_um"] for r in s["rows"]),
                         min_thickness=min(r["thickness"] for r in s["rows"]),
                         min_certificate=min(r["certificate"]["lower_bound"] for r in s["rows"])))
    return {k: (min if k.startswith("min") else max if k.startswith("max") else sum)(
        t[k] for t in data) for k in data[0]}


def mesh_sensitivity(rule, cases):
    """Two-load differences under grid refinement at fixed accepted geometry."""
    stem = STEMS[rule]
    old = rule == "center"
    fine = stem+("_M30" if old else "_fields")
    result = {}
    with np.load(DATA/(stem+"_fields.npz")) as a, np.load(DATA/(fine+".npz")) as h:
        for name, case in cases.items():
            v = case["validation"]
            i = v["selected"]["port6"] if old else v["selected"]
            goal = a[name+"_goal"]
            first = a[name+"_H"][i] if rule != "conserve" else a[name+("_trial" if i else "_anchor")]
            suffix = "_"+str(i) if old else ""
            middle = a[name+"_M25"+suffix]
            last = h[name+"_M30"+suffix]
            result[name] = {}
            for k, x, y in (("20-25", first, middle), ("25-30", middle, last), ("20-30", first, last)):
                errors = field_error(x, y, goal)
                bound = float(np.hypot(errors["W"], errors["C"]))
                assert errors["abs_L"] <= bound+1.e-12
                result[name][k] = dict(**errors, bound=bound)
    return dict(cases=result, mean={k: mean_table([case[k] for case in result.values()])
                                    for k in ("20-25", "25-30", "20-30")})


def selections(rule, cases):
    refined = read("port_mfdco_refinement") if rule == "center" else None
    for name, c in cases.items():
        s, v = c["search"], c["validation"]
        if rule == "center":
            i, key, metrics = old_metrics(cases, refined, name)
        else:
            i, key = v["selected"], v["key"]
            metrics = [v["M20"][i] if rule == "band" else v["M20"], v["M25"], v["M30"]]
        row = s["rows"][i]
        assert key == row["key"]
        for m, met in zip(GRIDS, metrics, strict=True):
            yield dict(device=s["device"], matched=int(s["matched"]), rule=rule, mesh=m,
                       index=i, seed=row["seed"], proposal=c["decision"]["proposal"]["port6"],
                       **{k: met[k] for k in METRICS},
                       min_gap_um=row["clearance"]["min_gap_um"], key=key)


def paired(lookup):
    """Matched minus free by rule, and the two sampling effects at fixed boundary type."""
    metrics = ("E", "J", "L", "cv", "Ep_worst_mPa")
    out = {}
    for dev in DEVICES:
        by_device = {}
        for mesh in GRIDS:
            def score(rule, b, k):
                return lookup[dev, b, rule, mesh][k]
            def effect(rule, k):
                return score(rule, 1, k)-score(rule, 0, k)
            entry = {}
            for rule in RULES:
                entry[rule] = dict(boundary={k: effect(rule, k) for k in metrics})
                if rule != "center":
                    entry[rule]["interaction"] = {k: effect(rule, k)-effect("center", k) for k in metrics}
                    for b, key in enumerate(("free", "matched")):
                        entry[rule][key] = {k: score(rule, b, k)-score("center", b, k) for k in metrics}
            by_device[mesh] = entry
        out[dev] = by_device
    return out


def columns(cases):
    checks = [c for a in cases.values() for row in a["columns"] for c in row.values()]
    return dict(groups=sum(a["columns"] for a in checks), limited=sum(a["limited"] for a in checks),
                min_factor=min(a["min_factor"] for a in checks),
                max_distance=max(a["max_distance"] for a in checks),
                **{k: dict(maximum=max(a[k]["max"] for a in checks),
                           mean_rms=float(np.mean([a[k]["rms"] for a in checks])))
                   for k in ("target", "direct", "deployed")})


def summarize():
    results, rows = {}, []
    for rule in RULES:
        stem = STEMS[rule]
        cases = read(stem+"_results")["cases"]
        records = list(selections(rule, cases))
        assert len(records) == 36
        rows.extend(records)
        averages = {}
        for m in GRIDS:
            averages[m] = {}
            for b, group in enumerate(("free", "matched", "all")):
                subset = [r for r in records if r["mesh"] == m and (b == 2 or r["matched"] == b)]
                averages[m][group] = mean_table([{k: r[k] for k in ("E", "J", "L", "cv", "Ep_worst_mPa")}
                                                 for r in subset])
        results[rule] = dict(prediction=prediction(stem, cases), budget=budget(cases, rule == "center"),
                             mesh_sensitivity=mesh_sensitivity(rule, cases), mean=averages)
        if rule == "conserve":
            results[rule]["columns"] = columns(cases)
    lookup = {(r["device"], r["matched"], r["rule"], r["mesh"]): r for r in rows}
    assert len(lookup) == len(rows) == 108
    for dev, b, rule in product(DEVICES, (0, 1), RULES):
        assert len({lookup[dev, b, rule, mesh]["key"] for mesh in GRIDS}) == 1
    with (DATA/"band_all_grids.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    dump(DATA/"band_all_stats.json", dict(results=results, differences=paired(lookup)))
    for key, item in results.items():
        print(key, [round(item["mean"][m]["all"]["L"], 6) for m in GRIDS], item["budget"])


if __name__ == "__main__":
    summarize()
