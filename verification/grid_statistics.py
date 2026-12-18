"""Recompute all rankings, uncertainty checks, and grid-specific outcomes offline."""
import csv
from itertools import combinations

import numpy as np

from .collect_grid import read
from .grid_drift import CHEAP, shared
from .grid_forecast import digest
from .grid_panel import NAMES, STEM
from .grid_policy import MESHES, METHODS, box_regret, decide, losses, risk, transport
from .neighbor_fields import DATA
from .neighbor_mfdco import field_error
from .study_lattice_mfdco import dump

DECISIONS = (*METHODS, *CHEAP, "local")
SCORES = ("E", "J", "L", "cv", "Ep_worst_mPa", "polar_iso_gain", "polar_rot_deg", "res", "ndof")


def mean(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def order(values, begin=0):
    i, j = np.triu_indices(values.shape[-1]-begin, 1)
    return np.sign(values[..., i+begin]-values[..., j+begin])


def comparison(h, estimate, goal, truth):
    values = losses(estimate, goal)
    charts = {}
    for g, m in enumerate(MESHES):
        errors = [field_error(x, y, goal) for x, y in zip(estimate[g, 1:], h[g, 1:], strict=True)]
        acc = order(values[g], 1)*order(truth[g], 1)
        charts[str(m)] = dict(**mean(errors), pairs=float(np.mean((acc > 0)+.5*(acc == 0))),
                              hit=int(np.argmin(values[g, 1:]) == np.argmin(truth[g, 1:])))
    actual, pred = order(truth), order(values)
    shifts = {}
    for i, j in combinations(range(3), 2):
        real, model = actual[i]*actual[j] < 0, pred[i]*pred[j] < 0
        shifts[f"{MESHES[i]}-{MESHES[j]}"] = dict(
            total=len(real), reversals=int(real.sum()), detected=int((real & model).sum()),
            sign_correct_both=int((real & (actual[i] == pred[i]) & (actual[j] == pred[j])).sum()),
            false_alarm=int((~real & model).sum()),
            ties=int(np.sum((actual[i]*actual[j]) == 0)), predicted_ties=int(np.sum(pred[i]*pred[j] == 0)))
    return dict(metrics=charts, transitions=shifts)


def certificate(y, h, goal, pre, truth, post, chosen, proposal):
    """Empirical bounds with full labels. Never used by decide()."""
    a = np.linalg.norm(y[:, :, :-2]-h[:, :, :-2], ord=2, axis=(-2, -1))
    b = np.linalg.norm(y[:, :, -2:]-h[:, :, -2:], ord=2, axis=(-2, -1))
    epsilon = np.hypot(a, b)
    assert np.all(abs(pre-truth) <= epsilon+2.e-11)
    lo, hi = np.maximum(0., pre-epsilon), pre+epsilon
    true_risk = risk(truth, "robust")
    box = box_regret(lo, hi)
    assert np.all(true_risk <= box+2.e-11)
    # The sharper regret bound cancels a common additive loss error per grid.
    spread = float(np.ptp(pre-truth, axis=1).max())
    spread_post = float(np.ptp(post-truth, axis=1).max())
    pre_risk, post_risk = risk(pre, "robust"), risk(post, "robust")
    assert np.max(abs(pre_risk-true_risk)) <= spread+2.e-11
    assert np.max(abs(post_risk-true_risk)) <= spread_post+2.e-11
    assert np.isclose(pre_risk[[0, proposal]].min(), pre_risk.min())
    assert np.isclose(post_risk[chosen], post_risk[[0, proposal]].min())
    excess = float(true_risk[chosen]-true_risk.min())
    assert excess <= 2*(spread+spread_post)+2.e-11
    return dict(max_field=float(epsilon.max()), max_abs=float(abs(pre-truth).max()),
                spread=spread, spread_post=spread_post, bound=2*(spread+spread_post),
                box_upper=float(box[chosen]), actual=excess)


def sources(name, a, base, mac):
    z = a[name+"_Z"]
    local = np.concatenate((z[:1], a[name+"_local"]))
    h = np.stack([mac[name+"_H"], a[name+"_H25"], a[name+"_H30"]])
    h0 = base[name+"_anchor"]
    np.testing.assert_allclose(h[0, 0], h0, atol=1.e-12)
    goal = base[name+"_goal"]
    alternatives = dict(world=z, local=local)
    for k in CHEAP:
        alternatives[k] = shared(z[0], z[:, 0], k)
    forecasts = {k: transport(f, h0) for k, f in alternatives.items()}
    forecasts["carry"] = np.broadcast_to(forecasts["world"][0], z.shape)
    forecasts["raw"] = z
    return alternatives, forecasts, h, goal


def evaluate(name, rec, old, validation, raw):
    operators, estimates, h, goal = raw
    truth = losses(h, goal)
    metrics = [validation["M20"], *[[r["metrics"] for r in rec["validation"][str(m)]]
                                    for m in MESHES[1:]]]
    np.testing.assert_allclose(truth, [[x["L"] for x in batch] for batch in metrics],
                               rtol=1.e-10, atol=1.e-12)
    for mode in ("local", "world"):
        lock = rec["modes"][mode]["lock"]
        assert lock["digest"] == digest(operators[mode], h[0, 0], goal)
        np.testing.assert_allclose(lock["loss"], losses(estimates[mode], goal), atol=1.e-12)
    predictions = {k: comparison(h, f, goal, truth) for k, f in estimates.items()}
    score = risk(truth, "robust")
    oracle = int(np.argmin(score))
    diagnostics = rec["modes"]["world"]["operators"]
    pairs, trials = [], {}
    for method in DECISIONS:
        mode = method if method in (*CHEAP, "local") else "world"
        policy = method if method in METHODS else "robust"
        source = rec["drift"][mode] if method in CHEAP else rec["modes"][mode]
        entry = source["methods"][policy]
        observed = decide(operators[mode], h[0, 0], goal, policy, lambda i: h[0, i])
        for k, val in observed.items():
            np.testing.assert_allclose(val, entry[k], rtol=1.e-9, atol=2.e-11)
        i, j = entry["selected"], entry["proposal"]
        assert entry["queries"] == [[20, 0], [20, j]]
        assert entry["key"] == rec["keys"][i]
        records = diagnostics if mode != "local" else [diagnostics[0], *source["operators"]]
        count = 0
        total = 0.
        for op in records:
            if method == "legacy" and op["mesh"] != 20:
                continue
            jobs = op["diagnostics"][:2] if method in CHEAP and op["mesh"] != 20 else op["diagnostics"]
            count += len(jobs)
            total += sum(v["sec"] for v in jobs)
        trials[method] = dict(selected=i, proposal=j, R=float(score[i]), excess=float(score[i]-score.min()),
                              optimal=int(i == oracle), mean=float(truth[:, i].mean()),
                              worst=float(truth[:, i].max()), r6_calls=count, r6_sec=total,
                              design_sec=old["search"]["timing"]["search"]+total+
                              validation["seconds20"][str(j)])
        for g, m in enumerate(MESHES):
            f = metrics[g][i]
            pairs.append(dict(arm=name, method=method, mesh=m, proposal=j, selected=i,
                              **{k: f[k] for k in SCORES},
                              predicted=None if method == "legacy" and m != 20 else entry["predicted"][g],
                              grid_regret=float(truth[g, i]-truth[g].min()), R=float(score[i]),
                              oracle=oracle, oracle_R=float(score.min()), key=rec["keys"][i]))
    pre = losses(estimates["world"], goal)
    post = pre.copy()
    main = rec["modes"]["world"]["methods"]["robust"]
    post[:, main["proposal"]] = main["updated"]
    bound = certificate(estimates["world"], h, goal, pre, truth, post, main["selected"], main["proposal"])
    return dict(oracle=oracle, oracle_R=float(score.min()), predictions=predictions,
                decisions=trials, certificate=bound, loss=truth.tolist()), pairs


def summarize(data, pairs):
    models = next(iter(data.values()))["predictions"]
    results = {}
    for key, model in models.items():
        all_arms = [a["predictions"][key] for a in data.values()]
        summary = {g: mean([a["metrics"][g] for a in all_arms]) for g in model["metrics"]}
        rev = {g: {k: sum(a["transitions"][g][k] for a in all_arms)
                   for k in row} for g, row in model["transitions"].items()}
        results[key] = dict(metrics=summary, transitions=rev)
    methods = {}
    for k in DECISIONS:
        rows = [a["decisions"][k] for a in data.values()]
        info = mean([{i: x for i, x in row.items() if i not in ("proposal", "selected")} for row in rows])
        info["grids"] = {m: mean([{s: row[s] for s in ("E", "J", "L", "cv", "grid_regret")}
                                  for row in pairs if row["method"] == k and row["mesh"] == m])
                         for m in MESHES}
        for item in ("R", "mean", "worst"):
            delta = [a["decisions"][k][item]-a["decisions"]["legacy"][item] for a in data.values()]
            info[item+"_pairs"] = dict(lower=sum(x < -1.e-12 for x in delta),
                                       higher=sum(x > 1.e-12 for x in delta),
                                       tied=sum(abs(x) <= 1.e-12 for x in delta))
        info["accepted"] = sum(r["selected"] != 0 for r in rows)
        methods[k] = info
    return dict(predictions=results, methods=methods, oracle_R=float(np.mean([a["oracle_R"] for a in data.values()])))


def main():
    source = read(DATA/"grid_results.json")["cases"]
    old = read(DATA/(STEM+"_results.json"))["cases"]
    mac = read(DATA/(STEM+"_audit.json"))["cases"]
    data, pairs = {}, []
    with (np.load(DATA/"grid_responses.npz") as arr, np.load(DATA/(STEM+"_fields.npz")) as base,
          np.load(DATA/(STEM+"_audit.npz")) as original):
        for name in NAMES:
            data[name], batch = evaluate(name, source[name], old[name], mac[name],
                                         sources(name, arr, base, original))
            pairs.extend(batch)
    summary = summarize(data, pairs)
    for k, row in summary["methods"].items():
        print(k, *(round(row[s], 7) for s in ("R", "excess", "mean", "worst")), row["R_pairs"])
    dump(DATA/"grid_statistics.json", dict(summary=summary, cases=data))
    with (DATA/"grid_decisions.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=pairs[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    with (DATA/"grid_panel.csv").open("w", newline="", encoding="utf8") as f:
        rows = []
        for name, item in data.items():
            for g, m in enumerate(MESHES):
                rec = source[name]
                for j, loss in enumerate(item["loss"][g]):
                    rows.append(dict(arm=name, mesh=m, candidate=j, key=rec["keys"][j], L=loss,
                                     **{k: rec["modes"][k]["lock"]["loss"][g][j] for k in ("local", "world")},
                                     rank=1+sum(v < loss for v in item["loss"][g])))
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
