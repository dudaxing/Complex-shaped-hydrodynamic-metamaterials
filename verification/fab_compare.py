"""Offline budget-matched decisions and previous-vs-new fabrication comparisons."""
import argparse
from pathlib import Path
import hashlib
import json

from .fab_panel import read, DIRECT, MESHES
from .fab_generate import ORDER, VARIANTS
from .tol_response import DATA, write_table, SCENARIOS


def policies(rows):
    """A fixed candidate bank: changing the rule does not rerun the candidate search."""
    scores = {}
    labels = {}
    for r in rows:
        for phase, score in (("project", "project"), ("trial", "refreshed")):
            k = phase, r["variant"]
            block = scores.setdefault(k, {})
            key = int(r["mesh"]), r["scenario"]
            if key in block:
                raise ValueError("Duplicate candidate score")
            block[key] = float(r[score]), float(r["predicted"] if phase == "trial" else r["project"])
            labels[k] = r["key" if phase == "trial" else "initial_key"]
    if len(scores) != 6 or any(len(v) != 10 for v in scores.values()):
        raise ValueError("Incomplete six-candidate ranking")

    def maximum(k, name):
        return max(a[name == "frozen"] for (m, s), a in scores[k].items()
                   if (name != "nominal" or s == "nominal") and
                   (name != "M30" or m == 30) and (name != "M40" or m == 40))

    win = min(scores, key=lambda k: (maximum(k, "both"), k))
    if any((r["selected_phase"], r["selected_variant"]) != win for r in rows):
        raise ValueError("Final selection mismatch")
    for policy in ("project", "nominal", "M30", "M40", "frozen", "both"):
        options = [k for k in scores if policy != "project" or k[0] == "project"]
        best = min(options, key=lambda k: (maximum(k, policy), k))
        yield dict(device=rows[0]["device"], policy=policy, phase=best[0], variant=best[1],
                   key=labels[best], rule_score=maximum(best, policy),
                   refreshed_worst=maximum(best, "both"), regret=maximum(best, "both")-maximum(win, "both"),
                   same_selection=int(labels[best] == labels[win]))


def changes(data, devices=ORDER):
    panel = read(data/"fab_panel.csv")
    summary = read(data/"fab_summary.csv")
    rank = read(data/"fab_rank.csv")
    budget = read(data/"fab_cost.csv")
    runs = read(data/"fab_mac.csv")
    checks = read(data/"fab_replay.csv")
    results, rules, timing = [], [], []
    for dev in devices:
        cohort = [r for r in summary if r["device"] == dev]
        old = min((r for r in cohort if r["variant"] in VARIANTS), key=lambda r: float(r["full_L"]))
        new, = [r for r in cohort if r["variant"] == "robust"]
        cost, = [r for r in budget if r["device"] == dev]
        rules.extend(policies([q for q in rank if q["device"] == dev]))
        if cost["winner_key"] != new["key"]:
            raise ValueError("Cost or winner mismatch")
        def subset(v):
            return {(int(q["mesh"]), q["scenario"]): q for q in panel
                    if q["variant"] == v and q["device"] == dev}
        a, b = subset(old["variant"]), subset("robust")
        item = dict(device=dev, previous=old["variant"], winner=cost["winner_variant"],
                    phase=cost["winner_phase"], previous_key=old["key"], key=new["key"],
                    old_pass=int(old["passes"]), new_pass=int(new["passes"]),
                    width_um=new["h_min"], clearance_um=new["g_min"],
                    best_project=cost["best_project"], selected_train=cost["winning_score"],
                    train_pct=100*(float(cost["winning_score"])/float(cost["best_project"])-1),
                    improved_count=sum(float(b[k]["L"]) < float(r["L"]) for k, r in a.items()))
        for metric in ("L_nom40", "E_nom40", "J_nom40", "dP_Pa_nom40", "gain_nom40", "angle_deg_nom40",
                       "full_L", "direct_L", "checked_L", "mild_L", "unseen_L", "full30_L", "full40_L",
                       "max_E", "max_J", "min_dP_pct", "max_dP_pct"):
            x, y = float(old[metric]), float(new[metric])
            item["old_"+metric], item["new_"+metric] = x, y
            if metric not in ("angle_deg_nom40", "min_dP_pct", "max_dP_pct"):
                item[metric+"_pct"] = 100*(y/x-1)
        item["max_grid_delta"] = max(abs(float(q["L"])-float(b[40, s]["L"]))
                                     for (m, s), q in b.items() if m == 30)
        results.append(item)
        for m in MESHES:
            for s in DIRECT[1:]:
                x, = [r for r in runs if r["device"] == dev and r["role"] == "checks"
                      and int(r["mesh"]) == m and r["state"] == s]
                src = SCENARIOS[s][1]
                y, = [r for r in checks if r["device"] == dev and int(r["mesh"]) == m and r["source"] == src]
                if x["key"] != new["key"] or y["key"] != new["key"]:
                    raise ValueError("Timing layout mismatch")
                t, u = float(x["seconds"]), float(y["seconds"])
                record = b[m, s]
                timing.append(dict(device=dev, mesh=m, scenario=s, mac_dofs=x["ndof"], r6_dofs=63802,
                                   mac_s=t, cold_r6_s=u, elapsed_ratio=t/u,
                                   prediction=record["estimate_L"], actual=record["L"],
                                   error_L=abs(float(record["estimate_L"])-float(record["L"])),
                                   error_dp_pp=100*abs(float(record["estimate_dP_Pa"])-float(record["dP_Pa"]))
                                   /float(b[m, "nominal"]["dP_Pa"])))
    return results, rules, timing


def stages(data, devices=ORDER):
    """Keep the observation model fixed when separating repair and discrete search."""
    rows = read(data/"fab_panel.csv")
    rank = read(data/"fab_rank.csv")
    result, groups = [], []
    for d in devices:
        dev = [q for q in rows if q["device"] == d]
        for v in VARIANTS:
            scores = [q for q in rank if q["device"] == d and q["variant"] == v]
            initial = {(q["mesh"], q["scenario"]): q for q in dev if q["variant"] == v}
            baseline = max(float(initial[q["mesh"], q["scenario"]]["estimate_L"]) for q in scores)
            project, frozen, refreshed = [max(float(q[name]) for q in scores)
                                           for name in ("project", "predicted", "refreshed")]
            label = scores[0]["selected_variant"] == v
            chosen = scores[0]["selected_phase"] if label else ""
            if label:
                field = "project" if chosen == "project" else "refreshed"
                new = {(q["mesh"], q["scenario"]): q for q in dev if q["variant"] == "robust"}
                if any(abs(float(q[field])-float(new[q["mesh"], q["scenario"]]["estimate_L"])) > 1.e-8
                       for q in scores):
                    raise ValueError("Inconsistent replay of selected training scores")
            result.append(dict(device=d, variant=v, selected_phase=chosen, baseline=baseline,
                               projected=project, frozen=frozen, refreshed=refreshed,
                               repair_delta=project-baseline, search_delta=refreshed-project,
                               refresh_delta=refreshed-frozen, net_delta=refreshed-baseline,
                               repair_pct=100*(project/baseline-1), search_pct=100*(refreshed/project-1)))
        for v in (*VARIANTS, "robust"):
            for g in dict.fromkeys(q["group"] for q in dev):
                block = [q for q in dev if q["variant"] == v and q["group"] == g]
                worst = max(block, key=lambda q: float(q["L"]))
                groups.append(dict(device=d, variant=v, group=g, cases=len(block)//2,
                                   passes=sum(int(q["qa"]) for q in block if q["mesh"] == "40"),
                                   max_L=worst["L"], mesh=worst["mesh"], state=worst["scenario"],
                                   method=worst["method"], min_dp_pct=min(float(q["dP_pct"]) for q in block),
                                   max_dp_pct=max(float(q["dP_pct"]) for q in block)))
    return result, groups


def evidence(folder):
    def digest(p):
        b = p.read_bytes()
        if p.suffix in (".py", ".json"):
            b = b.replace(b"\r\n", b"\n")
        return hashlib.sha256(b).hexdigest()

    paths = [p for p in sorted(folder.glob("fab_*")) if p.suffix in (".csv", ".npz")]
    modules = sorted(Path(__file__).parent.glob("fab_*.py"))
    return dict(baseline="27f0514d4943b1e048b359c7f3282a4b40031441",
                data={p.name: digest(p) for p in paths},
                analysis={p.name: digest(p) for p in modules},
                inputs={p.name: digest(p) for p in sorted(DATA.glob("tol_*")) if p.is_file()},
                grids=MESHES, devices=ORDER, starts=VARIANTS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--devices", choices=ORDER, nargs="+", default=ORDER)
    args = p.parse_args()
    out = args.data
    tables = (*changes(out, args.devices), *stages(out, args.devices))
    for key, table in zip(("comparison", "policies", "timing", "stages", "groups"), tables, strict=True):
        write_table(out/f"fab_{key}.csv", table)
    if tuple(args.devices) == ORDER:
        (out/"fab_evidence.json").write_text(json.dumps(evidence(out), indent=2)+"\n", encoding="utf8")
    for r in tables[0]:
        print(r["device"], r["previous"], r["winner"], r["full_L_pct"], r["train_pct"])
