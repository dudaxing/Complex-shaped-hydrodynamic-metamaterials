"""Compute paired effects, epsilon staircases, functional safeguards and work ledgers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from reproduction import geometry
from .fab_generate import ORDER, VARIANTS, load
from .fab_archive import write_npz
from .fab_panel import read, DATA, MESHES, STRESS
from .joint_search import CASES
from .joint_front import pareto, select, staircase
from .joint_select import TAGS, SOURCES
from .joint_cause import recover
from .tol_response import write_table


def bydev(rows, dev):
    return [q for q in rows if q["device"] == dev]


def front_path(points, labels, dev, source, cap):
    seen = set()
    for i in staircase(points):
        i = int(i)
        n, w = points[i]
        if n in seen or i != select(points, n):
            raise ValueError("Invalid epsilon path")
        seen.add(n)
        yield dict(device=dev, level=source, label=labels[i], nominal=n, worst=w,
                   nominal_pct=100*(n/cap-1), feasible=int(n <= cap))


def function_error(dev, q):
    if dev.endswith("rot"):
        theta = geometry.CIRC_ROT_ANGLE if dev.startswith("circ") else geometry.COMP_ROT_ANGLE
        return abs((float(q["angle_deg"])-np.rad2deg(theta)+180)%360-180)
    if dev.endswith("conc"):
        goal = 1.5 if dev.startswith("circ") else np.exp(.5)
        return abs(float(q["gain"])-goal)
    return float(q["E"])


def tradeoffs(dev, logs, exact, fields):
    """Screen labels are reservation slots. All selection rules compare measured objectives."""
    lookup = {q["screen"]: q for q in logs if q["screen"]}
    prev = next(r for r in exact if r["tag"] == "prior")
    lookup["prior"], = [q for q in logs if int(q["record"]) == 0 and q["key"] == prev["key"]]
    if set(lookup) != {"prior", *TAGS}:
        raise ValueError("Bad front labels")
    cap = float(prev["nominal"])
    pts, pred, labels, records, errors = [], [], [], [], []
    for r in exact:
        name = r["tag"]
        row = lookup[name]
        if row["key"] != r["key"]:
            raise ValueError("Mismatched selected key")
        labels.append(name)
        pts.append([float(r[k]) for k in ("nominal", "worst")])
        pred.append([float(row[k]) for k in ("nominal", "worst")])
        for m, state in CASES:
            q, = [x for x in fields if x["tag"] == name and int(x["mesh"]) == m and x["scenario"] == state]
            est = float(row[f"L_{m}_{state}"])
            errors.append(dict(device=dev, tag=name, label=row["label"], mesh=m, scenario=state,
                               predicted=est, actual=q["L"], error=est-float(q["L"])))
    if abs(pred[0][0]-cap) > 1.e-11:
        raise ValueError("Prior nominal score not reproduced")
    pred[0][0] = cap
    paths = []
    for method, x, l in (("pool", [[float(q["nominal"]), float(q["worst"])] for q in logs],
                         [q["label"] for q in logs]), ("short", pred, labels), ("direct", pts, labels)):
        paths.extend(front_path(x, l, dev, method, cap))

    def nominal(tag):
        return [next(q for q in fields if q["tag"] == tag and int(q["mesh"]) == m
                     and q["scenario"] == "nominal") for m in MESHES]

    original = nominal("prior")
    profile = []
    for tag in labels:
        candidate = nominal(tag)
        profile.append([max(f(a)-f(b) for a, b in zip(candidate, original, strict=True)) for f in
                        (lambda q: float(q["L"]), lambda q: float(q["E"]), lambda q: float(q["J"]),
                         lambda q: function_error(dev, q))])
    policies = []
    for rule, indexes in (("nominal", ()), ("unconstrained", ()), ("hard", ()),
                          ("each_grid", (0,)), ("function", (0, 3)), ("components", (0, 1, 2, 3))):
        accept = [i for i in range(len(labels)) if all(profile[i][k] <= 0 for k in indexes)
                  and (rule in ("unconstrained", "nominal") or pts[i][0] <= cap)]
        best = min(accept, key=lambda j: (*pts[j][::1 if rule == "nominal" else -1], j))
        policies.append(dict(device=dev, rule=rule, count=len(accept), tag=labels[best],
                             key=exact[best]["key"], nominal=pts[best][0], worst=pts[best][1],
                             extra_W=pts[best][1]-pts[select(pts, cap)][1]))
    for i, name in enumerate(labels):
        a = lookup[name]
        records.append(dict(device=dev, tag=name, label=a["label"], key=a["key"],
                            N_pred=pred[i][0], W_pred=pred[i][1], N=pts[i][0], W=pts[i][1],
                            pred_front=int(pareto(pred)[i]), front=int(pareto(pts)[i]),
                            prior_cap=cap, chosen=int(i == select(pts, cap)),
                            predicted_choice=int(i == select(pred, cap)),
                            max_dL=profile[i][0], max_dE=profile[i][1], max_dJ=profile[i][2],
                            max_dF=profile[i][3]))
    return records, policies, errors, paths


def changes(dev, data, panel):
    t = {q["variant"]: q for q in data}
    j, p = t["joint"], t["robust"]
    old = min(VARIANTS, key=lambda k: float(t[k]["W"]))
    item = dict(device=dev, paper=old, key=j["key"], previous=p["key"],
                width_um=j["min_width_um"], clearance_um=j["min_clearance_um"])
    names = ("N", "W", "W30", "W40", "direct", "nine", "ten", "train", "mild",
             "holdout", "enhanced", "max_E", "max_J", "L_nom40", "E_nom40", "J_nom40",
             "gain_nom40", "angle_deg_nom40", "dP_Pa_nom40", "grid_gap", "min_dP_pct", "max_dP_pct")
    for k in names:
        a, b = float(p[k]), float(j[k])
        item["previous_"+k], item["new_"+k] = a, b
        if k not in ("angle_deg_nom40", "min_dP_pct", "max_dP_pct"):
            item["pct_"+k] = 100*(b/a-1)
    for k in ("N", "W", "nine", "L_nom40"):
        a = float(t[old][k])
        item["paper_"+k] = a
        item["vs_paper_pct_"+k] = 100*(float(j[k])/a-1)
    a = {(int(r["mesh"]), r["scenario"]): float(r["L"]) for r in panel if r["variant"] == "robust"}
    b = {(int(r["mesh"]), r["scenario"]): float(r["L"]) for r in panel if r["variant"] == "joint"}
    if set(a) != set(b) or len(a) != 2*len(STRESS):
        raise ValueError("Invalid scenario comparison")
    item.update(improved=sum(b[k] < v for k, v in a.items()), worst_case=j["W_case"])
    return item


def actions(dev, logs, layouts):
    for v in VARIANTS:
        center = next(x for x in logs if x["variant"] == v and int(x["record"]) == 0)
        base = layouts[dev, center["label"]]
        for r in logs:
            if r["variant"] != v:
                continue
            dest = layouts[dev, r["label"]]
            shape = ((dest[0] != base[0]) |
                     np.any(dest[1][..., :2] != base[1][..., :2], axis=-1) |
                     np.any(dest[1][..., 3:] != base[1][..., 3:], axis=-1))
            turn = dest[1][..., 2] != base[1][..., 2]
            dif = np.rad2deg(dest[1][..., 2]-base[1][..., 2])
            yield dict(device=dev, label=r["label"], variant=v, stage=r["stage"], rule=r["rule"],
                       radius=r["radius"], grouped=r["grouped"], total=int((turn | shape).sum()),
                       only_shape=int((shape & ~turn).sum()), only_angle=int((turn & ~shape).sum()),
                       both=int((turn & shape).sum()), raw_angle_range=float(np.max(np.abs(dif))),
                       nominal=float(r["nominal"]), worst=float(r["worst"]),
                       dN=float(r["nominal"])-float(center["nominal"]),
                       dW=float(r["worst"])-float(center["worst"]),
                       merit_delta=float(r["merit"])-float(center["merit"]))


def budget(dev, data):
    def group(name):
        return bydev(data[name], dev)
    r6, jobs, mac, logs = map(group, ("factors", "replay", "mac", "search"))
    cat, = group("domains")

    def total(rows, key):
        return sum(float(q[key]) for q in rows)

    def elapsed(rows):
        return np.median([float(q["seconds"]) for q in rows])

    if (len(r6), len(jobs), len(mac), len(logs)) != (276, 88, 22, 45):
        raise ValueError("Incomplete budget")
    known = {(x["key"], int(x["mesh"]), x["state"]) for x in bydev(read(DATA/"fab_mac.csv"), dev)}
    all_direct = {(x["key"], m, s) for x in logs for m in MESHES for s in SOURCES}
    return dict(device=dev, starts=3, records=len(logs), distinct=len({q["key"] for q in logs}),
                gross_direct=len(all_direct), reusable_direct=len(all_direct & known),
                remaining_direct=len(all_direct-known),
                new_tiles=cat["new"], new_train_blocks=cat["blocks"], design_r6=len(r6),
                adjoint_rhs=840, mac_trials=sum(x["role"] == "trials" for x in mac),
                mac_checks=sum(x["role"] == "checks" for x in mac),
                replay_r6=int(total(jobs, "fresh_solves")), reused=int(total(jobs, "reused_whole")),
                replay_new_blocks=int(total(jobs, "new_blocks")), median_design_r6_s=elapsed(r6),
                median_mac30_s=elapsed([x for x in mac if int(x["mesh"]) == 30]),
                median_mac40_s=elapsed([x for x in mac if int(x["mesh"]) == 40]),
                domain_s=cat["domain_s"], library_s=cat["block_s"], design_s=total(logs, "task_s"),
                mac_s=total(mac, "seconds"), replay_s=total(jobs, "seconds")+total(jobs, "wall_s"),
                mac_peak_mib=max(float(q["peak_mib"]) for q in mac),
                max_mac_res=max(max(float(q["residual_x"]), float(q["residual_y"])) for q in mac),
                max_design_res=max(float(q["residual"]) for q in r6),
                max_replay_res=max(float(q["residual"]) for q in jobs))


def analyze(folder, devices=ORDER):
    tables = {k: read(folder/f"joint_{k}.csv") for k in
              ("mac", "domains", "search", "factors", "front", "direct", "summary", "panel", "replay")}
    history = read(DATA/"fab_panel.csv")
    layouts = load(folder/"joint_candidates.npz")
    report = {k: [] for k in ("comparison", "policies", "shortlist", "predictions", "paths",
                              "actions", "cost", "rotation")}
    reserved = {}
    for d in devices:
        def group(k):
            return bydev(tables[k], d)
        pool, f, obs = group("search"), group("front"), group("direct")
        front, policy, errors, paths = tradeoffs(d, pool, f, obs)
        report["cost"].append(budget(d, tables))
        report["actions"].extend(actions(d, pool, layouts))
        report["shortlist"].extend(front)
        report["policies"].extend(policy)
        report["paths"].extend(paths)
        report["predictions"].extend(errors)
        panel = [*bydev(history, d), *group("panel")]
        report["comparison"].append(changes(d, group("summary"), panel))
        for r in front:
            reserved[d, r["tag"]] = layouts[d, r["label"]]
        if d == "circ_rot":
            for r in obs:
                v = recover(*(float(r[k]) for k in ("angle_deg", "gain", "J")))
                report["rotation"].append(dict(**r, **v))
    return report, reserved


def extended(folder, devices=ORDER):
    """Post-selection comparison. Never feed the extended panel back to the shortlist."""
    paths, arms = [], []
    primary = read(folder/"joint_summary.csv")
    backup = read(folder/"joint_secondary_summary.csv")
    alt = read(folder/"joint_secondary_selection.csv")
    policies = read(folder/"joint_shortlist.csv")
    for d in devices:
        shortlist = bydev(policies, d)
        reference = {q["variant"]: q for q in bydev(primary, d) if q["variant"] in ("joint", "robust")}
        reference["secondary"], = bydev(backup, d)
        extra, = bydev(alt, d)
        cap = float(reference["robust"]["N"])
        labels = list(reference)
        pts = [[float(reference[t]["N"]), float(reference[t]["W"])] for t in labels]
        flags = pareto(pts)
        paths.extend(front_path(pts, labels, d, "evaluation", cap))
        for i, t in enumerate(labels):
            r = reference[t]
            info, = [x for x in shortlist if x["key"] == r["key"]]
            if (abs(float(info["N"])-float(r["N"])) > 1.e-10 or
                    abs(float(info["W"])-float(r["train"])) > 1.e-10):
                raise ValueError("Training comparison mismatch")
            if t == "secondary" and (extra["key"] != r["key"] or info["tag"] != extra["tag"]):
                raise ValueError("Secondary mismatch")
            item = dict(device=d, variant=t, key=r["key"], tag=info["tag"], label=info["label"],
                        nominal_cap=cap, feasible=int(pts[i][0] <= cap),
                        level=extra["level"] if t == "secondary" else "",
                        front53=int(flags[i]), best53=int(i == select(pts, cap)))
            for k in ("N", "W", "train", "direct", "nine", "ten", "holdout", "L_nom40", "E_nom40",
                      "J_nom40", "dP_Pa_nom40", "gain_nom40", "angle_deg_nom40",
                      "min_width_um", "min_clearance_um", "passes", "W_case"):
                item[k] = r[k]
            for k in ("N", "W", "ten", "holdout", "train", "dP_Pa_nom40"):
                item["pct_"+k] = 100*(float(r[k])/float(reference["robust"][k])-1)
            arms.append(item)
    return arms, paths


def evidence(folder):
    def digest(p):
        data = p.read_bytes()
        if p.suffix in (".py", ".json"):
            data = data.replace(b"\r\n", b"\n")
        return hashlib.sha256(data).hexdigest()

    docs = sorted(folder.glob("joint_*"))
    code = sorted(Path(__file__).parent.glob("joint_*.py"))
    return dict(base="e9885e266148a045ae1a400ffa01502ce23328b1", devices=ORDER, grids=MESHES,
                old={p.name: digest(p) for p in sorted(DATA.glob("fab_*")) if p.is_file()},
                analysis={p.name: digest(p) for p in code},
                data={p.name: digest(p) for p in docs if p.suffix in (".csv", ".npz")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--devices", nargs="+", choices=ORDER, default=ORDER)
    args = p.parse_args()
    tables, reserved = analyze(args.data, args.devices)
    write_npz(args.data/"joint_shortlist.npz", reserved)
    for name, rows in tables.items():
        write_table(args.data/f"joint_{name}.csv", rows)
    if (args.data/"joint_secondary_summary.csv").exists():
        arms, paths = extended(args.data, args.devices)
        write_table(args.data/"joint_extended.csv", arms)
        write_table(args.data/"joint_evaluation_path.csv", paths)
    if tuple(args.devices) == ORDER:
        (args.data/"joint_evidence.json").write_text(json.dumps(evidence(args.data), indent=2)+"\n",
                                                    encoding="utf8")
    for r in tables["comparison"]:
        print(r["device"], r["pct_N"], r["pct_W"], r["pct_ten"], r["pct_train"])
