"""Re-adjudicate the identical frozen pools after the mixed-wall and shell MAC challenges."""
import json
from .coop_analysis import (DATA, ORDER, ARMS, STARTS, SOURCES, SLOTS, DIMS, MESHES,
                            STAGES, TOL, gather, records, adjudicate, harmonize, evidence,
                            frozen, write_npz, load, write_table, geometry_id, pool_sensitivity)
from .coop_plus import EXTRA, STATE
from .coop_shell import STATE as SHELL
from .coop_growth import growth
from .balance_model import function
import numpy as np

LAYERS = dict(train=STAGES["train"], supported=STAGES["supported"],
              plus16=(*STAGES["supported"], *EXTRA), plus17=(*STAGES["supported"], *EXTRA, SHELL),
              panel=STAGES["panel"])


def correct(data, dest=DATA, shell=True):
    mac = records("plus", dest)+(records("shell", dest) if shell else [])
    states = (*EXTRA, SHELL) if shell else EXTRA
    pending = {(d, v, m, s) for d in ORDER for v in (*STARTS, *SOURCES) for m in MESHES for s in states}
    old = {k: data[k].copy() for k in pending}
    for q in mac:
        d, v, m, s = q["device"], q["variant"], int(q["mesh"]), q["scenario"]
        pending.remove((d, v, m, s))
        r = data[d, v, m, s]
        if r["key"] != q["key"] or r["method"] != "prediction":
            raise ValueError("Stale extra validation")
        for field in ("L", "F", "E", "J", "gain", "angle_deg", "dP_Pa"):
            r[field] = float(q[field])
        if not (abs(np.hypot(r["E"], r["J"])-r["L"]) < 1.e-10 and
                abs(r["F"]-function(d, r["E"], r["angle_deg"], r["gain"])) < 1.e-10):
            raise ArithmeticError("Inconsistent extra measurement")
        r["method"] = "MAC" if s in (STATE, SHELL) else "gap_from_MAC"
    if pending:
        raise ValueError("Missing extra measurement")
    errors = []
    for (d, v, m, s), pred in sorted(old.items()):
        for k in ("L", "F"):
            obs = data[d, v, m, s]
            ref = data[d, "full", m, s][k]
            ref0 = old[d, "full", m, s][k]
            dx, dp = obs[k]-ref, pred[k]-ref0
            errors.append(dict(device=d, variant=v, mesh=m, scenario=s, metric=k, observed=obs[k],
                               predicted=pred[k], reference=ref, ref_predicted=ref0, error=abs(obs[k]-pred[k]),
                               delta=dx, delta_est=dp, paired_error=abs(dx-dp), actual_pass=int(obs[k] <= ref*(1+TOL)),
                               predicted_pass=int(pred[k] <= ref0*(1+TOL))))
    return errors


def stress(profiles, errors, dest):
    """Post hoc sensitivity to paired errors on five post-nomination observations."""
    extra = {}
    for r in records("transfer", dest):
        d, v, m, k = r["device"], r["arm"]+"_"+r["tag"], int(r["mesh"]), r["metric"]
        extra.setdefault((d, v, m, k), []).append((r["scenario"], float(r["paired_error"])))
    for r in errors:
        if r["variant"] in SOURCES:
            key = r["device"], r["variant"], r["mesh"], r["metric"]
            extra[key].append((r["scenario"], r["paired_error"]))
    obs = {(r["device"], r["variant"], r["mesh"], r["scenario"]): r for r in profiles}
    if len(extra) != 144:
        raise ValueError("Incomplete stress study")
    for (d, v, m, k), pairs in extra.items():
        unknown = [s for s in LAYERS["panel"] if obs[d, v, m, s]["method"] == "prediction"]
        if len(unknown) != 40 or len(set(s for s, _ in pairs)) != 5:
            raise ValueError("Changed holdout coverage")
        def margin(s):
            return obs[d, "full", m, s][k]-obs[d, v, m, s][k]
        state = min(unknown, key=margin)
        reserve = margin(state)
        channel, err = max(pairs, key=lambda z: z[1])
        yield dict(device=d, variant=v, mesh=m, metric=k, reserve=reserve, worst=state, empirical=err,
                   channel=channel, stable=int(reserve >= err), ratio=reserve/err if err else "")


def generate(dest=DATA):
    data = gather(dest)
    prior = {k: r.copy() for k, r in data.items()}
    correct(prior, dest, shell=False)
    layers16 = {k: v for k, v in LAYERS.items() if k != "plus17"}
    errors = correct(data, dest)
    direct = {(q["device"], q["arm"], q["tag"], int(q["mesh"]), q["scenario"]): q for q in records("direct", dest)}
    front = {(q["device"], q["arm"], q["tag"]): q for q in records("front", dest)}
    old = {(q["device"], q["arm"], q["stage"], q["tag"]): q for q in records("screen", dest)}
    allrows, policies, profiles, changes, pool, paths = [], [], [], [], [], []
    for d in ORDER:
        rows = []
        for a in ARMS:
            first, _ = adjudicate(d, a, direct, prior, front, layers16)
            old16 = {q["tag"]: q for q in first if q["stage"] == "panel"}
            bank, decisions = adjudicate(d, a, direct, data, front, LAYERS)
            rows.extend(bank)
            policies.extend(decisions)
            for q in bank:
                stage, tag = q["stage"], q["tag"]
                if stage in ("train", "supported"):
                    before = old[d, a, stage, tag]
                    if any(abs(q[k]-float(before[k])) > 1.e-10 for k in DIMS):
                        raise ArithmeticError("Existing records changed")
                if stage != "panel":
                    continue
                prev = old[d, a, stage, tag]
                cols = ("feasible", "strict", "P", "Z", "chosen", "P_case")
                changes.append(dict(device=d, arm=a, tag=tag, key=q["key"],
                                    **{k: q[k] for k in cols}, **{"old_"+k: prev[k] for k in cols},
                                    **{"prior16_"+k: old16[tag][k] for k in cols}))
        summary, series = pool_sensitivity(d, rows, LAYERS)
        pool.extend(summary)
        paths.extend(series)
        allrows.extend(rows)
        for v in (*STARTS, *SOURCES):
            for m in MESHES:
                for s in LAYERS["panel"]:
                    obs, ref = data[d, v, m, s], data[d, "full", m, s]
                    profiles.append(dict(device=d, variant=v, mesh=m, scenario=s, method=obs["method"],
                                         key=obs["key"], L_ratio=obs["L"]/ref["L"], F_ratio=obs["F"]/ref["F"],
                                         **{k: obs[k] for k in ("E", "J", "L", "F", "gain", "angle_deg", "dP_Pa")}))
    return dict(revised=allrows, adjudication=policies, correction=changes, challenge=errors, matched=profiles,
                revised_union=pool, revised_paths=paths, stress=list(stress(profiles, errors, dest)),
                growth=list(growth(dest)))


def release(decisions, dest=DATA):
    proposals = load(dest/"coop_shortlist.npz")
    for name, stage, mode in (("revised", "panel", "standard"), ("dual", "panel", "strict"),
                              ("direct16", "plus16", "standard"), ("direct17", "plus17", "standard")):
        selected = {}
        for r in decisions:
            if (r["stage"], r["mode"]) == (stage, mode):
                d, a, t = r["device"], r["arm"], r["tag"]
                pair = frozen()[d, t] if t in STARTS else proposals[d, r["name"]]
                if geometry_id(*pair) != r["key"]:
                    raise ValueError("Revised winner mismatch")
                selected[d, a] = pair
        if len(selected) != 18:
            raise ValueError("Revised selection incomplete")
        write_npz(dest/f"coop_{name}.npz", selected)


if __name__ == "__main__":
    tables = generate()
    for k, rows in tables.items():
        write_table(DATA/f"coop_{k}.csv", harmonize(rows))
    release(tables["adjudication"])
    (DATA/"coop_evidence.json").write_text(json.dumps(evidence(), indent=2)+"\n", encoding="utf8")
