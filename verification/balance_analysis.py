"""Matched historical and crossed experiments, risk policies, evidence and cost accounting."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .balance_model import (PRIORITY, MESHES, STATES, SLOTS, HISTORY, TOL, limits, names, values,
                            reduce_cases, assess, anchor, function, DATA, read, write_table)
from .balance_replay import CROSS, REFERENCES
from .balance_error import build
from .balance_diagnostics import analyze
from .guard_analysis import panels as previous, pct, subset
from .guard_archive import harmonize
from .joint_panel import ALIAS
from .fab_panel import STRESS, DIRECT, SUPPORTED, MILD, MODEL_DATA

BASE = "013be5681dc17ddc1b512a7f919b3978314444aa"
ALL = (*STRESS, *CROSS)
SETS = dict(original=STRESS, direct=DIRECT, ten=(*SUPPORTED, ALIAS), fourteen=(*SUPPORTED, ALIAS, *CROSS),
            train=STATES, prior5=STATES[:-1], mild=MILD, holdout=tuple(s for s in ALL if s not in STATES),
            cross=CROSS, full=ALL)


def panels(folder=DATA):
    """Use exactly the same direct support for all five arms."""
    data = previous(folder)
    for name in ("panel", "cross"):
        for q in read(folder/f"balance_{name}.csv"):
            d, a, m, s = q["device"], q["variant"], int(q["mesh"]), q["scenario"]
            if (d, a, m, s) in data or s not in (CROSS if name == "cross" else STRESS):
                raise ValueError("Unknown state or collision")
            def F(col):
                return function(d, *[float(q[k+col]) for k in ("E", "angle_deg", "gain")])
            col = "_extra" if name == "panel" else ""
            data[d, a, m, s] = dict(q, F=F(""), F10=F(col), L10=float(q["L"+col]))
    if set(data) != {(d, v, m, s) for d in PRIORITY for v in REFERENCES for m in MESHES for s in ALL}:
        raise ValueError("Incomplete evaluation set")
    # Replace only the aliased response in the common 57-state columns.
    # Preserve L for the historically scored 53-state comparison.
    aliases = {(r["device"], int(r["mesh"]), r["key"]): r
               for r in read(folder/"balance_direct.csv") if r["scenario"] == ALIAS}
    for (d, v, m, s), q in data.items():
        if (q["key"] != data[d, v, 30, "nominal"]["key"]
                or not abs(float(q["L"])-np.hypot(float(q["E"]), float(q["J"]))) < 1.e-10):
            raise ValueError("Wrong geometry or loss")
        for k in ("method", "group", "geometry", "height_um", "gap_um"):
            if q[k] != data[d, "fab", m, s][k]:
                raise ValueError("Inconsistent process")
        if s == ALIAS:
            measured = aliases[d, m, q["key"]]
            if abs(float(measured["L"])-q["L10"]) > 1.e-10:
                raise ValueError("Wrong alias used in full panel")
            for k in MODEL_DATA:
                if k != "L":
                    q[k] = measured[k]
            q["F"] = q["F10"]
        if s in CROSS:
            source = data[d, v, m, "plus5"]
            for k in ("width_um", "clearance_um"):
                q[k] = source[k]
        if not np.isfinite([float(q[k]) for k in (*MODEL_DATA, "F", "L10", "F10")]).all():
            raise ArithmeticError("Invalid output")
    return data


def summary(d, v, data):
    rows = [data[d, v, m, s] for m in MESHES for s in ALL]
    q = dict(device=d, variant=v, key=rows[0]["key"])
    q["N"] = max(float(data[d, v, m, "nominal"]["L"]) for m in MESHES)
    for name, states in SETS.items():
        col = "L" if name == "original" else "L10"
        top = max((r for r in rows if r["scenario"] in states), key=lambda r: float(r[col]))
        q[name] = float(top[col])
        q[name+"_case"] = "M"+str(top["mesh"])+"/"+top["scenario"]
    for m in MESHES:
        for state in ("nominal", "short160", "plus5", CROSS[-1]):
            p = data[d, v, m, state]
            for k in ("L", "F", "E", "J", "angle_deg", "gain", "dP_Pa"):
                q[("" if state == "nominal" else state+"_")+k+str(m)] = float(p[k])
        for k in ("F", "L"):
            q["worst_"+k+str(m)] = max(data[d, v, m, s][k+"10"] for s in ALL)
    q["grid_gap"] = max(abs(data[d, v, 30, s]["L10"]-data[d, v, 40, s]["L10"]) for s in ALL)
    for k in ("E", "J", "F", "dP_Pa", "width_um", "clearance_um"):
        q["min_"+k] = min(float(r[k]) for r in rows)
        q["max_"+k] = max(float(r[k]) for r in rows)
    return q


def compare(data):
    summary_rows, pairs, groups = [], [], []
    for d in PRIORITY:
        arms = {v: summary(d, v, data) for v in REFERENCES}
        new = arms["balance"]
        for v in REFERENCES:
            q = arms[v]
            for suffix in ("", "30", "40"):
                cells = [(m, s) for m in MESHES if not suffix or str(m) == suffix for s in ALL]
                for k in ("L", "F"):
                    q["better_"+k+suffix] = sum(data[d, "balance", m, s][k+"10"] < data[d, v, m, s][k+"10"]
                                                for m, s in cells)
            for k in ("N", *SETS, "max_F", "max_E", "max_J", "dP_Pa40", "plus5_L30", "plus5_L40"):
                q["new_pct_"+k] = pct(new[k], q[k])
            for family in dict.fromkeys(data[d, v, 30, s]["group"] for s in ALL):
                rows = [data[d, v, m, s] for m in MESHES for s in ALL if data[d, v, m, s]["group"] == family]
                groups.append(dict(device=d, variant=v, group=family, count=len(rows),
                                   **{"max_"+k: max(float(r[k]) for r in rows) for k in
                                      ("L10", "E", "J", "F10", "dP_Pa")}))
            if v != "balance":
                for m in MESHES:
                    for s in ALL:
                        a, b = data[d, v, m, s], data[d, "balance", m, s]
                        pairs.append(dict(device=d, baseline=v, mesh=m, scenario=s,
                                          method="gap_from_MAC" if s == ALIAS else a["method"],
                                          old_L=a["L10"], new_L=b["L10"], pct_L=pct(b["L10"], a["L10"]),
                                          old_F=a["F10"], new_F=b["F10"], diff_F=b["F10"]-a["F10"]))
        summary_rows.extend(arms.values())
    return summary_rows, pairs, groups


def policies(front, direct, envelope):
    policy, paths = [], []
    for d in PRIORITY:
        bank = []
        _, nmax, wmax, _, _ = limits(d)
        for x in subset(front, d):
            t = x["tag"]
            seq = [q for q in subset(direct, d) if q["tag"] == t]
            l, f, b = values(d, seq)
            r = assess(d, reduce_cases(d, l, f, b))
            r.update(tag=t, old=max(np.delete(l, [5, 11])),
                     old_ok=int(np.max(reduce_cases(d, l, f, b)[4][:-2]) <= 1+TOL))
            bank.append(r)

        def save(label, pool, objective):
            r = min(pool, key=objective) if pool else {}
            keys = ("tag", "N", "W", "R", "score", "functional", "feasible", "protected")
            policy.append(dict(device=d, policy=label, count=len(pool),
                               **{k: r.get(k, "") for k in keys}))
            return r

        peak = lambda q: (q["W"], q["N"], q["R"])
        objective = lambda q: (-q["protected"], q["score"], q["N"], q["W"], q["R"])
        func = [r for r in bank if r["functional"]]
        valid = [r for r in bank if r["feasible"]]
        save("unconstrained", bank, peak)
        save("old5", [r for r in bank if r["old_ok"]], lambda q: (q["old"], q["N"]))
        save("functional", func, peak)
        save("nominal", valid, lambda q: (q["N"], q["W"]))
        save("minimax", valid, peak)
        save("no_feedback", [r for r in valid if r["tag"] != "local"], objective)
        save("per_grid", [r for r in valid if all(
            r["L0_"+m] <= min(float(history_row["L0_"+m]) for history_row in bank
                              if history_row["tag"] in ("joint", anchor(d, "guard")))*(1+TOL)
            for m in ("30", "40"))], objective)
        winner = save("balance", valid, objective)
        if winner["tag"] != next(q["tag"] for q in subset(front, d) if int(q["chosen"])):
            raise ValueError("The selected direct point is inconsistent")
        for method in ("z", "legacy", "tangent"):
            est = {q["tag"]: q for q in subset(envelope, d) if q["method"] == method}
            valid = [r for r in bank if est.get(r["tag"], {}).get("point", r["feasible"])]

            def predicted(q):
                p = est.get(q["tag"], q)
                return (-int(p["W"] <= wmax*(1+TOL)), p["score"], p["N"], p["W"], p["R"])
            save(method, valid, predicted)

        # Step function in TWO limits: all nonempty combinations of the observed N, R knots.
        for cap in sorted({nmax, *(r["N"] for r in func)}):
            for regret in sorted({r["R"] for r in func}):
                pool = [r for r in func if r["N"] <= cap and r["R"] <= regret]
                if pool:
                    x = min(pool, key=peak)
                    paths.append(dict(device=d, nominal_limit=cap, regret_limit=regret, count=len(pool),
                                      **{k: x[k] for k in ("tag", "N", "W", "R")}))
    return policy, paths


def work(folder=DATA):
    tables = {k: read(folder/f"balance_{k}.csv") for k in ("factors", "mac", "search", "replay")}
    out = []
    for d in PRIORITY:
        fac, mac, search, replay = (subset(q, d) for q in tables.values())
        if [len(x) for x in (fac, mac, search, replay)] != [426, 28, 67, 88]:
            raise ValueError("Budget mismatch")
        out.append(dict(device=d, n=len(search), unique=len({r["key"] for r in search}),
                        anchors=len([r for r in fac if r["rule"] == "anchor"]), R6=len(fac),
                        adjoint=14*12*7, MAC=len(mac), replay=sum(int(x["fresh_solves"]) for x in replay),
                        new_blocks=sum(int(x["new_blocks"]) for x in replay),
                        interrupt_r6=sum(float(q["seconds"])>600 for q in fac),
                        interrupt_mac=sum(float(q["seconds"])>600 for q in mac),
                        task_seconds=sum(float(q["seconds"]) for q in search),
                        median_r6=np.median([float(q["seconds"]) for q in fac]),
                        max_r6=max(float(x["residual"]) for x in fac),
                        max_replay=max(float(x["residual"]) for x in replay),
                        max_mac=max(float(x["residual_"+c]) for x in mac for c in "xy"),
                        peak_mib=max(float(x["peak_mib"]) for x in mac),
                        **{"median_mac"+m: np.median([float(q["seconds"]) for q in mac if q["mesh"] == m])
                           for m in ("30", "40")}))
    return out


def evidence(folder=DATA):
    def digest(f):
        b = f.read_bytes()
        if f.suffix in (".json", ".py"):
            b = b.replace(b"\r\n", b"\n")
        return hashlib.sha256(b).hexdigest()
    paths = sorted(p for pat in ("joint_*", "fab_*", "guard_*", "balance_*") for p in folder.glob(pat)
                   if p.suffix in (".npz", ".csv"))
    return dict(base=BASE, data={f.name: digest(f) for f in paths}, code={p.name: digest(p)
                for p in sorted(Path(__file__).parent.glob("balance_*.py"))})


def generate():
    errors, envelope, derivative = build()
    rows, pairs, groups = compare(panels())
    direct = read(DATA/"balance_direct.csv")
    front = read(DATA/"balance_front.csv")
    policy, paths = policies(front, direct, envelope)
    for q in rows:
        if q["variant"] == "balance":
            r, = [p for p in subset(front, q["device"]) if int(p["chosen"])]
            if q["key"] != r["key"] or abs(q["train"]-float(r["W"])) > 1.e-10:
                raise ValueError("Mismatch with frozen selection")
    return dict(summary=rows, comparison=pairs, groups=groups, paths=paths, policies=policy,
                errors=errors, envelope=envelope, derivative=derivative, cost=work(),
                **analyze(front, direct))


if __name__ == "__main__":
    for name, rows in generate().items():
        write_table(DATA/f"balance_{name}.csv", harmonize(rows))
    (DATA/"balance_evidence.json").write_text(json.dumps(evidence(), indent=2)+"\n", encoding="utf8")
