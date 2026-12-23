"""Matched comparison using the same process background, 53 scenarios and two grids."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .guard_model import PRIORITY, STARTS, SLOTS, TOL, names, reference, function, history
from .guard_error import build
from .guard_archive import harmonize
from .joint_front import staircase
from .joint_search import CASES, MESHES
from .joint_panel import ALIAS
from .fab_panel import DATA, STRESS, DIRECT, SUPPORTED, MILD, MODEL_DATA, read
from .tol_response import write_table

TRAIN = tuple(dict.fromkeys(s for _, s in CASES))
ARMS = (*STARTS, "guard")
SETS = dict(W=STRESS, direct=DIRECT, nine=SUPPORTED, ten=(*SUPPORTED, ALIAS), train=TRAIN,
            mild=MILD, holdout=tuple(s for s in STRESS if s not in TRAIN), enhanced=STRESS)
BASE = "2381070c0714d89bdb86f591bd1662c808c9f499"


def subset(rows, d):
    return [q for q in rows if q["device"] == d]


def pct(a, b):
    return 100*(float(a)/float(b)-1)


def panels(folder=DATA):
    """Joint primary, joint alternative and Fab baseline are never re-selected on the new outcomes."""
    out = {}
    for v, filename in zip(ARMS, ("fab_panel", "joint_panel", "joint_secondary_panel", "guard_panel"), strict=True):
        rows = read(folder/(filename+".csv"))
        if v == "fab":
            rows = [q for q in rows if q["variant"] == "robust"]
        lut = {(r["device"], int(r["mesh"]), r["scenario"]): r for r in rows}
        if len(lut) != len(rows) or set(lut) != {(d, m, s) for d in PRIORITY for m in MESHES for s in STRESS}:
            raise ValueError("Incomplete panel")
        for d in PRIORITY:
            training = history(d, v) if v != "guard" else subset(read(folder/"guard_direct.csv"), d)
            extra = {(int(q["mesh"]), q["scenario"]): q for q in training if q["key"] == lut[d, 30, "nominal"]["key"]}
            if (set(extra) != set(CASES) or
                    sum(q["key"] == lut[d, 30, "nominal"]["key"] for q in training) != len(CASES)):
                raise ValueError("Unknown training geometry")
            for m in MESHES:
                for s in STRESS:
                    q = lut[d, m, s]
                    a = extra[m, s] if s in TRAIN else q
                    if q["key"] != extra[m, "nominal"]["key"] or int(q["strict"]) != 1:
                        raise ValueError("Panel signature or manufacturing mismatch")
                    compare_keys = ("method", "group", "geometry", "height_um", "gap_um")
                    if v != "fab" and any(q[k] != out[d, "fab", m, s][k] for k in compare_keys):
                        raise ValueError("Mismatched process metadata")
                    if not np.isfinite([float(r[k]) for r in (a, q) for k in MODEL_DATA]).all():
                        raise ArithmeticError("Non-finite process data")
                    if s != ALIAS and any(abs(float(a[k])-float(q[k])) > 1.e-9 for k in MODEL_DATA):
                        raise ValueError("Inconsistent MAC channel")
                    if not abs(float(q["L"])-np.hypot(float(q["E"]), float(q["J"]))) < 1.e-10:
                        raise ArithmeticError("Loss mismatch")
                    def F(r):
                        return function(d, float(r["E"]), float(r["angle_deg"]), float(r["gain"]))
                    out[d, v, m, s] = {**q, "F": F(q), "F10": F(a), "L10": float(a["L"])}
    return out


def summary(d, v, data):
    rows = [data[d, v, m, s] for m in MESHES for s in STRESS]
    q = dict(device=d, variant=v, key=rows[0]["key"])
    q["N"] = max(float(data[d, v, m, "nominal"]["L"]) for m in MESHES)
    for name, states in SETS.items():
        col = "L10" if name in ("ten", "train", "enhanced") else "L"
        top = max((r for r in rows if r["scenario"] in states), key=lambda r: float(r[col]))
        q[name] = float(top[col])
        q[name+"_case"] = "M"+str(top["mesh"])+"/"+top["scenario"]
    for m in MESHES:
        p = data[d, v, m, "nominal"]
        for k in ("L", "F", "E", "J", "angle_deg", "gain", "dP_Pa"):
            q[k+str(m)] = float(p[k])
        plus = data[d, v, m, "plus5"]
        for k in ("L", "F", "E", "J", "gain", "angle_deg"):
            q["plus_"+k+str(m)] = float(plus[k])
        for k in ("F", "L"):
            q["worst_"+k+str(m)] = max(float(data[d, v, m, s][k]) for s in STRESS)
            q["supported_"+k+str(m)] = max(float(data[d, v, m, s][k+"10"]) for s in SETS["ten"])
    q["grid_gap"] = max(abs(float(data[d, v, 30, s]["L"])-float(data[d, v, 40, s]["L"])) for s in STRESS)
    for k in ("E", "J", "F", "dP_Pa", "width_um", "clearance_um"):
        q["min_"+k] = min(float(r[k]) for r in rows)
        q["max_"+k] = max(float(r[k]) for r in rows)
    return q


def compare(data):
    summary_rows, pairs, groups = [], [], []
    for d in PRIORITY:
        arms = {v: summary(d, v, data) for v in ARMS}
        new = arms["guard"]
        for v in ARMS:
            q = arms[v]
            for suffix in ("", "30", "40"):
                cells = [(m, s) for m in MESHES if not suffix or str(m) == suffix for s in STRESS]
                for k in ("L", "F"):
                    q["better_"+k+suffix] = sum(float(data[d, "guard", m, s][k]) < float(data[d, v, m, s][k])
                                                 for m, s in cells)
            for k in ("N", *SETS, "max_F", "max_E", "max_J", "dP_Pa40", "plus_L30", "plus_L40"):
                q["new_pct_"+k] = pct(new[k], q[k])
            for family in dict.fromkeys(data[d, v, 30, s]["group"] for s in STRESS):
                rows = [data[d, v, m, s] for m in MESHES for s in STRESS if data[d, v, m, s]["group"] == family]
                groups.append(dict(device=d, variant=v, group=family, count=len(rows),
                                   **{"max_"+k: max(float(r[k]) for r in rows) for k in ("L", "E", "J", "F", "dP_Pa")}))
            if v != "guard":
                for m in MESHES:
                    for s in STRESS:
                        a, b = data[d, v, m, s], data[d, "guard", m, s]
                        pairs.append(dict(device=d, baseline=v, mesh=m, scenario=s, method=a["method"],
                                          old_L=a["L"], new_L=b["L"], pct_L=pct(b["L"], a["L"]),
                                          old_F=a["F"], new_F=b["F"], diff_F=float(b["F"])-float(a["F"])))
        summary_rows.extend(arms.values())
    return summary_rows, pairs, groups


def paths_and_policies(front, search, envelope):
    steps, choices = [], []
    for d in PRIORITY:
        direct = subset(front, d)
        if tuple(r['tag'] for r in direct) != (*STARTS, *SLOTS, 'update'):
            raise ValueError('Unexpected shortlist order')

        def lower(level, pool, valid, x="N", y="W"):
            rows = [r for r in pool if valid(r)]
            pts = [[float(r[x]), float(r[y])] for r in rows]
            for i in staircase(pts):
                row = rows[int(i)]
                steps.append(dict(device=d, level=level, tag=row.get("tag", row["label"]),
                                  label=row["label"], N=pts[i][0], W=pts[i][1], key=row["key"]))
        for label, bank in (("search", subset(search, d)), ("initial", direct[:-1]), ("final", direct)):
            lower(label, bank, lambda q: int(q["feasible"]))
        lower("unconstrained", direct, lambda q: True)
        lower("predicted", direct, lambda q: int(q["pred_feasible"]), "pred_N", "pred_W")
        cap = reference(d)[2]
        for policy, indices in (("open", []), ("nominal", [0, 1]), ("function", list(range(6))),
                                ("without_growth", [j for j in range(len(cap)) if j not in (6, 7)]),
                                ("full", list(range(len(cap))))):
            valid = [r for r in direct if all(float(r[names(d)[i]]) <= cap[i]*(1+TOL) for i in indices)]
            winner = min(valid, key=lambda r: (float(r["W"]), float(r["N"])))
            choices.append(dict(device=d, policy=policy, count=len(valid), **{k: winner[k] for k in
                               ("tag", "N", "W", "feasible", "binding", "max_ratio")}))
        for mode in ("z", "legacy", "tangent"):
            pool = {q["tag"]: q for q in subset(envelope, d) if q["method"] == mode}
            # Known anchors use verified scores in every decision.
            for arm in direct[:3]:
                pool[arm["tag"]] = dict(N=arm["N"], W=arm["W"], point=arm["feasible"])
            valid = [r for r in direct if int(pool[r["tag"]]["point"])]
            winner = min(valid, key=lambda r: tuple(float(pool[r["tag"]][k]) for k in ("W", "N")))
            choices.append(dict(device=d, policy=mode, count=len(valid), **{k: winner[k] for k in
                               ("tag", "N", "W", "feasible", "binding", "max_ratio")}))
    return steps, choices


def work(folder=DATA):
    tables = {k: read(folder/f"guard_{k}.csv") for k in ("factors", "mac", "search", "replay")}
    out = []
    for d in PRIORITY:
        fac, mac, search, replay = (subset(q, d) for q in tables.values())
        if [len(x) for x in (fac, mac, search, replay)] != [354, 28, 55, 88]:
            raise ValueError("Budget mismatch")
        out.append(dict(device=d, n=len(search), unique=len({r["key"] for r in search}),
                        anchors=len([r for r in fac if r["rule"] == "anchor"]), R6=len(fac),
                        adjoint=14*10*7, MAC=len(mac), replay=sum(int(x["fresh_solves"]) for x in replay),
                        new_blocks=sum(int(x["new_blocks"]) for x in replay),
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
    paths = sorted(p for pat in ("joint_*", "fab_*", "guard_*") for p in folder.glob(pat)
                   if p.suffix in (".npz", ".csv"))
    return dict(base=BASE, data={f.name: digest(f) for f in paths}, code={p.name: digest(p)
                for p in sorted(Path(__file__).parent.glob("guard_*.py"))})


def generate(folder=DATA):
    errors, envelope, derivative = build(folder)
    summary_rows, pairs, groups = compare(panels(folder))
    steps, choices = paths_and_policies(read(folder/"guard_front.csv"), read(folder/"guard_search.csv"), envelope)
    return dict(summary=summary_rows, comparison=pairs, groups=groups, paths=steps, policies=choices,
                errors=errors, envelope=envelope, derivative=derivative, cost=work(folder))


if __name__ == "__main__":
    for name, rows in generate().items():
        write_table(DATA/f"guard_{name}.csv", harmonize(rows))
    (DATA/"guard_evidence.json").write_text(json.dumps(evidence(), indent=2)+"\n", encoding="utf8")
