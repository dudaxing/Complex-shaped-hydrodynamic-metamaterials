"""Offline cross-arm comparisons for the frozen equal-budget experiment."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .floor_model import (ARMS, ORDER, OLD, SLOTS, DIMS, MESHES,
                          report, grade, constants, values, reduce, anchor, DATA, TOL, read)
from .floor_select import pick, fronts
from .floor_policy import decisions, ladder
from .balance_analysis import panels as predecessors, ALL, SETS, ALIAS, REFERENCES
from .balance_archive import harmonize
from .balance_model import function, STATES, SPECIAL, write_table
from .fab_panel import DIRECT, MODEL_DATA
from .guard_error import compare
from .guard_analysis import pct

BASE = "3446bedeab96f74a0a595c10c08375d8c69bf40d"
VERSIONS = (*REFERENCES, *ARMS)
GROUPS = dict(train=STATES, first5=STATES[:-1], mac=DIRECT, supported=SETS["fourteen"],
              crossed=SETS["cross"], mild=SETS["mild"], holdout=SETS["holdout"],
              extra=tuple(x for x in SETS["holdout"] if x in SETS["fourteen"]),
              prediction=tuple(s for s in ALL if s not in SETS["fourteen"]), all57=ALL)


def records(k, dest=DATA):
    return read(dest/f"floor_{k}.csv")


def panel(dest=DATA):
    old = predecessors()
    data = {}
    for idx, raw in old.items():
        q = dict(raw)
        q["F"], q["L"] = q["F10"], q["L10"]
        if idx[3] == ALIAS:
            q["method"] = "gap_from_MAC"
        data[idx] = q
    for q in records("panel", dest):
        d, v, m, s = q["device"], q["variant"], int(q["mesh"]), q["scenario"]
        if (d, v, m, s) in data or v not in ARMS:
            raise ValueError("Repeated observation")
        data[d, v, m, s] = q
    expected = {(d, v, m, s) for d in ORDER for v in VERSIONS for m in MESHES for s in ALL}
    if set(data) != expected:
        raise ValueError("Missing or unexpected observation")
    for (d, v, m, s), q in data.items():
        ref = data[d, "balance", m, s]
        if (any(ref[k] != q[k] for k in ("method", "geometry", "group", "height_um", "gap_um"))
                or q["key"] != data[d, v, 30, "nominal"]["key"]):
            raise ValueError("Inconsistent layout or process")
        for k in (*MODEL_DATA, "F", "width_um", "clearance_um"):
            q[k] = float(q[k])
        if (not abs(q["L"]-np.hypot(q["E"], q["J"])) < 1.e-9 or
                not abs(q["F"]-function(d, q["E"], q["angle_deg"], q["gain"])) < 1.e-9):
            raise ArithmeticError("Hydraulic definition changed")
    return data


def summarize(d, v, data):
    q = lambda m, s: data[d, v, m, s]
    out = dict(device=d, variant=v, key=q(30, "nominal")["key"])
    for label, subset in GROUPS.items():
        where = [(m, s) for m in MESHES for s in subset]
        for k in ("L", "F"):
            m, s = max(where, key=lambda i: q(*i)[k])
            out[label+"_"+k] = q(m, s)[k]
            out[label+"_"+k+"_case"] = f"M{m}/{s}"
    for m in MESHES:
        for name, s in (("N", "nominal"), ("D", "short160"), ("A", "plus5"), ("X", SPECIAL)):
            for k in ("L", "E", "J", "F", "gain", "angle_deg", "dP_Pa"):
                out[f"{name}_{k}{m}"] = q(m, s)[k]
        for k in ("L", "F"):
            out["worst_"+k+str(m)] = max(q(m, s)[k] for s in ALL)
    out["N"] = max(q(m, "nominal")["L"] for m in MESHES)
    out["W"] = out["train_L"]
    out["S"] = max(q(m, "short160")["F"]/data[d, "balance", m, "short160"]["F"] for m in MESHES)
    out["R"] = max(q(m, s)["L"]/data[d, "balance", m, s]["L"] for m in MESHES for s in STATES[1:])
    out["X"] = max(q(m, SPECIAL)["L"]/data[d, "balance", m, SPECIAL]["L"] for m in MESHES)
    out["grid"] = max(abs(q(30, s)["L"]-q(40, s)["L"]) for s in ALL)
    for k in ("width_um", "clearance_um", "dP_Pa"):
        out["min_"+k] = min(q(m, s)[k] for m in MESHES for s in ALL)
    out["max_dP_Pa"] = max(q(m, s)["dP_Pa"] for m in MESHES for s in ALL)
    return out


def comparisons(data):
    summary, paired, transfer = [], [], []
    for d in ORDER:
        arms = {v: summarize(d, v, data) for v in VERSIONS}
        where = [(m, s) for m in MESHES for s in ALL]
        for v, result in arms.items():
            for a in ("balance", "full"):
                for k in (*DIMS, "all57_L", "all57_F", "supported_L", "crossed_L", "holdout_L",
                          "prediction_L", "extra_L", "mac_L", "first5_L", "mild_L"):
                    result["vs_"+a+"_"+k] = pct(result[k], arms[a][k])
                for k in ("L", "F"):
                    changes = [data[d, v, m, s][k]-data[d, a, m, s][k] for m, s in where]
                    result["better_"+a+"_"+k] = sum(x < -1.e-10 for x in changes)
                    result["worse_"+a+"_"+k] = sum(x > 1.e-10 for x in changes)
            summary.append(result)
            if v != "full":
                for m, s in where:
                    x, y = data[d, v, m, s], data[d, "full", m, s]
                    paired.append(dict(device=d, reference=v, mesh=m, scenario=s, method=x["method"],
                                       baseline_L=x["L"], full_L=y["L"], pct_L=pct(y["L"], x["L"]),
                                       baseline_F=x["F"], full_F=y["F"], change_F=y["F"]-x["F"]))
            if v in ARMS:
                for m, s in where:
                    if s not in ("minus5", "mix_minus_1560_0"):
                        continue
                    x = data[d, v, m, s]
                    f = function(d, *[float(x["estimate_"+k]) for k in ("E", "angle_deg", "gain")])
                    transfer.append(dict(device=d, arm=v, mesh=m, scenario=s, L=x["L"], F=x["F"],
                                         predicted_L=float(x["estimate_L"]), predicted_F=f,
                                         err_L=abs(float(x["estimate_L"])-x["L"]), err_F=abs(f-x["F"])))
    return summary, paired, transfer

def choose_id(row):
    return row["arm"]+"_"+row["tag"] if row["tag"] in SLOTS else row["tag"]


def aggregate(d, a, front, search, calls, factors, shots):
    f = [q for q in front if q["device"] == d and q["arm"] == a]
    tag = lambda key: next(x for x in f if x["tag"] == key)
    point = lambda x: {k: x[k] for k in DIMS}
    win = pick(f)
    if not win or not int(win["chosen"]):
        raise ValueError("Decision changed")
    new = [tag(t) for t in SLOTS]
    native = pick([dict(q, **{k[7:]: v for k, v in q.items() if k.startswith("native_")}) for q in f])
    chosen = tag(native["tag"])
    valid = pick(new)
    controls = pick([q for q in f if q["tag"] != "refine"])
    nvalid = sum(int(q["feasible"]) for q in new)
    ordered = [q for q in search if q["device"] == d and q["arm"] == a]
    nominations = [q for q in ordered if q["slot"]]
    mac = [q for q in calls if q["device"] == d and q["arm"] == a]
    r6 = [q for q in factors if q["device"] == d and q["arm"] == a]
    if [len(p) for p in (f, ordered, nominations, mac, r6)] != [13, 40, 2, 16, 264]:
        raise ValueError("Budget mismatch")
    trial, refine = new
    record = dict(device=d, arm=a, tag=win["tag"], key=win["key"], **point(win),
                  score=win["score"], rho=win["rho"], binding=win["binding"],
                  no_feedback=controls["tag"], feedback_score_change=float(win["score"])-float(controls["score"]),
                  native_choice=chosen["tag"], native_pass=chosen["feasible"], native_S=chosen["S"],
                  native_W=chosen["W"], native_N=chosen["N"], native_X=chosen["X"],
                  new_choice=valid["tag"] if valid else "", new_count=nvalid,
                  new_functional=sum(int(q["functional"]) for q in new),
                  new_protected=sum(int(q["protected"]) for q in new),
                  trial_key=trial["key"], refine_key=refine["key"], active_S_mesh=max(
                      (30, 40), key=lambda m: float(shots[d, a, win["tag"], m, "short160"]["F"])/
                      float(shots[d, a, "local", m, "short160"]["F"])),
                  unique=len({r["key"] for r in ordered}), common_eligible=sum(int(q["common_feasible"]) for q in ordered),
                  native_eligible=sum(int(q["feasible"]) for q in ordered), R6=len(r6), MAC=len(mac), adjoint=4*12*7*2,
                  max_R6=max(float(q["residual"]) for q in r6),
                  max_MAC=max(float(q["residual_"+c]) for q in mac for c in "xy"),
                  peak_mib=max(float(q["peak_mib"]) for q in mac),
                  median_R6=np.median([float(q["seconds"]) for q in r6]), **{
                      "median_MAC"+m: np.median([float(q["seconds"]) for q in mac if q["mesh"] == m])
                      for m in ("30", "40")})
    for k in DIMS:
        record["trial_"+k], record["refine_"+k] = trial[k], refine[k]
    return record


def frontier(d, front, shots):
    # This union is only a diagnostic; none of the three arms gets the other arms' slots.
    bank = {}
    for r in front:
        if r["device"] != d:
            continue
        vals = [shots[d, r["arm"], r["tag"], m, s] for m in MESHES for s in STATES]
        scores = report(d, "full", reduce(d, "full", *values(d, vals)))
        if any(abs(float(r[k])-scores[k]) > 1.e-10 for k in (*DIMS, "score", "gate")):
            raise ValueError("Direct score changed")
        q = dict(device=d, name=choose_id(r), key=r["key"], **scores)
        for m in MESHES:
            q[f"short{m}"] = float(shots[d, r["arm"], r["tag"], m, "short160"]["F"])
        if q["key"] in bank:
            p = bank[q["key"]]
            if max(abs(q[k]-p[k]) for k in DIMS) > 1.e-8:
                raise ArithmeticError("Repeated geometry disagrees")
            if r["tag"] in SLOTS:
                p["name"] += "/"+choose_id(r)
        else:
            bank[q["key"]] = q
    rows = list(bank.values())
    fronts(rows)
    _, n, base, caps, _, _, w = constants(d, "full")
    joint = np.array([float(shots[d, "full", "joint", m, "short160"]["F"]) for m in MESHES])
    aspir = np.maximum(caps-joint, 0.)
    for r in rows:
        f = np.array([r[f"short{m}"] for m in MESHES])
        ix = aspir > 0
        r["toward_joint"] = float(np.min((caps[ix]-f[ix])/aspir[ix])) if ix.all() else ""
        r["nominal_ok"] = int(r["N"] <= n*(1+TOL))
        r["target_ok"] = int(r["W"] <= w*(1+TOL) and r["N"] <= n*(1+TOL))
        r["feasible_front"] = int(r["feasible"] and r["front"])
    pool = [r for r in rows if r["functional"] and r["nominal_ok"]]
    paths = []
    for scale in sorted({.95, .97, .98, .99, 1., 1.01, 1.02, 1.05, 1.10, *(r["S"] for r in pool)}):
        for nominal in sorted({n, max(base[[0, 6]]), *(r["N"] for r in pool)}):
            points = [r for r in pool if r["S"] <= scale*(1+TOL) and r["N"] <= nominal*(1+TOL)]
            hit = min(points, key=lambda r: (r["W"], r["score"]), default={})
            paths.append(dict(device=d, Smax=scale, Nmax=nominal, count=len(points),
                              **{k: hit.get(k, "") for k in ("name", *DIMS, "target_ok")}))
    return rows, paths


def errors(dest, search, shots, front):
    out, proposals = [], []
    with np.load(dest/"floor_observations.npz", allow_pickle=False) as file:
        for q in search:
            d, a, t = q["device"], q["arm"], q["slot"]
            if not t:
                continue
            label = q["label"]
            true, = [r for r in front if (r["device"], r["arm"], r["tag"]) == (d, a, t)]
            if q["key"] != true["key"]:
                raise ValueError("Proposal mismatch")
            goal = file[d+"__goal"]
            for mode in ("z", "legacy", "tangent"):
                z = file[d+"__"+a+"_"+label+"__"+mode]
                pred = grade(d, "full", z, goal)
                meta = dict(device=d, arm=a, tag=t, key=q["key"], label=label, method=mode)
                proposals.append(dict(**meta, predicted=pred["feasible"], actual=true["feasible"],
                                      **{"pred_"+k: pred[k] for k in (*DIMS, "gate", "score")},
                                      **{k: true[k] for k in (*DIMS, "gate", "score")}))
                for v, (m, s) in zip(z, ((m, s) for m in MESHES for s in STATES), strict=True):
                    actual = shots[d, a, t, m, s]
                    out.append(dict(**meta, mesh=m, scenario=s, **compare(d, v, goal, actual)))
    return out, proposals


def generate(dest=DATA):
    data = panel(dest)
    summary, paired, transfer = comparisons(data)
    logs, front, search, mac, factors = (records(k, dest) for k in ("direct", "front", "search", "mac", "factors"))
    shots = {(q["device"], q["arm"], q["tag"], int(q["mesh"]), q["scenario"]): q for q in logs}
    if len(shots) != 2808 or len(logs) != len(shots):
        raise ValueError("Incomplete MAC observations")
    outcomes, union, paths = [], [], []
    for d in ORDER:
        for a in ARMS:
            result = aggregate(d, a, front, search, mac, factors, shots)
            observed, = [q for q in summary if q["variant"] == a and q["device"] == d]
            if result["key"] != observed["key"] or any(
                    abs(float(result[k])-observed[k]) > 1.e-9 for k in DIMS):
                raise ValueError("Expanded verification differs from selection")
            outcomes.append(result)
        items, series = frontier(d, front, shots)
        union.extend(items)
        paths.extend(series)
    err, proposals = errors(dest, search, shots, front)
    return dict(summary=summary, comparison=paired, transfer=transfer, outcomes=outcomes,
                union=union, paths=paths, errors=err, proposals=proposals,
                switches=list(decisions(front, shots)), ladder=list(ladder(dest, front, shots)))


def evidence(dest=DATA):
    def digest(p):
        x = p.read_bytes()
        if p.suffix in (".py", ".json"):
            x = x.replace(b"\r\n", b"\n")
        return hashlib.sha256(x).hexdigest()
    data = sorted(p for glob in ("floor_*", "balance_*", "guard_*", "joint_*", "fab_*")
                  for p in dest.glob(glob) if p.suffix in (".csv", ".npz"))
    return dict(base=BASE, data={p.name: digest(p) for p in data}, code={
        p.name: digest(p) for p in sorted(Path(__file__).parent.glob("floor_*.py"))})


if __name__ == "__main__":
    for k, rows in generate().items():
        write_table(DATA/f"floor_{k}.csv", harmonize(rows))
    (DATA/"floor_evidence.json").write_text(json.dumps(evidence(), indent=2)+"\n", encoding="utf8")
