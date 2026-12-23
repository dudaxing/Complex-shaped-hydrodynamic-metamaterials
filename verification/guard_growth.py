"""Direct contrasts, wall and edit counterfactuals on three frozen complex concentrators."""
import argparse
from itertools import permutations
from pathlib import Path
import hashlib

import numpy as np
from reproduction import geometry
from .fab_mac import validate, specification, fingerprint, location
from .fab_panel import control, MODEL_DATA, read
from .guard_growth_fields import (ARMS, MESHES, DATA, DEV, ROOT, PROFILES, plan, experiment_id,
                                  geometry_id, partitions, ORD)
from .neighbor_fields import masks
from .tol_response import metrics, write_table, couple


GOAL = np.exp(.5)
FACTOR_NAMES = {"wall": ("core", "shell", "exterior"),
                **{s: ("inner", "middle", "outer") for s in PROFILES}}
EFFECTS = ("gain", "log_gain", "log_device", "log_control", "E", "J", "L",
           "E2", "J2", "L2", "scale", "angle", "skew", "b", "dP_Pa")
DIRECT = ("minus5", "nominal", "plus5", "short160")


def split(C):
    x, y, z, w = np.asarray(C).ravel()
    u, v = (x+w+1j*(z-y))/2, (x-w+1j*(z+y))/2
    a, b, phi = abs(u), abs(v), np.angle(u)
    if not a > b:
        raise ValueError("Core transfer must preserve orientation")
    return dict(a=a, b=b, scale=(a-GOAL)**2, angle=4*a*GOAL*np.sin(phi/2)**2,
                skew=b*(2*abs(u-GOAL)+b))


def admissible(tau, E, b, angle_deg):
    """Possible determinant gain at fixed E, b and angle given L<=tau, g>0."""
    if min(tau, E, b) < 0 or not np.all(np.isfinite([tau, E, b, angle_deg])):
        raise ValueError("Invalid tolerance or transfer")
    phi = np.radians(angle_deg)
    if E > tau:
        return None
    r = np.sqrt((tau-E)*(tau+E))-b
    if r < abs(GOAL*np.sin(phi)):
        return None
    center = GOAL*np.cos(phi)
    half = np.sqrt(max(0., r*r-(GOAL*np.sin(phi))**2))
    if center+half <= b:
        return None
    return tuple(np.sqrt(max(0., (a-b)*(a+b))) for a in (max(b, center-half), center+half))


def score(u, bg):
    # The inputs are depth-integrated, with matched depth in the reference.
    core, _, outer = masks(geometry, DEV)
    met = metrics(u, bg, bg, core, outer, GOAL*np.eye(2))
    x, y = u[core].mean(axis=0), bg[core].mean(axis=0)
    parts = split(x@np.linalg.inv(y))
    def logmag(A):
        sign, val = np.linalg.slogdet(A)
        if sign <= 0:
            raise ArithmeticError("Expected a positive determinant")
        return .5*val
    m, n = logmag(x), logmag(y)
    if (abs(m-n-np.log(met["gain"])) > 1.e-10
            or abs(met["J"]**2-sum(parts[k] for k in ("scale", "angle", "skew"))) > 1.e-11):
        raise ArithmeticError("Invalid transfer decomposition")
    cols = (*MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")
    return dict(**{k: met[k] for k in cols}, **{k+"2": met[k]**2 for k in ("L", "E", "J")},
                **parts, log_device=m, log_control=n, log_gain=m-n)


def direct_fields(fab, joint, secondary, m, pairs):
    ledger = {}
    for prefix, root in (("fab", fab), ("joint", joint), ("joint_secondary", secondary)):
        for r in read(DATA/(prefix+"_mac.csv")):
            if r["device"] == DEV and int(r["mesh"]) == m:
                ledger[r["key"], r["state"]] = root, r
    fields = {}
    for state in DIRECT[:-1]:
        fields["uniform", state] = control(fab.parent, m, state)
        for arm in ARMS:
            key = geometry_id(*pairs[arm])
            root, r = ledger[key, state]
            meta = dict(device=DEV, tag=r["tag"], mesh=m, state=state, key=key,
                        identity=fingerprint(), **specification(state))
            with np.load(location(root/r["role"], m, state, (DEV, r["tag"]))) as f:
                validate(f, meta)
                if f["field_sha256"].item() != r["field_sha256"]:
                    raise ValueError("Unmatched direct field")
                fields[arm, state] = f["fields"]
    return fields


def field_rows(root, m, pairs, keys, cases):
    with np.load(root/f"growth_{m}.npz", allow_pickle=False) as src:
        f = dict(src)
    fields = f["fields"]
    if (f["mesh"] != m or f["order"] != ORD or f["signature"] != experiment_id(pairs, cases)
            or fields.shape != (len(cases), 50, 50, 2, 2) or not np.isfinite(fields).all()
            or hashlib.sha256(fields.tobytes()).hexdigest() != f["field_sha"]
            or f["nblocks"] != 2*len(keys)):
        raise ValueError("Stale R6 experiment or bad checksum")
    logs = []
    for i, (kind, arm, mask) in enumerate(cases):
        item = {k: f[k][i] for k in ("residual", "flux", "reciprocity", "sealed", "seconds")}
        if (not 0 < item["seconds"] < np.inf or not 0 <= item["sealed"] < (50*m)**2
                or any(not 0 <= item[k] < 1.e-7 for k in ("residual", "flux", "reciprocity"))):
            raise ArithmeticError("Invalid R6 diagnostics")
        logs.append(dict(mesh=m, experiment=kind, arm=arm, mask=mask, **item,
                         field_sha=hashlib.sha256(fields[i].tobytes()).hexdigest()))
    return dict(zip(cases, fields, strict=True)), logs


def baseline():
    result = {}
    for arm, prefix in zip(ARMS, ("fab", "joint", "joint_secondary"), strict=True):
        for q in read(DATA/(prefix+"_panel.csv")):
            if q["device"] == DEV and q["variant"] == arm and q["scenario"] in DIRECT:
                result[int(q["mesh"]), arm, q["scenario"]] = q
    return result


def compare(row, ref, prefix=""):
    vals = np.array([float(ref[prefix+k]) for k in MODEL_DATA])
    if not np.allclose([row[k] for k in MODEL_DATA], vals, atol=1.e-10, rtol=0.):
        raise ArithmeticError(f"Different response from {ref['variant']} {ref['scenario']}")


def direct_rows(m, pairs, mac, ref):
    rows = []
    for arm in ARMS:
        for scenario in DIRECT:
            s = scenario if scenario != "short160" else "nominal"
            gap = .2 if scenario == "short160" else 0.
            metrics_ = score(*(couple(mac[t, s], 2., gap) for t in (arm, "uniform")))
            key = geometry_id(*pairs[arm])
            q = ref[m, arm, scenario]
            if q["key"] != key:
                raise ValueError("Published geometry does not match direct solution")
            compare(metrics_, q)
            rows.append(dict(mesh=m, arm=arm, scenario=scenario, key=key, **metrics_))
    return rows


def evaluate(m, pairs, mac, raw, ref):
    """Cross-process R6 anchoring for wall interventions, cross-design for edit interventions."""
    cubes, rows = {}, []
    zones, tiers = partitions()
    old = pairs["robust"]
    for kind in FACTOR_NAMES:
        for arm in ARMS if kind == "wall" else ARMS[1:]:
            sid, params = pairs[arm]
            changed = (sid != old[0]) | np.any(params != old[1], axis=-1)
            for method in ("R6", "anchored"):
                cube = {}
                for mask in range(8):
                    if kind == "wall":
                        u, bg = (raw["wall", t, mask] for t in (arm, "uniform"))
                        if method == "anchored":
                            u = mac[arm, "nominal"]+(u-raw["wall", arm, 0])
                            bg = mac["uniform", "nominal"]+(bg-raw["wall", "uniform", 0])
                    else:
                        p = 7 if kind == "plus5" else 0
                        bg = raw["wall", "uniform", p]
                        if mask in (0, 7):
                            u = raw["wall", arm if mask else "robust", p]
                        else:
                            u = raw[kind, arm, mask]
                        if method == "anchored":
                            u = mac["robust", kind]+(u-raw["wall", "robust", p])
                            bg = mac["uniform", kind]
                    val = score(2*u, 2*bg)
                    if method == "anchored":
                        if kind == "wall" and mask in (0, 7):
                            compare(val, ref[m, arm, "plus5" if mask else "nominal"], "estimate_")
                        elif kind != "wall" and mask == 0:
                            compare(val, ref[m, "robust", kind])
                    parts = zones if kind == "wall" else [p & changed for p in tiers]
                    count = sum(int(p.sum()) for j, p in enumerate(parts) if mask & (1 << j))
                    rows.append(dict(mesh=m, experiment=kind, arm=arm, method=method, mask=mask,
                                     activated=count, **val))
                    cube[mask] = val
                cubes[kind, arm, method] = cube
    return cubes, rows


def shapley(cube):
    vals = np.array([[cube[i][k] for k in EFFECTS] for i in range(8)])
    weights = np.zeros((3, len(EFFECTS)))
    for order in permutations(range(3)):
        idx = 0
        for j in order:
            add = idx | (1 << j)
            weights[j] += (vals[add]-vals[idx])/6
            idx = add
    if not np.allclose(weights.sum(axis=0), vals[7]-vals[0], atol=1.e-12, rtol=0.):
        raise ArithmeticError("Incomplete attribution")
    return weights


def effects(m, cubes):
    rows = []
    for (kind, arm, method), cube in cubes.items():
        values = shapley(cube)
        names = FACTOR_NAMES[kind]
        for j, name in enumerate(names):
            rows.append(dict(mesh=m, experiment=kind, arm=arm, method=method, factor=name,
                             **dict(zip(EFFECTS, values[j], strict=True))))
    return rows

def contrasts(m, exact, cubes):
    tab = {(q["arm"], q["scenario"]): q for q in exact}
    results = []
    base, peak = tab["robust", "nominal"], tab["robust", "plus5"]
    for arm in ARMS:
        n, p, s = (tab[arm, label] for label in ("nominal", "plus5", "short160"))
        dg = p["gain"]-n["gain"]
        lo, hi = admissible(peak["L"], p["E"], p["b"], p["angle_deg"])
        # With other quantities frozen, this interval enforces both the +5 loss
        # cap and the old absolute nominal gain error. It is local to this arm.
        radius = abs(base["gain"]-GOAL)
        low, high = max(GOAL-radius, lo-dg), min(GOAL+radius, hi-dg)
        step = p["log_device"]-n["log_device"]
        refstep = p["log_control"]-n["log_control"]
        anchor = cubes["wall", arm, "anchored"][7]
        row = dict(mesh=m, arm=arm, nominal_bias=n["gain"]-GOAL, increment=dg,
                   increment_per_um=dg/5, nominal_shift=n["gain"]-base["gain"],
                   interaction=dg-(peak["gain"]-base["gain"]), gap_shift=s["gain"]-n["gain"],
                   device_pct=100*np.expm1(step), control_pct=100*np.expm1(refstep),
                   nominal_pct_L=100*(n["L"]/base["L"]-1),
                   plus_pct_L=100*(p["L"]/peak["L"]-1), short_pct_L=100*(s["L"]/tab["robust", "short160"]["L"]-1),
                   limit_L=peak["L"], allowed_min=lo, allowed_max=hi,
                   conditional_min=low, conditional_max=high, conditional_feasible=int(low <= high),
                   anchored_L_error=anchor["L"]-p["L"], anchored_gain_error=anchor["gain"]-p["gain"])
        for k in ("gain", "E2", "J2", "L2", "scale", "angle", "skew"):
            row["change_"+k] = p[k]-peak[k]
        if arm != "robust":
            for kind in PROFILES:
                model = cubes[kind, arm, "anchored"][7]
                for k in ("L", "gain"):
                    row[kind+"_"+k+"_error"] = model[k]-tab[arm, kind][k]
        else:
            for kind in PROFILES:
                for k in ("L", "gain"):
                    row[kind+"_"+k+"_error"] = 0.
        results.append(row)
    return results


def report(root, fab, joint, secondary):
    pairs, keys, cases = plan()
    ref = baseline()
    tables = {name: [] for name in ("cost", "mac", "cube", "effects", "contrast")}
    for m in MESHES:
        mac = direct_fields(fab, joint, secondary, m, pairs)
        raw, logs = field_rows(root, m, pairs, keys, cases)
        direct = direct_rows(m, pairs, mac, ref)
        cubes, rows = evaluate(m, pairs, mac, raw, ref)
        tables["cost"].extend(logs)
        tables["mac"].extend(direct)
        tables["cube"].extend(rows)
        tables["effects"].extend(effects(m, cubes))
        tables["contrast"].extend(contrasts(m, direct, cubes))
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--fab", type=Path, default=Path("output/Fab1"))
    parser.add_argument("--joint", type=Path, default=Path("output/Joint1"))
    parser.add_argument("--secondary", type=Path, default=Path("output/JointB"))
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args()
    results = report(args.root, args.fab, args.joint, args.secondary)
    args.out.mkdir(exist_ok=True, parents=True)
    for label, rows in results.items():
        write_table(args.out/f"guard_growth_{label}.csv", rows)
        print(label, len(rows))
