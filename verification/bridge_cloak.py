"""Anchored R6 replay, direct corner checks, inversion parity and cross-region interaction."""
import argparse
from functools import lru_cache
from pathlib import Path
import numpy as np
from reproduction import geometry
from .balance_nom import score
from .bridge_cloak_fields import (ANCHORS, BITS, CHANNELS, DATA, DEVICE, MESHES, ROOT,
                                  geometry_id, layouts)
from .coop_challenge import LAYERS
from .fab_panel import BG, control, location, read, uniform
from .floor_cloak import model_fields
from .floor_panel import process
from .neighbor_fields import masks, observation
from .tol_direct import _hash
from .tol_response import couple, write_table

STATES = LAYERS["plus17"]
PRIMARY = ("nominal", "plus5")
LABEL = {"mix_plus_1640": "mix_plus_1640_0", "mix_minus_1640": "mix_minus_1560_80",
         "mix_minus_1560": "mix_minus_1560_0"}
BASE = tuple(f"R{i}" for i in range(16))
COMMON = (*BASE, "M3", "M4", "M12", "add7", "fix7", "add15", "fix15",
          "lift8", "lift11")
EXTRA = ("M8", "add12", "fix12", "add11", "fix11")
PARTS = ("even", "odd", "core")


@lru_cache(None)
def signatures():
    log = {}
    for label in ("floor", "coop", "coop_plus", "coop_shell", "coop_second"):
        for row in read(DATA/f"{label}_mac.csv"):
            m, state, key = int(row["mesh"]), row["state"], row["key"]
            log.setdefault((label, m, state, key), set()).add(row["field_sha256"])
    return log


def stored(base, mesh, src, mask, specs):
    """Only consume the released MAC field for the exact layout, channel and map."""
    state = LABEL.get(src, src)
    if mask is None and src not in ("mix_plus_1640", "plus2_shell"):
        return control(base, mesh, state)
    key = geometry_id(*(uniform() if mask is None else specs[mask]))
    if src in ("mix_plus_1640", "plus2_shell"):
        shell = src == "plus2_shell"
        label = "coop_shell" if shell else "coop_plus"
        root = base/("Coop1_shell" if shell else "Coop1_plus")
        bg = (DEVICE, "background") if shell else BG
        name = bg if mask is None else (DEVICE, ANCHORS[mask])
    elif mask == 8:
        label, root, name = "coop_second", base/"Coop1_second", (DEVICE, "coop")
    elif mask == 0:
        label, name = "floor", (DEVICE, "robust")
        root = base/"Floor1_full"/("trials" if src == "nominal" else "checks")
    else:
        arm, slot = ANCHORS[mask].split("_")
        label, name = "coop", (DEVICE, slot)
        root = base/("Coop1_"+arm)/("checks" if src in ("minus5", "mix_minus_1560") else "trials")
    with np.load(location(root, mesh, state, name)) as f:
        u = f["fields"]
        if not (f["mesh"] == mesh and f["key"] == key and f["state"] == state
                and _hash(u) in signatures()[label, mesh, state, key]
                and f["field_sha256"] == _hash(u) and np.max(f["residuals"]) < 1.e-7):
            raise ValueError("Direct fields changed")
    return u


def blend(raw, mac, i, j):
    """Three measured corners, with or without the mixed increment computed by R6."""
    y = mac[i]+mac[j]-mac[0]
    return y, y+(raw[i+j]-raw[i]-raw[j]+raw[0])


def experiments(raw, mac):
    result = {f"R{m}": (m, mac[0]+(a-raw[0])) for m, a in enumerate(raw)}
    for k in (3, 4, 12):
        result[f"M{k}"] = k, mac[k]

    def add(i, j):
        a, b = blend(raw, mac, i, j)
        result[f"add{i+j}"] = i+j, a
        result[f"fix{i+j}"] = i+j, b
    add(3, 4)
    add(3, 12)
    # Use the B increment on A as a substitute when the isolated B field is unavailable.
    for k, tag in ((0, "lift8"), (3, "lift11")):
        result[tag] = k+8, mac[k]+mac[12]-mac[4]+((raw[k+8]-raw[k])-(raw[12]-raw[4]))
    if 8 in mac:
        result["M8"] = 8, mac[8]
        add(4, 8)
        add(3, 8)
    if tuple(result) != (COMMON+EXTRA if 8 in mac else COMMON):
        raise ArithmeticError("Study order mismatch")
    return result


def parts(u, bg):
    core, _, ext = masks(geometry, DEVICE)
    if not (np.array_equal(ext, ext[::-1, ::-1]) and np.array_equal(core, core[::-1, ::-1])):
        raise ValueError("Inversion-asymmetric regions")
    z = observation(u, bg, core, ext)
    x, c = z[:-2], z[-2:]-np.exp(-1.)*np.eye(2)
    rev = x.reshape(-1, 2, 2)[::-1].reshape(-1, 2)
    return (x+rev)*.5, (x-rev)*.5, c


def gram(vectors):
    return np.stack([u.T@u for u in (np.hstack(q) for q in zip(*vectors, strict=True))])


def interaction(vectors, obs, names):
    """Quadratic mean and largest-eigenvalue splitting, including non-additive fields."""
    values = {}
    for part, cols in zip(PARTS, zip(*(vectors[k] for k in names), strict=True), strict=True):
        h, x, y, xy = cols
        a, b, cross = x-h, y-h, xy-x-y+h
        da, db = np.linalg.norm(a), np.linalg.norm(b)
        ip = np.sum(a*b)
        values.update({part+"_dot": ip, part+"_cos": ip/(da*db),
                       part+"_amplitude": np.linalg.norm(xy-h)/(da+db),
                       part+"_field": np.sum((h+a+b+.5*cross)*cross)})
    h, a, b, c = (obs[k] for k in names)
    mixed = lambda q: c[q]-a[q]-b[q]+h[q]
    for k in ("L2", "E2", "J2"):
        values[k] = mixed(k)
    for group, cols, key in (("outer", PARTS[:2], "E2"), ("inside", PARTS[2:], "J2")):
        values["split_"+group] = values[key]-sum(values[p+"_dot"]+values[p+"_field"] for p in cols)
    return values


def diagnose(vectors, observed):
    probes = [("remote", "R1", "R2", "R3"), ("local", "R4", "R8", "R12"),
              ("cross", "R3", "R12", "R15"), ("cross_fix", "M3", "M12", "fix15"),
              ("cross_first", "M3", "M4", "fix7"), ("cross_lift", "M3", "lift8", "lift11")]
    if "M8" in observed:
        probes.extend([("local_actual", "M4", "M8", "M12"), ("cross_second", "M3", "M8", "fix11")])
    for label, a, b, pair in probes:
        names = ("R0", a, b, pair)
        yield dict(group=label, a=a, b=b, pair=pair, **interaction(vectors, observed, names))


def relative(results):
    y = {}
    for row in results:
        y.setdefault(row["method"], []).append(row)
    for method, rows in y.items():
        v = dict(method=method, n=len(rows), key=rows[0]["key"], mask=rows[0]["mask"])
        for k in ("E", "L"):
            obs = lambda x: x[k+"_diff"]
            worst = max(rows, key=lambda r: r[k+"_ratio"])
            v.update({k+"_peak": max(r[k] for r in rows), k+"_max_ratio": worst[k+"_ratio"],
                      k+"_state": f'M{worst["mesh"]}/{worst["scenario"]}',
                      k+"_max_change": max(map(obs, rows)), k+"_worse": sum(obs(r) > 1.e-12 for r in rows)})
        v["nominal"] = max(r["L"] for r in rows if r["scenario"] == "nominal")
        yield v


def study(root):
    specs = layouts()
    matched = {(int(q["mesh"]), q["scenario"], q["variant"]): q
               for q in read(DATA/"coop_matched.csv") if q["device"] == DEVICE}
    table, costs, coupling, err, archive = [], [], [], [], {}
    for m in MESHES:
        for src in CHANNELS:
            raw, work = model_fields(root, m, src, specs)
            with np.load(root/f"{DEVICE}_{m}_{src}.npz") as f:
                for row in work:
                    row["fresh"] = int(f["fresh"]) if row["mask"] == 0 else 0
            costs.extend(work)
            bg = stored(root.parent, m, src, None, specs)
            masks_ = (*ANCHORS, 8) if src in PRIMARY else ANCHORS
            mac = {k: stored(root.parent, m, src, k, specs) for k in masks_}
            cases = experiments(raw, mac)
            for state in STATES:
                _, origin, height, gap, _ = process(state)
                if origin != src:
                    continue
                info = dict(mesh=m, scenario=state)
                fields = lambda u: couple(u, (height+gap)/800., gap/800.)
                ref = fields(bg)
                obs, vectors = {}, {}
                for method, (mask, u) in cases.items():
                    y = fields(u)
                    z = obs[method] = score(DEVICE, y, ref)
                    vectors[method] = parts(y, ref)
                    ea, eb, _ = vectors[method]
                    if abs(np.sum(ea*eb)) > 1.e-14:
                        raise ValueError("Lost parity orthogonality")
                    rec = dict(**info, method=method, mask=mask, key=geometry_id(*specs[mask]),
                               **z, even2=np.sum(ea**2), odd2=np.sum(eb**2))
                    for k in ("E", "L"):
                        rec[k+"_diff"] = z[k]-obs["R0"][k]
                        rec[k+"_ratio"] = z[k]/obs["R0"][k]
                    table.append(rec)
                for i, tag in ANCHORS.items():
                    check = matched[m, state, tag]
                    truth = obs["M"+str(i) if i else "R0"]
                    if (check["key"] != geometry_id(*specs[i]) or check["method"] == "prediction"
                            or any(abs(truth[k]-float(check[k])) > 1.e-10 for k in ("E", "L", "J", "gain", "angle_deg"))):
                        raise ArithmeticError("Measured anchor mismatch")
                for q in diagnose(vectors, obs):
                    coupling.append(dict(**info, **q))
                compare = [("R3", "M3"), ("R4", "M4"), ("R12", "M12")]
                if src in PRIMARY:
                    compare.extend([("R8", "M8"), ("add12", "M12"), ("fix12", "M12"),
                                    ("lift8", "M8")])
                for a, b in compare:
                    x, y = obs[a], obs[b]
                    err.append(dict(**info, method=a, exact=b, L_error=abs(x["L"]-y["L"]),
                                    E_error=abs(x["E"]-y["E"]), J_error=abs(x["J"]-y["J"]),
                                    L_delta=x["L"]-obs["R0"]["L"], actual=y["L"]-obs["R0"]["L"]))
                archive[f"M{m}_{state}"] = gram(vectors.values())
    if len(costs) != 224 or len(archive) != 34 or len(table) != 950:
        raise ArithmeticError("Incomplete study")
    return archive, dict(metrics=table, cost=costs, interaction=coupling,
                         transfer=err, summary=list(relative(table)))


def export(root, qa):
    archive, tables = study(root)
    if qa:
        from .fab_qa import evaluate
        pairs = {(DEVICE, str(k)): pair for k, pair in layouts().items()}
        tests = evaluate(pairs, workers=2)
        if len(tests) != 480 or not all(int(r["strict_ok"]) for r in tests):
            raise ArithmeticError("Manufacturing check failed")
        tables["qa"] = tests
    for name, rows in tables.items():
        write_table(DATA/f"bridge_cloak_{name}.csv", rows)
    np.savez_compressed(DATA/"bridge_cloak_gram.npz", **archive)
    print({k: len(v) for k, v in tables.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--qa", action="store_true")
    args = p.parse_args()
    export(args.root.resolve(), args.qa)
