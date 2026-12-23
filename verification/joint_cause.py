"""Explain the circular rotator's nominal degradation using saved direct fields and 28 R6 controls."""
import argparse
import csv
from functools import lru_cache
from math import factorial
from pathlib import Path

import numpy as np
from reproduction import geometry
from .joint_cause_fields import (DEVICE, MESHES, FACTORS, BOUNDARIES, DATA, ROOT, designs,
                                 experiments, masks_and_radius, changed, geometry_id,
                                 archived_workflow, SAMPLES, identity)
from .tol_direct import location, _hash, BG
from .tol_flow import run_path
from .tol_response import metrics, write_table
from .limit_wall import uniform

STAGES = ("original", "project", "winner")
EFFECTS = ("L", "L2", "E2", "J2", "angle_deg", "gain", "anisotropy",
           "scale_part", "angle_part", "anisotropy_part", "dP_Pa", "solid_fraction")
ANGLE = np.pi/3
TARGET = np.array([[np.cos(ANGLE), -np.sin(ANGLE)], [np.sin(ANGLE), np.cos(ANGLE)]])


def polar(C):
    """Complex-linear and anti-linear parts of a real two-by-two matrix."""
    x, y, z, w = C.ravel()
    u, v = (x+w+1j*(z-y))/2, (x-w+1j*(z+y))/2
    amp, skew = abs(u), abs(v)
    if amp <= skew:
        raise ValueError("Polar angle requires a positively oriented core transfer")
    return dict(Cxx=x, Cxy=y, Cyx=z, Cyy=w, angle_deg=np.degrees(np.angle(u)),
                gain=np.sqrt(amp**2-skew**2), amplitude=amp, anisotropy=skew,
                scale_part=(amp-1)**2, angle_part=4*amp*np.sin((np.angle(u)-ANGLE)/2)**2,
                anisotropy_part=skew*(2*abs(u-np.exp(1j*ANGLE))+skew))


def score(u, bg):
    core, _, outer, _ = masks_and_radius()
    s = metrics(2*u, 2*bg, 2*bg, core, outer, TARGET)
    C = u[core].mean(0)@np.linalg.inv(bg[core].mean(0))
    values = polar(C)
    if (abs(s["J"]**2-sum(v for k, v in values.items() if k.endswith("_part"))) > 1.e-11
            or abs(s["angle_deg"]-values["angle_deg"]) > 1.e-10
            or abs(s["gain"]-values["gain"]) > 1.e-10):
        raise ArithmeticError("Inconsistent complex decomposition")
    return dict(L=s["L"], L2=s["L"]**2, E=s["E"], E2=s["E"]**2,
                J=s["J"], J2=s["J"]**2, dP_Pa=s["dP_Pa"], **values)


def bands():
    core, shell, outer, radius = masks_and_radius()
    rings = {name: (radius >= lo) & (radius < hi) for name, lo, hi in
             zip(FACTORS["radial"], BOUNDARIES[:-1], BOUNDARIES[1:], strict=True)}
    return dict(core=core, **rings, shell=shell, exterior=outer)


def geometry_rows(stages, areas):
    rows = []
    for idx, (name, (sid, p)) in enumerate(zip(STAGES, stages, strict=True)):
        prior = stages[max(0, idx-1)]
        diff = changed(prior, (sid, p))
        names = {k: v for k, v in bands().items() if k not in ("core", "exterior")}
        names.update({f"type{k}": bands()["shell"] & (prior[0] == k) for k in range(6)})
        for band, region in names.items():
            before = prior[1][region]
            after = p[region]
            angle = (after[:, 2]-before[:, 2]+np.pi/2) % np.pi-np.pi/2
            rows.append(dict(stage=name, region=band, total=region.sum(), changes=diff[region].sum(),
                             families=(sid[region] != prior[0][region]).sum(),
                             shortened=(after[:, 0] < before[:, 0]).sum(),
                             thickened=(after[:, 1] > before[:, 1]).sum(),
                             rotated=(np.abs(angle) > 1.e-12).sum(),
                             width_um=800*after[:, 0].mean(), thickness_um=800*after[:, 1].mean(),
                             mean_ratio=(after[:, 0]/after[:, 1]).mean(),
                             angle_motion_deg=np.degrees(np.abs(angle)).mean(),
                             solid_fraction=areas[geometry_id(sid, p)][region].mean()))
    return rows


def area_maps(micro, layouts):
    @lru_cache(maxsize=None)
    def area(kind, packed):
        p = np.frombuffer(packed, dtype=np.float64)
        x, y = micro.shape_local_polygon(kind, p, n_pts=SAMPLES).T
        return .5*abs(x@np.roll(y, -1)-y@np.roll(x, -1))

    return {key: np.array([area(int(k), p.tobytes()) for k, p in
                           zip(sid.flat, params.reshape(-1, 9), strict=True)]).reshape(sid.shape)
            for key, (sid, params) in layouts.items()}


def radial_rows(fields, bg, m):
    x, y = geometry.unit_centroids_mm()
    r = np.hypot(x, y)
    Q = np.stack((x, -y, y, x), axis=-1).reshape(50, 50, 2, 2)/r[..., None, None]
    rows = []
    for idx, (name, u) in enumerate(zip(STAGES, fields, strict=True)):
        before = fields[max(0, idx-1)]
        for band, region in bands().items():
            ref = bg[region].mean(0)
            local = u[region]@np.linalg.inv(ref)
            R = Q[region]
            v = (R.transpose(0, 2, 1)@local@R).mean(axis=0)
            rows.append(dict(mesh=m, stage=name, region=band, cells=region.sum(),
                             rr=v[0, 0], rt=v[0, 1], tr=v[1, 0], tt=v[1, 1],
                             rel_change=np.linalg.norm((u-before)[region])/np.linalg.norm(before[region]),
                             rel_initial=np.linalg.norm((u-fields[0])[region])/np.linalg.norm(fields[0][region]),
                             rel_background=np.linalg.norm((u-bg)[region])/np.linalg.norm(bg[region])))
    return rows


def read_csv(name):
    with (DATA/f"{name}.csv").open(encoding="utf8", newline="") as fp:
        return list(csv.DictReader(fp))


def recover(angle, gain, J):
    """Recover the anti-linear magnitude for a unit-gain rotation target."""
    delta = np.radians(angle)-ANGLE
    if not (gain > 0 and J >= 0):
        raise ValueError("Expected positive gain and nonnegative core residual")
    lo, hi = 0., J
    for _ in range(60):
        b = (lo+hi)/2
        a = np.hypot(gain, b)
        phase = 4*a*np.sin(delta/2)**2
        scale = (a-1)**2
        mismatch = np.sqrt(scale+phase)+b-J
        if mismatch > 0:
            hi = b
        else:
            lo = b
    if not abs(mismatch) < 1.e-10:
        raise ValueError("Inconsistent polar data")
    return dict(anisotropy=b, scale_part=scale, angle_part=phase, anisotropy_part=b*(2*J-b))


def stress_comparison():
    panel = {(q["mesh"], q["scenario"], q["variant"]): q for q in read_csv("fab_panel")
             if q["device"] == DEVICE and q["variant"] in ("free", "robust")}
    rows = []
    for (m, s, v), original in panel.items():
        if v != "free":
            continue
        winner = panel[m, s, "robust"]
        if original["method"] != winner["method"]:
            raise ValueError("Unmatched evidence")
        row = dict(mesh=m, scenario=s, method=original["method"])
        for role, q in (("original", original), ("winner", winner)):
            values = {k: float(q[k]) for k in ("L", "E", "J", "angle_deg", "gain")}
            values.update(recover(values["angle_deg"], values["gain"], values["J"]))
            values.update(L2=values["L"]**2, E2=values["E"]**2)
            row.update({role+"_"+k: x for k, x in values.items()})
        for k in values:
            row["delta_"+k] = row["winner_"+k]-row["original_"+k]
        mismatch = row["delta_L2"]-sum(row["delta_"+k] for k in
                                       ("E2", "scale_part", "angle_part", "anisotropy_part"))
        if not abs(mismatch) < 1.e-10:
            raise ArithmeticError("Incomplete stress decomposition")
        rows.append(row)
    if len(rows) != 106:
        raise ValueError("Incomplete stress panel")
    return rows


def direct_fields(fab, m, keys):
    """Bind reused fields to the archived per-case fingerprints."""
    tol = fab.parent/("Tol_direct" if m == 30 else "Tol_cloak40")
    old = {(r["device"], r["variant"]): r for r in read_csv("tol_direct" if m == 30 else "tol_direct40")
           if r["state"] == "nominal"}
    saved = {r["role"]: r for r in read_csv("fab_mac") if r["mesh"] == str(m) and r["state"] == "nominal"
             and r["device"] == DEVICE and r["tag"] == "free"}
    cases = [(tol, BG, geometry_id(*uniform()), old[BG])]
    dev = (DEVICE, "free")
    cases.extend([(tol, dev, keys[0], old[dev]), (fab/"anchors", dev, keys[1], saved["anchors"]),
                  (fab/"trials", dev, keys[2], saved["trials"])])
    outputs = []
    for path, name, key, record in cases:
        with np.load(location(path, m, "nominal", name), allow_pickle=False) as f:
            u = f["fields"]
            if (f["key"].item() != key or f["mesh"].item() != m or f["samples"].item() != SAMPLES
                    or f["drag"].item() != 3. or f["state"].item() != "nominal"
                    or _hash(u) != record["field_sha256"] or not np.max(f["residuals"]) < 1.e-7):
                raise ValueError(f"Invalid input field in {path} for {name}")
            outputs.append((u, float(np.max(f["residuals"])), int(f["sealed"])))
    return outputs[0][0], outputs[1:]


def shapley(table, group, m, response):
    """Average marginal effects over the six possible orders of three changes."""
    results = []
    for j, label in enumerate(FACTORS[group]):
        bit = 1 << j
        effect = dict(mesh=m, experiment=group, factor=label, response=response)
        for outcome in EFFECTS:
            values = []
            for mask in range(8):
                if not mask & bit:
                    k = mask.bit_count()
                    weight = factorial(k)*factorial(2-k)/6
                    values.append(weight*(table[mask | bit][outcome]-table[mask][outcome]))
            effect[outcome] = sum(values)
        results.append(effect)
    return results


def summarize(root=ROOT, fab=Path("output/Fab1")):
    stages = designs()
    keys = [geometry_id(*pair) for pair in stages]
    layouts, lookup = experiments()
    shell = masks_and_radius()[1]
    areas = area_maps(archived_workflow(root.resolve())[0], layouts)
    labels = dict(zip(keys, STAGES, strict=True))
    rows, radial, factors = [], [], []
    for m in MESHES:
        bg, mac = direct_fields(fab, m, keys)
        radial.extend(radial_rows([x[0] for x in mac], bg, m))
        for key, (u, residual, sealed) in zip(keys, mac, strict=True):
            rows.append(dict(mesh=m, method="MAC", stage=labels[key], key=key, edit="", radial="",
                             residual=residual, sealed=sealed, seconds="", library_seconds="", blocks="",
                             solid_fraction=areas[key][shell].mean(), **score(u, bg)))
        with np.load(root/f"cube{m}.npz", allow_pickle=False) as f:
            if (f["mesh"] != m or f["samples"] != SAMPLES or f["identity"] != identity() or f["drag"] != 3.
                    or f["order"] != 6 or set(f["keys"]) != set(layouts) or len(f["keys"]) != 14
                    or any(not np.max(f[k]) < 1.e-7 for k in ("residual", "flux", "reciprocity"))):
                raise ValueError("Incompatible R6 cube")
            fields = dict(zip(f["keys"].tolist(), f["fields"], strict=True))
            with np.load(run_path(fab.parent/"Tol_v1", m, 6, "nominal"), allow_pickle=False) as t:
                if t["identity"] != identity() or tuple(t["names"][0]) != BG:
                    raise ValueError("Incompatible R6 background")
                ref = t["fields"][0]
                np.testing.assert_allclose(fields[keys[0]], t["fields"][t["keys"].tolist().index(keys[0])],
                                           atol=1.e-10, rtol=0.)
            with np.load(fab/f"replay_{DEVICE}"/f"M{m}_nominal.npz", allow_pickle=False) as t:
                if t["keys"][0] != keys[2]:
                    raise ValueError("Unmatched winner")
                np.testing.assert_allclose(fields[keys[2]], t["fields"][0], atol=1.e-10, rtol=0.)
            records = {}
            for i, (key, u) in enumerate(fields.items()):
                ids = {g: next((j for j in range(8) if lookup[g, j] == key), "") for g in FACTORS}
                rec = dict(mesh=m, method="R6", stage=labels.get(key, "control"), key=key,
                           **ids, residual=f["residual"][i], sealed=f["sealed"][i], seconds=f["seconds"][i],
                           library_seconds=float(f["library_seconds"]) if i == 0 else "",
                           blocks=int(f["blocks"]) if i == 0 else "",
                           solid_fraction=areas[key][shell].mean(), **score(u, ref))
                records[key] = rec
                rows.append(rec)
            for group in FACTORS:
                cube = {j: records[lookup[group, j]] for j in range(8)}
                factors.extend(shapley(cube, group, m, "R6"))
    return {"metrics": rows, "geometry": geometry_rows(stages, areas), "radial": radial,
            "effects": factors, "stress": stress_comparison()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--fab", type=Path, default=Path("output/Fab1"))
    args = parser.parse_args()
    for name, table in summarize(args.root, args.fab).items():
        write_table(DATA/f"joint_cause_{name}.csv", table)
        print(name, len(table))
