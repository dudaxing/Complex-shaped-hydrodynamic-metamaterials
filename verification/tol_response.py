"""From two affine pressure solutions to full-device manufacturing stress tests.

The four boundaries remain pressure-driven. Flow is the power-conjugate
throughput, not the discharge of a sealed two-port channel.
"""
import argparse
import csv
import math
from pathlib import Path
import tempfile

import numpy as np
from reproduction import geometry
from .neighbor_fields import geometry_id, masks, norms, observation, target
from .study_lattice_mfdco import archived_workflow, DATA
from .tol_extra import JOINT, SPATIAL
from .tol_flow import GEOMETRY, STATES, identity, run_path
from .tol_layouts import load_layouts, VARIANTS

MESHES = (30, 40)
PITCH = 800e-6
MU = .00372
Q = 1.624e-6/60
DEFAULT_H = 1600
ALL_STATES = {**STATES, **JOINT}
# name -> (group, R6 field, column height um, gap um, uniform scale)
SCENARIOS = {
    k: ("nominal" if k == "nominal" else "wall" if k.startswith(("plus", "minus"))
        else "corner" if k.startswith("round") else "scale" if k.startswith(("shrink", "expand"))
        else "combined_xy", k, DEFAULT_H, 0, 1.) for k in GEOMETRY
}
for h in (1520, 1560, 1580, 1620, 1640, 1680):
    SCENARIOS[f"height{h}"] = ("height", f"d{h}", h, 0, 1.)
for g in (20, 40, 80, 160):
    SCENARIOS[f"raised{g}"] = ("raised_lid", f"d{1600+g}", 1600, g, 1.)
    SCENARIOS[f"short{g}"] = ("fixed_lid", "nominal", 1600-g, g, 1.)
for xy in ("mix_plus", "mix_minus"):
    for h in (1560, 1640):
        for g in (0, 80):
            SCENARIOS[f"{xy}_{h}_{g}"] = ("joint", f"{xy}_{h+g}", h, g, 1.)
for code in SPATIAL:
    SCENARIOS[code] = ("spatial", code, 1600, 0, 1.)
for scale in (.995, .99):
    SCENARIOS[f"similarity{int(1000*scale)}"] = ("similarity", "nominal", 1600, 0, scale)
SCENARIOS.update(stokes=("model", "stokes", 1600, 0, 1.),
                 parabola=("model", "parabola", 1600, 0, 1.),
                 height1720=("height", "d1720", 1720, 0, 1.))
# The sentinel stokes case has no plate drag. It only checks lateral response.
ROBUST_GROUPS = ("nominal", "wall", "corner", "scale", "combined_xy", "height",
                 "raised_lid", "fixed_lid", "joint", "spatial")


def couple(u, depth, gap):
    """Depth-integrated mobility per unit pressure gradient, normalized by pitch³.

    u is the full-depth channel solution with impermeable pillar
    footprints, not a local cell permeability. K is the whole-array mean.
    """
    if not (np.isfinite(depth) and np.isfinite(gap) and 0 <= gap < depth):
        raise ValueError("Infeasible height or interference with the lid")
    if not gap:
        return depth*u
    K = u.mean(axis=(0, 1))
    eye = np.eye(2)
    drag, alpha = 12/depth**2, (gap/depth)**3
    if (not np.allclose(K, K.T, rtol=0., atol=1e-9) or
            not (0 <= np.linalg.eigvalsh(K)[0] and drag*np.linalg.eigvalsh(K)[1] <= 1+1e-9)):
        raise ArithmeticError("Non-passive input mobility")
    B = np.linalg.solve(eye-alpha*drag*K, (1-alpha)*eye)
    W = gap**2/12*(eye-drag*K@B)
    return depth*(u@B)+gap*W


def angle_gain(C):
    c = np.asarray(C)
    angle = math.degrees(math.atan2(c[1, 0]-c[0, 1], c[0, 0]+c[1, 1]))
    return angle, math.sqrt(np.linalg.det(c))


def metrics(u, bg, original, core, outer, goal):
    """Measure function vs. the process-matched control and drift vs. the nominal control."""
    item = norms(observation(u, bg, core, outer), goal)
    C = np.asarray(item.pop("C"))
    angle, gain = angle_gain(C)
    theta, amplification = angle_gain(goal)
    fixed = norms(observation(u, original, core, outer), goal)
    K = u.mean(axis=(0, 1))
    if not (np.linalg.eigvalsh(K)[0] > 0 and np.linalg.norm(K-K.T) < 1e-9):
        raise ArithmeticError("Invalid reciprocal throughput")
    item.update(Cxx=C[0, 0], Cxy=C[0, 1], Cyx=C[1, 0], Cyy=C[1, 1],
                gain=gain, angle_deg=angle, gain_error=gain-amplification,
                angle_error_deg=(angle-theta+180)%360-180,
                E_fixed=fixed["E"], J_fixed=fixed["J"], L_fixed=fixed["L"],
                Txx=K[0, 0], Txy=K[0, 1], Tyx=K[1, 0], Tyy=K[1, 1],
                bg_Txx=bg[..., 0, 0].mean(), dP_Pa=MU*Q/(PITCH**3*K[0, 0]))
    return item


def read(root, m, state, layouts, digest, order=6):
    path = run_path(root, m, order, state)
    spatial = state in SPATIAL
    with np.load(path, allow_pickle=False) as f:
        index = list(layouts)
        names = [tuple(x) for x in f["names"].tolist()]
        if (f["state"].item(), f["mesh"].item(), f["order"].item(), f["identity"].item()) != (
                state, m, order, digest):
            raise ValueError(f"Inconsistent R6 state for {path}")
        data, keys = f["fields"], f["keys"].tolist()
        expected = [geometry_id(*layouts[k]) for k in index]
        offset = int(not spatial)
        if (names[offset:] != index or keys[offset:] != expected or
                (not spatial and names[0] != ("bg", "uniform")) or
                data.shape != ((18, 2, 50, 50, 2, 2) if spatial else (19, 50, 50, 2, 2))
                or not np.isfinite(data).all()):
            raise ValueError(f"Layout identity or field mismatch for {path}")
        diagnostics = {k: float(np.max(f[k])) for k in ("residuals", "symmetry", "flux")}
        if not all(0 <= v < 1e-7 for v in diagnostics.values()):
            raise ArithmeticError(f"R6 residual failed in {path}")
        changes = f["edits"].sum(axis=0)
        if np.any(changes[:2]):
            raise ArithmeticError(f"Trace clipping in {path}")
        stat = dict(mesh=m, order=order, state=state, solves=int(f["solves"]) if spatial else 19,
                    new_blocks=0 if spatial else int(f["unique"]),
                    clipped=int(sum(changes[:2])), sealed=int(changes[2]), **diagnostics)
    pairs = dict(zip(index, data if spatial else ((v, data[0]) for v in data[1:]), strict=True))
    return pairs, stat


def evaluate(root, cap, m, layouts, digest):
    records, checks = [], []
    nominal, _ = read(root, m, "nominal", layouts, digest)
    controls = {}
    for d, v in layouts:
        core, _, outer = masks(geometry, d)
        controls[d] = core, outer, target(cap, d)
    for state in [*ALL_STATES, *SPATIAL]:
        pairs, stat = read(root, m, state, layouts, digest)
        checks.append(stat)
        for label, (group, source, h, g, scale) in SCENARIOS.items():
            if source != state:
                continue
            depth = (h+g)/800.
            geom = state if group == "spatial" else ALL_STATES[state][0]
            if group not in ("spatial", "model") and h+g != ALL_STATES[state][1]:
                raise ValueError("The mobility and physical channel depth must match")
            for key, (u, bg) in pairs.items():
                dev, variant = key
                ref = nominal[key][1]*2.
                U, background = [scale**3*couple(x, depth, g/800.) for x in (u, bg)]
                row = metrics(U, background, ref, *controls[dev])
                records.append(dict(device=dev, variant=variant, mesh=m, scenario=label, group=group,
                                    geometry=geom, height_um=h*scale, gap_um=g*scale, scale=scale,
                                    layout_sha256=geometry_id(*layouts[key]), **row))
    return records, checks


def summary(records):
    lookup = {(q["mesh"], q["device"], q["variant"], q["scenario"]): q for q in records}
    if len(lookup) != len(records) or len(records) != 18*len(MESHES)*len(SCENARIOS):
        raise ValueError("Incomplete tolerance panel")
    out = []
    for m in MESHES:
        for dev in dict.fromkeys(k[1] for k in lookup):
            for variant in VARIANTS:
                ref = lookup[m, dev, variant, "nominal"]
                rows = [lookup[m, dev, variant, s] for s in SCENARIOS]
                for r in rows:
                    r["delta_L"] = r["L"]-ref["L"]
                    r["dP_change_pct"] = 100*(r["dP_Pa"]/ref["dP_Pa"]-1)
                    r["T_change_pct"] = 100*(r["Txx"]/ref["Txx"]-1)
                    r["regret"] = r["L"]-min(lookup[m, dev, v, r["scenario"]]["L"] for v in VARIANTS)
                stress = [r for r in rows if r["group"] in ROBUST_GROUPS]
                worst = max(stress, key=lambda r: r["L"])
                lo, hi = [fn(stress, key=lambda r: r["dP_change_pct"]) for fn in (min, max)]
                out.append(dict(mesh=m, device=dev, variant=variant, count=len(stress), E0=ref["E"],
                                J0=ref["J"], L0=ref["L"], nominal_Pa=ref["dP_Pa"],
                                worst_L=worst["L"], worst_scenario=worst["scenario"],
                                worst_E=max(r["E"] for r in stress), worst_J=max(r["J"] for r in stress),
                                worst_L_fixed=max(r["L_fixed"] for r in stress),
                                max_regret=max(r["regret"] for r in stress),
                                min_dp_pct=lo["dP_change_pct"], min_dp_scenario=lo["scenario"],
                                max_dp_pct=hi["dP_change_pct"], max_dp_scenario=hi["scenario"],
                                peak_angle_error_deg=max(abs(r["angle_error_deg"]) for r in stress),
                                peak_gain_error=max(abs(r["gain_error"]) for r in stress)))
    return out


def write_table(file, rows):
    with file.open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args()
    rows, checks = [], []
    layouts = load_layouts()
    run_id = identity()
    with tempfile.TemporaryDirectory() as td:
        _, _, cap = archived_workflow(Path(td))
        for m in MESHES:
            r, c = evaluate(args.root, cap, m, layouts, run_id)
            rows.extend(r)
            checks.extend(c)
    aggregate = summary(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, table in (("panel", rows), ("summary", aggregate), ("solves", checks)):
        write_table(args.out / f"tol_{name}.csv", table)
    print(len(rows), "records", sum(q["solves"] for q in checks), "global two-load solves")


if __name__ == "__main__":
    main()
