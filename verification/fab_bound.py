"""Audit finite-panel selection bounds on the earlier 18-layout tolerance study.

The default command uses only the CSV archive. Use --rebuild output to recover
the field-level evidence from the previous study's cell-average caches.
No geometry or flow solve is performed.
"""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from reproduction import geometry
from .neighbor_fields import DATA, DEVICES, archived_workflow, geometry_id, masks, norms, observation, target
from .tol_compare import index
from .tol_direct import BG, location, uniform
from .tol_layouts import VARIANTS, load_layouts
from .tol_response import MESHES, SCENARIOS, couple, identity, read, write_table
from .tol_validation import direct

TABLE = DATA / "fab_bound.csv"
WALL = ("nominal", "minus5", "plus5")
STATES = (*WALL, "mix_minus_1560_80", "mix_minus_1560_0")
MODES = ("raw", "self", "next", "previous")


def _smallest(a):
    return np.linalg.svd(a, compute_uv=False)[-1]


def observation_limits(u, b, up, bp, core, outer, goal):
    """A posteriori spectral radii from errors in the depth-integrated fields."""
    truth = norms(observation(u, b, core, outer), goal)
    pred = norms(observation(up, bp, core, outer), goal)
    du, db = u-up, b-bp
    zo = bp[outer].reshape(-1, 2)
    zc = bp[core].mean(axis=0)
    ea = np.linalg.norm((du-db)[outer].reshape(-1, 2), 2)
    eb = np.linalg.norm(db[outer].reshape(-1, 2), 2)
    ec = np.linalg.norm(du[core].mean(axis=0), 2)
    ed = np.linalg.norm(db[core].mean(axis=0), 2)
    so, sc = _smallest(zo)-eb, _smallest(zc)-ed
    if min(so, sc) <= 0:
        raise ValueError("Reference perturbation exceeds the singular-value margin")
    rad_e = (ea + pred["E"]*eb)/so
    rad_j = (ec + np.linalg.norm(pred["C"], 2)*ed)/sc
    return dict(E=truth["E"], J=truth["J"], L=truth["L"], predicted_E=pred["E"],
                predicted_J=pred["J"], predicted_L=pred["L"], outer_margin=so, core_margin=sc,
                radius_E=rad_e, radius_J=rad_j, radius_L=np.hypot(rad_e, rad_j))


def _control(root, mesh, s, k, pair, digest):
    if s in WALL:
        folder = root / ("Tol_direct" if mesh == 30 else "Tol_cloak40")
        return direct(folder, s, k, pair, mesh)
    _, _, h, g, _ = SCENARIOS[s]
    with np.load(location(root / "Tol_joint", mesh, s, k), allow_pickle=False) as f:
        if (f["label"].item() != s or int(f["mesh"]) != mesh or f["identity"].item() != digest
                or f["key"].item() != geometry_id(*pair) or not np.max(f["residuals"]) < 1.e-7
                or f["drag"].item() != 12/((h+g)/800.)**2):
            raise ValueError("Incompatible combination control")
        return f["fields"]


def rebuild(root, cap):
    """Compare no correction, an own-layout correction and both cyclic transfers."""
    layouts, digest = load_layouts(), identity()
    records = []
    for m in MESHES:
        for s in STATES:
            _, name, h, g, _ = SCENARIOS[s]
            reduced = read(root/"Tol_v1", m, name, layouts, digest)[0]
            full = {k: _control(root, m, s, k, p, digest) for k, p in {BG: uniform(), **layouts}.items()}
            if s == "nominal":
                initial = {k: full[k]-x[0] for k, x in reduced.items()}
                initial[BG] = full[BG]-next(iter(reduced.values()))[1]

            def integrate(field):
                return couple(field, (h+g)/800., g/800.)

            bg = integrate(full[BG])
            for (dev, v), (ur, br) in reduced.items():
                core, _, outer = masks(geometry, dev)
                goal = target(cap, dev)
                truth = integrate(full[dev, v])
                for mode, step in zip(MODES, (None, 0, 1, -1), strict=True):
                    donor = "" if step is None else VARIANTS[(VARIANTS.index(v)+step) % len(VARIANTS)]
                    estimate = integrate(ur+initial[dev, donor] if donor else ur)
                    control = integrate(br+initial[BG] if donor else br)
                    record = observation_limits(truth, bg, estimate, control, core, outer, goal)
                    records.append(dict(device=dev, variant=v, mesh=m, scenario=s,
                                        key=geometry_id(*layouts[dev, v]), mode=mode, donor=donor,
                                        **record))
    return records


def validate(records):
    """Independently rejoin the previous scalar results and check every enclosure."""
    keys = ("device", "variant", "mesh", "scenario")
    panels = {"raw": index("panel", keys), "self": index("anchor", keys)}
    reference = {}
    for m in MESHES:
        sources = [("direct" if m == 30 else "direct40", "state", ""),
                   (f"joint{m}", "scenario", "_mac"), (f"contact{m}", "scenario", "_mac")]
        for table, label, suffix in sources:
            for (d, v, s), q in index(table, ("device", "variant", label)).items():
                if d != "bg":
                    reference[d, v, str(m), s] = [float(q[a+suffix]) for a in "EJL"]
    seen = set()
    for r in records:
        k = tuple(str(r[a]) for a in keys)
        mode = r["mode"]
        donor = {"raw": "", "self": k[1], "next": VARIANTS[(VARIANTS.index(k[1])+1) % 3],
                 "previous": VARIANTS[VARIANTS.index(k[1])-1]}[mode]
        if ((k, mode) in seen or r["donor"] != donor or r["key"] != panels["self"][k]["key"]
                or not min(float(r[a]) for a in ("outer_margin", "core_margin")) > 0):
            raise ValueError(f"Inconsistent witness at {k}, {mode}")
        seen.add((k, mode))
        truth, pred, radius = (np.array([float(r[p+a]) for a in "EJL"])
                               for p in ("", "predicted_", "radius_"))
        for a in (truth, pred, radius):
            if not np.all(np.isfinite(a) & (a >= 0)) or abs(a[2]-np.hypot(*a[:2])) > 1.e-11:
                raise ValueError("Invalid observation")
        if np.any(abs(pred-truth) > radius+1.e-11):
            raise ValueError("Invalid enclosure")
        if not np.allclose(truth, reference[k], atol=1.e-10, rtol=0.):
            raise ValueError("Direct score mismatch")
        if mode in panels:
            recorded = [float(panels[mode][k][a]) for a in "EJL"]
            if not np.allclose(pred, recorded, atol=1.e-10, rtol=0.):
                raise ValueError("R6 score mismatch")
    expected = {((d, v, str(m), s), mode) for d in DEVICES for v in VARIANTS
                for m in MESHES for s in STATES for mode in MODES}
    if seen != expected:
        raise ValueError("Incomplete comparison")


def shortlist(pred, radius, truth, budget):
    """Audit predicted top-b verification. The interval never orders the candidates."""
    pred, radius, truth = [np.asarray(x, dtype=float) for x in (pred, radius, truth)]
    if (pred.ndim != 2 or radius.shape != pred.shape or truth.shape != pred.shape
            or not isinstance(budget, (int, np.integer)) or not 1 <= budget <= len(pred) or pred.shape[1] == 0
            or not all(np.all(np.isfinite(x) & (x >= 0)) for x in (pred, radius, truth))):
        raise ValueError("Invalid candidates or budget")
    if np.any(abs(pred-truth) > radius+1.e-11):
        raise ValueError("Invalid radius")
    lo = np.maximum(0., pred-radius).max(axis=1)
    hi = (pred+radius).max(axis=1)
    worst = truth.max(axis=1)
    ordered = np.argsort(pred.max(axis=1), kind="stable")
    checked, remaining = ordered[:budget], ordered[budget:]
    chosen = checked[np.argmin(worst[checked])]
    lower = lo[remaining].min(initial=np.inf)
    return dict(chosen=int(chosen), regret=worst[chosen]-worst.min(),
                bound_before=max(0., hi[checked].min()-lower),
                bound_after=max(0., worst[chosen]-lower))


def audit(records, states=STATES, grids=MESHES):
    data = {(r["device"], r["variant"], int(r["mesh"]), r["scenario"], r["mode"]): r
            for r in records}
    for mode in MODES:
        for d in DEVICES:
            def matrix(field):
                return np.array([[float(data[d, v, m, s, mode][field]) for m in grids for s in states]
                                 for v in VARIANTS])
            truth, pred, radius = map(matrix, ("L", "predicted_L", "radius_L"))
            for b in range(1, len(VARIANTS)+1):
                decision = shortlist(pred, radius, truth, b)
                yield dict(device=d, mode=mode, budget=b, winner=VARIANTS[decision["chosen"]], **decision)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuild", type=Path, help="Prior tolerance computation root, normally output")
    args = p.parse_args()
    if args.rebuild:
        with TemporaryDirectory() as tmp:
            records = rebuild(args.rebuild, archived_workflow(Path(tmp))[2])
        validate(records)
        write_table(TABLE, records)
    with TABLE.open(encoding="utf8") as f:
        records = list(csv.DictReader(f))
    validate(records)
    for mode in MODES:
        held = [r for r in records if r["mode"] == mode and r["scenario"] != "nominal"]
        diff = [abs(float(r["predicted_L"])-float(r["L"])) for r in held]
        print(mode, "mean / maximum error, mean bound", np.mean(diff), max(diff),
              np.mean([float(r["radius_L"]) for r in held]))
        for states in (WALL, STATES):
            checks = [r for r in audit(records, states) if r["mode"] == mode]
            for b in (1, 2, 3):
                selected = [r for r in checks if r["budget"] == b]
                print(len(states), b, "correct / worst regret / max bound / zero bounds",
                      sum(r["regret"] == 0 for r in selected), max(r["regret"] for r in selected),
                      max(r["bound_after"] for r in selected), sum(r["bound_after"] == 0 for r in selected))


if __name__ == "__main__":
    main()
