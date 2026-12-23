"""Check transfer of R6 perturbations using a single full MAC nominal anchor.

The two ±5 um controls are held out from the additive correction. Do not
interpret its error there as a certified bound at other perturbations.
"""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from reproduction import geometry
from .limit_wall import uniform
from .neighbor_fields import archived_workflow, geometry_id, masks, target
from .tol_layouts import load_layouts
from .tol_response import DATA, metrics, write_table, read, identity

STEPS = ("nominal", "minus5", "plus5")


def direct(folder, state, case, layout, mesh=30):
    file = folder / f"M{mesh}_{state}_{case[0]}_{case[1]}.npz"
    with np.load(file, allow_pickle=False) as a:
        u = a["fields"]
        if (a["state"].item() != state or tuple(a["case"].tolist()) != case or
                a["key"].item() != geometry_id(*layout) or a["mesh"].item() != mesh or
                a["drag"].item() != 3. or a["samples"].item() != 2880 or
                u.shape != (50, 50, 2, 2) or not np.isfinite(u).all() or
                not np.max(a["residuals"]) < 1.e-7):
            raise ValueError(f"Invalid MAC control {file}")
    return u


def field_error(u, v):
    return np.linalg.norm(u-v)/np.linalg.norm(v)


def validate(root, reference, cap, mesh=30):
    layouts = load_layouts()
    digest = identity()
    reduced = {s: read(root, mesh, s, layouts, digest)[0] for s in STEPS}
    base = {s: direct(reference, s, ("bg", "uniform"), uniform(), mesh) for s in STEPS}
    rows = []
    for k, layout in layouts.items():
        dev, variant = k
        core, _, outer = masks(geometry, dev)
        goal = target(cap, dev)
        original = direct(reference, "nominal", k, layout, mesh)
        u0, b0 = reduced["nominal"][k]
        m0 = metrics(2*original, 2*base["nominal"], 2*base["nominal"], core, outer, goal)
        r0 = metrics(2*u0, 2*b0, 2*b0, core, outer, goal)
        for state in STEPS[1:]:
            truth = direct(reference, state, k, layout, mesh)
            bg = base[state]
            u, b = reduced[state][k]
            estimate, control = original+(u-u0), base["nominal"]+(b-b0)
            ref = metrics(2*truth, 2*bg, 2*base["nominal"], core, outer, goal)
            raw = metrics(2*u, 2*b, 2*b0, core, outer, goal)
            corr = metrics(2*estimate, 2*control, 2*base["nominal"], core, outer, goal)
            exact = 100*(ref["dP_Pa"]/m0["dP_Pa"]-1)
            pred = 100*(raw["dP_Pa"]/r0["dP_Pa"]-1)
            update = 100*(corr["dP_Pa"]/m0["dP_Pa"]-1)
            rows.append(dict(device=dev, variant=variant, scenario=state,
                             key=geometry_id(*layout), field_r6_rel=field_error(u, truth),
                             field_corrected_rel=field_error(estimate, truth),
                             perturbation_rel=field_error(u-u0, truth-original),
                             L0_mac=m0["L"], L0_r6=r0["L"], L_mac=ref["L"], L_r6=raw["L"],
                             L_corrected=corr["L"], delta_L_mac=ref["L"]-m0["L"],
                             delta_L_r6=raw["L"]-r0["L"], delta_L_corrected=corr["L"]-m0["L"],
                             dP0_mac_Pa=m0["dP_Pa"], dP_mac_Pa=ref["dP_Pa"],
                             dp_mac_pct=exact, dp_r6_pct=pred, dp_corrected_pct=update,
                             gain_mac=ref["gain"], angle_mac=ref["angle_deg"],
                             E_mac=ref["E"], J_mac=ref["J"]))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--mesh", type=int, choices=(30, 40), default=30)
    args = p.parse_args()
    with TemporaryDirectory() as temp:
        rows = validate(args.root, args.reference, archived_workflow(Path(temp))[2], args.mesh)
    if len(rows) != 36 or not all(math.isfinite(float(v)) for r in rows for v in list(r.values())[4:]):
        raise ValueError("Missing or invalid validation rows")
    write_table(DATA / ("tol_transfer.csv" if args.mesh == 30 else "tol_transfer40.csv"), rows)


if __name__ == "__main__":
    main()
