"""Transfer R6 field changes around a direct nominal solution on each mesh.

Uses no perturbed full-order fields. The held-out checks are joined only
in tol_compare, downstream of this calculation.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from reproduction import geometry
from .limit_wall import uniform
from .neighbor_fields import archived_workflow, geometry_id, masks, target
from .tol_compare import STRESS
from .tol_layouts import load_layouts
from .tol_response import DATA, MESHES, SCENARIOS, couple, identity, metrics, read, write_table
from .tol_validation import direct


def anchored(root, folder, mesh, cap):
    layouts = load_layouts()
    digest = identity()
    reduced = read(root, mesh, "nominal", layouts, digest)[0]
    control = direct(folder, "nominal", ("bg", "uniform"), uniform(), mesh)
    anchors = {k: direct(folder, "nominal", k, v, mesh) for k, v in layouts.items()}
    controls = {}
    for dev, variant in layouts:
        core, _, outer = masks(geometry, dev)
        controls[dev] = core, outer, target(cap, dev)
    rows = []
    baseline = {}
    for label in STRESS:
        group, source, h, g, scale = SCENARIOS[label]
        if scale != 1.:
            raise ValueError("Use the similarity law separately")
        pairs = read(root, mesh, source, layouts, digest)[0]
        for key, (u, b) in pairs.items():
            dev, variant = key
            u0, b0 = reduced[key]
            U = couple(anchors[key]+(u-u0), (h+g)/800, g/800)
            B = couple(control+(b-b0), (h+g)/800, g/800)
            row = metrics(U, B, 2*control, *controls[dev])
            if label == "nominal":
                baseline[key] = row
            row["dP_change_pct"] = 100*(row["dP_Pa"]/baseline[key]["dP_Pa"]-1)
            row["delta_L"] = row["L"]-baseline[key]["L"]
            rows.append(dict(device=dev, variant=variant, mesh=mesh, scenario=label, group=group,
                             key=geometry_id(*layouts[key]), **row))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("controls", type=Path, nargs=2, help="M30 and M40 direct nominal folders")
    args = p.parse_args()
    with TemporaryDirectory() as td:
        cap = archived_workflow(Path(td))[2]
        rows = [q for m, folder in zip(MESHES, args.controls, strict=True)
                for q in anchored(args.root, folder, m, cap)]
    write_table(DATA/"tol_anchor.csv", rows)
    print(len(rows), "nominal-anchored responses")


if __name__ == "__main__":
    main()
