"""Forecast the historical fixed-x cloak reversal; independent of the C panels."""
import argparse
from pathlib import Path

import numpy as np

from . import band_conserve, band_rule
from .collect_band import read
from .grid_forecast import predict_grid
from .grid_policy import MESHES, losses, transport
from .neighbor_fields import DATA, archived_workflow, bind, geometry_id, target
from .port_search import catalog, proposed
from .study_lattice_mfdco import dump

DEV = "comp_cloak"
RULES = ("center", "average", "band", "conserve")


def reconstruct(cap, db, case):
    x = case["x"]
    rows = []
    for rule in RULES:
        if rule == "average":
            func = band_rule.corrected(cap, DEV, x, cost=0.)
            rec = cap.design_tomas_clearance_safe(DEV, func, db, enforce_gmin_um=8.15)
        else:
            fun = {"center": proposed, "band": band_rule.proposed, "conserve": band_conserve.proposed}
            rec = fun[rule](cap, DEV, x, db)
        layout = rec["unit_shape_id"], rec["unit_params"]
        if geometry_id(*layout) != case[rule]["key"]:
            raise ValueError("historical control geometry changed")
        rows.append(layout)
    return rows


def run(work, catalog_root):
    bind(work)
    _, _, cap = archived_workflow(work)
    db, _ = catalog(catalog_root)
    cases = read("band_fixed_results")["cases"]
    result, arrays = {}, {}
    goal = target(cap, DEV)
    rows = [layout for item in cases.values() for layout in reconstruct(cap, db, item)]
    grid = {}
    for m in MESHES:
        for align in ((False,) if m == 20 else (True, False)):
            grid[m, align], _ = predict_grid(work, DEV, rows, m, align)
            print("Historical geometries", m, align, flush=True)
    with np.load(DATA/"port_mfdco_fields.npz") as ref, np.load(DATA/"band_fixed_fields.npz") as original:
        for k, (name, case) in enumerate(cases.items()):
            j = case["index"]
            h0 = ref[name+"_H"][j]
            data = dict(keys=[case[r]["key"] for r in RULES])
            for align in (False, True):
                tag = "world" if align else "local"
                z = np.array([grid[m, align and m != 20][4*k:4*k+4] for m in MESHES])
                np.testing.assert_allclose(z[0, 0], ref[name+"_Z6"][j], atol=1.e-9)
                for r, f in zip(RULES[1:], z[0, 1:], strict=True):
                    np.testing.assert_allclose(f, original[f"{name}_{r}_Z6"], atol=1.e-9)
                arrays[name+"_"+tag] = z
                prediction = transport(z, h0)
                data[tag] = losses(prediction, goal).tolist()
            data["truth"] = [[case[r][f"M{m}"]["L"] for r in RULES] for m in MESHES]
            result[name] = data
    np.savez_compressed(DATA/"grid_controls.npz", **arrays)
    dump(DATA/"grid_controls.json", dict(rules=RULES, meshes=MESHES, cases=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("catalog_root", type=Path, help="prepared conservative or first-layer V6 directory")
    args = parser.parse_args()
    run(args.work.resolve(), args.catalog_root.resolve())
