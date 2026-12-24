"""Separate matched A2/T2 falsification in the complex cloak, after the fixed-budget study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from reproduction import geometry
from .reserve_stress import (BG, designs, archived_workflow, MESHES, metadata, random_map, location,
                             validate, fp, DATA, masks, function, write_table)

DEVICE = "comp_cloak"
STATE = "plus2_random3"
TAGS = ("inc", "adaptive_refine", "tangent_refine")


def jobs(base):
    d = DEVICE
    pairs = {**designs(base, d, True), **designs(base, d, False)}
    root = base.with_name(base.name+"_followup")
    for tag in (BG, *TAGS):
        pair = pairs[d, tag]
        for m in MESHES:
            yield location(root, m, STATE, (d, tag)), pair, metadata(d, tag, STATE, m, pair)


def run(base, workers):
    todo = list(jobs(base))
    archived_workflow(todo[0][0].parent)
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(random_map, [x for x in todo if not x[0].exists()]))
    d = DEVICE
    core, _, outer = masks(geometry, d)
    with np.load(DATA/"bridge_observations.npz") as f:
        goal = f[d+"__goal"]
    obs, calls, background = [], [], {}
    for path, _, meta in todo:
        tag, m = meta["tag"], meta["mesh"]
        with np.load(path) as f:
            validate(f, meta)
            calls.append(dict(device=d, variant=tag, mesh=m, key=meta["key"], state=STATE,
                              residual=max(f["residuals"]), **{k: f[k].item() for k in
                              ("seconds", "sealed", "ndof", "nnz", "peak_mib", "field_sha256",
                               "identity", "map_sha256", "height_um", "gap_um", "drag", "samples")}))
            u = 2.*f["fields"]
        if tag == BG:
            background[m] = u
            continue
        row = fp.metrics(u, background[m], 2*fp.control(base.parent, m, "nominal"), core, outer, goal)
        obs.append(dict(device=d, variant=tag, mesh=m, key=meta["key"], scenario=STATE,
                        b=.5*np.hypot(row["Cxx"]-row["Cyy"], row["Cxy"]+row["Cyx"]),
                        F=function(d, row["E"], row["angle_deg"], row["gain"]),
                        **{k: row[k] for k in (*fp.MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")}))
    write_table(DATA/"reserve_followup.csv", obs)
    write_table(DATA/"reserve_followup_mac.csv", calls)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    run(a.base.resolve(), a.workers)
