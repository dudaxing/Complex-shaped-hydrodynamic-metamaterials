"""Export one locked 50 x 50 design from the compact public tables. No PDE solves."""
from pathlib import Path
import argparse
import json

import numpy as np

from .limit_work import DATA, METHODS, STAGES, geometry_id


def design(arm, stage, method):
    entry = json.loads((DATA/"limit_results.json").read_text(encoding="utf8"))["cases"][arm]
    source = entry["stages"][stage]
    if method == "guard":
        choice = json.loads((DATA/"limit_guard.json").read_text(encoding="utf8"))[stage+"_"+arm]
    else:
        choice = source["methods"][method]
    i = source["index"][choice["selected"]]
    key = entry["keys"][i]
    if key != choice["key"]:
        raise ValueError("inconsistent decision")
    sid = np.zeros((50, 50), dtype=np.int32)
    params = np.zeros((50, 50, 9))
    params[..., :2] = .56
    with np.load(DATA/"limit_layouts.npz", allow_pickle=False) as layouts:
        shell = layouts[arm+"_shell"]
        ids = layouts["ids"]
        idx = layouts[arm][i]
        rows = np.searchsorted(ids, idx)
        np.testing.assert_array_equal(ids[rows], idx)
        sid[shell] = layouts["shape_id"][rows]
        params[shell] = layouts["params"][rows]
    if geometry_id(sid, params) != key:
        raise ValueError("geometry hash mismatch")
    metrics = [row for grid in entry["metrics"].values() for row in grid if row["i"] == i]
    return dict(unit_shape_id=sid, unit_params=params, shell=shell, idx=idx, key=key), metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", help="e.g. comp_cloak_free or comp_rot_matched")
    p.add_argument("--stage", choices=STAGES, default="early")
    p.add_argument("--method", choices=(*METHODS, "guard"), default="adaptive")
    p.add_argument("--output", type=Path, help="write a new .npz archive")
    args = p.parse_args()
    arrays, metrics = design(args.arm, args.stage, args.method)
    print(args.arm, args.stage, args.method, arrays["key"])
    for row in metrics:
        print(f"M{row['mesh']}  E={row['E']:.7f}  J={row['J']:.7f}  L={row['L']:.7f}")
    if args.output:
        with args.output.open("xb") as f:
            np.savez_compressed(f, **arrays)
