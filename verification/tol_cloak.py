"""M40 full MAC cross-check for the nominal complex cloak ranking reversal."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

if __name__ == "__main__":
    for name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
from reproduction import geometry
from .limit_wall import uniform
from .neighbor_fields import archived_workflow, geometry_id, masks, target
from .tol_direct import _task, location
from .tol_layouts import load_layouts
from .tol_response import read, metrics, identity, write_table, DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("output/Tol_cloak40"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--complete", action="store_true",
                        help="Extend the diagnostic to the 57-case M40 cross-check")
    args = parser.parse_args()
    full = load_layouts()
    case = "comp_cloak"
    layouts = {("bg", "uniform"): uniform(), **{k: a for k, a in full.items() if k[0] == case}}
    root = args.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    _, _, cap = archived_workflow(root)
    tasks = [(root, 40, "nominal", k, pair) for k, pair in layouts.items()
             if not location(root, 40, "nominal", k).exists()]
    if args.complete:
        for state in ("nominal", "minus5", "plus5"):
            for k, pair in {("bg", "uniform"): uniform(), **full}.items():
                if (state == "nominal" and k in layouts) or location(root, 40, state, k).exists():
                    continue
                tasks.append((root, 40, state, k, pair))
    if tasks:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(_task, tasks))
    reduced = read(args.folder, 40, "nominal", full, identity())[0]
    rows = []
    core, _, outer = masks(geometry, case)
    for k, a in layouts.items():
        path = location(root, 40, "nominal", k)
        with np.load(path, allow_pickle=False) as file:
            field = file["fields"]
            if (file["mesh"].item() != 40 or file["drag"].item() != 3.
                    or file["key"].item() != geometry_id(*a) or file["bias_um"].item() != 0.
                    or file["samples"].item() != 2880 or not np.max(file["residuals"]) < 1e-7):
                raise ValueError(f"Wrong control at {path}")
            if k[0] == "bg":
                bg = field
                bg_res = float(np.max(file["residuals"]))
                continue
            u, b = reduced[k]
            mac = metrics(2*field, 2*bg, 2*bg, core, outer, target(cap, case))
            r6 = metrics(2*u, 2*b, 2*b, core, outer, target(cap, case))
            rows.append(dict(device=case, variant=k[1], mesh=40, key=geometry_id(*a),
                             ndof=int(file["ndof"]), residual=float(np.max(file["residuals"])),
                             reference_residual=bg_res, field_rel=np.linalg.norm(field-u)/np.linalg.norm(field),
                             **{f"{metric}_{source}": obj[metric] for source, obj in (("mac", mac), ("r6", r6))
                                for metric in ("L", "E", "J", "Txx", "dP_Pa")}))
    if args.complete:
        from .tol_direct import compare
        check = compare(root, args.folder, 40, ["nominal", "minus5", "plus5"])
        write_table(DATA/"tol_direct40.csv", check)
    write_table(DATA/"tol_cloak40.csv", rows)
    print([(q["variant"], q["L_mac"], q["L_r6"]) for q in rows])


if __name__ == "__main__":
    main()
