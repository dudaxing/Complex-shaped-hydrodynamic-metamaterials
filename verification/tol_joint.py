"""Independent whole-array validation of the combined adverse fabrication corner."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for variable in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
from reproduction import geometry
from .neighbor_fields import geometry_id, masks, persist, target, archived_workflow
from .tol_direct import BG, uniform, _connected, solve, location, assemble, _mobility_drop, _hash
from .tol_flow import identity, GEOMETRY, SAMPLES, run_path
from .tol_layouts import load_layouts
from .tol_response import couple, read, metrics, DATA, write_table, SCENARIOS
from .tol_validation import direct, field_error

LABELS = {"joint": "mix_minus_1560_80", "contact": "mix_minus_1560_0"}


def setup(group):
    label = LABELS[group]
    _, source, height, gap, _ = SCENARIOS[label]
    depth = (height+gap)/800.
    return label, source, depth, gap, 12/depth**2


def task(args):
    from .tol_geometry import ProcessWall
    folder, mesh, k, pair, group = args
    label, _, _, _, drag = setup(group)
    start = perf_counter()
    wall = ProcessWall(archived_workflow(folder)[0], *GEOMETRY["mix_minus"], samples=SAMPLES)
    grids = assemble(wall, *pair, mesh)
    sealed = _connected(grids)
    solution = solve(grids, mesh, drag)
    persist(location(folder, mesh, label, k), **solution, mesh=mesh, key=geometry_id(*pair),
            label=label, drag=drag, sealed=sealed, geometry=GEOMETRY["mix_minus"],
            identity=identity(), seconds=perf_counter()-start)
    print(mesh, k, round(perf_counter()-start, 1), flush=True)


def compare(root, folder, ref, layouts, cap, mesh, group):
    label, source, depth, gap, drag = setup(group)
    digest = identity()
    nominal = read(root, mesh, "nominal", layouts, digest)[0]
    reduced = read(root, mesh, source, layouts, digest)[0]
    with np.load(run_path(root, mesh, 6, source), allow_pickle=False) as lib:
        flags = lib["edits"]
    rows = []
    for i, (k, pair) in enumerate({BG: uniform(), **layouts}.items()):
        with np.load(location(folder, mesh, label, k), allow_pickle=False) as f:
            u = f["fields"]
            if (f["label"].item() != label or f["key"].item() != geometry_id(*pair)
                    or f["identity"].item() != digest or f["mesh"].item() != mesh
                    or f["drag"].item() != drag or not np.array_equal(f["geometry"], GEOMETRY["mix_minus"])
                    or tuple(flags[i]) != (0, 0, int(f["sealed"])) or not np.max(f["residuals"]) < 1.e-7):
                raise ValueError(f"Incompatible control {k} M{mesh}")
            q = dict(mesh=mesh, scenario=label, device=k[0], variant=k[1], key=f["key"].item(),
                     ndof=int(f["ndof"]), sealed=int(f["sealed"]), residual=float(np.max(f["residuals"])),
                     field_sha256=_hash(u))
        u0 = direct(ref, "nominal", k, pair, mesh)
        r, b = reduced[k if k != BG else next(iter(layouts))]
        r0, b0 = nominal[k if k != BG else next(iter(layouts))]
        if k == BG:
            r, r0 = b, b0
        c = u0+(r-r0)
        q["mobility_drop_min"], q["mobility_drop_max"] = _mobility_drop(u, r)
        q["field_r6_rel"], q["field_corrected_rel"] = field_error(r, u), field_error(c, u)
        block = [couple(a, depth, gap/800.) for a in (u, r, c)]
        if k == BG:
            bg, control = block, u0
            continue
        core, _, outer = masks(geometry, k[0])
        goal = target(cap, k[0])
        for tag, U, B, init, base in zip(("mac", "r6", "corrected"), block, bg,
                                         (u0, r0, u0), (control, b0, control), strict=True):
            m = metrics(U, B, 2*base, core, outer, goal)
            original = metrics(2*init, 2*base, 2*base, core, outer, goal)
            q["delta_L_"+tag] = m["L"]-original["L"]
            q["dp_"+tag+"_pct"] = 100*(m["dP_Pa"]/original["dP_Pa"]-1)
            for field in ("L", "E", "J", "angle_deg", "gain", "dP_Pa", "L_fixed"):
                q[field+"_"+tag] = m[field]
        rows.append(q)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--mesh", type=int, choices=(30, 40), required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--group", choices=LABELS, default="joint")
    args = p.parse_args()
    folder = args.folder.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    cap = archived_workflow(folder)[2]
    layouts = load_layouts()
    tasks = [(folder, args.mesh, k, pair, args.group) for k, pair in {BG: uniform(), **layouts}.items()
             if not location(folder, args.mesh, LABELS[args.group], k).exists()]
    if tasks:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(task, tasks))
    rows = compare(args.root, folder, args.reference, layouts, cap, args.mesh, args.group)
    write_table(DATA/f"tol_{args.group}{args.mesh}.csv", rows)


if __name__ == "__main__":
    main()
