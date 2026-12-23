"""Joint tolerance corners and local spatial structure, using the same R6 equations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for env in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[env] = "1"

import numpy as np
from reproduction.geometry import device_region_masks, unit_centroids_mm
from . import port_operator as op
from .limit_wall import uniform
from .neighbor_fields import persist
from .tol_flow import STATES, identity, layout_ids, run, run_path
from .tol_layouts import load_layouts


JOINT = {f"{shape}_{d}": (shape, d, 1.) for shape in ("mix_plus", "mix_minus")
         for d in (1560, 1640, 1720)}
JOINT["d1720"] = ("nominal", 1720, 1.)
MODES = ("shell", "background", "gradient", "checker", "random0", "random1", "random2", "random3")
SPATIAL = [f"{label}_{mode}" for label in ("plus2", "minus2") for mode in MODES]


def joint(job):
    for name, settings in JOINT.items():
        if STATES.setdefault(name, settings) != settings:
            raise ValueError("State collision")
    run(job)


def pattern(mode, device):
    """Return a signed field in {-1,0,1}. The matched background has the same locations."""
    if mode in ("shell", "background"):
        shell = device_region_masks(*unit_centroids_mm(), device)[1]
        return (shell if mode == "shell" else ~shell).astype(int)
    x, y = np.indices((50, 50))
    if mode == "gradient":
        return np.where(x < 25, -1, 1)
    if mode == "checker":
        return 1-2*((x+y) % 2)
    if mode not in MODES:
        raise ValueError("Unknown tolerance map")
    # Four exactly balanced, reproducible draws. The two signs are antithetic.
    seed = 984301+int(mode[-1])
    return np.random.default_rng(seed).permutation(np.tile([1, -1], 1250)).reshape(50, 50)


def spatial(job):
    """Reassemble complete interfaces under heterogeneous offsets without refitting any local tile."""
    root, mesh, label = job
    out = run_path(root, mesh, 6, label)
    fingerprint = identity()
    if out.exists():
        with np.load(out) as f:
            if f["identity"].item() != fingerprint or f["state"].item() != label:
                raise ValueError("Stale spatial output")
        return
    start = perf_counter()
    layouts = {("bg", "uniform"): uniform(), **load_layouts()}
    keys, ids = layout_ids(layouts)
    total = len(keys)
    sign, mode = label.split("_")
    mats, rhs, base, flags = [], [], [], []
    for name in ("minus2", "nominal", "plus2"):
        with np.load(run_path(root, mesh, 6, name)) as file:
            if (file["identity"].item() != fingerprint or file["state"].item() != name or
                    len(file["blocks"]) != total or file["names"].tolist() != list(map(list, layouts))):
                raise ValueError("Stale or mismatched tile library")
            mats.extend(file["blocks"])
            rhs.extend(file["rhs"])
            base.extend(file["base"])
            flags.extend(file["flags"])
            hashes = file["keys"]
    library = list(zip(mats, rhs, base, strict=True))
    flags = np.array(flags)
    refs, fields, metadata, edits = {}, [], [], []
    count = 0
    for device, variant in list(layouts)[1:]:
        mapping = (1 if sign == "plus2" else -1)*pattern(mode, device).ravel()
        offset = (mapping+1)*total
        code = mapping.tobytes()
        if code not in refs:
            idx = ids["bg", "uniform"] + offset
            refs[code] = op._global([library[i] for i in idx], 50, 6)
            count += 1
        bg, diag_bg = refs[code]
        idx = ids[device, variant] + offset
        u, diag = op._global([library[i] for i in idx], 50, 6)
        count += 1
        fields.append([u, bg])
        edits.append(flags[idx].sum(axis=0))
        metadata.append([max(diag[k], diag_bg[k]) for k in ("rel_res", "flux_res", "reciprocity")])
    residual, flux, symmetry = np.array(metadata).T
    persist(out, fields=fields, residuals=residual, flux=flux, symmetry=symmetry, edits=edits,
            keys=hashes[1:], names=list(layouts)[1:], identity=fingerprint, state=label,
            mesh=mesh, order=6, seconds=perf_counter()-start, solves=count)
    print("spatial", mesh, label, count, round(perf_counter()-start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--meshes", type=int, nargs="+", default=(30, 40))
    parser.add_argument("--stage", choices=("joint", "spatial", "both"), default="both")
    args = parser.parse_args()
    root = args.root.resolve()
    with ProcessPoolExecutor(args.workers) as pool:
        if args.stage in ("both", "spatial"):
            list(pool.map(spatial, [(root, m, label) for label in SPATIAL for m in args.meshes]))
        if args.stage in ("both", "joint"):
            digest = identity()
            list(pool.map(joint, [(root, m, 6, n, digest, False)
                                 for n in JOINT for m in args.meshes]))
