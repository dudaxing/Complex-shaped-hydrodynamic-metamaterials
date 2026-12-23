"""Two post-design factor experiments on the original circular rotator. No search."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[env] = "1"

import numpy as np
from reproduction import geometry
from . import port_operator as op
from .fab_generate import load
from .neighbor_fields import geometry_id, archived_workflow, masks, persist
from .tol_flow import SAMPLES, identity, layout_ids
from .tol_layouts import load_layouts
from .tol_response import DATA, MESHES

DEVICE = "circ_rot"
ROOT = Path("output/JointCause")
FACTORS = {"edit": ("shorten", "thicken", "override"), "radial": ("inner", "middle", "outer")}
BOUNDARIES = (7., 7.+8/3, 7.+16/3, 15.)


def masks_and_radius():
    core, shell, outer = masks(geometry, DEVICE)
    x, y = geometry.unit_centroids_mm()
    radius = np.hypot(x, y)*10
    if not np.array_equal(shell, (radius >= 7.) & (radius < 15.)):
        raise ValueError("Unexpected 40 mm rotator geometry")
    return core, shell, outer, radius


def designs():
    original = load_layouts()[DEVICE, "free"]
    projected = load(DATA/"fab_candidates.npz")[DEVICE, "free_s0r0"]
    winner = load(DATA/"fab_winners.npz")[DEVICE, "robust"]
    if (not np.array_equal(original[0], projected[0])
            or not np.array_equal(original[1][..., 2:], projected[1][..., 2:])
            or np.any(projected[1][..., 0] > original[1][..., 0])
            or np.any(projected[1][..., 1] < original[1][..., 1])):
        raise ValueError("Unexpected manufacturing projection")
    return original, projected, winner


def changed(a, b):
    return (a[0] != b[0]) | np.any(a[1] != b[1], axis=-1)


def experiments():
    """Two complete 2^3 cubes with common original and projection endpoints."""
    a, b, c = designs()
    _, shell, _, radius = masks_and_radius()
    replacer = changed(b, c)
    if ((replacer | changed(a, b)) & ~shell).any():
        raise ValueError("Unintended change outside the shell")
    layouts, lookup = {}, {}
    for group in FACTORS:
        for mask in range(8):
            sid, params = a[0].copy(), a[1].copy()
            if group == "edit":
                for j in (0, 1):
                    if mask & (1 << j):
                        params[..., j] = b[1][..., j]
                if mask & 4:
                    sid[replacer] = c[0][replacer]
                    params[replacer] = c[1][replacer]
            else:
                for j, (lo, hi) in enumerate(zip(BOUNDARIES[:-1], BOUNDARIES[1:], strict=True)):
                    if mask & (1 << j):
                        band = (radius >= lo) & (radius < hi)
                        params[band] = b[1][band]
            key = geometry_id(sid, params)
            layouts[key] = sid, params
            lookup[group, mask] = key
    if len(layouts) != 14 or lookup["edit", 3] != lookup["radial", 7]:
        raise ValueError("Incorrect common endpoints")
    return layouts, lookup


def run(job):
    from .tol_geometry import ProcessWall
    root, m = job
    layouts, _ = experiments()
    keys, ids = layout_ids(layouts)
    wall = ProcessWall(archived_workflow(root)[0], samples=SAMPLES)
    start = perf_counter()
    blocks = [op.condense_tile(*op.distances(wall, k, np.frombuffer(x), m), m, 6, 3.)
              for k, x in keys]
    flags = np.array([b[3] for b in blocks])
    if flags[:, :2].any():
        raise ValueError("Unexpected trace clipping")
    block_time = perf_counter()-start
    print(m, "blocks", len(blocks), round(block_time, 2), flush=True)
    rows = []
    for key, code in ids.items():
        now = perf_counter()
        u, diag = op._global([blocks[i] for i in code], 50, 6)
        seconds = perf_counter()-now
        rows.append((key, u, diag["rel_res"], diag["flux_res"], diag["reciprocity"],
                     flags[code, 2].sum(), seconds))
        print(m, key[:8], len(rows), round(seconds, 2), flush=True)
    persist(root/f"cube{m}.npz", **dict(zip(
        ("keys", "fields", "residual", "flux", "reciprocity", "sealed", "seconds"),
        zip(*rows), strict=True)), blocks=len(blocks), library_seconds=block_time,
        mesh=m, samples=SAMPLES, drag=3., order=6, identity=identity())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=2, choices=(1, 2))
    args = p.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    archived_workflow(args.root.resolve())
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run, [(args.root.resolve(), mesh) for mesh in MESHES]))
