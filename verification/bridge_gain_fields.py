"""Independent 2^4 process study for two archived complex concentrators and their background.

No whole-array direct MAC solves. Every R6 system uses two drive columns and two
core adjoint columns with a common sparse factorization.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from reproduction import geometry
from . import port_operator as op
from .fab_adjoint import assemble
from .fab_generate import load
from .limit_wall import uniform
from .neighbor_fields import DATA, archived_workflow, geometry_id, persist
from .tol_flow import SAMPLES, identity, layout_ids

ROOT = Path("output/BridgeGain")
DEV = "comp_conc"
ORDER = 6
MESHES = (30, 40)
NAMES = ("background", "full", "fixed_refine")
CORE, SHELL, _ = geometry.device_region_masks(*geometry.unit_centroids_mm(), DEV)
WT = CORE.ravel().astype(float)/CORE.sum()


def layouts():
    baseline = load(DATA/"floor_winners.npz")[DEV, "full"]
    modified = load(DATA/"coop_shortlist.npz")[DEV, "fixed_refine"]
    return dict(zip(NAMES, (uniform(), baseline, modified), strict=True))


def maps():
    pairs = layouts()
    keys, ids = layout_ids(pairs)
    changes = np.flatnonzero(ids["full"] != ids["fixed_refine"])
    if len(changes) != 18 or not SHELL.ravel()[changes].all():
        raise ValueError("Expected 18 shell edits")
    return pairs, keys, ids, changes


def process(mask):
    if not 0 <= mask < 16:
        raise ValueError(mask)
    return 5.*bool(mask & 1), .005*bool(mask & 2), 20.*bool(mask & 4), 1600.+40.*bool(mask & 8)


def signature(mesh):
    h = hashlib.sha256(identity().encode())
    for source in ("bridge_gain_fields.py", "fab_adjoint.py"):
        h.update(Path(__file__).with_name(source).read_bytes().replace(b"\r\n", b"\n"))
    h.update(np.array([mesh, ORDER, SAMPLES], dtype="<i4").tobytes())
    for x in layouts().values():
        h.update(geometry_id(*x).encode())
    h.update(CORE.tobytes())
    return h.hexdigest()


def solve(library, index):
    import pypardiso
    start = perf_counter()
    S, d, B = (a[index] for a in library)
    ids, upper, rhs = assemble(S, d)
    adjoint = np.zeros_like(rhs)
    np.add.at(adjoint, ids, d*WT[:, None, None])
    rhs = np.asfortranarray(np.column_stack([rhs, adjoint]))
    solver = pypardiso.PyPardisoSolver(mtype=-2)
    try:
        v = solver.solve(upper, rhs)
    finally:
        solver.free_memory(everything=True)
    residual = upper@v+upper.T@v-upper.diagonal()[:, None]*v-rhs
    err = np.linalg.norm(residual, axis=0)/np.linalg.norm(rhs, axis=0)
    flux = np.linalg.norm(residual[-2500:])/np.linalg.norm(v[:-2500])
    y, z = v[ids, :2], v[ids, 2:]
    field = B+d.swapaxes(1, 2)@y
    K = field.mean(axis=0)
    symmetry = np.linalg.norm(K-K.T)/np.linalg.norm(K)
    if not (err.max() < 1.e-7 and flux < 1.e-7 and symmetry < 1.e-7
            and np.linalg.eigvalsh(K)[0] > 0):
        raise ArithmeticError("Invalid condensed solution")
    diagnostics = [max(err[:2]), max(err[2:]), flux, symmetry, perf_counter()-start]
    return (field, y, z, index, library), diagnostics


def difference(first, last):
    """Two exact finite decompositions of a core mean change, with opposite endpoint tests."""
    _, y, lam, i, src = first
    _, v, mu, j, dst = last
    S, d, B = (b[j]-a[i] for a, b in zip(src, dst, strict=True))

    def term(state, test):
        local = B+d.swapaxes(1, 2)@state
        return WT[:, None, None]*local+test.swapaxes(1, 2)@(d-S@state)
    values = np.stack([term(v, lam), term(y, mu)])
    check = last[0][CORE.ravel()].mean(axis=0)-first[0][CORE.ravel()].mean(axis=0)
    if not np.max(abs(values.sum(axis=1)-check)) < 1.e-11:
        raise ArithmeticError("Nonclosing finite-change decomposition")
    return values


def run(job):
    from .tol_geometry import ProcessWall
    root, m = job
    state = signature(m)
    micro = archived_workflow(root)[0]
    _, keys, ids, edits = maps()
    reference = None
    # The endpoint comparison uses the common plus5 reference.
    for p in (1, 7, 0, 3, 5, 2, 4, 6):
        start = perf_counter()
        t, shrink, r, _ = process(p)
        wall = ProcessWall(micro, t, r, shrink, samples=SAMPLES)
        samples = [op.distances(wall, k, np.frombuffer(raw, dtype=np.float64), m) for k, raw in keys]
        flags = np.array([v for _, v in samples])
        if flags[:, :2].any():
            raise ValueError("Trace clipping")
        counts = np.stack([[np.count_nonzero(grid > 0) for grid in s] for s, _ in samples])
        wall_s = perf_counter()-start
        for mask in (p, p+8):
            _, _, _, depth = process(mask)
            start = perf_counter()
            drag = 12./(depth/800.)**2
            blocks = [op.condense_tile(s, changed, m, ORDER, drag) for s, changed in samples]
            local = tuple(np.stack([b[k] for b in blocks]) for k in range(3))
            local_s = perf_counter()-start
            results, costs = zip(*(solve(local, ids[v]) for v in NAMES), strict=True)
            if mask == 1:
                reference = results
            U = np.stack([x[0] for x in results])
            changes = difference(*results[1:])
            process_change = np.stack([difference(a, b) for a, b in zip(reference, results, strict=True)])
            raw = dict(fields=U.reshape(3, 50, 50, 2, 2), changes=changes[:, edits], ids=edits,
                       process_change=process_change, times=costs, blocks=len(keys), wall_s=wall_s if p == mask else 0.,
                       local_s=local_s, sealed=np.stack([flags[i, 2] for i in ids.values()]),
                       counts=np.stack([counts[i] for i in ids.values()]), key=state,
                       checksum=hashlib.sha256(U.tobytes()).hexdigest(), m=m, mask=mask)
            if signature(m) != state:
                raise RuntimeError("Changed solver inputs")
            persist(filename(root, m, mask), **raw)
            print("M", m, "mask", mask, "local", round(local_s, 2), "wall", round(raw["wall_s"], 2),
                  "residual", np.max(np.array(costs)[:, :4]), flush=True)


def filename(root, m, mask):
    return root/f"gain_M{m}_{mask:02d}.npz"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    archived_workflow(args.root.resolve())
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run, [(args.root.resolve(), m) for m in MESHES]))
