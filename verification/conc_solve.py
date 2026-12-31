"""Fresh whole-device Stokes solves with the locked 40 mm layouts.

Use this driver in an isolated, pinned archive (see conc_bundle.py).
Each child handles one factorization and checks the unpermuted equations.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import platform

import numpy as np

from . import lid_full as flow
from .conc_inputs import case, KEYS, ARCHIVE
from .lid_full_reverse import ordered
from .tol_geometry import ProcessWall

SIGNATURE = "7a703db72953e9321a7de39519e43d2459e468ff3b53876317e9cb85d0c6668f"


def planar_equilibrated(grids, mesh, drag):
    """Same open Brinkman system as tol_direct, equilibrated two-phase solve on Linux."""
    from scipy import sparse
    system = flow.mac(grids, 1./mesh, False)
    rhs = system.F
    matrix = system.A + sparse.diags(drag*rhs.sum(axis=1), format="csc")
    upper = sparse.triu(matrix, format="csr")
    upper.setdiag(matrix.diagonal())
    upper.sort_indices()
    sol, _, peak, it = flow.solve(upper, rhs)
    rel = np.linalg.norm(matrix @ sol-rhs, axis=0)/np.linalg.norm(rhs, axis=0)
    if not np.all(rel < 1.e-7):
        raise ArithmeticError("Planar residual")
    return dict(fields=flow._means(system.fields(sol), mesh), residuals=rel,
                ndof=matrix.shape[0], nnz=matrix.nnz, peak=peak, refinements=it)


def solve_one(out, d, v, m, depth, gap, level, reverse=False):
    import scipy
    import shapely
    import pypardiso

    if (flow.signature() != SIGNATURE or (d, v) not in KEYS or m < 4 or
            level not in (0, 1, 2, 3) or not 0 <= gap < depth or
            (depth != 1600 and depth != 1600+gap and level != 0) or
            (level == 0 and gap != 0)):
        raise ValueError("Case outside the protocol")
    sid, params = case(d, v)
    key = flow.geometry_id(sid, params)
    if key != KEYS[d, v]:
        raise ValueError("Layout mismatch")
    out.mkdir(exist_ok=True, parents=True)
    path = flow.name(out, d, v, m, gap, level, depth)
    if path.exists():
        raise FileExistsError(path)
    start = perf_counter()
    wall = ProcessWall(flow.archived_workflow(out)[0], 0., samples=2880)
    grids = flow.assemble(wall, sid, params, m)
    p, u, w = grids
    old = p > 0
    sealed = flow._connected(grids)
    for i, j in np.argwhere(old & (p == 0)):
        if (old[i-1, j] and u[i, j] > 0 or old[i+1, j] and u[i+1, j] > 0 or
                old[i, j-1] and w[i, j] > 0 or old[i, j+1] and w[i, j+1] > 0):
            raise ArithmeticError("Internal lower component has active faces")
    meta = dict(device=d, variant=v, key=key, mesh=m, depth_um=depth, gap_um=gap,
                level=level, signature=SIGNATURE, archive=ARCHIVE, sealed=sealed,
                runner=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                runtime=json.dumps(dict(python=platform.python_version(), os=platform.system(),
                                        scipy=scipy.__version__, numpy=np.__version__,
                                        shapely=shapely.__version__, pypardiso=pypardiso.__version__,
                                        threads=os.getenv("MKL_NUM_THREADS"))),
                ordering="reverse" if reverse else "native")
    if level == 0:
        ans = planar_equilibrated(grids, m, 12./(depth/800)**2)
    else:
        tab = flow.forms(grids, m, gap/800, level, depth/800)
        mat = flow.assembly(tab)
        rhs = tab["rhs"]
        meta.update(ndof=mat.shape[0], nnz=mat.nnz)
        print("assembled", path.stem, mat.shape, mat.nnz, flush=True)
        if reverse:
            mat = ordered(mat)
            y, _, peak, it = flow.solve(mat, rhs[::-1].copy())
            y = y[::-1].copy()
            del mat
            mat = flow.assembly(tab)
        else:
            y, _, peak, it = flow.solve(mat, rhs)
        r = mat @ y + mat.T @ y - mat.diagonal()[:, None]*y - rhs
        rel = np.linalg.norm(r, axis=0)/np.linalg.norm(rhs, axis=0)
        if not np.all(rel < 1.e-7):
            raise ArithmeticError("Unpermuted residual")
        # Remove both pressure cross terms before computing pure viscous work.
        n = tab["pressure"][0].shape[0]
        work = y.T @ rhs
        cross = y[-n:].T @ r[-n:]
        diss = y.T @ (rhs+r) - cross - cross.T
        balance = np.linalg.norm(diss-work)/np.linalg.norm(work)
        del mat
        ans = flow.outputs(tab, y)
        ans.update(peak=peak, residuals=rel, refinements=it, work_residual=balance)
        if balance >= 1.e-8 or np.any(ans["vertical_energy"] <= 0):
            raise ArithmeticError("Nonphysical dissipation or work imbalance")
        for s in ("upper", "over_tip"):
            ans[s] = ans[s].mean((0, 1))
    t = perf_counter()-start
    flow.persist(path, **meta, **ans, seconds=t)
    print("done", path.stem, t, ans["residuals"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("device")
    parser.add_argument("variant")
    for arg in ["mesh", "depth", "gap", "level"]:
        parser.add_argument(arg, type=int)
    parser.add_argument("--reverse", action="store_true")
    a = parser.parse_args()
    solve_one(a.output.resolve(), a.device, a.variant, a.mesh, a.depth, a.gap, a.level, a.reverse)
