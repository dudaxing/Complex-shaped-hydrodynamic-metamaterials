"""Compare true Stokes, exact condensation, and piecewise periodic-tensor closures."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[k] = "1"

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu

from . import study_v2
from .lattice_coupling import distance
from .neighbor_schur import assembled_distances, direct, relative, schur
from .neighbor_schur_gap import equal_squares
from .replay_lattice_mfdco import geometry
from .study_microscale import solve_periodic_stokes_full_tensor


DATA = Path(__file__).with_name("data")
OUTPUT = DATA/"neighbor_schur_results.json"
WINDOWS = {"circ_rot_hybrid": (6, 25), "comp_rot_deployed": (32, 23)}


def cases():
    result = equal_squares()
    info = {}
    report = json.loads((DATA/"lattice_mfdco_results.json").read_text(encoding="utf-8"))
    with np.load(DATA/"lattice_mfdco_layouts.npz", allow_pickle=False) as archive:
        for tag, (i, j) in WINDOWS.items():
            case = report["cases"][tag]
            sid, p, shell = geometry(case, archive)
            level = case["selected"]-1
            result[tag] = tuple(tuple((int(sid[level, a, b]), *p[level, a, b, :3])
                                      for b in range(j, j+3)) for a in range(i, i+3))
            info[tag] = dict(pass_number=level+1, lower_corner=[i, j],
                             layout_sha256=case["passes"][level]["layout_sha256"],
                             shell=shell[i:i+3, j:j+3].tolist())
    return result, info


def darcy(k, periodic, refinement):
    """Q1 continuous pressure corrector with exact quadrature of a cellwise SPD K."""
    n = len(k)
    r, size = refinement, n*refinement
    i, j = np.indices((size, size)).reshape(2, -1)
    width = size if periodic else size+1
    ids = np.stack([((i+a) % width)*width + (j+b) % width
                    for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], axis=-1)
    coeff = k[i//r, j//r]
    corners = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    grad = r*corners/2
    a_local = np.zeros((len(i), 4, 4))
    for x in (-1/np.sqrt(3), 1/np.sqrt(3)):
        for y in (-1/np.sqrt(3), 1/np.sqrt(3)):
            g = grad*(1+corners[:, ::-1]*[y, x])
            a_local += (g@coeff@g.T)/(4*r*r)
    ii = np.broadcast_to(ids[:, :, None], a_local.shape)
    jj = np.broadcast_to(ids[:, None, :], a_local.shape)
    A = sp.coo_matrix((a_local.ravel(), (ii.ravel(), jj.ravel())),
                      shape=(width**2, width**2)).tocsc()
    F = np.zeros((width**2, 2))
    np.add.at(F, ids, grad@coeff/r**2)
    free = np.ones((width, width), bool)
    if periodic:
        free[0, 0] = False
    else:
        free[[0, -1], :] = free[:, [0, -1]] = False
    free = free.ravel()
    sol = np.zeros_like(F)
    sol[free] = splu(A[free][:, free].tocsc()).solve(F[free])
    v = coeff@(np.eye(2)-grad.T@sol[ids])
    return v.reshape(n, r, n, r, 2, 2).mean(axis=(1, 3))


def _independent(tiles, m):
    """Periodic fields for every distinct shape, with no neighbor information."""
    states = {}
    k = np.empty((len(tiles), len(tiles), 2, 2))
    for i, j in np.ndindex(k.shape[:2]):
        s = tiles[i][j]
        if s not in states:
            state, mean, diag = direct(((s,),), m, True)
            if diag["direct_residual"] > 1.e-8 or diag["min_eigenvalue"] <= 0:
                raise ArithmeticError("invalid isolated-cell coefficient")
            states[s] = state, mean[0, 0]
        k[i, j] = states[s][1]
    return states, k


def _normal_jump(tiles, states, periodic):
    """Two-drive normal-velocity L2 mismatch on identified tile edges."""
    n = len(tiles)
    jump, scale = 0., 0.
    for i, j in np.ndindex(n, n):
        for axis in (0, 1):
            if not periodic and (i, j)[axis] == n-1:
                continue
            nb = tiles[(i+(axis == 0)) % n][(j+(axis == 1)) % n]
            a = np.take(states[tiles[i][j]][0][axis], -1, axis=axis)
            b = np.take(states[nb][0][axis], 0, axis=axis)
            jump += np.sum((a-b)**2)
            scale += .5*np.sum(a*a+b*b)
    return np.sqrt(jump/scale)


def _v2(tiles, m, means):
    """Keep V2's original diagonal pressure regularizer and MKL backend."""
    n = len(tiles)
    # V2 uses this module constant only to reshape its cell averages.
    with patch.object(study_v2, "N_UNITS", n):
        out = study_v2.solve_stokes_mac_two_basis(
            1/m, *assembled_distances(tiles, m), mu=1., dP=n, L_dom=n)
    coarse = np.stack([out[k] for k in ("ux_x", "ux_y", "uy_x", "uy_y")], axis=-1)
    return relative(coarse.reshape(means.shape), means)


def _results(value, truth):
    k, k0 = (q.mean(axis=(0, 1)) for q in (value, truth))
    return dict(K=k.tolist(), field_rel=relative(value, truth), mean_rel=relative(k, k0),
                d_AI=float(distance(k0, k)), cells=value.tolist())


def _study(job):
    name, tiles, m = job
    rows = []
    states, k = _independent(tiles, m)
    for periodic in (True, False):
        ref, q, diag = direct(tiles, m, periodic)
        reduced, trace = schur(tiles, m, periodic, ref)
        diag.update(trace, means_rel=relative(reduced, q))
        if max(v for key, v in diag.items() if key not in
               ("ndof", "trace_dofs", "min_eigenvalue")) > 1.e-8 or diag["min_eigenvalue"] <= 0:
            raise ArithmeticError((name, m, periodic, diag))
        if not periodic and m in (20, 25):
            diag["v2_field_rel"] = _v2(tiles, m, q)
            if diag["v2_field_rel"] > 1.e-7:
                raise ArithmeticError("original open MAC and pressure-exact solution differ")
        if name == "uniform" and periodic:
            _, w, h, t = tiles[0][0]
            sol = solve_periodic_stokes_full_tensor(w, h, t, N=m, force_superlu=True)
            old = np.array([[sol["Kxx"], sol["Kxy"]], [sol["Kyx"], sol["Kyy"]]])
            diag["microscale_rel"] = relative(old, k[0, 0])
            if diag["microscale_rel"] > 1.e-7 or relative(k, q) > 1.e-8:
                raise ArithmeticError("homogeneous periodic limit failed")
        fine = darcy(k, periodic, 32)
        coarse = darcy(k, periodic, 16)
        rows.append(dict(case=name, m=m, boundary="periodic" if periodic else "open",
                         direct_K=q.mean(axis=(0, 1)).tolist(), direct_cells=q.tolist(),
                         independent=_results(k, q), darcy=_results(fine, q),
                         darcy_refinement_rel=relative(coarse, fine),
                         independent_normal_jump=_normal_jump(tiles, states, periodic),
                         diagnostics=diag))
    return rows


def _bounds(rows):
    out = []
    for m in sorted({r["m"] for r in rows}):
        for bc in ("periodic", "open"):
            group = {r["case"]: r for r in rows if r["m"] == m and r["boundary"] == bc}
            a, b = group["uniform"], group["checker"]
            u, v = np.array(a["direct_K"]), np.array(b["direct_K"])
            out.append(dict(m=m, boundary=bc,
                            input_rel=relative(np.array(a["independent"]["cells"]),
                                               np.array(b["independent"]["cells"])),
                            minimax_mean_rel_lower=np.linalg.norm(u-v)/(np.linalg.norm(u)+np.linalg.norm(v)),
                            minimax_d_AI_lower=float(distance(u, v)/2)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    args = ap.parse_args()
    tiles, source = cases()
    jobs = [(name, t, m) for m in (20, 25, 40, 60, 80) for name, t in tiles.items()]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for pair in pool.map(_study, jobs):
            rows.extend(pair)
            print(pair[0]["case"], pair[0]["m"],
                  [round(r["darcy"]["field_rel"], 5) for r in pair], flush=True)
    results = dict(convention="unit pitch and viscosity, fields indexed x,y,component,drive",
                   shape="id (0 rectangle, 1 ellipse), width, height, CCW angle in radians",
                   tiles=tiles, source=source, rows=rows, lower_bounds=_bounds(rows))
    OUTPUT.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("Wrote", OUTPUT)


if __name__ == "__main__":
    main()
