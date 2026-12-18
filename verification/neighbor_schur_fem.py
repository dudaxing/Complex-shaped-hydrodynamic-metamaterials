"""Conforming periodic P2/P1 check for the equal-square counterexample.

All corners are vertices. No staggered stencils or fitted wall distances enter.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[k] = "1"

import numpy as np
from scipy.sparse.linalg import splu

from .lattice_fem import system
from .neighbor_schur_gap import THETA, equal_squares


OUTPUT = Path(__file__).with_name("data")/"neighbor_schur_fem.json"


def _rays(q):
    # Each edge has rays through all the corners of both possible squares.
    # Grade the intervals toward these rays on both sides of a tile seam.
    t = np.tan(THETA)
    a = -t-(1-t)*np.linspace(1., 0., 3*q+1)**2
    b = -t*np.cos(np.linspace(0., np.pi, 4*q+1))
    y = np.r_[a[:-1], b[:-1], -a[:0:-1]]
    x = np.ones_like(y)
    return .5*np.vstack([np.column_stack(z) for z in ((x, y), (-y, x), (-x, -y), (y, -x))])


def _mesh(tiles, q):
    n = len(tiles)
    outer = _rays(q)
    count, layers = len(outer), 4*q
    i = np.arange(count*layers)
    j = np.where((i+1) % count, i+1, i+1-count)
    quad = np.column_stack((i, i+count, j+count, j))
    centers = np.repeat((i+count*(layers+1))[:, None], 4, axis=1)
    local = np.stack([quad, np.roll(quad, -1, axis=1), centers], axis=-1).reshape(-1, 3)
    vertices, triangles, walls = [], [], []
    for ix, iy in np.ndindex(n, n):
        _, w, _, t = tiles[ix][iy]
        c, s = np.cos(t), np.sin(t)
        local_xy = outer @ np.array([[c, -s], [s, c]])
        inner = outer*w/(2*np.max(abs(local_xy), axis=1, keepdims=True))
        rings = np.linspace(inner, outer, layers+1).reshape(-1, 2)
        tile = np.vstack([rings, rings[quad].mean(axis=1)]) + [ix+.5, iy+.5]
        shift = len(vertices)*len(tile)
        vertices.append(tile)
        triangles.append(local+shift)
        walls.append(np.arange(count)+shift)
    xyz = np.vstack(vertices)
    tri = np.vstack(triangles)
    # Use untranslated coordinates in element integration. Only the DOF
    # identifiers are merged across neighboring faces and opposite edges.
    key = np.round(xyz, 12) % n
    _, labels = np.unique(key, axis=0, return_inverse=True)
    pres = labels[tri]
    nvert = int(labels.max()+1)
    edges, index = np.unique(np.sort(np.stack([pres, np.roll(pres, -1, axis=1)],
                                              axis=-1).reshape(-1, 2)), axis=0, return_inverse=True)
    wall = np.zeros(nvert, bool)
    wall[labels[np.concatenate(walls)]] = True
    interior = ~np.r_[wall, wall[edges].all(axis=1)]
    ids = np.full(len(interior), -1)
    ids[interior] = np.arange(interior.sum())
    velocity = ids[np.column_stack((pres, nvert+index.reshape(-1, 3)))]
    return xyz[tri], velocity, pres


def solve(name, w, q):
    arrangement = equal_squares(w)[name]
    tiles = ((arrangement[0][0],),) if name == "uniform" else arrangement
    xyz, v, p = _mesh(tiles, q)
    area = len(tiles)**2
    fluid = np.linalg.det(xyz[:, 1:]-xyz[:, :1]).sum()/2/area
    A, F = system(xyz, v, p)
    x = splu(A, diag_pivot_thresh=.01).solve(F)
    K = F.T@x/area
    k = np.trace(K)/2
    residual = np.linalg.norm(A@x-F)/np.linalg.norm(F)
    error = np.linalg.norm(K-K.T)/k
    iso = np.linalg.norm(K-k*np.eye(2))/k
    if not (abs(fluid-(1-w*w)) < 1.e-11 and residual < 1.e-8 and error < 1.e-9
            and np.linalg.eigvalsh(K)[0] > 0 and (name == "stripe" or iso < 1.e-8)):
        raise ArithmeticError((name, w, q, fluid, residual, error, iso))
    return dict(K=K.tolist(), k=k, dofs=len(x), triangles=len(xyz), residual=residual,
                reciprocity=error, fluid_area_fraction=fluid, isotropy_error=iso)


def _run(job):
    q, d = job
    w = .68 if d is None else (1-d)/(np.cos(THETA)+np.sin(THETA))
    row = dict(q=q, width=w, gap=1-w*(np.cos(THETA)+np.sin(THETA)))
    for name in ("uniform", "checker", "stripe") if d is None else ("uniform", "checker"):
        row[name] = solve(name, w, q)
    a, b = row["uniform"]["k"], row["checker"]["k"]
    row.update(checker_over_gap2=b/row["gap"]**2, ratio=b/a,
               minimax_relative_lower=abs(a-b)/(a+b), minimax_d_AI_lower=abs(np.log(a/b))/np.sqrt(2))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    args = ap.parse_args()
    jobs = [(q, d) for q in (1, 2, 3) for d in (None, .24, .18, .12, .09, .06, .045, .03)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(_run, jobs):
            rows.append(r)
            print(r["q"], r["gap"], r["ratio"], r["checker_over_gap2"], flush=True)
    out = dict(theta_rad=THETA, pitch=1., rows=rows)
    OUTPUT.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
