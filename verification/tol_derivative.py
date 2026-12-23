"""Audit fixed-active-set wall and depth derivatives in a periodic 3 x 3 patch."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import os
from pathlib import Path

if __name__ == "__main__":
    for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[_key] = "1"

import numpy as np
from scipy import sparse as sp

from .neighbor_schur import _means, _solve, mac, relative


PITCH = 800.
N = 3
M = 12
DATA = Path(__file__).resolve().parent / "data" / "tol_derivative.csv"
# Straight half-length, end radius (um), angle (degrees). Zero length is a disk.
SHAPES = (((0, 187, 0), (117, 153, 31), (90, 155, -46)),
          ((126, 127, -18), (85, 148, 69), (0, 154, 0)),
          ((104, 149, 5), (75, 178, -58), (0, 222, 0)))
STATES = ((0., 1600., 0., 0.), (-5., 1520., 0., 0.), (5., 1680., 0., 0.),
          (-2., 1560., .0025, 0.), (2., 1640., -.005, 0.))
DIRECTIONS = ("bias_um", "depth_um", "shrink", "neighbor_um")
STEPS = (.16, 80., .0008, .16)


def _distance(x, y, params):
    """Exact periodic union SDF. Return pitch-normalized distances and derivatives."""
    bias, _, shrink, neighbor = params
    x, y = np.meshgrid(x, y, indexing="ij")
    dist = np.full(x.shape, np.inf)
    slope = np.zeros((*x.shape, 4))
    period = N*PITCH
    for i, j in np.ndindex(N, N):
        length, radius, angle = SHAPES[i][j]
        chosen = (i, j) == (0, 1)
        r = (1-shrink)*radius + bias + chosen*neighbor
        ell = (1-shrink)*length
        if r <= 0 or ell < 0 or r+ell >= PITCH*(.5-1/M):
            raise ValueError("Post is degenerate or too close to the tile boundary")
        dx = (x-(i+.5)*PITCH+period/2) % period - period/2
        dy = (y-(j+.5)*PITCH+period/2) % period - period/2
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        cut = np.maximum(np.abs(c*dx+s*dy)-ell, 0.)
        norm = np.hypot(cut, -s*dx+c*dy)
        ratio = np.divide(cut, norm, out=np.zeros_like(norm), where=norm > 0)
        win = norm-r < dist
        dist[win] = norm[win]-r
        slope[win, 0] = -1.
        slope[win, 2] = radius+length*ratio[win]
        slope[win, 3] = -float(chosen)
    return dist/PITCH, slope/PITCH


def _cut_slopes(sys, grids, slopes):
    """Each directed active-to-inactive link contributes at most one diagonal term."""
    derivative = np.zeros((len(sys.F), 4))
    branch = []
    for idx, phi, jac in zip(sys.faces, grids[1:], slopes[1:]):
        phi, jac = phi[:N*M, :N*M], jac[:N*M, :N*M]
        for axis in (0, 1):
            for step in (-1, 1):
                cut = (idx >= 0) & (np.roll(idx, step, axis=axis) < 0)
                u = idx[cut]
                d0, d1 = phi[cut], np.roll(phi, step, axis=axis)[cut]
                p0, p1 = jac[cut], np.roll(jac, step, axis=axis)[cut]
                if np.any((d1 < 0) & (d0-d1 <= 1e-12)):
                    raise ValueError("Degenerate wall distance denominator")
                moving = (d1 < 0) & (d0 > .05*(d0-d1))
                branch.append(((d1 < 0).tobytes(), moving.tobytes()))
                # Differentiate (d0-d1)/d0. Clipped and inactive-fluid links are fixed.
                values = (d1[:, None]*p0-d0[:, None]*p1)/d0[:, None]**2
                derivative[u[moving]] += values[moving]
    return derivative, branch


@dataclass
class State:
    sys: object
    a: sp.csc_matrix
    x: np.ndarray
    slopes: np.ndarray
    active: tuple
    branch: list
    k: np.ndarray
    local: np.ndarray
    residual: float


def _central(sys, x):
    return _means(sys.fields(x), M)[1, 1]


def state(params):
    depth = params[1]
    if depth <= 0 or params[2] >= 1:
        raise ValueError("Expected a positive height and positive post scaling")
    c = (np.arange(N*M)+.5)*PITCH/M
    f = np.arange(N*M+1)*PITCH/M
    grids, slopes = zip(*(_distance(x, y, params) for x, y in ((c, c), (f, c), (c, f))))
    sys = mac(grids, 1./M, True)
    drag = 12*(PITCH/depth)**2
    mass = sys.F.sum(axis=1)
    a = (sys.A+sp.diags(drag*mass)).tocsc()
    x = _solve(a, sys.F, pin=sys.pressure[0, 0])
    derivative, branch = _cut_slopes(sys, grids, slopes)
    derivative[:, 1] = -2*drag/depth*mass
    active = tuple((v >= 0).tobytes() for v in (sys.pressure, *sys.faces))
    return State(sys, a, x, derivative, active, branch, sys.F.T @ x/N**2, _central(sys, x),
                 relative(a @ x, sys.F))


def tangent(base, direction):
    rhs = -base.slopes[:, direction, None]*base.x
    dx = _solve(base.a, rhs, pin=base.sys.pressure[0, 0])
    dk = base.x.T @ rhs/N**2
    if relative(base.sys.F.T @ dx/N**2, dk) > 1e-9:
        raise ValueError("Adjoint and tangent permeability derivatives disagree")
    return dk, _central(base.sys, dx), relative(base.a @ dx, rhs)


def compare(params, base, direction, analytic, step):
    dk, dl, residual = analytic
    shift = step*np.eye(4)[direction]
    plus, minus = state(params+shift), state(params-shift)
    fixed = minus.active == base.active == plus.active
    smooth = fixed and minus.branch == base.branch == plus.branch
    fd_k = (plus.k-minus.k)/(2*step)
    fd_l = (plus.local-minus.local)/(2*step)
    matrix_error = ""
    if fixed:
        delta = (plus.a-minus.a)/(2*step)
        exact = sp.diags(base.slopes[:, direction])
        matrix_error = sp.linalg.norm(delta-exact)/sp.linalg.norm(exact)
    return dict(bias_um=params[0], depth_um=params[1], shrink=params[2],
                variable=DIRECTIONS[direction], step=step, same_dofs=int(fixed), same_branch=int(smooth),
                ndof_minus=len(minus.x)-1, ndof=len(base.x)-1, ndof_plus=len(plus.x)-1,
                matrix_rel=matrix_error, K_rel=relative(fd_k, dk), center_rel=relative(fd_l, dl),
                Kxx=base.k[0, 0], Kxx_dot=dk[0, 0], Kxx_fd=fd_k[0, 0],
                center_xx=base.local[0, 0], center_xx_dot=dl[0, 0], center_xx_fd=fd_l[0, 0],
                center_yx_dot=dl[1, 0], center_yx_fd=fd_l[1, 0],
                solve_rel=max(minus.residual, base.residual, plus.residual), tangent_rel=residual)


def rows():
    for params in STATES:
        base = state(params)
        for direction, step in enumerate(STEPS):
            analytic = tangent(base, direction)
            for k in range(4):
                yield compare(params, base, direction, analytic, step/2**k)
            if params == STATES[0] and direction == 0:
                for size in (2., 5.):
                    yield compare(params, base, direction, analytic, size)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args(argv)
    data = list(rows())
    fixed = [r for r in data if r["same_branch"]]
    print(f"{len(fixed)} fixed branches, {len(data)-len(fixed)} transitions")
    with args.output.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
