"""Check the linear lattice coupling by projecting circular-wall shear.

Run with python -B -m verification.check_lattice_wall_shear. Both estimates
share one circular Stokes state per mesh. The wall integral uses no mesh
motion, differentiated matrices or noncircular solves.
"""
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np

from .lattice_shape_derivative import Circle


def project_wall(cell, order=8):
    """Return [alpha, beta_1] as complex numbers, retaining imaginary leakage."""
    # Radial mesh: the inner wall is local edge 01 of one triangle per chord.
    wall, _, tri = cell.topology
    adjacent = (tri[:, 0] < len(wall)) & (tri[:, 1] < len(wall))
    if np.count_nonzero(adjacent) != len(wall):
        raise ValueError("incomplete circular wall")
    xyz = cell.xyz[adjacent]
    dof = cell.vel[adjacent]
    if np.any(dof[:, [0, 1, 3]] != -1):
        raise ValueError("expected a no-slip P2 boundary edge")

    # Rows = P2 node, physical velocity component, body-force direction.
    # Wall DOF -1 indexes the explicitly zero last row.
    nv = int(cell.vel.max()+1)
    u = np.zeros((nv+1, 2, 2))
    u[:nv, 0], u[:nv, 1] = cell.U[:nv], cell.U[nv:2*nv]
    local_u = u[dof]
    edges = xyz[:, 1:]-xyz[:, :1]
    grad = np.array([[-1., -1.], [1., 0.], [0., 1.]]) @ np.linalg.inv(edges).transpose(0, 2, 1)
    cross = np.abs(np.linalg.det(xyz[:, :2]))
    coeff = np.zeros(2, dtype=complex)
    arc = 0.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    for t, weight in zip((1+nodes)/2, weights/2):
        lam = np.array([1-t, t, 0.])
        point = lam @ xyz
        r2 = np.sum(point**2, axis=1)
        # Polar projection of a straight chord onto the reference circle.
        dpsi = weight*cross/r2
        arc += dpsi.sum()
        radial = point/np.sqrt(r2[:, None])
        tangent = np.column_stack((-radial[:, 1], radial[:, 0]))
        dl = np.einsum("eij,ej->ei", grad, radial)
        dr = np.column_stack(((4*lam-1)*dl, 4*(lam*np.roll(dl, -1, axis=1)
                                               + np.roll(lam, -1)*dl)))
        tau = np.einsum("ei,eijb,ej->eb", dr, local_u, tangent)
        spin = (radial[:, 0]+1j*radial[:, 1])**2
        # Complex square, not an absolute square: both cross terms are needed.
        coeff += np.stack((spin.conj(), spin)) @ (dpsi*(tau[:, 0]+1j*tau[:, 1])**2)
    if abs(arc-2*np.pi) > 1e-8:
        raise ArithmeticError("angular quadrature does not cover the full circle")
    radius_sq = cell.fraction/np.pi  # unit cell area = 1
    return -radius_sq*coeff/(4*cell.kc)


def check(n, fraction, level):
    cell = Circle(n, fraction, level)
    wall = project_wall(cell)
    quadrature_change = float(np.max(np.abs(wall-project_wall(cell, 5))))
    # Independent volume route. At pi/4 the co-rotating first-order response
    # is alpha - beta_1, including in D6 where beta_1 must vanish.
    k0, k45 = [cell.coefficients(theta, order=1, energy_only=True)["log"][0, 1]
                for theta in (0., np.pi/4)]
    alpha, beta1 = (k0+k45)/2, (k0-k45)/2
    if not (np.isfinite(wall).all() and np.max(abs(wall.imag)) < 1e-8 and
            quadrature_change < 1e-8 and (n == 4 or max(abs(wall[1]), abs(beta1)) < 1e-8)):
        raise ArithmeticError("failed shear symmetry or quadrature check")
    return dict(n=n, fraction=fraction, level=level, layers=cell.layers,
                n_dof=len(cell.U), k_c=cell.kc, base_residual=cell.residual,
                alpha_wall=wall[0].real, alpha_volume=alpha,
                alpha_relative_gap=abs(wall[0].real/alpha-1),
                beta1_wall=wall[1].real, beta1_volume=beta1,
                beta1_absolute_gap=abs(wall[1].real-beta1),
                beta1_relative_gap=abs(wall[1].real/beta1-1) if n == 4 else None,
                alpha_imag=wall[0].imag, beta1_imag=wall[1].imag,
                quadrature_change=quadrature_change)


def main():
    rows = []
    for n in (4, 6):
        for phi in (.15, .30):
            for level in (8, 16, 24):
                row = check(n, phi, level)
                print(f"D{n} phi={phi:.2f} L={level:2d} "
                      f"wall={row['beta1_wall']:.8g} volume={row['beta1_volume']:.8g} "
                      f"quad={row['quadrature_change']:.2e}", flush=True)
                rows.append(row)
    data = dict(
        convention="Unit area, unit viscosity. Linear lab-frame log-K deviator = "
                   "alpha*eta + beta1*conj(eta), eta=s*exp(2i*theta).",
        note="beta1 is beta for D4. In D6 beta1 vanishes, separate from quadratic beta.",
        method="Circular P2 wall gradient on each chord, polar angle quadrature "
               "(8 points vs 5), compared with linear-extension matrix derivatives.",
        rows=rows)
    path = Path(__file__).with_name("data")/"lattice_wall_shear_results.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
