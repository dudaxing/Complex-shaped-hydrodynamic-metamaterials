"""Conforming, horizontally solenoidal Ritz check of a square post and lid gap.

Run python -B -m verification.tol_depth from the repository root. Only the
horizontal streamfunction is discretized. Vertical modal solutions are exact.
"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import math
import os
from pathlib import Path

if __name__ == "__main__":
    for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_key] = "2"

import numpy as np
from scipy.linalg import eigh, solve


PITCH_UM = 800.
WIDTH = .56
CASES = ((1600, 0), (1600, 20), (1600, 40), (1600, 80), (1600, 160), (1560, 40))
DATA = Path(__file__).resolve().parent / "data" / "tol_depth.csv"


def _line(x):
    """Cubic Hermite Gram matrices of orders 0, 1, 2, using physical slopes."""
    u, w = np.polynomial.legendre.leggauss(4)
    t = .5*(1+u)
    phi = (np.array([1-3*t**2+2*t**3, t-2*t**2+t**3, 3*t**2-2*t**3, t**3-t**2]),
           np.array([-6*t+6*t**2, 1-4*t+3*t**2, 6*t-6*t**2, 3*t**2-2*t]),
           np.array([-6+12*t, -4+6*t, 6-12*t, 6*t-2]))
    for k, v in enumerate(phi):
        a = np.zeros((2*len(x), 2*len(x)))
        for i, h in enumerate(np.diff(x)):
            p = v*np.array([1., h, 1., h])[:, None]/h**k
            sl = slice(2*i, 2*i+4)
            a[sl, sl] += .5*h*(p*w) @ p.T
        yield (a+a.T)/2


def _spectrum(a, b):
    """Diagonal congruence for the value/slope scaling, then B-orthonormalize."""
    s = np.diag(b)**-.5
    values, vectors = eigh((a*s)*s[:, None], (b*s)*s[:, None])
    if values[0] <= 0:
        raise ValueError("Unexpected nonpositive periodic mode")
    return values, vectors*s[:, None]


def _reduce(a, active, lift, constant):
    """Gram matrix on the perforated plane, using a smooth unit-flux lift."""
    out = np.empty((len(active)+1, len(active)+1))
    out[:-1, :-1] = a[np.ix_(active, active)]
    last = a @ lift
    out[-1, :-1] = out[:-1, -1] = last[active]
    out[-1, -1] = lift @ last + constant
    return out


def horizontal(m, grade=1.5):
    """Quarter-cell modes. m intervals each side of the post edge in each axis."""
    if not isinstance(m, int) or not 1 <= m <= 16 or not 1 <= grade <= 2:
        raise ValueError("Expected 1..16 intervals per subregion and grading in [1,2]")
    b = WIDTH/2
    r = np.linspace(0., 1., m+1)**grade
    x = np.r_[b*(1-r[::-1]), b+(.5-b)*r[1:]]
    dof = np.arange(2*len(x))
    # psi even in x, odd in y. Its nonperiodic component Q*y is separate.
    ix, iy = np.delete(dof, [1, -1]), np.delete(dof, [0, -2])
    line = list(_line(x))
    x0, x1, x2 = (a[np.ix_(ix, ix)] for a in line)
    y0, y1, y2 = (a[np.ix_(iy, iy)] for a in line)
    mass = 4*(np.kron(x1, y0)+np.kron(x0, y1))
    stiff = 4*(np.kron(x2, y0)+2*np.kron(x1, y1)+np.kron(x0, y2))
    # The post occupies [0,b]^2. Force the entire bicubic there to vanish.
    i, j = np.meshgrid(ix, iy, indexing="ij")
    active = np.flatnonzero((i//2 > m) | (j//2 > m))
    y = x[j//2]
    z = np.maximum(y-b, 0.)/(.5-b)
    lift = ((i % 2 == 0)*np.where(j % 2 == 0, .5*z**2-y, z/(.5-b)-1)).ravel()
    lam, v = _spectrum(_reduce(stiff, active, lift, 0.), _reduce(mass, active, lift, 1.))
    force = v[-1].copy()
    mu, u = _spectrum(stiff, mass)
    # Modal trace map from the perforated plane into the full plane.
    # The uniform mode (eigenvalue zero) has coefficient force @ trace.
    projected = np.column_stack([mass[:, active], mass @ lift]) @ v
    transfer = u.T @ projected
    defect = np.linalg.norm(transfer.T @ transfer + np.outer(force, force)
                            - np.eye(len(force)), ord=np.inf)
    if defect > 1e-6:
        raise ValueError(f"Modal trace lost isometry, defect {defect:g}")
    return lam, force, mu, transfer, float(defect)


def _clamped(eig, depth):
    """Flux, interface traction forcing, and impedance of a unit-forced mode."""
    if depth <= 0 or np.any(eig < 0):
        raise ValueError("Invalid modal depth or eigenvalue")
    x = np.sqrt(eig)*depth
    z = x*x
    # Series at zero avoid cancellation for the uniform parallel-plate mode.
    q = 1/12-z/120+17*z*z/20160
    b = .5-z/24+z*z/240
    r = 1+z/3-z*z/45
    mask = x > .002
    b[mask] = np.tanh(.5*x[mask])/x[mask]
    q[mask] = (1-2*b[mask])/z[mask]
    r[mask] = x[mask]/np.tanh(x[mask])
    return depth**3*q, depth*b, r/depth


def conductance(modes, h, g):
    """Unit-gradient conductance, artificial no-slip split, and solve residual."""
    if h <= 0 or g < 0:
        raise ValueError("Nonphysical depth or gap")
    lam, f, mu, t, _ = modes
    q, b, r = _clamped(lam, h)
    sealed = (f*f) @ q + g**3/12
    if not g:
        return float(sealed), float(sealed), 0.
    _, _, ru = _clamped(mu, g)
    lhs = t.T @ (ru[:, None]*t) + np.outer(f, f)/g
    lhs[np.diag_indices_from(lhs)] += r
    rhs = f*(b + .5*g)
    trace = solve(lhs, rhs, assume_a="pos")
    residual = lhs @ trace - rhs
    rel = np.linalg.norm(residual)/np.linalg.norm(rhs)
    # Evaluate the variational functional, retaining the solve defect.
    gain = trace @ (rhs-residual)
    if gain < 0 or rel > 1e-8:
        raise ValueError("Failed positive interface solve")
    return float(sealed+gain), float(sealed), float(rel)


def upper_bound(h, g):
    """Continuum upper bound from relaxed cross-sectional strip resistances."""
    if h <= 0 or g < 0:
        raise ValueError("Nonphysical depth or gap")
    c = 1-WIDTH
    # Ignore z derivatives in the lower neck. In the gap retain only vertical
    # shear with one or two no-slip plates, depending on lateral position.
    neck = (h*c**3 + g**3*(4*c+WIDTH))/12
    outside = (h+g)**3/12
    return 1/(WIDTH/neck+c/outside)


@lru_cache(maxsize=32)
def _track_a(depth, kappa=1.):
    from .study_microscale import solve_periodic_stokes_full_tensor

    cell = solve_periodic_stokes_full_tensor(WIDTH, WIDTH, 0., N=40,
                                            brinkman_drag=12/(depth**2*kappa))
    if cell["rel_res"] > 1e-8:
        raise ValueError("Track A solve failed")
    return (cell["Kxx"]+cell["Kyy"])/(2*kappa)


def common(k, depth, gap):
    alpha = (gap/depth)**3
    return depth*(1-alpha)**2*k/(1-alpha*12*k/depth**2)+gap**3/12


def rows(m):
    modes = horizontal(m)
    lam, f, mu, _, defect = modes

    def hermite(depth, kappa=1.):
        return (f*f) @ (1/(kappa*lam+12/depth**2))

    baseline = None
    for h_um, g_um in CASES:
        h, g = h_um/PITCH_UM, g_um/PITCH_UM
        d = h+g
        ritz, sealed, residual = conductance(modes, h, g)
        result = dict(ritz=ritz, ritz_sealed=sealed)
        for name, k in (("n40", _track_a), ("hermite", hermite)):
            result["split_"+name] = h*k(h)+g**3/12
            result["common_"+name] = common(k(d), d, g)
            result["parabolic_"+name] = common(k(d, 1.2), d, g)
        bound = upper_bound(h, g)
        if not (0 < result["parabolic_hermite"] <= ritz+1e-11 and sealed <= ritz < bound):
            raise ValueError("Inconsistent variational or continuum bound")
        if baseline is None:
            baseline = result
        changes = {key+"_change_pct": 100*(val/baseline[key]-1) for key, val in result.items()}
        yield dict(h_um=h_um, g_um=g_um, D_um=h_um+g_um, half_intervals=2*m,
                   post_modes=len(lam), gap_modes=len(mu)+1, trace_isometry_inf=defect,
                   trace_relative_residual=residual, trace_gain=ritz-sealed, upper_bound=bound,
                   empty_plates=d**3/12, **result, **changes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args(argv)
    data = []
    for m in (2, 4, 8, 16):
        block = list(rows(m))
        if data and any(r["ritz"]+1e-11 < old["ritz"] for r, old in zip(block, data[-len(block):])):
            raise ValueError("Nested Ritz lower bound decreased")
        data.extend(block)
        print(f"{2*m} half-cell intervals, contact {block[0]['ritz']:.10g}, "
              f"40 um gap {block[2]['ritz_change_pct']:.6g}%", flush=True)
    with args.output.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
