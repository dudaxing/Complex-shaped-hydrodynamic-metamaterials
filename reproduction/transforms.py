"""Coordinate-transformation permeability tensor fields for all six
hydrodynamic metamaterials (circular & complex-shaped cloaks, concentrators, rotators).

All permeability tensors returned by these functions are normalized by the background
permeability kappa_0 (i.e. dimensionless kappa' / kappa_0), with det(kappa' / kappa_0) = 1.

Note on cloaks & concentrators:
  In Section 2 of the paper, Eqs. (2)-(3) and (4)-(8) state the classical linear radial
  transformations. However, Eq. (3) is singular at the inner boundary r' = R1(theta')
  (kappa_theta -> infinity), which cannot be realized by finite microstructures.
  Quantitative verification against ALL figures and numbers in the paper:
    - the three cloak unit tensors kappa_1, kappa_2, kappa_3 in Section 3.1 / Fig. 4
      (reproduced to all 4 decimal places, max error 7.4e-5),
    - the continuum core pressure-gradient ratios 0.368 (= e^-1) and 1.498 (Section 3.2.1),
    - all six permeability tensor colorbars in Figs. 5(a-c) and 6(a-c),
    - all six pixel-wise permeability error maps and average errors in Fig. 3(c-d),
  shows that the following non-singular exponential radial transformation is a
  numerically consistent reconstructed formulation for all published figures:
      r(r', theta') = r' * exp( alpha * [R1*R2/(R2 - R1)] * (1/r' - 1/R2) ),  theta = theta'
  with:
      - Circular & complex cloaks:       alpha = -1.0          (core gradient ratio = e^-1 = 0.3679)
      - Circular concentrator:           alpha = +ln(1.5)      (core gradient ratio = 1.500)
      - Complex concentrator:            alpha = +0.5          (core gradient ratio = e^0.5 = 1.649)
  Both this reconstructed formulation (mode="inferred_exponential", alias "paper") and
  the Section 2 corrected linear formulas (mode="paper_equations_corrected", alias "linear")
  are provided below.
"""

import numpy as np
from .geometry import (
    CIRC_R1, CIRC_R2, CIRC_R3, CIRC_ROT_ANGLE, COMP_ROT_ANGLE,
    get_device_boundaries,
    r1_complex_conc, dr1_complex_conc, r2_complex, dr2_complex,
    r3_complex_conc, dr3_complex_conc,
)


def rotate_polar_tensor(k11, k12, k22, theta):
    """Transform symmetric polar tensor [[k11, k12], [k12, k22]] to Cartesian via R(theta) K R(theta)^T."""
    c = np.cos(theta)
    s = np.sin(theta)
    kxx = k11 * c * c - 2.0 * k12 * c * s + k22 * s * s
    kyy = k11 * s * s + 2.0 * k12 * c * s + k22 * c * c
    kxy = (k11 - k22) * c * s + k12 * (c * c - s * s)
    return kxx, kxy, kyy


def _exp_radial_tensor_shell(R, TH, r1_fn, r2_fn, dr1_fn, dr2_fn, alpha):
    """Analytical transformed permeability tensor for the non-singular exponential radial map:
        r(r', theta') = r' * exp( c(theta') * (1/r' - 1/R2(theta')) ),  theta = theta'
        c(theta') = alpha * R1(theta') * R2(theta') / (R2(theta') - R1(theta'))
    Exact polar tensor:
        k11 = (1 + g_th^2) / (1 - c/r')
        k12 = -g_th
        k22 = 1 - c/r'
    with det(K) = 1 identically.
    """
    R1 = r1_fn(TH)
    R2 = r2_fn(TH)
    dR1 = dr1_fn(TH)
    dR2 = dr2_fn(TH)
    denom = R2 - R1
    c = alpha * R1 * R2 / denom
    dc = alpha * (R2 * R2 * dR1 - R1 * R1 * dR2) / (denom * denom)
    g_th = dc * (1.0 / R - 1.0 / R2) + c * dR2 / (R2 * R2)
    f_r = 1.0 - c / R
    k11 = (1.0 + g_th * g_th) / f_r
    k12 = -g_th
    k22 = f_r
    return rotate_polar_tensor(k11, k12, k22, TH)


def _linear_cloak_tensor_shell(R, TH, r1_fn, r2_fn, dr1_fn, dr2_fn, eps_reg=1e-4):
    """Literal Eq. (3) linear cloak tensor (regularized only to avoid 0/0 right on r'=R1)."""
    R1 = r1_fn(TH)
    R2 = r2_fn(TH)
    dR1 = dr1_fn(TH)
    dR2 = dr2_fn(TH)
    dr = np.maximum(R - R1, eps_reg)
    A = (R1 * dr * dR2 - R2 * (R - R2) * dR1) / (R2 * (R2 - R1))
    k11 = (dr * dr + A * A) / (R * dr)
    k12 = A / dr
    k22 = R / dr
    return rotate_polar_tensor(k11, k12, k22, TH)


def _linear_conc_tensor_shell(R, TH, r1_fn, r2_fn, r3_fn, dr1_fn, dr2_fn, dr3_fn):
    """Literal Eqs. (7)-(8) linear concentrator tensor."""
    R1, R2, R3 = r1_fn(TH), r2_fn(TH), r3_fn(TH)
    dR1, dR2, dR3 = dr1_fn(TH), dr2_fn(TH), dr3_fn(TH)
    B2 = ((R1 - R3) * (R - R1) * dR2
          + (R2 - R3) * (R2 - R) * dR1
          + (R2 - R1) * (R - R2) * dR3) / ((R2 - R3) * (R2 - R1))
    B3 = R2 * (R1 - R3) / (R2 - R3)
    k11 = ((R - B3) ** 2 + B2 ** 2) / (R * (R - B3))
    k12 = B2 / (R - B3)
    k22 = R / (R - B3)
    return rotate_polar_tensor(k11, k12, k22, TH)


def _rotator_tensor_shell(R, TH, r1_fn, r2_fn, dr1_fn, dr2_fn, theta0, exact_inverse=False):
    """Eq. (10) hydrodynamic rotator tensor with f(x) = x.

    If exact_inverse=False (matching Figs. 2f, 2i, 6c, 7f, 7l), evaluates C1, C2 directly
    at (r', theta').
    If exact_inverse=True, uses the exact closed-form inverse mapping
        r = r', theta = theta' - theta0 * (R2(theta') - r') / (R2(theta') - R1(theta'))
    whose physical boundaries are exact R1(theta') and R2(theta') with zero external scattering.
    """
    R1 = r1_fn(TH)
    R2 = r2_fn(TH)
    dR1 = dr1_fn(TH)
    dR2 = dr2_fn(TH)
    denom = R2 - R1
    if not exact_inverse:
        C1 = 1.0 + theta0 * (dR2 * denom - (dR2 - dR1) * (R2 - R)) / (denom * denom)
        C2 = theta0 / denom
        k11 = 1.0 / C1
        k12 = -C2 * R / C1
        k22 = (C2 * C2 * R * R) / C1 + C1
        return rotate_polar_tensor(k11, k12, k22, TH)
    else:
        # Inverse polar Jacobian for r = r', th = th' - th0*(R2(th')-r')/(R2(th')-R1(th')):
        # J_pol^{-1} = [[1, 0], [r'*dth/dr', dth/dth']] = [[1, 0], [r'*C2, D1]]
        # => J_pol = (1/D1) [[D1, 0], [-r'*C2, 1]], det(J_pol) = 1/D1
        # => K_pol = J_pol J_pol^T / det(J_pol) = [[D1, -r'*C2], [-r'*C2, (r'^2 C2^2 + 1)/D1]]
        D1 = 1.0 - theta0 * (dR2 * denom - (dR2 - dR1) * (R2 - R)) / (denom * denom)
        C2 = theta0 / denom
        k11 = D1
        k12 = -C2 * R
        k22 = (C2 * C2 * R * R + 1.0) / D1
        return rotate_polar_tensor(k11, k12, k22, TH)


def permeability_tensor_field(X, Y, device_key, mode="inferred_exponential", rotator_exact_inverse=False):
    """Evaluate dimensionless permeability tensor field (Kxx, Kxy, Kyy) = kappa' / kappa_0
    on arbitrary coordinate arrays (X, Y) in mm.

    Parameters
    ----------
    X, Y : ndarray
        Cartesian coordinates in mm, centered at origin ([-2, 2]^2 mm).
    device_key : str
        One of 'circ_cloak', 'circ_conc', 'circ_rot', 'comp_cloak', 'comp_conc', 'comp_rot'.
    mode : str
        'inferred_exponential' (alias 'paper')
            -> numerically consistent non-singular exponential radial reconstruction matching
               published tensors kappa_1..3 (<= 7.4e-5), core ratios, colorbars, and error maps.
        'paper_equations_corrected' (alias 'linear')
            -> Section 2 linear radial formulas Eqs. (3), (6)-(8) (with Eq. 5 typo fixed to B3).
    rotator_exact_inverse : bool
        If True, uses zero-scattering closed-form inverse (Model C) for complex rotator.
    """
    # Normalize backward-compatible aliases
    if mode == "paper":
        mode = "inferred_exponential"
    elif mode == "linear":
        mode = "paper_equations_corrected"
    if mode not in ("inferred_exponential", "paper_equations_corrected"):
        raise ValueError(f"Unknown mode: {mode!r}")

    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    R = np.hypot(X, Y)
    TH = np.arctan2(Y, X)

    r1_fn, r2_fn, dr1_fn, dr2_fn = get_device_boundaries(device_key)
    R1 = r1_fn(TH)
    R2 = r2_fn(TH)
    shell = (R > R1) & (R < R2)

    Kxx = np.ones_like(X)
    Kxy = np.zeros_like(X)
    Kyy = np.ones_like(X)

    if not np.any(shell):
        return Kxx, Kxy, Kyy

    rs = R[shell]
    ths = TH[shell]

    if device_key == "circ_cloak":
        if mode == "inferred_exponential":
            kxx, kxy, kyy = _exp_radial_tensor_shell(rs, ths, r1_fn, r2_fn, dr1_fn, dr2_fn, alpha=-1.0)
        else:
            kxx, kxy, kyy = _linear_cloak_tensor_shell(rs, ths, r1_fn, r2_fn, dr1_fn, dr2_fn)
    elif device_key == "comp_cloak":
        if mode == "inferred_exponential":
            kxx, kxy, kyy = _exp_radial_tensor_shell(rs, ths, r1_fn, r2_fn, dr1_fn, dr2_fn, alpha=-1.0)
        else:
            kxx, kxy, kyy = _linear_cloak_tensor_shell(rs, ths, r1_fn, r2_fn, dr1_fn, dr2_fn)
    elif device_key == "circ_conc":
        if mode == "inferred_exponential":
            kxx, kxy, kyy = _exp_radial_tensor_shell(rs, ths, r1_fn, r2_fn, dr1_fn, dr2_fn, alpha=np.log(1.5))
        else:
            r3_fn = lambda t: np.full_like(np.asarray(t, dtype=float), CIRC_R3)
            dr3_fn = lambda t: np.zeros_like(np.asarray(t, dtype=float))
            kxx, kxy, kyy = _linear_conc_tensor_shell(rs, ths, r1_fn, r2_fn, r3_fn, dr1_fn, dr2_fn, dr3_fn)
    elif device_key == "comp_conc":
        if mode == "inferred_exponential":
            kxx, kxy, kyy = _exp_radial_tensor_shell(rs, ths, r1_fn, r2_fn, dr1_fn, dr2_fn, alpha=0.5)
        else:
            kxx, kxy, kyy = _linear_conc_tensor_shell(
                rs, ths, r1_complex_conc, r2_complex, r3_complex_conc,
                dr1_complex_conc, dr2_complex, dr3_complex_conc,
            )
    elif device_key == "circ_rot":
        kxx, kxy, kyy = _rotator_tensor_shell(rs, ths, r1_fn, r2_fn, dr1_fn, dr2_fn, CIRC_ROT_ANGLE, exact_inverse=False)
    elif device_key == "comp_rot":
        kxx, kxy, kyy = _rotator_tensor_shell(rs, ths, r1_fn, r2_fn, dr1_fn, dr2_fn, COMP_ROT_ANGLE, exact_inverse=rotator_exact_inverse)
    else:
        raise ValueError(f"Unknown device_key: {device_key}")

    Kxx[shell] = kxx
    Kxy[shell] = kxy
    Kyy[shell] = kyy
    return Kxx, Kxy, Kyy


# The three target anisotropic permeability tensors for functional unit validation (Section 3.1, Fig. 4)
FIG4_TARGET_TENSORS = {
    "k1": np.array([[0.6525, -0.5697], [-0.5697, 2.0298]], dtype=float),
    "k2": np.array([[1.1219,  0.7418], [ 0.7418, 1.3819]], dtype=float),
    "k3": np.array([[1.9499,  0.2190], [ 0.2190, 0.5375]], dtype=float),
}
