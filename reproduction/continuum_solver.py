"""2D anisotropic Darcy continuum finite-element solver (Q1 bilinear elements + PARDISO).

Solves:
    div( kappa'(x, y) * grad P ) = 0   on [-2, 2] x [-2, 2] mm
with constant pressure inlet/outlet (P_max = 1 Pa, P_min = 0 Pa) and zero-normal-flux
(impermeable wall) boundary conditions on the remaining two sides.

Darcy velocity:
    u = -(kappa' / mu_0) * grad P
Normalized velocity magnitude:
    v / v_b = |u| / v_b,   where v_b = (kappa_0 / mu_0) * (dP / L_dom)
Notice that both P(x, y) and v / v_b depend ONLY on the dimensionless tensor kappa' / kappa_0.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .geometry import DOMAIN_SIZE_MM, DP_APPLIED, device_region_masks
from .transforms import permeability_tensor_field


def solve_darcy_fem(K_func, N=240, direction="LR", L_dom=DOMAIN_SIZE_MM, dP=DP_APPLIED):
    """Solve div(K grad P) = 0 on [-L_dom/2, L_dom/2]^2 using uniform N x N Q1 elements.

    Parameters
    ----------
    K_func : callable
        K_func(X, Y) -> (Kxx, Kxy, Kyy) dimensionless permeability tensor arrays.
    N : int
        Number of elements per side (N x N elements, (N+1) x (N+1) nodes).
    direction : {'LR', 'TB'}
        'LR': P=dP on left (x=-L/2), P=0 on right (x=+L/2).
        'TB': P=dP on top  (y=+L/2), P=0 on bottom (y=-L/2).

    Returns
    -------
    dict with keys:
        xs, ys : 1D node coordinates (N+1,) in mm
        xc, yc : 1D element center coordinates (N,) in mm
        P      : 2D nodal pressure field (N+1, N+1) in Pa
        Pc     : 2D element-center pressure field (N, N) in Pa
        ux_n, uy_n : 2D element-center velocity components normalized by v_b (N, N)
        vmag_n : 2D element-center velocity magnitude |v| / v_b (N, N)
        Kxx, Kxy, Kyy : 2D element-center dimensionless permeability tensor (N, N)
    """
    half = 0.5 * L_dom
    h = L_dom / N
    xs = np.linspace(-half, half, N + 1)
    ys = np.linspace(-half, half, N + 1)
    xc = 0.5 * (xs[:-1] + xs[1:])
    yc = 0.5 * (ys[:-1] + ys[1:])
    XC, YC = np.meshgrid(xc, yc, indexing="ij")

    Kxx, Kxy, Kyy = K_func(XC, YC)
    kxx_f = Kxx.ravel()
    kxy_f = Kxy.ravel()
    kyy_f = Kyy.ravel()

    # Reference Q1 element stiffness matrices on [0, h]^2 using 2x2 Gauss quadrature
    gp = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
    coords = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    Gxx = np.zeros((4, 4))
    Gyy = np.zeros((4, 4))
    Gxy = np.zeros((4, 4))
    for xi in gp:
        for eta in gp:
            dNx = np.array([0.25 * c[0] * (1.0 + c[1] * eta) for c in coords]) * (2.0 / h)
            dNy = np.array([0.25 * c[1] * (1.0 + c[0] * xi) for c in coords]) * (2.0 / h)
            w = 0.25 * h * h
            Gxx += w * np.outer(dNx, dNx)
            Gyy += w * np.outer(dNy, dNy)
            Gxy += w * (np.outer(dNx, dNy) + np.outer(dNy, dNx))

    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    M = N + 1
    enodes = np.stack([
        ii * M + jj,
        (ii + 1) * M + jj,
        (ii + 1) * M + (jj + 1),
        ii * M + (jj + 1),
    ], axis=-1).reshape(-1, 4)

    I = np.repeat(enodes, 4, axis=1).ravel()
    J = np.tile(enodes, (1, 4)).ravel()
    Ke = (
        kxx_f[:, None] * Gxx.ravel()[None, :]
        + kxy_f[:, None] * Gxy.ravel()[None, :]
        + kyy_f[:, None] * Gyy.ravel()[None, :]
    ).ravel()

    A = sp.coo_matrix((Ke, (I, J)), shape=(M * M, M * M)).tocsr()

    if direction == "LR":
        inlet = np.arange(M)                   # i = 0, all j (x = -half)
        outlet = N * M + np.arange(M)          # i = N, all j (x = +half)
    elif direction == "TB":
        inlet = np.arange(M) * M + N           # all i, j = N (y = +half)
        outlet = np.arange(M) * M              # all i, j = 0 (y = -half)
    else:
        raise ValueError(f"Invalid direction: {direction}")

    bc_nodes = np.concatenate([inlet, outlet])
    bc_vals = np.concatenate([np.full(M, dP), np.zeros(M)])
    is_bc = np.zeros(M * M, dtype=bool)
    is_bc[bc_nodes] = True
    free = np.where(~is_bc)[0]

    p = np.zeros(M * M)
    p[bc_nodes] = bc_vals
    rhs = -A[free, :] @ p
    A_ff = A[free, :][:, free]
    try:
        import pypardiso
        p[free] = pypardiso.spsolve(A_ff, rhs)
    except ImportError:
        p[free] = spla.spsolve(A_ff.tocsc(), rhs)
    P = p.reshape(M, M)

    # Element-center pressure and gradient
    Pc = 0.25 * (P[:-1, :-1] + P[1:, :-1] + P[1:, 1:] + P[:-1, 1:])
    dPdx = 0.5 * ((P[1:, :-1] - P[:-1, :-1]) + (P[1:, 1:] - P[:-1, 1:])) / h
    dPdy = 0.5 * ((P[:-1, 1:] - P[:-1, :-1]) + (P[1:, 1:] - P[1:, :-1])) / h

    # Background pressure gradient magnitude = dP / L_dom
    grad_bg = dP / L_dom
    ux_n = -(Kxx * dPdx + Kxy * dPdy) / grad_bg
    uy_n = -(Kxy * dPdx + Kyy * dPdy) / grad_bg
    vmag_n = np.hypot(ux_n, uy_n)

    return {
        "xs": xs, "ys": ys, "xc": xc, "yc": yc,
        "P": P, "Pc": Pc,
        "ux_n": ux_n, "uy_n": uy_n, "vmag_n": vmag_n,
        "Kxx": Kxx, "Kxy": Kxy, "Kyy": Kyy,
        "direction": direction,
    }


def solve_device_continuum(device_key, direction="LR", N=240, mode="paper", rotator_exact_inverse=False):
    """Run continuum Darcy simulation for one of the 6 hydrodynamic metamaterials."""
    K_func = lambda X, Y: permeability_tensor_field(
        X, Y, device_key, mode=mode, rotator_exact_inverse=rotator_exact_inverse
    )
    res = solve_darcy_fem(K_func, N=N, direction=direction)
    res["device_key"] = device_key
    res["metrics"] = compute_continuum_metrics(res, device_key)
    return res


def solve_homogeneous_plate_continuum(K_tensor, N=240, direction="LR"):
    """Run continuum Darcy simulation for a homogeneous anisotropic plate (Fig. 4a-c)."""
    kxx, kxy, kyy = float(K_tensor[0, 0]), float(K_tensor[0, 1]), float(K_tensor[1, 1])
    K_func = lambda X, Y: (
        np.full_like(X, kxx),
        np.full_like(X, kxy),
        np.full_like(X, kyy),
    )
    return solve_darcy_fem(K_func, N=N, direction=direction)


def compute_continuum_metrics(res, device_key):
    """Compute quantitative metrics matching Section 3.2:
    - core_grad_ratio : ratio of average core pressure gradient to background gradient
    - core_rot_deg    : average flow deflection angle (deg) inside core relative to inflow
    - ext_p_rms       : RMS pressure disturbance (Pa) in background region r > R2
    """
    XC, YC = np.meshgrid(res["xc"], res["yc"], indexing="ij")
    core, shell, bg = device_region_masks(XC, YC, device_key)
    direction = res["direction"]
    grad_bg = DP_APPLIED / DOMAIN_SIZE_MM

    # Core velocity & gradient (inside core K = I so |u|/v_b = |grad P|/grad_bg)
    ux_c = res["ux_n"][core]
    uy_c = res["uy_n"][core]
    mean_ux = float(np.mean(ux_c))
    mean_uy = float(np.mean(uy_c))
    core_speed_ratio = float(np.mean(res["vmag_n"][core]))

    if direction == "LR":
        core_grad_ratio = abs(mean_ux)
        # Deflection angle relative to +x inflow (positive CCW)
        core_rot_deg = float(np.degrees(np.arctan2(mean_uy, mean_ux)))
        P_bg = 0.5 * DP_APPLIED - grad_bg * XC
    else:
        core_grad_ratio = abs(mean_uy)
        # Inflow is top-to-bottom (0, -1); CCW rotation by +theta0 yields (+sin(theta0), -cos(theta0))
        core_rot_deg = float(np.degrees(np.arctan2(mean_ux, -mean_uy)))
        P_bg = 0.5 * DP_APPLIED + grad_bg * YC

    ext_p_rms = float(np.sqrt(np.mean((res["Pc"][bg] - P_bg[bg]) ** 2)))
    return {
        "core_grad_ratio": core_grad_ratio,
        "core_speed_ratio": core_speed_ratio,
        "core_rot_deg": core_rot_deg,
        "ext_p_rms": ext_p_rms,
    }


def extract_observation_line(res, device_key):
    """Extract pressure along the paper's observation line (Figs. 5m-o, 7d-f, 7j-l).

    Convention matching the inset red lines and profile directions in Figs. 5(m-o) & 7(d-f, j-l):
      - Cloak / Concentrator, LR: horizontal midline y = 0, L in [0, 4] mm (left   -> right,  x: -2 -> +2)
      - Cloak / Concentrator, TB: vertical   midline x = 0, L in [0, 4] mm (top    -> bottom, y: +2 -> -2)
      - Rotator,              LR: vertical   midline x = 0, L in [0, 4] mm (bottom -> top,    y: -2 -> +2)
      - Rotator,              TB: horizontal midline y = 0, L in [0, 4] mm (left   -> right,  x: -2 -> +2)
    Returns (L_mm, P_line, P_bg_line).
    """
    xs, ys, P = res["xs"], res["ys"], res["P"]
    direction = res["direction"]
    is_rot = "rot" in device_key
    mid_x = len(xs) // 2
    mid_y = len(ys) // 2

    if (direction == "LR" and not is_rot) or (direction == "TB" and is_rot):
        # Horizontal midline y = 0 from x = -2 (L=0) to +2 mm (L=4)
        L_mm = xs + 0.5 * DOMAIN_SIZE_MM
        P_line = P[:, mid_y]
        P_bg = (1.0 - L_mm / DOMAIN_SIZE_MM) if direction == "LR" else np.full_like(L_mm, 0.5)
    elif direction == "LR" and is_rot:
        # Vertical midline x = 0 from y = -2 (bottom, L=0) to y = +2 (top, L=4)
        L_mm = ys + 0.5 * DOMAIN_SIZE_MM
        P_line = P[mid_x, :]
        P_bg = np.full_like(L_mm, 0.5)
    else:
        # Vertical midline x = 0 from y = +2 (top, L=0) to y = -2 (bottom, L=4)
        L_mm = 0.5 * DOMAIN_SIZE_MM - ys[::-1]
        P_line = P[mid_x, ::-1]
        P_bg = 1.0 - L_mm / DOMAIN_SIZE_MM

    return L_mm, P_line, P_bg
