"""2D periodic Stokes numerical homogenization and functional unit database matching
(Section 3.1, Eq. 13, Fig. 3).

Constructs the 2500-entry database of rectangular basic microstructures (nx, ny in 1..50
solid elements within a 50 x 50 uniform unit cell), evaluates each diagonal effective
permeability tensor [kappa_x, 0; 0, kappa_y] via periodic 2D Stokes flow homogenization,
and provides tensor diagonalization, optimal matching, rotation angle extraction, and
permeability error sigma calculation.
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .geometry import N_UNITS, BG_PILLAR_N, KAPPA_0, unit_centroids_mm, device_region_masks
from .transforms import permeability_tensor_field


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def solve_unit_cell_stokes_kx(args):
    """Compute dimensionless effective permeability kappa_x / L^2 for a centered
    nx x ny solid rectangle inside an N x N periodic 2D Stokes unit cell (MAC grid).
    """
    N, nx, ny = args
    if ny >= N:
        return (nx, ny, 0.0)
    h = 1.0 / N
    if nx >= N:
        # Exact 1D discrete MAC Poiseuille slit of height m = N - ny cells with half-cell walls
        m = N - ny
        A = np.zeros((m, m))
        for i in range(m):
            A[i, i] = 2.0 / (h * h)
            if i > 0:
                A[i, i - 1] = -1.0 / (h * h)
            else:
                A[i, i] += 1.0 / (h * h)
            if i < m - 1:
                A[i, i + 1] = -1.0 / (h * h)
            else:
                A[i, i] += 1.0 / (h * h)
        u = np.linalg.solve(A, np.ones(m))
        return (nx, ny, float(u.sum() / N))

    solid = np.zeros((N, N), dtype=bool)
    a, b = (N - nx) // 2, (N - ny) // 2
    solid[a:a + nx, b:b + ny] = True

    u_active = (~solid) & (~np.roll(solid, 1, axis=0))
    v_active = (~solid) & (~np.roll(solid, 1, axis=1))
    p_active = ~solid
    nu, nv, np_ = int(u_active.sum()), int(v_active.sum()), int(p_active.sum())
    if nu == 0:
        return (nx, ny, 0.0)

    u_idx = -np.ones((N, N), dtype=int); u_idx[u_active] = np.arange(nu)
    v_idx = -np.ones((N, N), dtype=int); v_idx[v_active] = np.arange(nv) + nu
    p_idx = -np.ones((N, N), dtype=int); p_idx[p_active] = np.arange(np_) + nu + nv
    ndof = nu + nv + np_

    rows, cols, vals = [], [], []
    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    # Nondimensional O(1) scaling: multiply momentum by h^2, continuity by h, p_tilde = h * p
    ui, uj = np.where(u_active); r_u = u_idx[ui, uj]
    diag_u = np.full(nu, 4.0)
    for di in (-1, 1):
        c = u_idx[(ui + di) % N, uj]; m = c >= 0
        add(r_u[m], c[m], np.full(m.sum(), -1.0))
    for dj in (-1, 1):
        c = u_idx[ui, (uj + dj) % N]; m = c >= 0
        add(r_u[m], c[m], np.full(m.sum(), -1.0))
        diag_u[~m] += 1.0
    add(r_u, r_u, diag_u)
    add(r_u, p_idx[ui, uj], np.ones(nu))
    add(r_u, p_idx[(ui - 1) % N, uj], -np.ones(nu))

    vi, vj = np.where(v_active); r_v = v_idx[vi, vj]
    diag_v = np.full(nv, 4.0)
    for dj in (-1, 1):
        c = v_idx[vi, (vj + dj) % N]; m = c >= 0
        add(r_v[m], c[m], np.full(m.sum(), -1.0))
    for di in (-1, 1):
        c = v_idx[(vi + di) % N, vj]; m = c >= 0
        add(r_v[m], c[m], np.full(m.sum(), -1.0))
        diag_v[~m] += 1.0
    add(r_v, r_v, diag_v)
    add(r_v, p_idx[vi, vj], np.ones(nv))
    add(r_v, p_idx[vi, (vj - 1) % N], -np.ones(nv))

    pi, pj = np.where(p_active); r_p = p_idx[pi, pj]
    for c, sgn in [
        (u_idx[(pi + 1) % N, pj], -1.0),
        (u_idx[pi, pj],            1.0),
        (v_idx[pi, (pj + 1) % N], -1.0),
        (v_idx[pi, pj],            1.0),
    ]:
        m = c >= 0
        add(r_p[m], c[m], np.full(m.sum(), sgn))

    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof))
    # Eliminate last pressure DOF cleanly to remove the single constant-pressure null mode
    rhs = np.zeros(ndof - 1)
    rhs[:nu] = h * h

    if nx >= N - 2:
        A_red = A.tocsc()[:-1, :-1]
        sol = spla.spsolve(A_red, rhs)
    else:
        try:
            import pypardiso
            A_red = A.tocsr()[:-1, :-1]
            sol = pypardiso.spsolve(A_red, rhs)
        except ImportError:
            A_red = A.tocsc()[:-1, :-1]
            sol = spla.spsolve(A_red, rhs)

    return (nx, ny, float(sol[:nu].sum() / (N * N)))


def build_or_load_database(cache_path, N=50, n_workers=16, force_rebuild=False):
    """Build (in parallel) or load the 2500-entry basic microstructure database.

    Returns dict with:
      - N : int (50)
      - kx_dimless, ky_dimless : (N, N) arrays of kappa / L^2
      - k0_dimless : float, permeability of the 28 x 28 background square pillar
      - kx_norm, ky_norm : (N, N) arrays normalized by k0_dimless (dimensionless kappa / kappa_0)
      - kx_phys, ky_phys : (N, N) arrays in m^2 scaled so background = KAPPA_0 = 9.5e-9 m^2
    """
    if (not force_rebuild) and os.path.exists(cache_path):
        data = np.load(cache_path)
        kx = data["kx_dimless"]
        ky = data["ky_dimless"]
    else:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        t0 = time.time()
        tasks = [(N, nx, ny) for nx in range(1, N + 1) for ny in range(1, N + 1)]
        kx = np.zeros((N, N), dtype=float)
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
            for nx, ny, val in ex.map(solve_unit_cell_stokes_kx, tasks, chunksize=25):
                kx[nx - 1, ny - 1] = val
        ky = kx.T.copy()
        np.savez(cache_path, kx_dimless=kx, ky_dimless=ky)
        print(f"[homogenization] Built {N}x{N} Stokes DB ({N*N} microstructures) in {time.time() - t0:.2f}s")

    k0_dimless = float(kx[BG_PILLAR_N - 1, BG_PILLAR_N - 1])
    kx_norm = kx / k0_dimless
    ky_norm = ky / k0_dimless
    kx_phys = kx_norm * KAPPA_0
    ky_phys = ky_norm * KAPPA_0

    return {
        "N": N,
        "kx_dimless": kx,
        "ky_dimless": ky,
        "k0_dimless": k0_dimless,
        "kx_norm": kx_norm,
        "ky_norm": ky_norm,
        "kx_phys": kx_phys,
        "ky_phys": ky_phys,
    }


def _match_score(kpx, kpy, kx_f, ky_f, match_metric="euclidean"):
    """Compute matching objective between target principal permeabilities (kpx, kpy)
    and database entries (kx_f, ky_f).

    Supported match_metric values:
      - 'euclidean': paper Section 3.1 criterion (kpx - kx)^2 + (kpy - ky)^2
      - 'relative' : directly minimizes relative error sigma = 0.5*(|dkx|/kpx + |dky|/kpy)
      - 'log'      : scale-balanced log-space distance (log(kpx/kx))^2 + (log(kpy/ky))^2
    """
    if match_metric == "euclidean":
        return (kpx - kx_f) ** 2 + (kpy - ky_f) ** 2
    if match_metric == "relative":
        return 0.5 * (np.abs(kpx - kx_f) / kpx + np.abs(kpy - ky_f) / kpy)
    if match_metric == "log":
        kx_pos = np.where(kx_f > 0.0, kx_f, np.nan)
        ky_pos = np.where(ky_f > 0.0, ky_f, np.nan)
        score = np.log(kpx / kx_pos) ** 2 + np.log(kpy / ky_pos) ** 2
        return np.where(np.isfinite(score), score, np.inf)
    raise ValueError(f"Unknown match_metric: {match_metric!r}")


def match_single_tensor(K_norm, db, match_metric="euclidean"):
    """Diagonalize a 2x2 dimensionless tensor K_norm = kappa' / kappa_0, find the optimal
    microstructure (nx, ny) in the database, and return rotation angle theta and error sigma.

    Returns dict:
      nx, ny : 1-indexed solid element counts in 1..50 (w = nx/50, h = ny/50)
      w, h   : normalized rectangle side lengths in (0, 1]
      theta  : rotation angle (rad) so R(theta) diag(kx_match, ky_match) R(theta)^T ~ K_norm
      kpx, kpy : target principal permeabilities (normalized by kappa_0)
      mx, my   : matched principal permeabilities (normalized by kappa_0)
      sigma    : relative permeability error per Section 3.1
    """
    kxx, kxy, kyy = float(K_norm[0, 0]), float(K_norm[0, 1]), float(K_norm[1, 1])
    tr = kxx + kyy
    disc = np.sqrt((kxx - kyy) ** 2 + 4.0 * kxy * kxy)
    kpx = 0.5 * (tr + disc)
    kpy = 0.5 * (tr - disc)
    theta = 0.5 * np.arctan2(2.0 * kxy, kxx - kyy)

    kx_f = db["kx_norm"].ravel()
    ky_f = db["ky_norm"].ravel()
    score = _match_score(kpx, kpy, kx_f, ky_f, match_metric=match_metric)
    idx = int(np.argmin(score))
    N = db["N"]
    ix, iy = np.unravel_index(idx, (N, N))
    mx = float(kx_f[idx])
    my = float(ky_f[idx])
    sigma = 0.5 * (abs(kpx - mx) / kpx + abs(kpy - my) / kpy)
    return {
        "nx": int(ix + 1),
        "ny": int(iy + 1),
        "w": (ix + 1) / float(N),
        "h": (iy + 1) / float(N),
        "theta": float(theta),
        "kpx": float(kpx),
        "kpy": float(kpy),
        "mx": mx,
        "my": my,
        "sigma": float(sigma),
        "match_metric": match_metric,
    }


def design_device_units(device_key, db, mode="paper", rotator_exact_inverse=False,
                        match_metric="euclidean"):
    """Discretize a hydrodynamic meta-device into 50 x 50 functional units and retrieve
    the optimal rotated rectangular micropillar for every unit cell from the database.

    Background and target regions use the uniform 28 x 28 square pillar (44.8 um in 80 um).
    """
    X, Y = unit_centroids_mm(N_UNITS)
    core, shell, bg = device_region_masks(X, Y, device_key)
    Kxx, Kxy, Kyy = permeability_tensor_field(
        X, Y, device_key, mode=mode, rotator_exact_inverse=rotator_exact_inverse
    )

    N_db = db["N"]
    kx_f = db["kx_norm"].ravel()
    ky_f = db["ky_norm"].ravel()

    unit_nx = np.full((N_UNITS, N_UNITS), BG_PILLAR_N, dtype=int)
    unit_ny = np.full((N_UNITS, N_UNITS), BG_PILLAR_N, dtype=int)
    unit_w = np.full((N_UNITS, N_UNITS), BG_PILLAR_N / float(N_db), dtype=float)
    unit_h = np.full((N_UNITS, N_UNITS), BG_PILLAR_N / float(N_db), dtype=float)
    unit_th = np.zeros((N_UNITS, N_UNITS), dtype=float)
    sigma_map = np.zeros((N_UNITS, N_UNITS), dtype=float)

    # Vectorized matching over all shell functional units
    kxx_s = Kxx[shell]
    kxy_s = Kxy[shell]
    kyy_s = Kyy[shell]
    tr = kxx_s + kyy_s
    disc = np.sqrt((kxx_s - kyy_s) ** 2 + 4.0 * kxy_s * kxy_s)
    kpx = 0.5 * (tr + disc)
    kpy = 0.5 * (tr - disc)
    theta_s = 0.5 * np.arctan2(2.0 * kxy_s, kxx_s - kyy_s)

    score = _match_score(kpx[:, None], kpy[:, None], kx_f[None, :], ky_f[None, :], match_metric=match_metric)
    best_idx = np.argmin(score, axis=1)
    ix, iy = np.unravel_index(best_idx, (N_db, N_db))
    mx = kx_f[best_idx]
    my = ky_f[best_idx]
    sig_s = 0.5 * (np.abs(kpx - mx) / kpx + np.abs(kpy - my) / kpy)

    unit_nx[shell] = ix + 1
    unit_ny[shell] = iy + 1
    unit_w[shell] = (ix + 1) / float(N_db)
    unit_h[shell] = (iy + 1) / float(N_db)
    unit_th[shell] = theta_s
    sigma_map[shell] = sig_s

    return {
        "device_key": device_key,
        "match_metric": match_metric,
        "X": X, "Y": Y,
        "core_mask": core, "shell_mask": shell, "bg_mask": bg,
        "Kxx": Kxx, "Kxy": Kxy, "Kyy": Kyy,
        "unit_nx": unit_nx, "unit_ny": unit_ny,
        "unit_w": unit_w, "unit_h": unit_h, "unit_th": unit_th,
        "sigma_map": sigma_map,
        "avg_sigma": float(sig_s.mean()),
        "max_sigma": float(sig_s.max()),
        "n_shell_units": int(shell.sum()),
    }
