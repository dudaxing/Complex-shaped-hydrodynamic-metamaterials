"""Microscale fluid-mechanics, homogenization & retrieval-metric verification studies:
  - 8.4 & 8.5: Dimensional consistency audit (K0, vb, U0) + high-resolution
               mesh-converged 2D periodic Stokes homogenization of the 80 um / 44.8 um
               background pillar vs analytical Poiseuille upper bound g^3 / (12 w)
  - 8.6:       Exact full-tensor periodic 2D Stokes homogenization K_true(w, h, theta)
               for an arbitrarily rotated rectangle inside a FIXED Cartesian square lattice;
               quantification of lattice-rotation coupling Delta_K_lattice(theta)
               (including square-pillar C4 scalar variation and anisotropic attenuation),
               plus construction of a cached 3D direct full-tensor database
  - 8.8:       Comparison of Euclidean, Relative, Log-eigenvalue, and Affine-Invariant
               Riemannian SPD tensor distance d_SPD(K, K*)
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

from reproduction.geometry import (
    DOMAIN_SIZE_MM, UNIT_SIZE_MM, N_UNITS, BG_PILLAR_N, MU_WATER, KAPPA_0, DP_APPLIED,
    unit_centroids_mm, device_region_masks,
)
from reproduction.transforms import permeability_tensor_field
from reproduction.em_solver import rect_sdf, _cutcell_alpha


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


# ==============================================================================
# Exact 2D Periodic Full-Tensor Cut-Cell Stokes Homogenization Solver
# ==============================================================================
def _periodic_rect_sdf(X, Y, w, h, theta):
    """Exact periodic SDF on [0, 1)^2 for a rectangle (w, h) centered at (0.5, 0.5)
    rotated CCW by theta, accounting for all 9 periodic images.
    """
    sdf = np.full_like(X, 1e9)
    for ox in (-1.0, 0.0, 1.0):
        for oy in (-1.0, 0.0, 1.0):
            d = rect_sdf(X, Y, 0.5 + ox, 0.5 + oy, w, h, theta)
            sdf = np.minimum(sdf, d)
    return sdf


def solve_periodic_stokes_full_tensor(w, h_rect, theta, N=64, use_cutcell=True, alpha_min=0.05,
                                     periodic_sdf=None, force_superlu=False, *, brinkman_drag=0.0):
    """Compute the 2x2 dimensionless effective permeability tensor K / a^2
    for an inclusion (w*a, h_rect*a) rotated CCW by theta inside a FIXED [0, a]^2
    Cartesian periodic square unit cell, by solving periodic 2D Stokes flow under
    both unit body forces e_x = (1, 0) and e_y = (0, 1) with a single LU factorization.

    periodic_sdf(X, Y, w, h_rect, theta) supplies signed distances in pitch units
    (negative in the solid). The default geometry is a centered periodic rectangle.
    force_superlu=True keeps the small-grid SciPy backend on finer meshes too.
    brinkman_drag is the dimensionless coefficient of u in -Laplace(u) + drag*u.
    Zero reproduces 2D Stokes. Parallel plates in Track A use 12*(a/H)**2.
    Returns dict: Kxx, Kxy, Kyx, Kyy (all dimensionless K / a^2), sym_err, porosity.
    """
    if not np.isfinite(brinkman_drag) or brinkman_drag < 0:
        raise ValueError("Brinkman resistance must be finite and nonnegative")
    dx = 1.0 / N
    diagonal = 4.0 + float(brinkman_drag) * dx**2
    xc = (np.arange(N) + 0.5) * dx
    xf = np.arange(N) * dx
    XC, YC = np.meshgrid(xc, xc, indexing="ij")
    XU, YU = np.meshgrid(xf, xc, indexing="ij")
    XV, YV = np.meshgrid(xc, xf, indexing="ij")

    sdf = _periodic_rect_sdf if periodic_sdf is None else periodic_sdf
    sdf_p = sdf(XC, YC, w, h_rect, theta)
    sdf_u = sdf(XU, YU, w, h_rect, theta)
    sdf_v = sdf(XV, YV, w, h_rect, theta)

    solid = sdf_p <= 0.0
    p_active = ~solid
    u_active = (~solid) & (~np.roll(solid, 1, axis=0))
    v_active = (~solid) & (~np.roll(solid, 1, axis=1))
    if use_cutcell:
        u_active &= (sdf_u > 0.0)
        v_active &= (sdf_v > 0.0)

    nu, nv, np_ = int(u_active.sum()), int(v_active.sum()), int(p_active.sum())
    if np_ == 0 or (nu == 0 and nv == 0):
        return {"Kxx": 0.0, "Kxy": 0.0, "Kyx": 0.0, "Kyy": 0.0, "sym_err": 0.0, "porosity": 0.0}

    # Find connected components of p_active via active periodic faces so we pin 1 pressure DOF
    # per connected fluid component (eliminates ALL null modes cleanly even if pinched!)
    ui_a, uj_a = np.where(u_active)
    vi_a, vj_a = np.where(v_active)
    e_src = np.concatenate([((ui_a - 1) % N) * N + uj_a, vi_a * N + ((vj_a - 1) % N)])
    e_dst = np.concatenate([ui_a * N + uj_a,             vi_a * N + vj_a])
    G = sp.coo_matrix((np.ones(len(e_src), dtype=np.int8), (e_src, e_dst)), shape=(N * N, N * N))
    _, labels = connected_components(G, directed=False)
    labels_2d = labels.reshape(N, N)

    # Identify one pinned pressure cell per connected component of active fluid cells
    pin_mask = np.zeros((N, N), dtype=bool)
    for lbl in np.unique(labels_2d[p_active]):
        comp = p_active & (labels_2d == lbl)
        ci, cj = np.where(comp)
        pin_mask[ci[-1], cj[-1]] = True

    p_free = p_active & (~pin_mask)
    np_free = int(p_free.sum())

    u_idx = -np.ones((N, N), dtype=int); u_idx[u_active] = np.arange(nu)
    v_idx = -np.ones((N, N), dtype=int); v_idx[v_active] = np.arange(nv) + nu
    p_idx = -np.ones((N, N), dtype=int); p_idx[p_free] = np.arange(np_free) + nu + nv
    ndof = nu + nv + np_free

    rows, cols, vals = [], [], []
    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    # --- u-momentum ---
    if nu > 0:
        ui, uj = np.where(u_active); r_u = u_idx[ui, uj]
        diag_u = np.full(nu, diagonal)
        for di in (-1, 1):
            ni = (ui + di) % N
            c = u_idx[ni, uj]; m = c >= 0
            add(r_u[m], c[m], np.full(m.sum(), -1.0))
            if (~m).any():
                if use_cutcell:
                    alpha = _cutcell_alpha(sdf_u[ui[~m], uj[~m]], sdf_u[ni[~m], uj[~m]], alpha_min)
                    diag_u[~m] += (1.0 / alpha - 1.0)
        for dj in (-1, 1):
            nj = (uj + dj) % N
            c = u_idx[ui, nj]; m = c >= 0
            add(r_u[m], c[m], np.full(m.sum(), -1.0))
            if (~m).any():
                if use_cutcell:
                    alpha = _cutcell_alpha(sdf_u[ui[~m], uj[~m]], sdf_u[ui[~m], nj[~m]], alpha_min)
                    diag_u[~m] += (1.0 / alpha - 1.0)
                else:
                    diag_u[~m] += 1.0
        add(r_u, r_u, diag_u)
        cp1 = p_idx[ui, uj]; m1 = cp1 >= 0
        add(r_u[m1], cp1[m1], np.ones(m1.sum()))
        cp0 = p_idx[(ui - 1) % N, uj]; m0 = cp0 >= 0
        add(r_u[m0], cp0[m0], -np.ones(m0.sum()))

    # --- v-momentum ---
    if nv > 0:
        vi, vj = np.where(v_active); r_v = v_idx[vi, vj]
        diag_v = np.full(nv, diagonal)
        for dj in (-1, 1):
            nj = (vj + dj) % N
            c = v_idx[vi, nj]; m = c >= 0
            add(r_v[m], c[m], np.full(m.sum(), -1.0))
            if (~m).any():
                if use_cutcell:
                    alpha = _cutcell_alpha(sdf_v[vi[~m], vj[~m]], sdf_v[vi[~m], nj[~m]], alpha_min)
                    diag_v[~m] += (1.0 / alpha - 1.0)
        for di in (-1, 1):
            ni = (vi + di) % N
            c = v_idx[ni, vj]; m = c >= 0
            add(r_v[m], c[m], np.full(m.sum(), -1.0))
            if (~m).any():
                if use_cutcell:
                    alpha = _cutcell_alpha(sdf_v[vi[~m], vj[~m]], sdf_v[ni[~m], vj[~m]], alpha_min)
                    diag_v[~m] += (1.0 / alpha - 1.0)
                else:
                    diag_v[~m] += 1.0
        add(r_v, r_v, diag_v)
        cp1 = p_idx[vi, vj]; m1 = cp1 >= 0
        add(r_v[m1], cp1[m1], np.ones(m1.sum()))
        cp0 = p_idx[vi, (vj - 1) % N]; m0 = cp0 >= 0
        add(r_v[m0], cp0[m0], -np.ones(m0.sum()))

    # --- Continuity on free pressure cells ---
    if np_free > 0:
        pi, pj = np.where(p_free); r_p = p_idx[pi, pj]
        for c, sgn in [
            (u_idx[(pi + 1) % N, pj], -1.0),
            (u_idx[pi, pj],            1.0),
            (v_idx[pi, (pj + 1) % N], -1.0),
            (v_idx[pi, pj],            1.0),
        ]:
            m = c >= 0
            add(r_p[m], c[m], np.full(m.sum(), sgn))
        # Tiny diagonal entry so sp.triu(A) has non-empty pressure rows for PARDISO mtype=-2
        add(r_p, r_p, np.full(np_free, -1e-12))

    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(ndof, ndof))
    rhs_x = np.zeros(ndof); rhs_x[:nu] = dx * dx
    rhs_y = np.zeros(ndof); rhs_y[nu:nu + nv] = dx * dx

    if N <= 64 or force_superlu:
        lu = spla.splu(A.tocsc())
        sol_x = lu.solve(rhs_x)
        sol_y = lu.solve(rhs_y)
    else:
        # Use PARDISO mtype=11 (general unsymmetric with weighted matching & 1e-13 pivot threshold)
        # rather than default mtype=-2 (whose default iparm[9]=8 perturbs tiny pressure pivots
        # on single-point-anchored periodic meshes, causing ~1e-2 residual drift at N=300!).
        import pypardiso
        A_csr = A.tocsr()
        solver = pypardiso.PyPardisoSolver(mtype=11)
        sol_x = solver.solve(A_csr, rhs_x)
        sol_y = solver.solve(A_csr, rhs_y)
        solver.free_memory(everything=True)

    res_x = float(np.linalg.norm(A @ sol_x - rhs_x) / max(np.linalg.norm(rhs_x), 1e-30))
    res_y = float(np.linalg.norm(A @ sol_y - rhs_y) / max(np.linalg.norm(rhs_y), 1e-30))

    inv_N2 = 1.0 / float(N * N)
    Kxx = float(sol_x[:nu].sum() * inv_N2)
    Kyx = float(sol_x[nu:nu + nv].sum() * inv_N2)
    Kxy = float(sol_y[:nu].sum() * inv_N2)
    Kyy = float(sol_y[nu:nu + nv].sum() * inv_N2)
    return {
        "Kxx": Kxx, "Kxy": 0.5 * (Kxy + Kyx), "Kyx": Kyx, "Kyy": Kyy,
        "sym_err": float(abs(Kxy - Kyx)),
        "rel_res": max(res_x, res_y),
        "porosity": float(p_active.mean()),
    }


def _worker_full_tensor(args):
    idx, w, h_rect, theta, N = args
    r = solve_periodic_stokes_full_tensor(w, h_rect, theta, N=N, use_cutcell=True)
    return (idx, r["Kxx"], r["Kxy"], r["Kyy"], r["sym_err"])


# ==============================================================================
# 8.4 & 8.5 Dimensional Consistency & Background Pillar Periodic Stokes Audit
# ==============================================================================
def verify_8_4_and_8_5_dimensional_and_pillar():
    """Mesh-converged 2D periodic Stokes homogenization of the 80 um / 44.8 um
    background square pillar vs Poiseuille upper bound and paper parameters.
    """
    a_m = UNIT_SIZE_MM * 1e-3       # 80e-6 m
    w_m = (BG_PILLAR_N / 50.0) * a_m  # 44.8e-6 m
    g_m = a_m - w_m                 # 35.2e-6 m
    fs = (w_m / a_m) ** 2
    phi = 1.0 - fs
    k_upper_m2 = (g_m ** 3) / (12.0 * w_m)  # Rigorous Poiseuille dissipation bound

    # Mesh convergence study for BOTH staircase and exact SDF cut-cell (including empirical order p!)
    mesh_conv = []
    for N in (50, 100, 150, 200, 300):
        r_cut = solve_periodic_stokes_full_tensor(0.56, 0.56, 0.0, N=N, use_cutcell=True)
        r_stair = solve_periodic_stokes_full_tensor(0.56, 0.56, 0.0, N=N, use_cutcell=False)
        mesh_conv.append({
            "N": N,
            "k_dimless_cutcell": r_cut["Kxx"],
            "k_phys_cutcell_m2": r_cut["Kxx"] * (a_m ** 2),
            "rel_res_cutcell": r_cut["rel_res"],
            "k_dimless_staircase": r_stair["Kxx"],
            "k_phys_staircase_m2": r_stair["Kxx"] * (a_m ** 2),
            "rel_res_staircase": r_stair["rel_res"],
            "sym_err": r_cut["sym_err"],
            "ratio_to_upper_bound": (r_cut["Kxx"] * a_m ** 2) / k_upper_m2,
        })

    # Empirical convergence order p from N = (50, 100, 200) (exact doubling!)
    k50_c, k100_c, k200_c = mesh_conv[0]["k_dimless_cutcell"], mesh_conv[1]["k_dimless_cutcell"], mesh_conv[3]["k_dimless_cutcell"]
    k50_s, k100_s, k200_s = mesh_conv[0]["k_dimless_staircase"], mesh_conv[1]["k_dimless_staircase"], mesh_conv[3]["k_dimless_staircase"]
    p_obs_cut = float(np.log2(abs((k50_c - k100_c) / (k100_c - k200_c))))
    p_obs_st  = float(np.log2(abs((k50_s - k100_s) / (k100_s - k200_s))))

    # Empirical-order Richardson extrapolation from N=200 & N=300 using observed order p
    k200 = mesh_conv[-2]["k_dimless_cutcell"]
    k300 = mesh_conv[-1]["k_dimless_cutcell"]
    p_use = max(min(p_obs_cut, 2.0), 1.0)
    k_extrap_dimless = (k300 * (300 ** p_use) - k200 * (200 ** p_use)) / (300 ** p_use - 200 ** p_use)
    k_exact_m2 = k_extrap_dimless * (a_m ** 2)

    k200_s_val, k300_s_val = mesh_conv[-2]["k_dimless_staircase"], mesh_conv[-1]["k_dimless_staircase"]
    p_use_s = max(min(p_obs_st, 2.0), 1.0)
    k_extrap_st_m2 = ((k300_s_val * (300 ** p_use_s) - k200_s_val * (200 ** p_use_s))
                      / (300 ** p_use_s - 200 ** p_use_s)) * (a_m ** 2)

    # Sensitivity check on alpha_min at N=100 for a rotated rectangle (0.70, 0.40, 35 deg)
    alpha_sens = {}
    for amin in (0.02, 0.05, 0.10):
        ra = solve_periodic_stokes_full_tensor(0.70, 0.40, float(np.radians(35.0)), N=100, use_cutcell=True, alpha_min=amin)
        alpha_sens[str(amin)] = {"Kxx": ra["Kxx"], "Kxy": ra["Kxy"], "Kyy": ra["Kyy"], "rel_res": ra["rel_res"]}

    L_m = DOMAIN_SIZE_MM * 1e-3  # 4e-3 m
    U0_from_paper_K0 = (KAPPA_0 / MU_WATER) * (DP_APPLIED / L_m)
    vb_paper_fig2 = 2.5e-5
    K0_from_paper_vb = vb_paper_fig2 * MU_WATER * L_m / DP_APPLIED
    U_from_true_80um_pillar = (k_exact_m2 / MU_WATER) * (DP_APPLIED / L_m)
    U_pore_80um_pillar = U_from_true_80um_pillar / phi
    implied_a_for_paper_K0_mm = float(np.sqrt(KAPPA_0 / k_extrap_dimless) * 1e3)

    return {
        "geometry": {
            "a_um": a_m * 1e6, "w_um": w_m * 1e6, "gap_um": g_m * 1e6,
            "solid_fraction": fs, "porosity": phi,
        },
        "poiseuille_upper_bound_m2": k_upper_m2,
        "mesh_convergence": mesh_conv,
        "observed_order_cutcell": p_obs_cut,
        "observed_order_staircase": p_obs_st,
        "extrapolated_cutcell_m2": float(k_exact_m2),
        "extrapolated_staircase_m2": float(k_extrap_st_m2),
        "converged_dimless_k0": float(k_extrap_dimless),
        "converged_80um_k0_m2": float(k_exact_m2),
        "converged_to_upper_bound_ratio": float(k_exact_m2 / k_upper_m2),
        "alpha_min_sensitivity_rotated_N100": alpha_sens,
        "paper_K0_m2": KAPPA_0,
        "paper_K0_over_upper_bound": float(KAPPA_0 / k_upper_m2),
        "paper_K0_over_converged_80um": float(KAPPA_0 / k_exact_m2),
        "equivalent_unit_pitch_for_paper_K0_mm": implied_a_for_paper_K0_mm,
        "velocities_m_s": {
            "U0_darcy_from_paper_K0": float(U0_from_paper_K0),
            "vb_paper_fig2_caption": float(vb_paper_fig2),
            "ratio_U0_to_vb": float(U0_from_paper_K0 / vb_paper_fig2),
            "K0_backcalculated_from_vb_m2": float(K0_from_paper_vb),
            "U_superficial_true_80um_pillar": float(U_from_true_80um_pillar),
            "U_pore_avg_true_80um_pillar": float(U_pore_80um_pillar),
        },
        "brinkman_bl_thickness_um": {
            "at_paper_K0": float(np.sqrt(KAPPA_0) * 1e6),
            "at_true_80um_K0": float(np.sqrt(k_exact_m2) * 1e6),
        },
    }


# ==============================================================================
# 8.8 Exact Vectorized Riemannian SPD Distance & Matching Metrics
# ==============================================================================
def spd_distance_2x2(K_cand_xx, K_cand_xy, K_cand_yy, K_targ_xx, K_targ_xy, K_targ_yy):
    """Exact affine-invariant Riemannian SPD distance:
        d_SPD(K, K*) = || log( (K*)^{-1/2} K (K*)^{-1/2} ) ||_F
                     = sqrt( (ln mu_1)^2 + (ln mu_2)^2 )
    where mu_1 >= mu_2 > 0 are the generalized eigenvalues of (K*)^{-1} K.
    Uses cancellation-free formula mu_1 = (t + sqrt(t^2 - 4d))/2, mu_2 = d / mu_1,
    which preserves full float64 precision across physically relevant hydrodynamic
    anisotropy ratios (<= 1e4, err ~ 1e-13); note that for extreme synthetic ratios
    (lam_max/lam_min ~ 1e12), determinant subtraction Kxx*Kyy - Kxy^2 still limits
    accuracy to ~2e-3 (use eigvalsh if extreme conditioning > 1e8 is required).
    """
    det_t = K_targ_xx * K_targ_yy - K_targ_xy * K_targ_xy
    det_c = K_cand_xx * K_cand_yy - K_cand_xy * K_cand_xy
    valid = (det_c > 1e-24) & (det_t > 1e-24) & (K_cand_xx > 0.0) & (K_targ_xx > 0.0)
    det_t_s = np.where(valid, det_t, 1.0)
    tr_m = (K_targ_yy * K_cand_xx - 2.0 * K_targ_xy * K_cand_xy + K_targ_xx * K_cand_yy) / det_t_s
    det_m = np.where(valid, det_c / det_t_s, 1.0)
    valid &= (tr_m > 0.0) & (det_m > 0.0)
    disc = np.sqrt(np.maximum(tr_m * tr_m - 4.0 * det_m, 0.0))
    mu1 = np.where(valid, np.maximum(0.5 * (tr_m + disc), 1e-30), 1.0)
    mu2 = np.where(valid, np.maximum(det_m / mu1, 1e-30), 1.0)
    dist = np.sqrt(np.log(mu1) ** 2 + np.log(mu2) ** 2)
    return np.where(valid, dist, np.inf)


# ==============================================================================
# 8.6 Lattice-Rotation Coupling Study & Direct 3D K_true(w, h, theta) Database
# ==============================================================================
def verify_8_6_rotation_coupling(k0_dimless, N_sweep=64):
    """Quantify Delta_K_lattice(theta) = K_true(w, h, theta) - R(theta) K(w, h, 0) R(theta)^T
    for a square pillar (0.56x0.56) and three representative anisotropic rectangles
    from the cloak, Fig. 4 (k1), and circular rotator.
    """
    cases = [
        ("bg_square_28x28", 28 / 50.0, 28 / 50.0),
        ("fig4_k1_35x20",   35 / 50.0, 20 / 50.0),
        ("cloak_37x17",     37 / 50.0, 17 / 50.0),
        ("rotator_42x8",    42 / 50.0,  8 / 50.0),
    ]
    angles_deg = np.linspace(0.0, 45.0, 10)  # 0, 5, ..., 45 deg (symmetric on [45, 90])

    tasks = []
    meta = []
    idx = 0
    for name, w, h_r in cases:
        for deg in angles_deg:
            tasks.append((idx, w, h_r, float(np.radians(deg)), N_sweep))
            meta.append((name, w, h_r, float(deg)))
            idx += 1

    raw = {}
    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        for i_r, kxx, kxy, kyy, serr in ex.map(_worker_full_tensor, tasks):
            raw[i_r] = (kxx / k0_dimless, kxy / k0_dimless, kyy / k0_dimless, serr)

    out = {}
    for name, w, h_r in cases:
        # Base tensor at theta = 0
        i0 = next(i for i, m in enumerate(meta) if m[0] == name and m[3] == 0.0)
        kx0, _, ky0, _ = raw[i0]
        records = []
        for i, m in enumerate(meta):
            if m[0] != name:
                continue
            deg = m[3]
            th = np.radians(deg)
            kxx_t, kxy_t, kyy_t, serr = raw[i]

            # Ideal analytical rotation R(theta) diag(kx0, ky0) R(theta)^T
            c, s = np.cos(th), np.sin(th)
            kxx_i = kx0 * c * c + ky0 * s * s
            kyy_i = kx0 * s * s + ky0 * c * c
            kxy_i = (kx0 - ky0) * c * s

            # Principal values & direction of K_true
            tr = kxx_t + kyy_t
            disc = np.sqrt((kxx_t - kyy_t) ** 2 + 4.0 * kxy_t * kxy_t)
            lam1_t, lam2_t = 0.5 * (tr + disc), 0.5 * (tr - disc)
            th_t_deg = float(np.degrees(0.5 * np.arctan2(2.0 * kxy_t, kxx_t - kyy_t)))
            ang_bias = 0.0 if abs(w - h_r) < 1e-9 else float(th_t_deg - deg)

            d_spd = float(spd_distance_2x2(kxx_t, kxy_t, kyy_t, kxx_i, kxy_i, kyy_i))
            frob_rel = float(
                np.sqrt((kxx_t - kxx_i) ** 2 + 2 * (kxy_t - kxy_i) ** 2 + (kyy_t - kyy_i) ** 2)
                / np.sqrt(kxx_i ** 2 + 2 * kxy_i ** 2 + kyy_i ** 2)
            )
            records.append({
                "theta_deg": deg,
                "K_true": [float(kxx_t), float(kxy_t), float(kyy_t)],
                "K_ideal_rot": [float(kxx_i), float(kxy_i), float(kyy_i)],
                "lam1_true": float(lam1_t), "lam2_true": float(lam2_t),
                "aniso_true": float(lam1_t / max(lam2_t, 1e-12)),
                "aniso_ideal": float(kx0 / max(ky0, 1e-12)),
                "theta_true_deg": th_t_deg,
                "angle_bias_deg": ang_bias,
                "d_spd": d_spd,
                "frob_rel_err": frob_rel,
                "onsager_sym_err": float(serr),
            })
        out[name] = {
            "w": w, "h": h_r, "kx0_norm": float(kx0), "ky0_norm": float(ky0),
            "sweep": records,
        }
    return out


def build_or_load_3d_full_tensor_db(cache_path, N_cell=40, n_workers=16, force_rebuild=False):
    """Build or load the direct 3D full-tensor database K_true(w, h, theta) inside a
    FIXED Cartesian square lattice, exploiting exact D4 (8-fold) square-lattice symmetry:
      - Compute only w >= h and theta in [0, 45] deg with non-overlapping clearance
        (max bounding-box extent <= 0.94 so neighboring rotated pillars never collide!).
      - Expand via exact lattice symmetries to full theta in (-90, 90] deg.
    """
    if (not force_rebuild) and os.path.exists(cache_path):
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    t0 = time.time()

    # Compute exact reference k0 for 28/50=0.56 background square pillar at same N_cell!
    r_bg = solve_periodic_stokes_full_tensor(0.56, 0.56, 0.0, N=N_cell, use_cutcell=True)
    k0_ref = r_bg["Kxx"]

    # Dense grid over w, h in [0.06, 0.94] (step 0.04 -> 23 levels) + exact 0.56 included!
    sizes = np.round(np.arange(0.06, 0.95, 0.04), 4)
    if 0.56 not in sizes:
        sizes = np.sort(np.append(sizes, 0.56))
    angles_deg = np.linspace(0.0, 45.0, 10)  # every 5 degrees in [0, 45]

    tasks = []
    params = []
    idx = 0
    for w in sizes:
        for h_r in sizes:
            if h_r > w + 1e-9:
                continue
            for deg in angles_deg:
                if abs(w - h_r) < 1e-9 and deg > 45.0:
                    continue
                th = float(np.radians(deg))
                # Ensure pillar stays cleanly inside [0,1]^2 with >= 0.05 gap to neighbors
                bx = w * np.cos(th) + h_r * np.sin(th)
                by = w * np.sin(th) + h_r * np.cos(th)
                if max(bx, by) > 0.95:
                    continue
                tasks.append((idx, float(w), float(h_r), th, N_cell))
                params.append((float(w), float(h_r), th))
                idx += 1

    base_kxx = np.zeros(len(tasks))
    base_kxy = np.zeros(len(tasks))
    base_kyy = np.zeros(len(tasks))
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for i_r, kxx, kxy, kyy, _ in ex.map(_worker_full_tensor, tasks, chunksize=20):
            base_kxx[i_r] = kxx / k0_ref
            base_kxy[i_r] = kxy / k0_ref
            base_kyy[i_r] = kyy / k0_ref

    # Expand via exact D4 square-lattice symmetries to cover full (-90, 90] deg
    w_all, h_all, th_all, xx_all, xy_all, yy_all = [], [], [], [], [], []
    for (w, h_r, th), kxx, kxy, kyy in zip(params, base_kxx, base_kxy, base_kyy):
        # 4 orientations covering [-90, 90] deg via D4 reflections/rotations:
        # 1) original theta in [0, 45]
        # 2) reflection across y=x: theta -> pi/2 - theta, (Kxx, Kxy, Kyy) -> (Kyy, Kxy, Kxx)
        # 3) reflection across x-axis: theta -> -theta, (Kxx, Kxy, Kyy) -> (Kxx, -Kxy, Kyy)
        # 4) rot90 of (3) / reflect y=x of (3): theta -> -(pi/2 - theta), (Kyy, -Kxy, Kxx)
        variants = [
            (th,                 kxx,  kxy, kyy),
            (0.5 * np.pi - th,   kyy,  kxy, kxx),
            (-th,                kxx, -kxy, kyy),
            (th - 0.5 * np.pi,   kyy, -kxy, kxx),
        ]
        seen = set()
        for t_v, a, b, c in variants:
            # Canonicalize angle into (-pi/2, pi/2]
            if t_v <= -0.5 * np.pi + 1e-9:
                t_v += np.pi
            if t_v > 0.5 * np.pi + 1e-9:
                t_v -= np.pi
            key = round(t_v, 6)
            if key in seen:
                continue
            seen.add(key)
            w_all.append(w); h_all.append(h_r); th_all.append(t_v)
            xx_all.append(a); xy_all.append(b); yy_all.append(c)

    out = {
        "N_cell": np.array(N_cell, dtype=int),
        "k0_ref": np.array(k0_ref, dtype=float),
        "n_base_solves": np.array(len(tasks), dtype=int),
        "w": np.array(w_all, dtype=float),
        "h": np.array(h_all, dtype=float),
        "theta": np.array(th_all, dtype=float),
        "Kxx": np.array(xx_all, dtype=float),
        "Kxy": np.array(xy_all, dtype=float),
        "Kyy": np.array(yy_all, dtype=float),
    }
    np.savez(cache_path, **out)
    print(f"[study_microscale] Built 3D K_true(w,h,theta) DB: {len(tasks)} solves -> {len(w_all)} entries in {time.time()-t0:.2f}s")
    return out


def design_device_direct_3d_spd(device_key, db3d, mode="paper", rotator_exact_inverse=False):
    """Directly match target full 2x2 tensors K*(x, y) against K_true(w, h, theta)
    using exact affine-invariant Riemannian SPD distance d_SPD(K, K*).
    """
    X, Y = unit_centroids_mm(N_UNITS)
    core, shell, bg = device_region_masks(X, Y, device_key)
    Kxx, Kxy, Kyy = permeability_tensor_field(
        X, Y, device_key, mode=mode, rotator_exact_inverse=rotator_exact_inverse
    )

    unit_w = np.full((N_UNITS, N_UNITS), BG_PILLAR_N / 50.0, dtype=float)
    unit_h = np.full((N_UNITS, N_UNITS), BG_PILLAR_N / 50.0, dtype=float)
    unit_th = np.zeros((N_UNITS, N_UNITS), dtype=float)
    spd_map = np.zeros((N_UNITS, N_UNITS), dtype=float)

    kxx_s, kxy_s, kyy_s = Kxx[shell], Kxy[shell], Kyy[shell]
    c_xx, c_xy, c_yy = db3d["Kxx"], db3d["Kxy"], db3d["Kyy"]

    # Chunked exact SPD distance matching to keep memory light
    n_s = len(kxx_s)
    best_idx = np.empty(n_s, dtype=int)
    best_spd = np.empty(n_s, dtype=float)
    chunk = 100
    for i0 in range(0, n_s, chunk):
        i1 = min(i0 + chunk, n_s)
        D = spd_distance_2x2(
            c_xx[None, :], c_xy[None, :], c_yy[None, :],
            kxx_s[i0:i1, None], kxy_s[i0:i1, None], kyy_s[i0:i1, None],
        )
        bi = np.argmin(D, axis=1)
        best_idx[i0:i1] = bi
        best_spd[i0:i1] = D[np.arange(i1 - i0), bi]

    unit_w[shell] = db3d["w"][best_idx]
    unit_h[shell] = db3d["h"][best_idx]
    unit_th[shell] = db3d["theta"][best_idx]
    spd_map[shell] = best_spd

    return {
        "device_key": device_key,
        "X": X, "Y": Y,
        "core_mask": core, "shell_mask": shell, "bg_mask": bg,
        "Kxx": Kxx, "Kxy": Kxy, "Kyy": Kyy,
        "unit_w": unit_w, "unit_h": unit_h, "unit_th": unit_th,
        "spd_map": spd_map,
        "avg_spd": float(best_spd.mean()),
        "max_spd": float(best_spd.max()),
        "n_shell_units": int(shell.sum()),
    }


# ==============================================================================
# 8.8 Retrieval Metric Comparison (Euclidean vs Relative vs Log vs SPD)
# ==============================================================================
def verify_8_8_retrieval_metrics(db, db3d):
    """Compare Euclidean, Relative, Log-eigenvalue (1D/2D rotated DB) and
    Direct-3D Riemannian SPD retrieval across all 6 devices + synthetic (10, 0.1) example.
    """
    # Synthetic example from Section 8.8
    t_l1, t_l2 = 10.0, 0.1
    cand_A = (10.1, 0.2)
    cand_B = (9.5, 0.1)
    synth = {}
    for label, (c1, c2) in [("A", cand_A), ("B", cand_B)]:
        synth[label] = {
            "euc": float(np.hypot(c1 - t_l1, c2 - t_l2)),
            "rel_pct": float(50.0 * (abs(c1 - t_l1) / t_l1 + abs(c2 - t_l2) / t_l2)),
            "log_spd": float(np.hypot(np.log(c1 / t_l1), np.log(c2 / t_l2))),
            "low_perm_rel_err_pct": float(100.0 * abs(c2 - t_l2) / t_l2),
        }

    from reproduction.homogenization import design_device_units

    devices = ["circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot"]
    comp = {}
    for dev in devices:
        comp[dev] = {}
        for metric in ("euclidean", "relative", "log"):
            des = design_device_units(dev, db, mode="paper", match_metric=metric)
            sh = des["shell_mask"]
            # Also compute coaxial SPD (= log distance) and true lattice-coupled SPD error
            kxx_s, kxy_s, kyy_s = des["Kxx"][sh], des["Kxy"][sh], des["Kyy"][sh]
            tr = kxx_s + kyy_s
            disc = np.sqrt((kxx_s - kyy_s) ** 2 + 4.0 * kxy_s * kxy_s)
            kpx, kpy = 0.5 * (tr + disc), 0.5 * (tr - disc)
            mx = db["kx_norm"][des["unit_nx"][sh] - 1, des["unit_ny"][sh] - 1]
            my = db["ky_norm"][des["unit_nx"][sh] - 1, des["unit_ny"][sh] - 1]
            d_log = np.hypot(np.log(mx / kpx), np.log(my / kpy))
            low_err = np.abs(my - kpy) / kpy
            comp[dev][metric] = {
                "avg_sigma_pct": float(100.0 * des["avg_sigma"]),
                "max_sigma_pct": float(100.0 * des["max_sigma"]),
                "avg_d_spd_ideal": float(np.mean(d_log)),
                "max_d_spd_ideal": float(np.max(d_log)),
                "avg_low_eig_err_pct": float(100.0 * np.mean(low_err)),
                "max_low_eig_err_pct": float(100.0 * np.max(low_err)),
            }

        # Direct 3D K_true(w, h, theta) SPD retrieval
        des3d = design_device_direct_3d_spd(dev, db3d, mode="paper")
        comp[dev]["direct_3d_spd"] = {
            "avg_d_spd_true_lattice": des3d["avg_spd"],
            "max_d_spd_true_lattice": des3d["max_spd"],
        }

    return {"synthetic_10_0p1": synth, "devices": comp}
