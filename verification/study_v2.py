"""V2 High-Fidelity Verification & Realizability-Aware Design Studies:
  - V2-1 (P0-2): Same-matrix PARDISO (mtype=11) vs SciPy cross-backend check,
                 empirical convergence order p, and SPD stability unit test vs eigvalsh
  - V2-2 (P1-1): Strictly controlled 4-way ablation (A/B/C/D) on identical 8,860-entry
                 candidate pool, identical k0_ref, and identical macroscopic evaluation
  - V2-3 (P1-2): Multi-fidelity re-evaluation (N=40 -> 100 -> 150) of top selected shell units
  - V2-4 (P2-1): Direction-dependent realizable anisotropy envelope xi_max(psi) under |m| <= 0.15
  - V2-5 (P2-2): Minimum-distortion coordinate maps (power-law cloak/concentrator + logarithmic
                 closed-form inverse Model-C rotator) compared apples-to-apples at matched core specs
  - V2-6 (P2-3): Exact 2-basis-solve continuous omnidirectional 1000x1000 (M_cell=20) 2D Stokes EM
                 with generalized Rayleigh quotient E_worst = sqrt(lambda_max(A, B)),
                 Core Response Matrix C = R_C S_C polar decomposition, 2D planar gradient regression,
                 and independent-background coarse-grained E_p
"""

import time
from collections import Counter
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

from reproduction.geometry import (
    DOMAIN_SIZE_MM, N_UNITS, MU_WATER, DP_APPLIED, BG_PILLAR_N,
    CIRC_ROT_ANGLE, COMP_ROT_ANGLE,
    unit_centroids_mm, device_region_masks,
)
from reproduction.transforms import permeability_tensor_field
from reproduction.homogenization import design_device_units
from reproduction.continuum_solver import solve_darcy_fem, compute_continuum_metrics
from reproduction.em_solver import build_assembled_device_sdf, _cutcell_alpha

from .study_theory import (
    minimum_distortion_tensor_field,
    power_law_radial_field,
    log_inverse_rotator_field,
    _principal_eigs,
)
from .study_microscale import (
    solve_periodic_stokes_full_tensor,
    spd_distance_2x2,
    verify_8_4_and_8_5_dimensional_and_pillar,
)


# ==============================================================================
# V2-1 (P0-2): Same-Matrix Cross-Backend Check & SPD Stability Validation
# ==============================================================================
def run_v2_1_solver_and_spd_audit():
    """Verify exact machine-precision agreement between PARDISO (mtype=11) and SciPy
    on the identical periodic Stokes matrix, plus validate cancellation-free spd_distance_2x2
    against scipy.linalg.eigvalsh across random and extreme-anisotropy (10^6) SPD matrices.
    """
    # 1. Re-run background pillar mesh convergence with fixed mtype=11 solver
    pillar = verify_8_4_and_8_5_dimensional_and_pillar()

    # 2. Same-matrix cross-backend check at N=100 (cutcell & staircase)
    # Call solve_periodic_stokes_full_tensor (which uses mtype=11 for N=100) vs direct SciPy
    a2 = (80e-6) ** 2
    r100_p = solve_periodic_stokes_full_tensor(0.56, 0.56, 0.0, N=100, use_cutcell=False)
    # Build same matrix by calling internal helper pattern at N=100 via spla.spsolve
    from .study_microscale import _periodic_rect_sdf
    N = 100; dx = 1.0 / N
    xc = (np.arange(N) + 0.5) * dx
    XC, YC = np.meshgrid(xc, xc, indexing="ij")
    solid = _periodic_rect_sdf(XC, YC, 0.56, 0.56, 0.0) <= 0.0
    p_act = ~solid
    u_act = (~solid) & (~np.roll(solid, 1, axis=0))
    v_act = (~solid) & (~np.roll(solid, 1, axis=1))
    nu, nv = int(u_act.sum()), int(v_act.sum())
    pin = np.zeros((N, N), dtype=bool); ci, cj = np.where(p_act); pin[ci[-1], cj[-1]] = True
    p_free = p_act & (~pin); np_f = int(p_free.sum())
    u_idx = -np.ones((N, N), dtype=int); u_idx[u_act] = np.arange(nu)
    v_idx = -np.ones((N, N), dtype=int); v_idx[v_act] = np.arange(nv) + nu
    p_idx = -np.ones((N, N), dtype=int); p_idx[p_free] = np.arange(np_f) + nu + nv
    ndof = nu + nv + np_f
    rows, cols, vals = [], [], []
    def add(r, c, v): rows.append(r); cols.append(c); vals.append(v)
    ui, uj = np.where(u_act); ru = u_idx[ui, uj]; du = np.full(nu, 4.0)
    for di in (-1, 1):
        c = u_idx[(ui + di) % N, uj]; m = c >= 0; add(ru[m], c[m], np.full(m.sum(), -1.0))
    for dj in (-1, 1):
        c = u_idx[ui, (uj + dj) % N]; m = c >= 0; add(ru[m], c[m], np.full(m.sum(), -1.0)); du[~m] += 1.0
    add(ru, ru, du)
    c1 = p_idx[ui, uj]; m1 = c1 >= 0; add(ru[m1], c1[m1], np.ones(m1.sum()))
    c0 = p_idx[(ui - 1) % N, uj]; m0 = c0 >= 0; add(ru[m0], c0[m0], -np.ones(m0.sum()))
    vi, vj = np.where(v_act); rv = v_idx[vi, vj]; dv = np.full(nv, 4.0)
    for dj in (-1, 1):
        c = v_idx[vi, (vj + dj) % N]; m = c >= 0; add(rv[m], c[m], np.full(m.sum(), -1.0))
    for di in (-1, 1):
        c = v_idx[(vi + di) % N, vj]; m = c >= 0; add(rv[m], c[m], np.full(m.sum(), -1.0)); dv[~m] += 1.0
    add(rv, rv, dv)
    c1 = p_idx[vi, vj]; m1 = c1 >= 0; add(rv[m1], c1[m1], np.ones(m1.sum()))
    c0 = p_idx[vi, (vj - 1) % N]; m0 = c0 >= 0; add(rv[m0], c0[m0], -np.ones(m0.sum()))
    pi, pj = np.where(p_free); rp = p_idx[pi, pj]
    for c, sgn in [(u_idx[(pi + 1) % N, pj], -1.0), (u_idx[pi, pj], 1.0),
                   (v_idx[pi, (pj + 1) % N], -1.0), (v_idx[pi, pj], 1.0)]:
        m = c >= 0; add(rp[m], c[m], np.full(m.sum(), sgn))
    add(rp, rp, np.full(np_f, -1e-12))
    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof))
    rhs = np.zeros(ndof); rhs[:nu] = dx * dx
    sol_sp = spla.spsolve(A.tocsc(), rhs)
    k100_sp = float(sol_sp[:nu].sum() / (N * N) * a2)
    k100_p  = float(r100_p["Kxx"] * a2)

    # 3. SPD distance unit test against scipy.linalg.eigvalsh on 500 random + extreme SPD matrices
    rng = np.random.default_rng(42)
    max_err_rand = 0.0
    for _ in range(500):
        # Mix normal and extreme anisotropy (up to 1e6)
        aniso1 = 10.0 ** rng.uniform(0.0, 6.0)
        aniso2 = 10.0 ** rng.uniform(0.0, 6.0)
        t1, t2 = rng.uniform(0, np.pi), rng.uniform(0, np.pi)
        R1 = np.array([[np.cos(t1), -np.sin(t1)], [np.sin(t1), np.cos(t1)]])
        R2 = np.array([[np.cos(t2), -np.sin(t2)], [np.sin(t2), np.cos(t2)]])
        K1 = R1 @ np.diag([aniso1, 1.0 / aniso1]) @ R1.T
        K2 = R2 @ np.diag([aniso2, 1.0 / aniso2]) @ R2.T
        d_fast = float(spd_distance_2x2(K1[0, 0], K1[0, 1], K1[1, 1], K2[0, 0], K2[0, 1], K2[1, 1]))
        mu_ref = sla.eigvalsh(K1, K2)
        d_ref = float(np.sqrt(np.sum(np.log(mu_ref) ** 2)))
        max_err_rand = max(max_err_rand, abs(d_fast - d_ref))

    return {
        "pillar_convergence_v2": pillar,
        "same_matrix_N100_cross_backend": {
            "pardiso_mtype11_m2": k100_p,
            "scipy_spsolve_m2": k100_sp,
            "abs_diff_m2": abs(k100_p - k100_sp),
            "rel_diff": abs(k100_p - k100_sp) / k100_sp,
            "pardiso_rel_res": r100_p["rel_res"],
        },
        "spd_stability_vs_eigvalsh": {
            "n_tests": 500,
            "max_anisotropy_tested": 1e6,
            "max_abs_err": float(max_err_rand),
        },
    }


# ==============================================================================
# V2-2 (P1-1): Strictly Controlled 4-Way Ablation (A / B / C / D)
# ==============================================================================
def run_v2_2_four_way_ablation(db3d):
    """Run strictly controlled 4-way ablation on the IDENTICAL 8,860-entry candidate pool,
    identical background normalization k0_ref, and identical 160x160 macroscopic Darcy evaluator:
      A: Analytical rotation R K(0) R^T  + Frobenius Euclidean distance
      B: Analytical rotation R K(0) R^T  + Riemannian d_SPD distance
      C: True fixed-lattice K_true(w,h,th) + Frobenius Euclidean distance
      D: True fixed-lattice K_true(w,h,th) + Riemannian d_SPD distance
    All four designs are evaluated macroscopically using the TRUE K_true(w,h,th) of their
    selected units so the comparison is 100% apples-to-apples.
    """
    w_arr, h_arr, th_arr = db3d["w"], db3d["h"], db3d["theta"]
    t_xx, t_xy, t_yy = db3d["Kxx"], db3d["Kxy"], db3d["Kyy"]

    # Build lookup of theta=0 axis-aligned true tensors (w, h) -> (kx0, ky0)
    axis0 = {}
    for w, h, th, kxx, kyy in zip(w_arr, h_arr, th_arr, t_xx, t_yy):
        if abs(th) < 1e-6:
            axis0[(round(float(w), 4), round(float(h), 4))] = (float(kxx), float(kyy))

    # Construct analytical-rotation approximation R(theta) diag(kx0, ky0) R(theta)^T on exact same 8,860 entries
    a_xx = np.empty_like(t_xx)
    a_xy = np.empty_like(t_xy)
    a_yy = np.empty_like(t_yy)
    for k, (w, h, th) in enumerate(zip(w_arr, h_arr, th_arr)):
        kx0, ky0 = axis0[(round(float(w), 4), round(float(h), 4))]
        c, s = np.cos(th), np.sin(th)
        a_xx[k] = kx0 * c * c + ky0 * s * s
        a_yy[k] = kx0 * s * s + ky0 * c * c
        a_xy[k] = (kx0 - ky0) * c * s

    X, Y = unit_centroids_mm(N_UNITS)
    devices = ["circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot"]
    schemes = [
        ("A_approx_frob", a_xx, a_xy, a_yy, "frob"),
        ("B_approx_spd",  a_xx, a_xy, a_yy, "spd"),
        ("C_true_frob",   t_xx, t_xy, t_yy, "frob"),
        ("D_true_spd",    t_xx, t_xy, t_yy, "spd"),
    ]

    out = {}
    for dev in devices:
        core, shell, bg = device_region_masks(X, Y, dev)
        Kxx_t, Kxy_t, Kyy_t = permeability_tensor_field(X, Y, dev, mode="inferred_exponential")
        kxx_s, kxy_s, kyy_s = Kxx_t[shell], Kxy_t[shell], Kyy_t[shell]
        n_s = len(kxx_s)

        out[dev] = {}
        for s_name, cxx, cxy, cyy, dist_type in schemes:
            best_idx = np.empty(n_s, dtype=int)
            chunk = 120
            for i0 in range(0, n_s, chunk):
                i1 = min(i0 + chunk, n_s)
                if dist_type == "frob":
                    D = ((cxx[None, :] - kxx_s[i0:i1, None]) ** 2
                         + 2.0 * (cxy[None, :] - kxy_s[i0:i1, None]) ** 2
                         + (cyy[None, :] - kyy_s[i0:i1, None]) ** 2)
                else:
                    D = spd_distance_2x2(
                        cxx[None, :], cxy[None, :], cyy[None, :],
                        kxx_s[i0:i1, None], kxy_s[i0:i1, None], kyy_s[i0:i1, None],
                    )
                best_idx[i0:i1] = np.argmin(D, axis=1)

            # Evaluate TRUE local SPD error using t_xx, t_xy, t_yy of selected candidates
            true_spd = spd_distance_2x2(
                t_xx[best_idx], t_xy[best_idx], t_yy[best_idx],
                kxx_s, kxy_s, kyy_s,
            )

            # Assemble 50x50 unit-cell effective tensor grid using TRUE tensors and solve 150x150 Darcy FEM
            grid_xx = np.ones((N_UNITS, N_UNITS))
            grid_xy = np.zeros((N_UNITS, N_UNITS))
            grid_yy = np.ones((N_UNITS, N_UNITS))
            grid_xx[shell] = t_xx[best_idx]
            grid_xy[shell] = t_xy[best_idx]
            grid_yy[shell] = t_yy[best_idx]

            def K_eval(Xq, Yq, gxx=grid_xx, gxy=grid_xy, gyy=grid_yy):
                ix = np.clip(((Xq + 0.5 * DOMAIN_SIZE_MM) / (DOMAIN_SIZE_MM / N_UNITS)).astype(int), 0, N_UNITS - 1)
                iy = np.clip(((Yq + 0.5 * DOMAIN_SIZE_MM) / (DOMAIN_SIZE_MM / N_UNITS)).astype(int), 0, N_UNITS - 1)
                return gxx[ix, iy], gxy[ix, iy], gyy[ix, iy]

            c_res = solve_darcy_fem(K_eval, N=150, direction="LR")
            cm = compute_continuum_metrics(c_res, dev)
            out[dev][s_name] = {
                "avg_true_d_spd": float(np.mean(true_spd)),
                "max_true_d_spd": float(np.max(true_spd)),
                "macro_core_grad_ratio": cm["core_grad_ratio"],
                "macro_core_rot_deg": cm["core_rot_deg"],
                "macro_ext_p_rms_mPa": cm["ext_p_rms"] * 1000.0,
            }
    return out


# ==============================================================================
# V2-3 (P1-2): Multi-Fidelity Re-Evaluation (N=40 -> 100 -> 150) of Top Candidates
# ==============================================================================
def run_v2_3_multifidelity_candidates(db3d, designs_dict):
    """Re-evaluate the top frequently selected shell candidates (and highest-error unit)
    at N = 40, 100, 150 using machine-precision mtype=11 periodic Stokes.
    """
    counts = Counter()
    for des in designs_dict.values():
        sh = des["shell_mask"]
        for w, h, th in zip(des["unit_w"][sh], des["unit_h"][sh], des["unit_th"][sh]):
            # Fold into [0, 45] canonical symmetry class for deduplicated high-res re-eval
            deg = float(np.degrees(th)) % 180.0
            if deg > 90.0:
                deg = 180.0 - deg
            if deg > 45.0:
                deg = 90.0 - deg
            counts[(round(float(w), 4), round(float(h), 4), round(deg, 1))] += 1

    top_cands = [geom for geom, _ in counts.most_common(5)]
    # Ensure reviewer's exact test candidate (0.94, 0.18, 40.0) [sym equiv to 50 deg] is included
    for extra in [(0.94, 0.22, 40.0), (0.94, 0.18, 40.0)]:
        if extra not in top_cands:
            top_cands.append(extra)

    results = []
    for w, h, deg in top_cands:
        th = float(np.radians(deg))
        row = {"w": w, "h": h, "theta_deg": deg, "usage_count": counts.get((w, h, deg), 0), "resolutions": {}}
        for N in (40, 100, 150):
            r = solve_periodic_stokes_full_tensor(w, h, th, N=N, use_cutcell=True)
            kxx, kxy, kyy = r["Kxx"], r["Kxy"], r["Kyy"]
            l1, l2 = _principal_eigs(kxx, kxy, kyy)
            psi = float(np.degrees(0.5 * np.arctan2(2.0 * kxy, kxx - kyy)))
            row["resolutions"][str(N)] = {
                "lam_min": float(l2), "lam_max": float(l1),
                "aniso": float(l1 / max(l2, 1e-15)),
                "psi_deg": psi, "rel_res": r["rel_res"],
                "K": [kxx, kxy, kyy],
            }
        K40 = row["resolutions"]["40"]["K"]
        K150 = row["resolutions"]["150"]["K"]
        row["d_spd_40_vs_150"] = float(spd_distance_2x2(K40[0], K40[1], K40[2], K150[0], K150[1], K150[2]))
        row["psi_err_40_vs_150_deg"] = float(row["resolutions"]["40"]["psi_deg"] - row["resolutions"]["150"]["psi_deg"])
        results.append(row)
    return results


# ==============================================================================
# V2-4 (P2-1): Direction-Dependent Realizable Anisotropy Envelope xi_max(psi)
# ==============================================================================
def run_v2_4_directional_envelope(db3d, eps_m=0.15):
    """Compute (m, xi, psi) for every entry in the three-parameter 2D full-tensor DB:
        m   = 0.5 * ln(det(K) / k0^2)
        xi  = 0.5 * ln(lam_max / lam_min)
        psi = 0.5 * atan2(2*Kxy, Kxx - Kyy)   in [-90, 90] deg
    Extract xi_max(psi) under |m| <= eps_m and compare against target demands of:
      - Circular 60-deg linear rotator vs logarithmic rotator
      - Circular cloak exponential vs power-law (eta = e^-1)
    """
    kxx, kxy, kyy = db3d["Kxx"], db3d["Kxy"], db3d["Kyy"]
    l1, l2 = _principal_eigs(kxx, kxy, kyy)
    valid = (l1 > 1e-12) & (l2 > 1e-12)
    m = 0.5 * np.log(l1[valid] * l2[valid])
    xi = 0.5 * np.log(l1[valid] / l2[valid])
    psi_deg = np.degrees(0.5 * np.arctan2(2.0 * kxy[valid], kxx[valid] - kyy[valid]))

    # Bin psi in 5-deg increments across [-90, 90]
    bins = np.linspace(-90.0, 90.0, 37)
    centers = 0.5 * (bins[:-1] + bins[1:])
    xi_env_strict = []
    xi_env_relaxed = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        in_bin = (psi_deg >= b0) & (psi_deg < b1)
        m1 = in_bin & (np.abs(m) <= eps_m)
        m2 = in_bin & (np.abs(m) <= 0.35)
        xi_env_strict.append(float(np.max(xi[m1])) if np.any(m1) else 0.0)
        xi_env_relaxed.append(float(np.max(xi[m2])) if np.any(m2) else 0.0)

    # Target demands on 50x50 centroids for key devices
    Xc, Yc = unit_centroids_mm(N_UNITS)
    demands = {}
    for label, dev_key, fn in [
        ("circ_rot_linear",    "circ_rot",   lambda X, Y: permeability_tensor_field(X, Y, "circ_rot", mode="inferred_exponential")),
        ("circ_rot_log",       "circ_rot",   lambda X, Y: log_inverse_rotator_field(X, Y, "circ_rot")),
        ("circ_cloak_exp",     "circ_cloak", lambda X, Y: permeability_tensor_field(X, Y, "circ_cloak", mode="inferred_exponential")),
        ("circ_cloak_pow",     "circ_cloak", lambda X, Y: power_law_radial_field(X, Y, "circ_cloak", eta=float(np.exp(-1.0)))),
        ("comp_rot_log_modC",  "comp_rot",   lambda X, Y: log_inverse_rotator_field(X, Y, "comp_rot")),
    ]:
        _, sh, _ = device_region_masks(Xc, Yc, dev_key)
        Kx, Kxy_t, Ky = fn(Xc, Yc)
        tl1, tl2 = _principal_eigs(Kx[sh], Kxy_t[sh], Ky[sh])
        txi = 0.5 * np.log(tl1 / tl2)
        tpsi = np.degrees(0.5 * np.arctan2(2.0 * Kxy_t[sh], Kx[sh] - Ky[sh]))
        # Count fraction of shell units exceeding strict envelope at their direction
        idx_b = np.clip(np.digitize(tpsi, bins) - 1, 0, len(centers) - 1)
        env_at_unit = np.array(xi_env_strict)[idx_b]
        demands[label] = {
            "xi_max": float(np.max(txi)),
            "xi_median": float(np.median(txi)),
            "lam_max": float(np.max(tl1)),
            "frac_exceed_strict_env": float(np.mean(txi > env_at_unit)),
            "psi_deg": tpsi.tolist(),
            "xi": txi.tolist(),
        }

    return {
        "eps_m_strict": eps_m,
        "psi_centers_deg": centers.tolist(),
        "xi_max_strict": xi_env_strict,
        "xi_max_relaxed_0p35": xi_env_relaxed,
        "xi_max_at_0deg": float(xi_env_strict[len(centers) // 2]),
        "xi_max_at_45deg": float(xi_env_strict[np.argmin(np.abs(centers - 45.0))]),
        "demands": demands,
    }


# ==============================================================================
# V2-5 & V2-6 (P2-2 & P2-3): Exact 2-Basis-Solve Continuous Omnidirectional
#                            1000x1000 (M_cell=20) 2D Stokes EM + Min-Distortion!
# ==============================================================================
def design_device_custom_field_spd(device_key, K_func, db3d):
    """Retrieve optimal (w, h, theta) from the three-parameter 2D full-tensor DB
    for any custom target permeability field K_func(X, Y) using exact d_SPD.
    """
    X, Y = unit_centroids_mm(N_UNITS)
    core, shell, bg = device_region_masks(X, Y, device_key)
    Kxx, Kxy, Kyy = K_func(X, Y)

    unit_w = np.full((N_UNITS, N_UNITS), BG_PILLAR_N / 50.0, dtype=float)
    unit_h = np.full((N_UNITS, N_UNITS), BG_PILLAR_N / 50.0, dtype=float)
    unit_th = np.zeros((N_UNITS, N_UNITS), dtype=float)
    spd_map = np.zeros((N_UNITS, N_UNITS), dtype=float)

    kxx_s, kxy_s, kyy_s = Kxx[shell], Kxy[shell], Kyy[shell]
    c_xx, c_xy, c_yy = db3d["Kxx"], db3d["Kxy"], db3d["Kyy"]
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
        "device_key": device_key, "X": X, "Y": Y,
        "core_mask": core, "shell_mask": shell, "bg_mask": bg,
        "unit_w": unit_w, "unit_h": unit_h, "unit_th": unit_th,
        "avg_spd": float(best_spd.mean()), "max_spd": float(best_spd.max()),
    }


def solve_stokes_mac_two_basis(dx, sdf_p, sdf_u, sdf_v, mu=MU_WATER, dP=DP_APPLIED,
                               alpha_min=0.05, eps_p=1e-11, L_dom=DOMAIN_SIZE_MM,
                               also_solve_45deg=False):
    """Assemble the N x N symmetric indefinite open-perimeter MAC Stokes matrix ONCE,
    factorize ONCE via PARDISO (mtype=-2), and solve BOTH zero-mean orthogonal basis
    inflows simultaneously:
      Basis (x): P_bc(x, y) = -(dP / L_dom) * x   (uniform +x inflow)
      Basis (y): P_bc(x, y) = -(dP / L_dom) * y   (uniform +y inflow)
    Zero-mean P_bc ensures exact linear superposition without pressure-offset leakage!
    Returns cell-averaged 50x50 coarse-grained velocity & pressure fields for both bases.
    """
    t0 = time.time()
    N = sdf_p.shape[0]
    solid = sdf_p <= 0.0
    p_active = ~solid

    u_active = np.zeros((N + 1, N), dtype=bool)
    u_active[1:N, :] = (~solid[:-1, :]) & (~solid[1:, :])
    u_active[0, :] = ~solid[0, :]; u_active[N, :] = ~solid[N - 1, :]
    u_active &= (sdf_u > 0.0)

    v_active = np.zeros((N, N + 1), dtype=bool)
    v_active[:, 1:N] = (~solid[:, :-1]) & (~solid[:, 1:])
    v_active[:, 0] = ~solid[:, 0]; v_active[:, N] = ~solid[:, N - 1]
    v_active &= (sdf_v > 0.0)

    ui_i, uj_i = np.where(u_active[1:N, :]); ui_i += 1
    vi_i, vj_i = np.where(v_active[:, 1:N]); vj_i += 1
    e_src = np.concatenate([(ui_i - 1) * N + uj_i, vi_i * N + (vj_i - 1)])
    e_dst = np.concatenate([ui_i * N + uj_i,       vi_i * N + vj_i])
    G = sp.coo_matrix((np.ones(len(e_src), dtype=np.int8), (e_src, e_dst)), shape=(N * N, N * N))
    _, labels = connected_components(G, directed=False)
    labels_2d = labels.reshape(N, N)
    open_lbls = np.unique(np.concatenate([
        labels_2d[0, np.where(u_active[0, :])[0]],
        labels_2d[N - 1, np.where(u_active[N, :])[0]],
        labels_2d[np.where(v_active[:, 0])[0], 0],
        labels_2d[np.where(v_active[:, N])[0], N - 1],
    ]))
    p_active = np.isin(labels_2d, open_lbls) & p_active
    u_active[1:N, :] &= p_active[:-1, :] & p_active[1:, :]
    u_active[0, :] &= p_active[0, :]; u_active[N, :] &= p_active[N - 1, :]
    v_active[:, 1:N] &= p_active[:, :-1] & p_active[:, 1:]
    v_active[:, 0] &= p_active[:, 0]; v_active[:, N] &= p_active[:, N - 1]

    nu, nv, np_ = int(u_active.sum()), int(v_active.sum()), int(p_active.sum())
    u_idx = -np.ones((N + 1, N), dtype=int); u_idx[u_active] = np.arange(nu)
    v_idx = -np.ones((N, N + 1), dtype=int); v_idx[v_active] = np.arange(nv) + nu
    p_idx = -np.ones((N, N), dtype=int);     p_idx[p_active] = np.arange(np_) + nu + nv
    ndof = nu + nv + np_

    rows, cols, vals = [], [], []
    def add(r, c, v): rows.append(r); cols.append(c); vals.append(v)

    rhs_x = np.zeros(ndof)
    rhs_y = np.zeros(ndof)
    half = 0.5 * L_dom
    grad_bg = dP / L_dom

    # --- u-momentum ---
    ui, uj = np.where(u_active); r_u = u_idx[ui, uj]
    diag_u = np.full(nu, 4.0)
    is_ul = (ui == 0); is_ur = (ui == N); is_ui = (~is_ul) & (~is_ur)
    idx_iu = np.where(is_ui)[0]

    for di in (-1, 1):
        ii_m, jj_m, ru_m = ui[is_ui], uj[is_ui], r_u[is_ui]
        ni = ii_m + di; c = u_idx[ni, jj_m]; m = c >= 0
        add(ru_m[m], c[m], np.full(m.sum(), -1.0))
        if (~m).any():
            alpha = _cutcell_alpha(sdf_u[ii_m[~m], jj_m[~m]], sdf_u[ni[~m], jj_m[~m]], alpha_min)
            diag_u[idx_iu[~m]] += (1.0 / alpha - 1.0)
    for dj in (-1, 1):
        ii_m, jj_m, ru_m = ui[is_ui], uj[is_ui], r_u[is_ui]
        nj = jj_m + dj; in_d = (nj >= 0) & (nj < N)
        diag_u[idx_iu[~in_d]] -= 1.0
        ii_i, jj_i, nj_i, ru_i = ii_m[in_d], jj_m[in_d], nj[in_d], ru_m[in_d]
        c = u_idx[ii_i, nj_i]; m = c >= 0
        add(ru_i[m], c[m], np.full(m.sum(), -1.0))
        if (~m).any():
            alpha = _cutcell_alpha(sdf_u[ii_i[~m], jj_i[~m]], sdf_u[ii_i[~m], nj_i[~m]], alpha_min)
            diag_u[idx_iu[in_d][~m]] += (1.0 / alpha - 1.0)
    add(r_u[is_ui], p_idx[ui[is_ui], uj[is_ui]], np.ones(is_ui.sum()))
    add(r_u[is_ui], p_idx[ui[is_ui] - 1, uj[is_ui]], -np.ones(is_ui.sum()))

    for mask_b, ni_b, p_col, p_sgn, x_b in [(is_ul, 1, 0, 1.0, -half), (is_ur, N - 1, N - 1, -1.0, half)]:
        if mask_b.any():
            idx_b = np.where(mask_b)[0]
            ii_b, jj_b, ru_b = ui[mask_b], uj[mask_b], r_u[mask_b]
            diag_u[idx_b] = 2.0
            c_in = u_idx[ni_b, jj_b]; m_in = c_in >= 0
            add(ru_b[m_in], c_in[m_in], np.full(m_in.sum(), -1.0))
            for dj in (-1, 1):
                nj = jj_b + dj; in_d = (nj >= 0) & (nj < N)
                diag_u[idx_b[~in_d]] -= 0.5
                c = u_idx[ii_b[in_d], nj[in_d]]; m = c >= 0
                add(ru_b[in_d][m], c[m], np.full(m.sum(), -0.5))
                diag_u[idx_b[in_d][~m]] += 0.5
            add(ru_b, p_idx[p_col, jj_b], np.full(mask_b.sum(), p_sgn))
            y_b = (jj_b + 0.5) * dx - half
            rhs_x[ru_b] += p_sgn * (dx * (-grad_bg * x_b))
            rhs_y[ru_b] += p_sgn * (dx * (-grad_bg * y_b))
    add(r_u, r_u, diag_u)

    # --- v-momentum ---
    vi, vj = np.where(v_active); r_v = v_idx[vi, vj]
    diag_v = np.full(nv, 4.0)
    is_vb = (vj == 0); is_vt = (vj == N); is_vi = (~is_vb) & (~is_vt)
    idx_iv = np.where(is_vi)[0]

    for dj in (-1, 1):
        ii_m, jj_m, rv_m = vi[is_vi], vj[is_vi], r_v[is_vi]
        nj = jj_m + dj; c = v_idx[ii_m, nj]; m = c >= 0
        add(rv_m[m], c[m], np.full(m.sum(), -1.0))
        if (~m).any():
            alpha = _cutcell_alpha(sdf_v[ii_m[~m], jj_m[~m]], sdf_v[ii_m[~m], nj[~m]], alpha_min)
            diag_v[idx_iv[~m]] += (1.0 / alpha - 1.0)
    for di in (-1, 1):
        ii_m, jj_m, rv_m = vi[is_vi], vj[is_vi], r_v[is_vi]
        ni = ii_m + di; in_d = (ni >= 0) & (ni < N)
        diag_v[idx_iv[~in_d]] -= 1.0
        ii_i, jj_i, ni_i, rv_i = ii_m[in_d], jj_m[in_d], ni[in_d], rv_m[in_d]
        c = v_idx[ni_i, jj_i]; m = c >= 0
        add(rv_i[m], c[m], np.full(m.sum(), -1.0))
        if (~m).any():
            alpha = _cutcell_alpha(sdf_v[ii_i[~m], jj_i[~m]], sdf_v[ni_i[~m], jj_i[~m]], alpha_min)
            diag_v[idx_iv[in_d][~m]] += (1.0 / alpha - 1.0)
    add(r_v[is_vi], p_idx[vi[is_vi], vj[is_vi]], np.ones(is_vi.sum()))
    add(r_v[is_vi], p_idx[vi[is_vi], vj[is_vi] - 1], -np.ones(is_vi.sum()))

    for mask_b, nj_b, p_row, p_sgn, y_b in [(is_vb, 1, 0, 1.0, -half), (is_vt, N - 1, N - 1, -1.0, half)]:
        if mask_b.any():
            idx_b = np.where(mask_b)[0]
            ii_b, jj_b, rv_b = vi[mask_b], vj[mask_b], r_v[mask_b]
            diag_v[idx_b] = 2.0
            c_in = v_idx[ii_b, nj_b]; m_in = c_in >= 0
            add(rv_b[m_in], c_in[m_in], np.full(m_in.sum(), -1.0))
            for di in (-1, 1):
                ni = ii_b + di; in_d = (ni >= 0) & (ni < N)
                diag_v[idx_b[~in_d]] -= 0.5
                c = v_idx[ni[in_d], jj_b[in_d]]; m = c >= 0
                add(rv_b[in_d][m], c[m], np.full(m.sum(), -0.5))
                diag_v[idx_b[in_d][~m]] += 0.5
            add(rv_b, p_idx[ii_b, p_row], np.full(mask_b.sum(), p_sgn))
            x_b = (ii_b + 0.5) * dx - half
            rhs_x[rv_b] += p_sgn * (dx * (-grad_bg * x_b))
            rhs_y[rv_b] += p_sgn * (dx * (-grad_bg * y_b))
    add(r_v, r_v, diag_v)

    # --- Continuity ---
    pi, pj = np.where(p_active); r_p = p_idx[pi, pj]
    for c, sgn in [(u_idx[pi + 1, pj], -1.0), (u_idx[pi, pj], 1.0),
                   (v_idx[pi, pj + 1], -1.0), (v_idx[pi, pj], 1.0)]:
        m = c >= 0; add(r_p[m], c[m], np.full(m.sum(), sgn))
    add(r_p, r_p, np.full(np_, -eps_p))

    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(ndof, ndof)).tocsr()
    A_upper = sp.triu(A, format="csr")
    # Passing all RHS together avoids two independent phase-13 factorizations.
    loads = [rhs_x, rhs_y]
    if also_solve_45deg:
        loads.append((rhs_x + rhs_y) / np.sqrt(2.0))
    rhs_mat = np.asfortranarray(np.column_stack(loads))
    try:
        import pypardiso
        solver = pypardiso.PyPardisoSolver(mtype=-2)
        try:
            solutions = solver.solve(A_upper, rhs_mat)
        finally:
            solver.free_memory(everything=True)
    except ImportError as exc:
        if ndof <= 150000:
            solutions = spla.splu(A.tocsc(), diag_pivot_thresh=0.01).solve(rhs_mat)
        else:
            raise ModuleNotFoundError(
                f"pypardiso (Intel MKL) is required for full-domain two-basis EM solves (ndof={ndof})."
            ) from exc
    sol_x, sol_y = solutions[:, 0], solutions[:, 1]
    superpos_err = None
    if also_solve_45deg:
        sol_45 = solutions[:, 2]
        sol_45_lin = (sol_x + sol_y) / np.sqrt(2.0)
        superpos_err = float(np.linalg.norm(sol_45 - sol_45_lin) / np.linalg.norm(sol_45))

    res_x = float(np.linalg.norm(A @ sol_x - rhs_x) / np.linalg.norm(rhs_x))
    res_y = float(np.linalg.norm(A @ sol_y - rhs_y) / np.linalg.norm(rhs_y))
    if not (np.isfinite(res_x) and np.isfinite(res_y)) or max(res_x, res_y) > 1e-8:
        raise RuntimeError(
            f"Two-basis EM Stokes solve failed residual gate (res_x={res_x:.2e}, res_y={res_y:.2e}, required finite and <= 1e-8)."
        )

    M = N // N_UNITS
    def unpack_coarse(sol):
        ug = np.zeros((N + 1, N)); ug[u_active] = sol[:nu] / mu
        vg = np.zeros((N, N + 1)); vg[v_active] = sol[nu:nu + nv] / mu
        pg = np.full((N, N), np.nan); pg[p_active] = sol[nu + nv:] / dx
        uc = 0.5 * (ug[:-1, :] + ug[1:, :])
        vc = 0.5 * (vg[:, :-1] + vg[:, 1:])
        # Exact 50x50 unit-cell superficial velocity average & fluid-only pressure average
        ux_u = uc.reshape(N_UNITS, M, N_UNITS, M).mean(axis=(1, 3))
        uy_u = vc.reshape(N_UNITS, M, N_UNITS, M).mean(axis=(1, 3))
        p_u  = np.nanmean(pg.reshape(N_UNITS, M, N_UNITS, M), axis=(1, 3))
        return ux_u, uy_u, p_u

    ux_x, uy_x, p_x = unpack_coarse(sol_x)
    ux_y, uy_y, p_y = unpack_coarse(sol_y)
    return {
        "ux_x": ux_x, "uy_x": uy_x, "p_x": p_x,
        "ux_y": ux_y, "uy_y": uy_y, "p_y": p_y,
        "ndof": ndof, "rel_res": max(res_x, res_y),
        "t_total": time.time() - t0,
        "superpos_45deg_err": superpos_err,
    }


def evaluate_continuous_omnidirectional(dev_res, bg_res, device_key):
    """Compute exact continuous 360-deg omnidirectional metrics from two orthogonal basis solves:
      - Generalized Rayleigh quotient: E_worst = sqrt(lambda_max(A, B)), E_best = sqrt(lambda_min(A, B))
      - Background-referenced coarse-grained pressure error E_p_worst (mPa)
      - Core Response Matrix C = C_dev @ C_bg^{-1} and polar decomposition C = R_C S_C
      - 2D planar core pressure gradient regression p(x,y) ~ p_c + g_x*x + g_y*y
    """
    X, Y = unit_centroids_mm(N_UNITS)
    core, _, bg = device_region_masks(X, Y, device_key)
    bg_in = bg & (np.abs(X) < 1.84) & (np.abs(Y) < 1.84)

    # 1. Exact continuous E_out(alpha) via 2x2 generalized eigenvalue problem (A, B)
    dux_x = dev_res["ux_x"][bg_in] - bg_res["ux_x"][bg_in]
    duy_x = dev_res["uy_x"][bg_in] - bg_res["uy_x"][bg_in]
    dux_y = dev_res["ux_y"][bg_in] - bg_res["ux_y"][bg_in]
    duy_y = dev_res["uy_y"][bg_in] - bg_res["uy_y"][bg_in]

    bux_x, buy_x = bg_res["ux_x"][bg_in], bg_res["uy_x"][bg_in]
    bux_y, buy_y = bg_res["ux_y"][bg_in], bg_res["uy_y"][bg_in]

    A = np.array([
        [np.sum(dux_x**2 + duy_x**2), np.sum(dux_x*dux_y + duy_x*duy_y)],
        [np.sum(dux_x*dux_y + duy_x*duy_y), np.sum(dux_y**2 + duy_y**2)],
    ])
    B = np.array([
        [np.sum(bux_x**2 + buy_x**2), np.sum(bux_x*bux_y + buy_x*buy_y)],
        [np.sum(bux_x*bux_y + buy_x*buy_y), np.sum(bux_y**2 + buy_y**2)],
    ])
    evals, evecs = sla.eigh(A, B)
    E_best = float(np.sqrt(max(evals[0], 0.0)))
    E_worst = float(np.sqrt(max(evals[1], 0.0)))
    alpha_worst_deg = float(np.degrees(np.arctan2(evecs[1, 1], evecs[0, 1])) % 180.0)
    alpha_best_deg = float(np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0])) % 180.0)

    # Continuous curve E_out(alpha) on dense 72 angles for plotting
    angs_deg = np.linspace(0.0, 360.0, 72, endpoint=False)
    e_curve = []
    for deg in angs_deg:
        a = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
        e_curve.append(float(np.sqrt((a @ A @ a) / (a @ B @ a))))

    # 2. Background-referenced coarse-grained external pressure RMS (continuous worst over alpha)
    dpx = dev_res["p_x"][bg_in] - bg_res["p_x"][bg_in]
    dpy = dev_res["p_y"][bg_in] - bg_res["p_y"][bg_in]
    Ap = np.array([
        [np.mean(dpx**2), np.mean(dpx*dpy)],
        [np.mean(dpx*dpy), np.mean(dpy**2)],
    ])
    ep_evals = sla.eigvalsh(Ap)
    Ep_worst_mPa = float(np.sqrt(max(ep_evals[1], 0.0)) * 1000.0)
    Ep_x_mPa = float(np.sqrt(np.mean(dpx**2)) * 1000.0)

    # 3. Core Response Matrix C = C_dev @ C_bg^{-1} and Polar Decomposition C = R_C @ S_C
    C_dev = np.array([
        [np.mean(dev_res["ux_x"][core]), np.mean(dev_res["ux_y"][core])],
        [np.mean(dev_res["uy_x"][core]), np.mean(dev_res["uy_y"][core])],
    ])
    C_bg = np.array([
        [np.mean(bg_res["ux_x"][core]), np.mean(bg_res["ux_y"][core])],
        [np.mean(bg_res["uy_x"][core]), np.mean(bg_res["uy_y"][core])],
    ])
    C = C_dev @ np.linalg.inv(C_bg)
    R_C, S_C = sla.polar(C)
    theta_C_deg = float(np.degrees(np.arctan2(R_C[1, 0], R_C[0, 0])))
    s_eigs = sla.eigvalsh(S_C)
    gain_iso = float(np.sqrt(max(s_eigs[0] * s_eigs[1], 0.0)))
    parasitic_aniso = float(s_eigs[1] / max(s_eigs[0], 1e-12))

    # Target ideal core response matrix C*
    if "cloak" in device_key:
        C_targ = float(np.exp(-1.0)) * np.eye(2)
    elif device_key == "circ_conc":
        C_targ = 1.5 * np.eye(2)
    elif device_key == "comp_conc":
        C_targ = float(np.exp(0.5)) * np.eye(2)
    elif device_key == "circ_rot":
        t0 = CIRC_ROT_ANGLE
        C_targ = np.array([[np.cos(t0), -np.sin(t0)], [np.sin(t0), np.cos(t0)]])
    else:
        t0 = COMP_ROT_ANGLE
        C_targ = np.array([[np.cos(t0), -np.sin(t0)], [np.sin(t0), np.cos(t0)]])

    J_core_spec = float(np.linalg.norm(C - C_targ, ord=2))
    J_core_frob = float(np.linalg.norm(C - C_targ, ord="fro"))

    # 4. 2D joint planar regression of core pressure gradient p(x,y) ~ p_c + g_x*x + g_y*y (for x-inflow)
    M_reg = np.column_stack([X[core], Y[core], np.ones(core.sum())])
    coef_dev, _, _, _ = np.linalg.lstsq(M_reg, dev_res["p_x"][core], rcond=None)
    coef_bg,  _, _, _ = np.linalg.lstsq(M_reg, bg_res["p_x"][core], rcond=None)
    grad_mag_ratio_2d = float(np.hypot(coef_dev[0], coef_dev[1]) / np.hypot(coef_bg[0], coef_bg[1]))
    grad_rot_2d_deg = float(np.degrees(np.arctan2(-coef_dev[1], -coef_dev[0])))

    return {
        "E_worst": E_worst, "E_best": E_best,
        "alpha_worst_deg": alpha_worst_deg, "alpha_best_deg": alpha_best_deg,
        "Ep_worst_mPa": Ep_worst_mPa, "Ep_x_mPa": Ep_x_mPa,
        "C_matrix": C.tolist(),
        "polar_rot_deg": theta_C_deg,
        "polar_iso_gain": gain_iso,
        "polar_parasitic_aniso": parasitic_aniso,
        "J_core_spectral": J_core_spec,
        "J_core_frobenius": J_core_frob,
        "core_2d_grad_ratio": grad_mag_ratio_2d,
        "core_2d_grad_rot_deg": grad_rot_2d_deg,
        "angles_deg": angs_deg.tolist(),
        "E_out_curve": e_curve,
    }


def run_v2_5_and_v2_6_full_1000x1000_em_benchmark(db_2d, db3d, M_cell=20):
    """Run FULL 1000x1000 (M_cell=20) exact 2-basis continuous omnidirectional EM benchmark
    comparing THREE generations of metamaterial designs across all 6 devices:
      Gen 1 (Reconstructed Baseline):   Inferred exp/Eq10 + R K(0) R^T + Euclidean
      Gen 2 (Fixed-Lattice + SPD):      Inferred exp/Eq10 + 3-param 2D K_true + d_SPD
      Gen 3 (Min-Distortion + 2D-SPD):  Power-law / Log-Model-C + 3-param 2D K_true + d_SPD
    """
    print(f"  Solving 1000x1000 (M_cell={M_cell}) 2-basis uniform background reference (+45 deg linearity check)...", flush=True)
    uw_bg = np.full((N_UNITS, N_UNITS), BG_PILLAR_N / 50.0)
    dx_bg, sp_b, su_b, sv_b = build_assembled_device_sdf(uw_bg, uw_bg, np.zeros((N_UNITS, N_UNITS)), M_cell=M_cell)
    bg_res = solve_stokes_mac_two_basis(dx_bg, sp_b, su_b, sv_b, also_solve_45deg=True)
    print(f"    Background 2-basis done in {bg_res['t_total']:.2f}s (ndof={bg_res['ndof']}, res={bg_res['rel_res']:.1e}, "
          f"45-deg linearity err={bg_res['superpos_45deg_err']:.2e})", flush=True)

    devices = ["circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot"]
    out = {
        "M_cell": M_cell,
        "bg_ndof": bg_res["ndof"],
        "bg_rel_res": bg_res["rel_res"],
        "superpos_45deg_linearity_err": bg_res["superpos_45deg_err"],
        "devices": {},
    }
    gen3_designs = {}

    for dev in devices:
        out["devices"][dev] = {}
        des_g1 = design_device_units(dev, db_2d, mode="inferred_exponential", match_metric="euclidean")
        des_g2 = design_device_custom_field_spd(
            dev, lambda X, Y, d=dev: permeability_tensor_field(X, Y, d, mode="inferred_exponential"), db3d
        )
        des_g3 = design_device_custom_field_spd(
            dev, lambda X, Y, d=dev: minimum_distortion_tensor_field(X, Y, d), db3d
        )
        gen3_designs[dev] = des_g3

        for gen_name, des in [
            ("Gen1_baseline_analytic_euc", des_g1),
            ("Gen2_fixed_lattice_spd",     des_g2),
            ("Gen3_mindist_lattice_spd",   des_g3),
        ]:
            dx, sp_, su_, sv_ = build_assembled_device_sdf(des["unit_w"], des["unit_h"], des["unit_th"], M_cell=M_cell)
            res = solve_stokes_mac_two_basis(dx, sp_, su_, sv_)
            metrics = evaluate_continuous_omnidirectional(res, bg_res, dev)
            metrics["ndof"] = res["ndof"]
            metrics["rel_res"] = res["rel_res"]
            metrics["t_solve_s"] = res["t_total"]
            if "avg_spd" in des:
                metrics["avg_unit_d_spd"] = des["avg_spd"]
                metrics["max_unit_d_spd"] = des["max_spd"]
            out["devices"][dev][gen_name] = metrics

        g1 = out["devices"][dev]["Gen1_baseline_analytic_euc"]
        g2 = out["devices"][dev]["Gen2_fixed_lattice_spd"]
        g3 = out["devices"][dev]["Gen3_mindist_lattice_spd"]
        print(
            f"  {dev:10s} | E_worst: {g1['E_worst']:.4f} -> {g2['E_worst']:.4f} -> {g3['E_worst']:.4f} | "
            f"gain: {g1['polar_iso_gain']:.3f} -> {g2['polar_iso_gain']:.3f} -> {g3['polar_iso_gain']:.3f} | "
            f"rot: {g1['polar_rot_deg']:+5.1f} -> {g2['polar_rot_deg']:+5.1f} -> {g3['polar_rot_deg']:+5.1f} deg | "
            f"||C-C*||_2: {g1['J_core_spectral']:.3f} -> {g2['J_core_spectral']:.3f} -> {g3['J_core_spectral']:.3f}",
            flush=True,
        )

    return out, gen3_designs
