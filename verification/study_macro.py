"""Macroscale validation studies:
  - 8.9:  Six-metric functional unit audit (Fig. 4: pressure, total flow Q/dP,
          mean velocity vector, full-tensor re-homogenization, viscous dissipation
          vs hydraulic power, mass conservation residual) + scale-invariance proof
          + Darcy vs Brinkman side-wall no-slip analysis
  - 8.6+8.8 End-to-End EM Upgrade: Full-domain 1000x1000 2D Stokes EM benchmark
          comparing original paper design (R K(0) R^T + Euclidean) against our
          direct 3D K_true(w, h, theta) + Riemannian d_SPD design across all 6 devices
  - 8.10: True omnidirectional sweep alpha in [0, 360) deg with E_out(alpha) & E_worst
          under a fixed linear all-perimeter pressure boundary operator (Continuum 24-angle
          + Full-domain 2D Stokes EM 8-angle) + wall-reassignment superposition check
"""

import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

from reproduction.geometry import (
    DOMAIN_SIZE_MM, N_UNITS, MU_WATER, KAPPA_0, DP_APPLIED, COMP_ROT_ANGLE,
    device_region_masks, r1_complex_cloak, r2_complex,
)
from reproduction.transforms import permeability_tensor_field, FIG4_TARGET_TENSORS
from reproduction.homogenization import match_single_tensor, design_device_units
from reproduction.continuum_solver import solve_darcy_fem, solve_homogeneous_plate_continuum
from reproduction.em_solver import (
    build_assembled_device_sdf, build_rotated_periodic_lattice_sdf,
    solve_stokes_mac, solve_device_em, extract_diagonal_profile, _cutcell_alpha,
)
from .study_theory import complex_rotator_field_model
from .study_microscale import (
    solve_periodic_stokes_full_tensor, spd_distance_2x2, design_device_direct_3d_spd,
)


# ==============================================================================
# 8.9 Six-Metric Functional Unit Audit + Darcy vs Brinkman
# ==============================================================================
def _stokes_energy_and_flux_metrics(dx, sdf_p, sdf_u, sdf_v, direction="LR",
                                    mu=MU_WATER, dP=DP_APPLIED, alpha_min=0.05):
    """Run MAC Stokes solve and also return exact face velocities, inlet/outlet fluxes,
    discrete viscous dissipation Phi = u^T K_visc u / mu, hydraulic power Q*dP,
    and max discrete divergence residual.
    """
    N = sdf_p.shape[0]
    solid = sdf_p <= 0.0
    p_active = ~solid
    u_active = np.zeros((N + 1, N), dtype=bool)
    u_active[1:N, :] = (~solid[:-1, :]) & (~solid[1:, :])
    u_active[0, :] = ~solid[0, :]
    u_active[N, :] = ~solid[N - 1, :]
    v_active = np.zeros((N, N + 1), dtype=bool)
    v_active[:, 1:N] = (~solid[:, :-1]) & (~solid[:, 1:])
    u_active &= (sdf_u > 0.0)
    v_active &= (sdf_v > 0.0)

    ui_i, uj_i = np.where(u_active[1:N, :]); ui_i += 1
    vi_i, vj_i = np.where(v_active[:, 1:N]); vj_i += 1
    e_src = np.concatenate([(ui_i - 1) * N + uj_i, vi_i * N + (vj_i - 1)])
    e_dst = np.concatenate([ui_i * N + uj_i,       vi_i * N + vj_i])
    G = sp.coo_matrix((np.ones(len(e_src), dtype=np.int8), (e_src, e_dst)), shape=(N * N, N * N))
    _, labels = connected_components(G, directed=False)
    labels_2d = labels.reshape(N, N)
    open_labels = np.unique(labels_2d[0, np.where(u_active[0, :])[0]])
    p_active = np.isin(labels_2d, open_labels) & p_active
    u_active[1:N, :] &= p_active[:-1, :] & p_active[1:, :]
    u_active[0, :] &= p_active[0, :]
    u_active[N, :] &= p_active[N - 1, :]
    v_active[:, 1:N] &= p_active[:, :-1] & p_active[:, 1:]

    nu, nv, np_ = int(u_active.sum()), int(v_active.sum()), int(p_active.sum())
    u_idx = -np.ones((N + 1, N), dtype=int); u_idx[u_active] = np.arange(nu)
    v_idx = -np.ones((N, N + 1), dtype=int); v_idx[v_active] = np.arange(nv) + nu
    p_idx = -np.ones((N, N), dtype=int);     p_idx[p_active] = np.arange(np_) + nu + nv
    ndof = nu + nv + np_

    rows, cols, vals = [], [], []
    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    rhs = np.zeros(ndof)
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
        diag_u[idx_iu[~in_d]] += 1.0
        ii_i, jj_i, nj_i, ru_i = ii_m[in_d], jj_m[in_d], nj[in_d], ru_m[in_d]
        c = u_idx[ii_i, nj_i]; m = c >= 0
        add(ru_i[m], c[m], np.full(m.sum(), -1.0))
        if (~m).any():
            alpha = _cutcell_alpha(sdf_u[ii_i[~m], jj_i[~m]], sdf_u[ii_i[~m], nj_i[~m]], alpha_min)
            diag_u[idx_iu[in_d][~m]] += (1.0 / alpha - 1.0)
    add(r_u[is_ui], p_idx[ui[is_ui], uj[is_ui]], np.ones(is_ui.sum()))
    add(r_u[is_ui], p_idx[ui[is_ui] - 1, uj[is_ui]], -np.ones(is_ui.sum()))

    for mask_b, ni_b, p_col, p_sgn, P_val in [(is_ul, 1, 0, 1.0, dP), (is_ur, N - 1, N - 1, -1.0, 0.0)]:
        if mask_b.any():
            idx_b = np.where(mask_b)[0]
            ii_b, jj_b, ru_b = ui[mask_b], uj[mask_b], r_u[mask_b]
            diag_u[idx_b] = 2.0
            c_in = u_idx[ni_b, jj_b]; m_in = c_in >= 0
            add(ru_b[m_in], c_in[m_in], np.full(m_in.sum(), -1.0))
            for dj in (-1, 1):
                nj = jj_b + dj; in_d = (nj >= 0) & (nj < N)
                diag_u[idx_b[~in_d]] += 0.5
                c = u_idx[ii_b[in_d], nj[in_d]]; m = c >= 0
                add(ru_b[in_d][m], c[m], np.full(m.sum(), -0.5))
                diag_u[idx_b[in_d][~m]] += 0.5
            add(ru_b, p_idx[p_col, jj_b], np.full(mask_b.sum(), p_sgn))
            rhs[ru_b] += p_sgn * (dx * P_val)
    add(r_u, r_u, diag_u)

    vi, vj = np.where(v_active); r_v = v_idx[vi, vj]
    diag_v = np.full(nv, 4.0)
    idx_iv = np.arange(nv)
    for dj in (-1, 1):
        nj = vj + dj; c = v_idx[vi, nj]; m = c >= 0
        add(r_v[m], c[m], np.full(m.sum(), -1.0))
        if (~m).any():
            alpha = _cutcell_alpha(sdf_v[vi[~m], vj[~m]], sdf_v[vi[~m], nj[~m]], alpha_min)
            diag_v[idx_iv[~m]] += (1.0 / alpha - 1.0)
    for di in (-1, 1):
        ni = vi + di; in_d = (ni >= 0) & (ni < N)
        diag_v[idx_iv[~in_d]] -= 1.0
        c = v_idx[ni[in_d], vj[in_d]]; m = c >= 0
        add(r_v[in_d][m], c[m], np.full(m.sum(), -1.0))
        if (~m).any():
            alpha = _cutcell_alpha(sdf_v[vi[in_d][~m], vj[in_d][~m]], sdf_v[ni[in_d][~m], vj[in_d][~m]], alpha_min)
            diag_v[idx_iv[in_d][~m]] += (1.0 / alpha - 1.0)
    add(r_v, p_idx[vi, vj], np.ones(nv))
    add(r_v, p_idx[vi, vj - 1], -np.ones(nv))
    add(r_v, r_v, diag_v)

    pi, pj = np.where(p_active); r_p = p_idx[pi, pj]
    for c, sgn in [
        (u_idx[pi + 1, pj], -1.0), (u_idx[pi, pj], 1.0),
        (v_idx[pi, pj + 1], -1.0), (v_idx[pi, pj], 1.0),
    ]:
        m = c >= 0
        add(r_p[m], c[m], np.full(m.sum(), sgn))
    add(r_p, r_p, np.full(np_, -1e-11))

    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(ndof, ndof)).tocsr()
    import pypardiso
    solver = pypardiso.PyPardisoSolver(mtype=-2)
    sol = solver.solve(sp.triu(A, format="csr"), rhs)
    solver.free_memory(everything=True)

    # Extract velocity sub-matrix K_visc (nu+nv x nu+nv) for exact discrete viscous dissipation!
    nuv = nu + nv
    u_vec = sol[:nuv] / mu   # physical velocity (with dx in mm, u_vec in Pa*mm / (Pa*s) = mm/s -> *1e-3 for m/s)
    # Wait: in our nondim system: K_visc * (mu * u_phys) + G * (dx * p) = rhs_p
    # Multiplying by u_phys^T: mu * (u_phys^T K_visc u_phys) = Q_in * dP (exact discrete Green identity!)
    # With dx in meters (dx_m = dx * 1e-3): Q_phys (m^2/s) = sum(u_face_m_s) * dx_m
    dx_m = dx * 1e-3
    u_phys_ms = (sol[:nuv] * 1e-3) / mu  # because rhs used dx_mm, scale sol by 1e-3 to match dx_m!
    K_visc = A[:nuv, :nuv]
    phi_visc = float(mu * (u_phys_ms @ (K_visc @ u_phys_ms)))  # W/m (2D dissipation per unit depth)

    u_grid = np.zeros((N + 1, N)); u_grid[u_active] = (sol[:nu] * 1e-3) / mu
    v_grid = np.zeros((N, N + 1)); v_grid[v_active] = (sol[nu:nuv] * 1e-3) / mu
    p_grid = np.full((N, N), np.nan); p_grid[p_active] = sol[nuv:] / dx

    Q_in = float(np.sum(u_grid[0, :]) * dx_m)
    Q_out = float(np.sum(u_grid[N, :]) * dx_m)
    W_hyd = float(Q_in * dP)

    # Discrete divergence (1/s) on active pressure cells
    div_u = ((u_grid[1:, :] - u_grid[:-1, :]) + (v_grid[:, 1:] - v_grid[:, :-1])) / dx_m
    max_div = float(np.max(np.abs(div_u[p_active])))
    rms_div = float(np.sqrt(np.mean(div_u[p_active] ** 2)))

    uc = 0.5 * (u_grid[:-1, :] + u_grid[1:, :])
    vc = 0.5 * (v_grid[:, :-1] + v_grid[:, 1:])
    xc = (np.arange(N) + 0.5) * dx - 0.5 * DOMAIN_SIZE_MM
    return {
        "xc": xc, "yc": xc.copy(), "P": p_grid, "uc": uc, "vc": vc, "fluid": p_active,
        "Q_in_m2_s": Q_in, "Q_out_m2_s": Q_out,
        "flux_bal_rel": float(abs(Q_in - Q_out) / max(abs(Q_in), 1e-30)),
        "W_hyd_W_m": W_hyd, "Phi_visc_W_m": phi_visc,
        "energy_bal_rel": float(abs(Phi_visc := phi_visc - W_hyd) / max(abs(W_hyd), 1e-30)),
        "max_div_1_s": max_div, "rms_div_1_s": rms_div,
        "mean_u_vec_m_s": [float(np.mean(uc)), float(np.mean(vc))],
        "rel_res": float(np.linalg.norm(A @ sol - rhs) / np.linalg.norm(rhs)),
    }


def verify_8_9_multimetric_and_brinkman(db, k0_exact_m2, M_cell=16):
    """Comprehensive 6-metric validation of Fig. 4 (kappa_1, kappa_2, kappa_3):
      - Scale-invariance counterexample (K -> 10*K)
      - Continuum Darcy vs Rotated-Lattice EM vs Cartesian-Grid In-Place-Rotated EM
      - Darcy vs Brinkman side-wall no-slip effect
    """
    L_m = DOMAIN_SIZE_MM * 1e-3
    # 1. Scale-invariance counterexample
    K1 = FIG4_TARGET_TENSORS["k1"]
    c1 = solve_homogeneous_plate_continuum(K1, N=160, direction="LR")
    c1_10x = solve_homogeneous_plate_continuum(10.0 * K1, N=160, direction="LR")
    scale_proof = {
        "scale_factor": 10.0,
        "pressure_max_diff_Pa": float(np.max(np.abs(c1["P"] - c1_10x["P"]))),
        "flux_ratio": float(np.mean(c1_10x["ux_n"]) / np.mean(c1["ux_n"])),
    }

    # Reference background 50x50 square pillar flux at same M_cell so absolute Q/Q_bg is exact!
    uw_bg = np.full((N_UNITS, N_UNITS), 0.56)
    dx_bg, sp_b, su_b, sv_b = build_assembled_device_sdf(uw_bg, uw_bg, np.zeros((N_UNITS, N_UNITS)), M_cell=M_cell)
    bg_em = _stokes_energy_and_flux_metrics(dx_bg, sp_b, su_b, sv_b)
    Q_bg_em = bg_em["Q_in_m2_s"]
    k0_em_plate_m2 = Q_bg_em * MU_WATER / DP_APPLIED  # since L_x = L_y = 4 mm, Q = (K/mu)*dP

    # 2. Six-metric audit for k1, k2, k3
    units_audit = {}
    for key, K in FIG4_TARGET_TENSORS.items():
        m = match_single_tensor(K, db, match_metric="euclidean")
        c_res = solve_homogeneous_plate_continuum(K, N=200, direction="LR")
        # Continuum Q / Q_bg (dimensionless since K is normalized by kappa_0; in square domain Q/Q_bg = mean(ux_n))
        Q_cont_norm = float(np.mean(c_res["ux_n"]))
        u_cont_vec = [float(np.mean(c_res["ux_n"])), float(np.mean(c_res["uy_n"]))]
        Lc, Pc = extract_diagonal_profile(c_res["xs"], c_res["ys"], c_res["P"], n_samples=26)

        # (a) Rotated periodic lattice EM (Fig. 4d-f)
        dx1, sp1, su1, sv1 = build_rotated_periodic_lattice_sdf(m["w"], m["h"], m["theta"], M_cell=M_cell)
        em_lat = _stokes_energy_and_flux_metrics(dx1, sp1, su1, sv1)
        _, Pe_lat = extract_diagonal_profile(em_lat["xc"], em_lat["yc"], em_lat["P"], n_samples=26)

        # (b) Cartesian fixed-grid in-place rotated EM (device assembly style)
        uw = np.full((N_UNITS, N_UNITS), m["w"])
        uh = np.full((N_UNITS, N_UNITS), m["h"])
        ut = np.full((N_UNITS, N_UNITS), m["theta"])
        dx2, sp2, su2, sv2 = build_assembled_device_sdf(uw, uh, ut, M_cell=M_cell)
        em_cart = _stokes_energy_and_flux_metrics(dx2, sp2, su2, sv2)
        _, Pe_cart = extract_diagonal_profile(em_cart["xc"], em_cart["yc"], em_cart["P"], n_samples=26)

        # (c) Periodic full-tensor re-homogenization of BOTH rotated lattice (analytical R K(0) R^T)
        #     and fixed Cartesian cell K_true(w, h, theta) at N=64!
        r_bg64 = solve_periodic_stokes_full_tensor(0.56, 0.56, 0.0, N=64, use_cutcell=True)
        k0_64 = r_bg64["Kxx"]
        r_axis64 = solve_periodic_stokes_full_tensor(m["w"], m["h"], 0.0, N=64, use_cutcell=True)
        c_t, s_t = np.cos(m["theta"]), np.sin(m["theta"])
        kxx_lat = (r_axis64["Kxx"] * c_t**2 + r_axis64["Kyy"] * s_t**2) / k0_64
        kyy_lat = (r_axis64["Kxx"] * s_t**2 + r_axis64["Kyy"] * c_t**2) / k0_64
        kxy_lat = ((r_axis64["Kxx"] - r_axis64["Kyy"]) * c_t * s_t) / k0_64
        d_spd_lat = float(spd_distance_2x2(kxx_lat, kxy_lat, kyy_lat, K[0, 0], K[0, 1], K[1, 1]))

        r_cart64 = solve_periodic_stokes_full_tensor(m["w"], m["h"], m["theta"], N=64, use_cutcell=True)
        kxx_ct, kxy_ct, kyy_ct = r_cart64["Kxx"] / k0_64, r_cart64["Kxy"] / k0_64, r_cart64["Kyy"] / k0_64
        d_spd_cart = float(spd_distance_2x2(kxx_ct, kxy_ct, kyy_ct, K[0, 0], K[0, 1], K[1, 1]))

        # Normalize EM fluxes and mean velocities by Q_bg_em and v_bg_em = Q_bg_em / L_m
        v_bg_em = Q_bg_em / L_m
        units_audit[key] = {
            "target_K": [[float(K[0, 0]), float(K[0, 1])], [float(K[0, 1]), float(K[1, 1])]],
            "matched_unit": {"nx": m["nx"], "ny": m["ny"], "theta_deg": float(np.degrees(m["theta"])), "sigma_pct": 100.0 * m["sigma"]},
            "continuum": {
                "Q_norm": Q_cont_norm,
                "mean_u_norm": u_cont_vec,
                "L_diag": Lc.tolist(), "P_diag": Pc.tolist(),
            },
            "rotated_lattice_em": {
                "diag_p_rms_Pa": float(np.sqrt(np.mean((Pc - Pe_lat) ** 2))),
                "Q_norm": float(em_lat["Q_in_m2_s"] / Q_bg_em),
                "Q_rel_err_pct": float(100.0 * (em_lat["Q_in_m2_s"] / Q_bg_em - Q_cont_norm) / Q_cont_norm),
                "mean_u_norm": [em_lat["mean_u_vec_m_s"][0] / v_bg_em, em_lat["mean_u_vec_m_s"][1] / v_bg_em],
                "rehomog_K": [float(kxx_lat), float(kxy_lat), float(kyy_lat)],
                "rehomog_d_spd": d_spd_lat,
                "energy_bal_rel": em_lat["energy_bal_rel"],
                "flux_bal_rel": em_lat["flux_bal_rel"],
                "max_div_1_s": em_lat["max_div_1_s"],
                "P_diag": Pe_lat.tolist(),
            },
            "cartesian_grid_em": {
                "diag_p_rms_Pa": float(np.sqrt(np.mean((Pc - Pe_cart) ** 2))),
                "Q_norm": float(em_cart["Q_in_m2_s"] / Q_bg_em),
                "Q_rel_err_pct": float(100.0 * (em_cart["Q_in_m2_s"] / Q_bg_em - Q_cont_norm) / Q_cont_norm),
                "mean_u_norm": [em_cart["mean_u_vec_m_s"][0] / v_bg_em, em_cart["mean_u_vec_m_s"][1] / v_bg_em],
                "rehomog_K": [float(kxx_ct), float(kxy_ct), float(kyy_ct)],
                "rehomog_d_spd": d_spd_cart,
                "energy_bal_rel": em_cart["energy_bal_rel"],
                "flux_bal_rel": em_cart["flux_bal_rel"],
                "max_div_1_s": em_cart["max_div_1_s"],
                "P_diag": Pe_cart.tolist(),
            },
        }

    # 3. Darcy vs Brinkman side-wall no-slip boundary layer analysis
    brinkman = {}
    for label, K_val in [("paper_K0_9p5e_9", KAPPA_0), ("true_80um_K0", k0_exact_m2)]:
        delta_B = float(np.sqrt(K_val))
        Da = float(K_val / (L_m ** 2))
        # Exact analytical Brinkman flux ratio Q_Brinkman / Q_Darcy in channel of width H = L_m
        arg = L_m / (2.0 * delta_B)
        q_ratio = float(1.0 - np.tanh(arg) / arg)
        brinkman[label] = {
            "K_m2": float(K_val),
            "Darcy_number": Da,
            "bl_thickness_um": delta_B * 1e6,
            "bl_over_H_pct": float(100.0 * delta_B / L_m),
            "Q_brinkman_over_Q_darcy": q_ratio,
            "flux_reduction_pct": float(100.0 * (1.0 - q_ratio)),
        }

    return {
        "scale_invariance_proof": scale_proof,
        "bg_plate_em_K0_m2": float(k0_em_plate_m2),
        "bg_plate_energy_bal_rel": bg_em["energy_bal_rel"],
        "bg_plate_flux_bal_rel": bg_em["flux_bal_rel"],
        "units": units_audit,
        "darcy_vs_brinkman": brinkman,
    }


# ==============================================================================
# 8.6 + 8.8 End-to-End Full-Domain 1000x1000 EM Upgrade Benchmark
# ==============================================================================
def verify_8_6_end_to_end_em_upgrade(db, db3d, M_cell=20):
    """Compare full-domain 1000x1000 2D Stokes EM performance for ALL 6 devices:
      (1) Original paper assembly: R(theta) K(w,h,0) R(theta)^T + Euclidean matching
      (2) Direct 3D assembly:      K_true(w, h, theta) + affine-invariant Riemannian d_SPD
    """
    devices = ["circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot"]
    out = {}
    for dev in devices:
        c_res = solve_darcy_fem(
            lambda X, Y, d=dev: permeability_tensor_field(X, Y, d, mode="paper"),
            N=200, direction="LR",
        )
        from reproduction.continuum_solver import compute_continuum_metrics
        cm = compute_continuum_metrics(c_res, dev)

        des_orig = design_device_units(dev, db, mode="paper", match_metric="euclidean")
        em_orig = solve_device_em(des_orig, direction="LR", M_cell=M_cell, use_cutcell=True)

        des_3d = design_device_direct_3d_spd(dev, db3d, mode="paper")
        em_3d = solve_device_em(des_3d, direction="LR", M_cell=M_cell, use_cutcell=True)

        out[dev] = {
            "continuum": cm,
            "orig_paper_euclid": {
                "avg_sigma_pct": 100.0 * des_orig["avg_sigma"],
                "em": em_orig["metrics"],
                "rel_res": em_orig["rel_res"],
            },
            "direct_3d_spd": {
                "avg_d_spd": des_3d["avg_spd"],
                "max_d_spd": des_3d["max_spd"],
                "em": em_3d["metrics"],
                "rel_res": em_3d["rel_res"],
            },
        }
        print(
            f"  [8.6 EM Upgrade] {dev:10s} | Cont: grad={cm['core_grad_ratio']:.3f} rot={cm['core_rot_deg']:+5.1f} | "
            f"Orig: grad={em_orig['metrics']['core_grad_ratio']:.3f} rot={em_orig['metrics']['core_rot_deg']:+5.1f} ext={em_orig['metrics']['ext_p_rms']:.4f} | "
            f"3D-SPD: grad={em_3d['metrics']['core_grad_ratio']:.3f} rot={em_3d['metrics']['core_rot_deg']:+5.1f} ext={em_3d['metrics']['ext_p_rms']:.4f}",
            flush=True,
        )
    return out


# ==============================================================================
# 8.10 True Omnidirectional Validation (Continuum 24-angle + Stokes EM 8-angle)
# ==============================================================================
def solve_darcy_fem_angled(K_func, alpha_rad, N=180, L_dom=DOMAIN_SIZE_MM, dP=DP_APPLIED):
    """Solve div(K grad P) = 0 on [-L/2, L/2]^2 with a FIXED linear Dirichlet pressure
    boundary operator around the entire perimeter:
        P(x, y) = 0.5*dP - (dP/L_dom) * (x cos(alpha) + y sin(alpha))
    corresponding to uniform far-field inflow at angle alpha (u_bg = (cos alpha, sin alpha)).
    """
    half = 0.5 * L_dom
    h = L_dom / N
    xs = np.linspace(-half, half, N + 1)
    ys = np.linspace(-half, half, N + 1)
    xc = 0.5 * (xs[:-1] + xs[1:])
    yc = 0.5 * (ys[:-1] + ys[1:])
    XC, YC = np.meshgrid(xc, yc, indexing="ij")
    Kxx, Kxy, Kyy = K_func(XC, YC)
    kxx_f, kxy_f, kyy_f = Kxx.ravel(), Kxy.ravel(), Kyy.ravel()

    gp = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
    coords = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    Gxx = np.zeros((4, 4)); Gyy = np.zeros((4, 4)); Gxy = np.zeros((4, 4))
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
        ii * M + jj, (ii + 1) * M + jj, (ii + 1) * M + (jj + 1), ii * M + (jj + 1)
    ], axis=-1).reshape(-1, 4)
    I = np.repeat(enodes, 4, axis=1).ravel()
    J = np.tile(enodes, (1, 4)).ravel()
    Ke = (kxx_f[:, None] * Gxx.ravel()[None, :] + kxy_f[:, None] * Gxy.ravel()[None, :]
          + kyy_f[:, None] * Gyy.ravel()[None, :]).ravel()
    A = sp.coo_matrix((Ke, (I, J)), shape=(M * M, M * M)).tocsr()

    XN, YN = np.meshgrid(xs, ys, indexing="ij")
    is_bc = np.zeros((M, M), dtype=bool)
    is_bc[0, :] = True; is_bc[-1, :] = True; is_bc[:, 0] = True; is_bc[:, -1] = True
    is_bc_f = is_bc.ravel()
    free = np.where(~is_bc_f)[0]

    grad_bg = dP / L_dom
    ca, sa = np.cos(alpha_rad), np.sin(alpha_rad)
    p = np.zeros(M * M)
    p[is_bc_f] = (0.5 * dP - grad_bg * (XN * ca + YN * sa)).ravel()[is_bc_f]
    rhs = -A[free, :] @ p
    A_ff = A[free, :][:, free]
    try:
        import pypardiso
        p[free] = pypardiso.spsolve(A_ff, rhs)
    except ImportError:
        p[free] = spla.spsolve(A_ff.tocsc(), rhs)
    P = p.reshape(M, M)

    dPdx = 0.5 * ((P[1:, :-1] - P[:-1, :-1]) + (P[1:, 1:] - P[:-1, 1:])) / h
    dPdy = 0.5 * ((P[:-1, 1:] - P[:-1, :-1]) + (P[1:, 1:] - P[1:, :-1])) / h
    ux_n = -(Kxx * dPdx + Kxy * dPdy) / grad_bg
    uy_n = -(Kxy * dPdx + Kyy * dPdy) / grad_bg
    return {"xc": xc, "yc": yc, "P": P, "ux_n": ux_n, "uy_n": uy_n}


def solve_stokes_mac_all_pressure(dx, sdf_p, sdf_u, sdf_v, alpha_rad, mu=MU_WATER, dP=DP_APPLIED,
                                  alpha_min=0.05, eps_p=1e-11, L_dom=DOMAIN_SIZE_MM):
    """Exact symmetric 2D MAC Stokes solver with linear open-pressure boundary condition
        P_bc(x, y) = 0.5*dP - (dP/L_dom)*(x cos(alpha) + y sin(alpha))
    applied uniformly around ALL FOUR perimeter edges (zero artificial wall-reassignment bias).
    """
    N = sdf_p.shape[0]
    solid = sdf_p <= 0.0
    p_active = ~solid

    u_active = np.zeros((N + 1, N), dtype=bool)
    u_active[1:N, :] = (~solid[:-1, :]) & (~solid[1:, :])
    u_active[0, :] = ~solid[0, :]
    u_active[N, :] = ~solid[N - 1, :]
    u_active &= (sdf_u > 0.0)

    v_active = np.zeros((N, N + 1), dtype=bool)
    v_active[:, 1:N] = (~solid[:, :-1]) & (~solid[:, 1:])
    v_active[:, 0] = ~solid[:, 0]
    v_active[:, N] = ~solid[:, N - 1]
    v_active &= (sdf_v > 0.0)

    # Connected component pruning to any of the 4 open boundaries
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
    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    rhs = np.zeros(ndof)
    half = 0.5 * L_dom
    grad_bg = dP / L_dom
    ca, sa = np.cos(alpha_rad), np.sin(alpha_rad)
    def P_bc_fn(x_mm, y_mm):
        return 0.5 * dP - grad_bg * (x_mm * ca + y_mm * sa)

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
        diag_u[idx_iu[~in_d]] -= 1.0  # open top/bottom boundary: du/dy = 0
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
                diag_u[idx_b[~in_d]] -= 0.5  # open corner du/dy = 0
                c = u_idx[ii_b[in_d], nj[in_d]]; m = c >= 0
                add(ru_b[in_d][m], c[m], np.full(m.sum(), -0.5))
                diag_u[idx_b[in_d][~m]] += 0.5
            add(ru_b, p_idx[p_col, jj_b], np.full(mask_b.sum(), p_sgn))
            y_b = (jj_b + 0.5) * dx - half
            rhs[ru_b] += p_sgn * (dx * P_bc_fn(x_b, y_b))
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
        diag_v[idx_iv[~in_d]] -= 1.0  # open left/right boundary: dv/dx = 0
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
                diag_v[idx_b[~in_d]] -= 0.5  # open corner dv/dx = 0
                c = v_idx[ni[in_d], jj_b[in_d]]; m = c >= 0
                add(rv_b[in_d][m], c[m], np.full(m.sum(), -0.5))
                diag_v[idx_b[in_d][~m]] += 0.5
            add(rv_b, p_idx[ii_b, p_row], np.full(mask_b.sum(), p_sgn))
            x_b = (ii_b + 0.5) * dx - half
            rhs[rv_b] += p_sgn * (dx * P_bc_fn(x_b, y_b))
    add(r_v, r_v, diag_v)

    # --- Continuity ---
    pi, pj = np.where(p_active); r_p = p_idx[pi, pj]
    for c, sgn in [
        (u_idx[pi + 1, pj], -1.0), (u_idx[pi, pj], 1.0),
        (v_idx[pi, pj + 1], -1.0), (v_idx[pi, pj], 1.0),
    ]:
        m = c >= 0
        add(r_p[m], c[m], np.full(m.sum(), sgn))
    add(r_p, r_p, np.full(np_, -eps_p))

    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(ndof, ndof)).tocsr()
    import pypardiso
    solver = pypardiso.PyPardisoSolver(mtype=-2)
    sol = solver.solve(sp.triu(A, format="csr"), rhs)
    solver.free_memory(everything=True)
    rel_res = float(np.linalg.norm(A @ sol - rhs) / np.linalg.norm(rhs))

    u_grid = np.zeros((N + 1, N)); u_grid[u_active] = sol[:nu] / mu
    v_grid = np.zeros((N, N + 1)); v_grid[v_active] = sol[nu:nu + nv] / mu
    p_grid = np.full((N, N), np.nan); p_grid[p_active] = sol[nu + nv:] / dx
    uc = 0.5 * (u_grid[:-1, :] + u_grid[1:, :])
    vc = 0.5 * (v_grid[:, :-1] + v_grid[:, 1:])
    xc = (np.arange(N) + 0.5) * dx - half
    return {"xc": xc, "yc": xc.copy(), "P": p_grid, "uc": uc, "vc": vc, "fluid": p_active, "rel_res": rel_res}


def verify_8_10_omnidirectional(db, db3d, M_cell_em=12):
    """True omnidirectional verification across alpha in [0, 360) deg:
      1. Continuum 24-angle sweep for comp_cloak, comp_conc, comp_rot (Model A literal
         vs Model B exact forward Eq. 9 vs Model C exact closed inverse).
      2. Wall-reassignment superposition discrepancy test at alpha = 45 deg.
      3. Full-domain 2D Stokes EM 8-angle sweep (0..157.5 deg, extended by 180 deg symmetry
         to 16 angles) for comp_cloak, comp_conc, comp_rot (Original & Direct-3D-SPD).
    """
    angles_cont = np.linspace(0.0, 360.0, 24, endpoint=False)
    cont_specs = [
        ("comp_cloak",          "comp_cloak", lambda X, Y: permeability_tensor_field(X, Y, "comp_cloak", mode="paper"), False),
        ("comp_conc",           "comp_conc",  lambda X, Y: permeability_tensor_field(X, Y, "comp_conc",  mode="paper"), False),
        ("comp_rot_paper_A",    "comp_rot",   lambda X, Y: complex_rotator_field_model(X, Y, "A_paper_literal"), False),
        ("comp_rot_exact_B",    "comp_rot",   lambda X, Y: complex_rotator_field_model(X, Y, "B_exact_forward_eq9"), True),
        ("comp_rot_exact_C",    "comp_rot",   lambda X, Y: complex_rotator_field_model(X, Y, "C_exact_closed_inverse"), False),
    ]

    cont_sweep = {}
    for name, dev_key, K_fn, rotated_core in cont_specs:
        e_out_list, core_ratio_list, core_rot_list = [], [], []
        for deg in angles_cont:
            a = float(np.radians(deg))
            res = solve_darcy_fem_angled(K_fn, a, N=160)
            XC, YC = np.meshgrid(res["xc"], res["yc"], indexing="ij")
            if rotated_core:
                R = np.hypot(XC, YC); TH = np.arctan2(YC, XC)
                core = R <= r1_complex_cloak(TH - COMP_ROT_ANGLE)
                bg = R >= r2_complex(TH)
            else:
                core, _, bg = device_region_masks(XC, YC, dev_key)
            ca, sa = np.cos(a), np.sin(a)
            du2 = (res["ux_n"][bg] - ca) ** 2 + (res["uy_n"][bg] - sa) ** 2
            e_out = float(np.sqrt(np.mean(du2)))  # since |u_bg| = 1 identically
            ux_c, uy_c = float(np.mean(res["ux_n"][core])), float(np.mean(res["uy_n"][core]))
            core_spd = float(np.hypot(ux_c, uy_c))
            # Signed CCW deflection angle relative to inflow vector (ca, sa)
            rot_deg = float(np.degrees(np.arctan2(ca * uy_c - sa * ux_c, ca * ux_c + sa * uy_c)))
            e_out_list.append(e_out)
            core_ratio_list.append(core_spd)
            core_rot_list.append(rot_deg)

        cont_sweep[name] = {
            "angles_deg": angles_cont.tolist(),
            "E_out": e_out_list,
            "E_worst": float(np.max(e_out_list)),
            "E_mean": float(np.mean(e_out_list)),
            "core_speed_ratio": core_ratio_list,
            "core_rot_deg": core_rot_list,
        }

    # Superposition non-equivalence test (paper reassigned-wall LR + TB vs true 45-deg inflow)
    c_lr = solve_darcy_fem(lambda X, Y: permeability_tensor_field(X, Y, "comp_cloak", mode="paper"), N=160, direction="LR")
    c_tb = solve_darcy_fem(lambda X, Y: permeability_tensor_field(X, Y, "comp_cloak", mode="paper"), N=160, direction="TB")
    # Linear combo (u_LR - u_TB)/sqrt(2) mimics +45 deg? Wait: u_LR=(1,0), u_TB=(0,-1), so (u_LR - u_TB)/sqrt(2) = (1,1)/sqrt(2) = +45 deg
    ux_sup = (c_lr["ux_n"] - c_tb["ux_n"]) / np.sqrt(2.0)
    uy_sup = (c_lr["uy_n"] - c_tb["uy_n"]) / np.sqrt(2.0)
    c_45 = solve_darcy_fem_angled(lambda X, Y: permeability_tensor_field(X, Y, "comp_cloak", mode="paper"), np.pi / 4.0, N=160)
    XC, YC = np.meshgrid(c_45["xc"], c_45["yc"], indexing="ij")
    _, _, bg = device_region_masks(XC, YC, "comp_cloak")
    # Also test a scattering-perturbed (non-ideal) medium where wall-reassignment fails!
    # E.g. complex rotator Model A (non-zero scattering):
    r_lr = solve_darcy_fem(lambda X, Y: complex_rotator_field_model(X, Y, "A_paper_literal"), N=160, direction="LR")
    r_tb = solve_darcy_fem(lambda X, Y: complex_rotator_field_model(X, Y, "A_paper_literal"), N=160, direction="TB")
    r_45 = solve_darcy_fem_angled(lambda X, Y: complex_rotator_field_model(X, Y, "A_paper_literal"), np.pi / 4.0, N=160)
    ux_rsup = (r_lr["ux_n"] - r_tb["ux_n"]) / np.sqrt(2.0)
    uy_rsup = (r_lr["uy_n"] - r_tb["uy_n"]) / np.sqrt(2.0)
    superposition_test = {
        "comp_cloak_ideal_sup_vs_45_L2": float(np.sqrt(np.mean((ux_sup - c_45["ux_n"])**2 + (uy_sup - c_45["uy_n"])**2))),
        "comp_rot_A_sup_vs_45_L2": float(np.sqrt(np.mean((ux_rsup - r_45["ux_n"])**2 + (uy_rsup - r_45["uy_n"])**2))),
        "comp_rot_A_sup_vs_45_bg_L2": float(np.sqrt(np.mean((ux_rsup[bg] - r_45["ux_n"][bg])**2 + (uy_rsup[bg] - r_45["uy_n"][bg])**2))),
    }

    # Full-domain 2D Stokes EM omnidirectional sweep (8 unique angles in [0, 180) deg)
    angles_em = np.linspace(0.0, 180.0, 8, endpoint=False)  # 0, 22.5, ..., 157.5 deg
    # Pre-solve background reference plate (uniform 28x28 pillars) for each angle to get exact u_bg_alpha!
    uw_bg = np.full((N_UNITS, N_UNITS), 0.56)
    dx_bg, sp_b, su_b, sv_b = build_assembled_device_sdf(uw_bg, uw_bg, np.zeros((N_UNITS, N_UNITS)), M_cell=M_cell_em)
    bg_em_by_ang = {}
    for deg in angles_em:
        bg_em_by_ang[float(deg)] = solve_stokes_mac_all_pressure(dx_bg, sp_b, su_b, sv_b, float(np.radians(deg)))

    em_sweep = {}
    em_configs = [
        ("comp_cloak_orig",   "comp_cloak", design_device_units("comp_cloak", db, mode="paper")),
        ("comp_conc_orig",    "comp_conc",  design_device_units("comp_conc",  db, mode="paper")),
        ("comp_rot_orig",     "comp_rot",   design_device_units("comp_rot",   db, mode="paper")),
        ("comp_cloak_3d_spd", "comp_cloak", design_device_direct_3d_spd("comp_cloak", db3d, mode="paper")),
        ("comp_conc_3d_spd",  "comp_conc",  design_device_direct_3d_spd("comp_conc",  db3d, mode="paper")),
        ("comp_rot_3d_spd",   "comp_rot",   design_device_direct_3d_spd("comp_rot",   db3d, mode="paper")),
    ]
    for label, dev_key, des in em_configs:
        dx, sp_, su_, sv_ = build_assembled_device_sdf(des["unit_w"], des["unit_h"], des["unit_th"], M_cell=M_cell_em)
        e_out_u, e_out_p, core_spd_list, core_rot_list = [], [], [], []
        for deg in angles_em:
            a = float(np.radians(deg))
            res = solve_stokes_mac_all_pressure(dx, sp_, su_, sv_, a)
            ref = bg_em_by_ang[float(deg)]
            XC, YC = np.meshgrid(res["xc"], res["yc"], indexing="ij")
            core, _, bg = device_region_masks(XC, YC, dev_key)
            # Evaluate E_out on interior background (exclude 2-unit perimeter margin) via unit-cell averaging
            bg_in = bg & (np.abs(XC) < 1.84) & (np.abs(YC) < 1.84)
            # Coarse-grain velocity to 50x50 unit-cell superficial averages so pore-scale shift doesn't pollute E_out!
            M = M_cell_em
            ux_u = res["uc"].reshape(N_UNITS, M, N_UNITS, M).mean(axis=(1, 3))
            uy_u = res["vc"].reshape(N_UNITS, M, N_UNITS, M).mean(axis=(1, 3))
            ux_r = ref["uc"].reshape(N_UNITS, M, N_UNITS, M).mean(axis=(1, 3))
            uy_r = ref["vc"].reshape(N_UNITS, M, N_UNITS, M).mean(axis=(1, 3))
            _, _, bg_u = device_region_masks(des["X"], des["Y"], dev_key)
            bg_u_in = bg_u & (np.abs(des["X"]) < 1.84) & (np.abs(des["Y"]) < 1.84)
            num = np.sum((ux_u[bg_u_in] - ux_r[bg_u_in]) ** 2 + (uy_u[bg_u_in] - uy_r[bg_u_in]) ** 2)
            den = np.sum(ux_r[bg_u_in] ** 2 + uy_r[bg_u_in] ** 2)
            e_out = float(np.sqrt(num / max(den, 1e-30)))

            bg_f = bg_in & res["fluid"] & ref["fluid"]
            p_rms = float(np.sqrt(np.mean((res["P"][bg_f] - ref["P"][bg_f]) ** 2)))

            # Core superficial velocity relative to background superficial speed
            v_bg = float(np.hypot(np.mean(ref["uc"][bg_in]), np.mean(ref["vc"][bg_in])))
            ux_c, uy_c = float(np.mean(res["uc"][core])), float(np.mean(res["vc"][core]))
            ca, sa = np.cos(a), np.sin(a)
            rot_deg = float(np.degrees(np.arctan2(ca * uy_c - sa * ux_c, ca * ux_c + sa * uy_c)))
            e_out_u.append(e_out)
            e_out_p.append(p_rms)
            core_spd_list.append(float(np.hypot(ux_c, uy_c) / max(v_bg, 1e-30)))
            core_rot_list.append(rot_deg)

        # Extend 0..157.5 to full 0..337.5 by exact linearity/inversion symmetry of Stokes flow
        full_ang = list(angles_em) + [float(d + 180.0) for d in angles_em]
        em_sweep[label] = {
            "angles_deg": full_ang,
            "E_out": e_out_u + e_out_u,
            "E_worst": float(np.max(e_out_u)),
            "E_mean": float(np.mean(e_out_u)),
            "ext_p_rms": e_out_p + e_out_p,
            "core_speed_ratio": core_spd_list + core_spd_list,
            "core_rot_deg": core_rot_list + core_rot_list,
        }
        print(
            f"  [8.10 EM Omni] {label:18s}: E_worst={np.max(e_out_u):.4f}, E_mean={np.mean(e_out_u):.4f}, "
            f"core_spd=[{np.min(core_spd_list):.3f}, {np.max(core_spd_list):.3f}], "
            f"core_rot=[{np.min(core_rot_list):+.1f}, {np.max(core_rot_list):+.1f}] deg",
            flush=True,
        )

    return {
        "continuum_24_angle": cont_sweep,
        "superposition_test": superposition_test,
        "em_16_angle": em_sweep,
    }
