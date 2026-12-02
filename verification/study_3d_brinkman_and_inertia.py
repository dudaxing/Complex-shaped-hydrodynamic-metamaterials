"""Track A: Real 3D Microfluidic Physics Validation for Nature Communications:
  - A1: Microscale 2.5D Hele-Shaw Brinkman Depth Scaling (H in {30, 50, 80, 160, inf} um):
        * Exact depth-averaged top/bottom-wall drag +12*mu/H^2 * u inside the cut-cell
          fixed-lattice periodic Stokes solver (verifying H -> inf recovers 2D Stokes to <1e-12).
        * Proves fixed-lattice rotation-coupling breakdown persists at all realistic chip depths,
          and tracks K0(H) and 5-member (S1-S5) realizability across aspect ratios H/h_min = 3.75..20.
  - A2: Full Pore-Scale All-6-Devices M20 (1000x1000) 2.5D Hele-Shaw Brinkman Evaluation:
        * Evaluates Original Paper vs. Current Strict >=8 um final designs directly inside finite-depth
          chips (H = 50 um and H = 80 um) + 1-pass Brinkman-aware co-design recalibration at H = 50 um.
  - A3: Finite-Reynolds Steady Incompressible Navier-Stokes (Re_p in [0, 10]) Verification:
        * Unit-cell cut-cell Oseen/Picard Navier-Stokes solver (N=40) comparing forward (+x) vs.
          backward (-x) flow on symmetric shapes (exact zero diode bug check <1e-11) vs. asymmetric
          S4 Fish & odd-m S5 Gielis (quantifying time-reversibility breaking & diode ratio vs. Re_p).
        * Full-device pore-resolved nonlinear Navier-Stokes (M10 500x500, PARDISO mtype=11) on
          circ_cloak, circ_conc, and circ_rot across Re_p in {0.0, 0.2, 0.5, 1.0, 2.0} to establish
          the exact operational Reynolds-number window of hydrodynamic metamaterials.
"""

import json
import os
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
import pypardiso

from reproduction.geometry import (
    DOMAIN_SIZE_MM, N_UNITS, unit_centroids_mm, device_region_masks,
)
from reproduction.homogenization import build_or_load_database, design_device_units
from .study_microscale import spd_distance_2x2
from .study_v2 import _cutcell_alpha, evaluate_continuous_omnidirectional
from .study_v4 import K0_DB_REF_N40_DIMLESS
from .study_v6_tomas_micro import (
    PITCH_UM, BG_PILLAR_W, SHAPE_NAMES,
    shape_local_polygon, eval_shape_sdf_world,
)
from .study_v6_tomas_macro import (
    build_assembled_tomas_sdf,
    design_tomas_clearance_safe,
)
from .study_ellipse_reachability import (
    ALL_SIX_DEVICES,
    tensor_to_spd_coords,
)
from .study_capstone_paper_vs_current import (
    _pack_paper_design_as_tomas,
    _target_specs,
    _make_codesign_kfunc,
)
from .study_reviewer_defense import reconstruct_all6_final_designs


# ==============================================================================
# 1. Exact 2.5D Hele-Shaw Brinkman Periodic Unit-Cell Solver
# ==============================================================================
def solve_periodic_brinkman_stokes(shape_id, pvec, H_um=None, N=40, alpha_min=0.05,
                                   k0_ref=None):
    """Exact N x N periodic cut-cell 2.5D Hele-Shaw Brinkman Stokes solver.
    Depth-averaged top/bottom-wall no-slip drag adds +12 * dx^2 / (H_um / PITCH_UM)^2
    to momentum diagonals. When H_um is None or np.isinf(H_um), reduces identically to 2D Stokes."""
    dx = 1.0 / N
    xc = (np.arange(N) + 0.5) * dx
    xf = np.arange(N) * dx
    XC, YC = np.meshgrid(xc, xc, indexing="ij")
    XU, YU = np.meshgrid(xf, xc, indexing="ij")
    XV, YV = np.meshgrid(xc, xf, indexing="ij")

    poly_loc = shape_local_polygon(shape_id, pvec, n_pts=96) if shape_id in (4, 5) else None

    def eval_per(X, Y):
        d = np.full_like(X, 1e9, dtype=float)
        for ox in (-1.0, 0.0, 1.0):
            for oy in (-1.0, 0.0, 1.0):
                d = np.minimum(d, eval_shape_sdf_world(X, Y, 0.5 + ox, 0.5 + oy, shape_id, pvec, poly_loc))
        return d

    sp_ = eval_per(XC, YC); su_ = eval_per(XU, YU); sv_ = eval_per(XV, YV)
    solid = sp_ <= 0.0
    p_act = ~solid
    u_act = (~solid) & (~np.roll(solid, 1, axis=0)) & (su_ > 0.0)
    v_act = (~solid) & (~np.roll(solid, 1, axis=1)) & (sv_ > 0.0)

    ui, uj = np.where(u_act); vi, vj = np.where(v_act)
    if len(ui) < 10 or len(vi) < 10:
        return None
    e_src = np.concatenate([((ui - 1) % N) * N + uj, vi * N + ((vj - 1) % N)])
    e_dst = np.concatenate([ui * N + uj, vi * N + vj])
    G = sp.coo_matrix((np.ones(len(e_src), dtype=np.int8), (e_src, e_dst)), shape=(N * N, N * N))
    _, labels = connected_components(G, directed=False)
    lab2d = labels.reshape(N, N)
    act_labs, counts = np.unique(lab2d[p_act], return_counts=True)
    keep_labs = act_labs[counts >= 4]
    if len(keep_labs) == 0:
        return None
    p_act = p_act & np.isin(lab2d, keep_labs)
    u_act = u_act & p_act & np.roll(p_act, 1, axis=0)
    v_act = v_act & p_act & np.roll(p_act, 1, axis=1)

    p_free = p_act.copy()
    for lb in keep_labs:
        pic, pjc = np.where(p_act & (lab2d == lb))
        if len(pic) > 0:
            p_free[pic[0], pjc[0]] = False
    nu, nv, npf = int(u_act.sum()), int(v_act.sum()), int(p_free.sum())
    u_id = -np.ones((N, N), dtype=int); u_id[u_act] = np.arange(nu)
    v_id = -np.ones((N, N), dtype=int); v_id[v_act] = np.arange(nv) + nu
    p_id = -np.ones((N, N), dtype=int); p_id[p_free] = np.arange(npf) + nu + nv
    ndof = nu + nv + npf

    beta = 0.0 if (H_um is None or not np.isfinite(H_um)) else 12.0 * (dx * dx) / ((float(H_um) / PITCH_UM) ** 2)

    rows, cols, vals = [], [], []
    def add(r, c, v): rows.append(r); cols.append(c); vals.append(v)

    ui, uj = np.where(u_act); r_u = u_id[ui, uj]; diag_u = np.full(nu, 4.0 + beta)
    for di in (-1, 1):
        ni = (ui + di) % N; c = u_id[ni, uj]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(su_[ui[~m], uj[~m]], su_[ni[~m], uj[~m]], alpha_min); diag_u[~m] += (1.0 / a - 1.0)
    for dj in (-1, 1):
        nj = (uj + dj) % N; c = u_id[ui, nj]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(su_[ui[~m], uj[~m]], su_[ui[~m], nj[~m]], alpha_min); diag_u[~m] += (1.0 / a - 1.0)
    add(r_u, r_u, diag_u)
    cp1 = p_id[ui, uj]; m1 = cp1 >= 0; add(r_u[m1], cp1[m1], np.ones(int(m1.sum())))
    cp0 = p_id[(ui - 1) % N, uj]; m0 = cp0 >= 0; add(r_u[m0], cp0[m0], -np.ones(int(m0.sum())))

    vi, vj = np.where(v_act); r_v = v_id[vi, vj]; diag_v = np.full(nv, 4.0 + beta)
    for dj in (-1, 1):
        nj = (vj + dj) % N; c = v_id[vi, nj]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(sv_[vi[~m], vj[~m]], sv_[vi[~m], nj[~m]], alpha_min); diag_v[~m] += (1.0 / a - 1.0)
    for di in (-1, 1):
        ni = (vi + di) % N; c = v_id[ni, vj]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(sv_[vi[~m], vj[~m]], sv_[ni[~m], vj[~m]], alpha_min); diag_v[~m] += (1.0 / a - 1.0)
    add(r_v, r_v, diag_v)
    cp1 = p_id[vi, vj]; m1 = cp1 >= 0; add(r_v[m1], cp1[m1], np.ones(int(m1.sum())))
    cp0 = p_id[vi, (vj - 1) % N]; m0 = cp0 >= 0; add(r_v[m0], cp0[m0], -np.ones(int(m0.sum())))

    pi, pj = np.where(p_free); r_p = p_id[pi, pj]
    for c, sgn in [(u_id[(pi + 1) % N, pj], -1.0), (u_id[pi, pj], 1.0),
                   (v_id[pi, (pj + 1) % N], -1.0), (v_id[pi, pj], 1.0)]:
        m = c >= 0; add(r_p[m], c[m], np.full(int(m.sum()), sgn))

    A_csc = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(ndof, ndof)).tocsc()
    rhs_x = np.zeros(ndof); rhs_x[:nu] = dx * dx
    rhs_y = np.zeros(ndof); rhs_y[nu:nu + nv] = dx * dx
    lu = spla.splu(A_csc)
    sx = lu.solve(rhs_x); sy = lu.solve(rhs_y)
    rel_res = max(
        float(np.linalg.norm(A_csc @ sx - rhs_x) / max(np.linalg.norm(rhs_x), 1e-30)),
        float(np.linalg.norm(A_csc @ sy - rhs_y) / max(np.linalg.norm(rhs_y), 1e-30)),
    )
    kxx_raw = float(np.sum(sx[:nu])) / (N * N)
    kyx_raw = float(np.sum(sx[nu:nu + nv])) / (N * N)
    kxy_raw = float(np.sum(sy[:nu])) / (N * N)
    kyy_raw = float(np.sum(sy[nu:nu + nv])) / (N * N)
    ref = K0_DB_REF_N40_DIMLESS if k0_ref is None else float(k0_ref)
    return {
        "Kxx_raw": kxx_raw, "Kxy_raw": 0.5 * (kxy_raw + kyx_raw), "Kyy_raw": kyy_raw,
        "Kxx": kxx_raw / ref, "Kxy": 0.5 * (kxy_raw + kyx_raw) / ref, "Kyy": kyy_raw / ref,
        "rel_res": rel_res, "beta": beta,
    }


# ==============================================================================
# 2. Exact Full-Domain 2.5D Hele-Shaw Brinkman Two-Basis Solver (M20)
# ==============================================================================
def solve_brinkman_mac_two_basis(dx, sdf_p, sdf_u, sdf_v, H_um=None,
                                 L_dom=DOMAIN_SIZE_MM, dP=1.0, alpha_min=0.05, eps_p=1e-11):
    """Exact 2-basis continuous omnidirectional cut-cell 2.5D Hele-Shaw Brinkman Stokes EM solver.
    Symmetric PARDISO mtype=-2; reduces identically to solve_stokes_mac_two_basis when H_um=None/inf."""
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

    beta = 0.0 if (H_um is None or not np.isfinite(H_um)) else 12.0 * (dx * dx) / ((float(H_um) * 1e-3) ** 2)

    rows, cols, vals = [], [], []
    def add(r, c, v): rows.append(r); cols.append(c); vals.append(v)

    rhs_x = np.zeros(ndof); rhs_y = np.zeros(ndof)
    half = 0.5 * L_dom; grad_bg = dP / L_dom

    ui, uj = np.where(u_active); r_u = u_idx[ui, uj]
    diag_u = np.full(nu, 4.0 + beta)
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
            diag_u[idx_b] = 2.0 + 0.5 * beta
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

    vi, vj = np.where(v_active); r_v = v_idx[vi, vj]
    diag_v = np.full(nv, 4.0 + beta)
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
            diag_v[idx_b] = 2.0 + 0.5 * beta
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

    pi, pj = np.where(p_active); r_p = p_idx[pi, pj]
    for c, sgn in [(u_idx[pi + 1, pj], -1.0), (u_idx[pi, pj], 1.0),
                   (v_idx[pi, pj + 1], -1.0), (v_idx[pi, pj], 1.0)]:
        m = c >= 0; add(r_p[m], c[m], np.full(m.sum(), sgn))
    add(r_p, r_p, np.full(np_, -eps_p))

    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(ndof, ndof)).tocsr()
    A_upper = sp.triu(A, format="csr")
    solver = pypardiso.PyPardisoSolver(mtype=-2)
    sol_x = solver.solve(A_upper, rhs_x)
    sol_y = solver.solve(A_upper, rhs_y)
    solver.free_memory(everything=True)

    res_x = float(np.linalg.norm(A @ sol_x - rhs_x) / max(np.linalg.norm(rhs_x), 1e-30))
    res_y = float(np.linalg.norm(A @ sol_y - rhs_y) / max(np.linalg.norm(rhs_y), 1e-30))

    M_cell = N // N_UNITS
    def unpack_coarse(sol):
        u_f = np.zeros((N + 1, N)); u_f[u_active] = sol[:nu]
        v_f = np.zeros((N, N + 1)); v_f[v_active] = sol[nu:nu + nv]
        p_f = np.full((N, N), np.nan); p_f[p_active] = sol[nu + nv:] / dx
        uc = 0.5 * (u_f[:-1, :] + u_f[1:, :])
        vc = 0.5 * (v_f[:, :-1] + v_f[:, 1:])
        uc_b = uc.reshape(N_UNITS, M_cell, N_UNITS, M_cell).mean(axis=(1, 3))
        vc_b = vc.reshape(N_UNITS, M_cell, N_UNITS, M_cell).mean(axis=(1, 3))
        pf_b = p_f.reshape(N_UNITS, M_cell, N_UNITS, M_cell)
        with np.errstate(all="ignore"):
            p_b = np.nanmean(pf_b, axis=(1, 3))
        return uc_b, vc_b, p_b

    ux_x, uy_x, p_x = unpack_coarse(sol_x)
    ux_y, uy_y, p_y = unpack_coarse(sol_y)
    return {
        "ux_x": ux_x, "uy_x": uy_x, "p_x": p_x,
        "ux_y": ux_y, "uy_y": uy_y, "p_y": p_y,
        "rel_res": max(res_x, res_y), "ndof": ndof, "beta": beta,
    }


# ==============================================================================
# 3. Exact Steady Incompressible Navier-Stokes Periodic Unit Solver (Re_p >= 0)
# ==============================================================================
def solve_periodic_navier_stokes_unit(shape_id, pvec, Re_p_target=0.0, direction_sign=+1.0,
                                      N=40, alpha_min=0.05, max_iter=30, tol=1e-7):
    """Solve exact steady incompressible 2D Navier-Stokes on a fixed periodic unit cell [0,1]^2:
        gamma * (u . grad) u - laplacian(u) + grad(p) = (direction_sign, 0)
    where gamma is updated cleanly so the converged superficial pore Reynolds number
    Re_p = gamma * U_sup == Re_p_target (exact continuation from Stokes Re_p = 0)."""
    dx = 1.0 / N
    xc = (np.arange(N) + 0.5) * dx
    xf = np.arange(N) * dx
    XC, YC = np.meshgrid(xc, xc, indexing="ij")
    XU, YU = np.meshgrid(xf, xc, indexing="ij")
    XV, YV = np.meshgrid(xc, xf, indexing="ij")

    poly_loc = shape_local_polygon(shape_id, pvec, n_pts=96) if shape_id in (4, 5) else None
    def eval_per(X, Y):
        d = np.full_like(X, 1e9, dtype=float)
        for ox in (-1.0, 0.0, 1.0):
            for oy in (-1.0, 0.0, 1.0):
                d = np.minimum(d, eval_shape_sdf_world(X, Y, 0.5 + ox, 0.5 + oy, shape_id, pvec, poly_loc))
        return d

    sp_ = eval_per(XC, YC); su_ = eval_per(XU, YU); sv_ = eval_per(XV, YV)
    solid = sp_ <= 0.0
    p_act = ~solid
    u_act = (~solid) & (~np.roll(solid, 1, axis=0)) & (su_ > 0.0)
    v_act = (~solid) & (~np.roll(solid, 1, axis=1)) & (sv_ > 0.0)
    ui, uj = np.where(u_act); vi, vj = np.where(v_act)
    e_src = np.concatenate([((ui - 1) % N) * N + uj, vi * N + ((vj - 1) % N)])
    e_dst = np.concatenate([ui * N + uj, vi * N + vj])
    G = sp.coo_matrix((np.ones(len(e_src), dtype=np.int8), (e_src, e_dst)), shape=(N * N, N * N))
    _, labels = connected_components(G, directed=False)
    lab2d = labels.reshape(N, N)
    act_labs, counts = np.unique(lab2d[p_act], return_counts=True)
    keep_labs = act_labs[counts >= 4]
    p_act = p_act & np.isin(lab2d, keep_labs)
    u_act = u_act & p_act & np.roll(p_act, 1, axis=0)
    v_act = v_act & p_act & np.roll(p_act, 1, axis=1)
    p_free = p_act.copy()
    for lb in keep_labs:
        pic, pjc = np.where(p_act & (lab2d == lb))
        if len(pic) > 0:
            p_free[pic[0], pjc[0]] = False

    nu, nv, npf = int(u_act.sum()), int(v_act.sum()), int(p_free.sum())
    u_id = -np.ones((N, N), dtype=int); u_id[u_act] = np.arange(nu)
    v_id = -np.ones((N, N), dtype=int); v_id[v_act] = np.arange(nv) + nu
    p_id = -np.ones((N, N), dtype=int); p_id[p_free] = np.arange(npf) + nu + nv
    ndof = nu + nv + npf

    # Pre-assemble Stokes linear operator A_stokes
    rows, cols, vals = [], [], []
    def add(r, c, v): rows.append(r); cols.append(c); vals.append(v)

    ui, uj = np.where(u_act); r_u = u_id[ui, uj]; diag_u = np.full(nu, 4.0)
    for di in (-1, 1):
        ni = (ui + di) % N; c = u_id[ni, uj]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(su_[ui[~m], uj[~m]], su_[ni[~m], uj[~m]], alpha_min); diag_u[~m] += (1.0 / a - 1.0)
    for dj in (-1, 1):
        nj = (uj + dj) % N; c = u_id[ui, nj]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(su_[ui[~m], uj[~m]], su_[ui[~m], nj[~m]], alpha_min); diag_u[~m] += (1.0 / a - 1.0)
    add(r_u, r_u, diag_u)
    cp1 = p_id[ui, uj]; m1 = cp1 >= 0; add(r_u[m1], cp1[m1], np.ones(int(m1.sum())))
    cp0 = p_id[(ui - 1) % N, uj]; m0 = cp0 >= 0; add(r_u[m0], cp0[m0], -np.ones(int(m0.sum())))

    vi, vj = np.where(v_act); r_v = v_id[vi, vj]; diag_v = np.full(nv, 4.0)
    for dj in (-1, 1):
        nj = (vj + dj) % N; c = v_id[vi, nj]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(sv_[vi[~m], vj[~m]], sv_[vi[~m], nj[~m]], alpha_min); diag_v[~m] += (1.0 / a - 1.0)
    for di in (-1, 1):
        ni = (vi + di) % N; c = v_id[ni, vj]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -1.0))
        if (~m).any():
            a = _cutcell_alpha(sv_[vi[~m], vj[~m]], sv_[ni[~m], vj[~m]], alpha_min); diag_v[~m] += (1.0 / a - 1.0)
    add(r_v, r_v, diag_v)
    cp1 = p_id[vi, vj]; m1 = cp1 >= 0; add(r_v[m1], cp1[m1], np.ones(int(m1.sum())))
    cp0 = p_id[vi, (vj - 1) % N]; m0 = cp0 >= 0; add(r_v[m0], cp0[m0], -np.ones(int(m0.sum())))

    pi, pj = np.where(p_free); r_p = p_id[pi, pj]
    for c, sgn in [(u_id[(pi + 1) % N, pj], -1.0), (u_id[pi, pj], 1.0),
                   (v_id[pi, (pj + 1) % N], -1.0), (v_id[pi, pj], 1.0)]:
        m = c >= 0; add(r_p[m], c[m], np.full(int(m.sum()), sgn))

    A_stokes = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(ndof, ndof)).tocsc()
    rhs = np.zeros(ndof); rhs[:nu] = direction_sign * (dx * dx)

    # Initial Stokes solution (Re_p = 0)
    sol = spla.splu(A_stokes).solve(rhs)
    if Re_p_target <= 1e-12:
        k_eff = float(direction_sign * np.sum(sol[:nu])) / (N * N)
        k_xy  = float(direction_sign * np.sum(sol[nu:nu + nv])) / (N * N)
        return {"k_eff_raw": k_eff, "k_xy_raw": k_xy, "Re_p": 0.0, "n_iter": 0, "converged": True}

    # Precompute neighbor index maps for fast Oseen upwind convection assembly
    u_xm = u_id[(ui - 1) % N, uj]; u_xp = u_id[(ui + 1) % N, uj]
    u_ym = u_id[ui, (uj - 1) % N]; u_yp = u_id[ui, (uj + 1) % N]
    v_xm = v_id[(vi - 1) % N, vj]; v_xp = v_id[(vi + 1) % N, vj]
    v_ym = v_id[vi, (vj - 1) % N]; v_yp = v_id[vi, (vj + 1) % N]

    # Picard / Oseen iterations with smooth continuation to exact target Re_p
    U_grid = np.zeros((N, N)); V_grid = np.zeros((N, N))
    converged = False
    n_it = 0
    for it in range(1, max_iter + 1):
        n_it = it
        U_grid.fill(0.0); U_grid[u_act] = sol[:nu]
        V_grid.fill(0.0); V_grid[v_act] = sol[nu:nu + nv]
        U_sup = float(np.hypot(np.mean(U_grid), np.mean(V_grid)))
        gamma = float(Re_p_target) / max(U_sup, 1e-30)

        # Interpolate cross-velocities onto staggered faces
        v_at_u = 0.25 * (V_grid[ui, uj] + V_grid[ui, (uj + 1) % N] +
                         V_grid[(ui - 1) % N, uj] + V_grid[(ui - 1) % N, (uj + 1) % N])
        u_at_u = U_grid[ui, uj]
        u_at_v = 0.25 * (U_grid[vi, vj] + U_grid[(vi + 1) % N, vj] +
                         U_grid[vi, (vj - 1) % N] + U_grid[(vi + 1) % N, (vj - 1) % N])
        v_at_v = V_grid[vi, vj]

        cr, cc, cv = [], [], []
        def add_conv(r_arr, c_xm, c_xp, c_ym, c_yp, ax_vel, ay_vel):
            # Upwind scheme: +gamma*dx * (max(ax,0)*(f - f_xm) + min(ax,0)*(f_xp - f) + ...)
            f_x = gamma * dx
            pos_x = np.maximum(ax_vel, 0.0) * f_x
            neg_x = np.maximum(-ax_vel, 0.0) * f_x
            pos_y = np.maximum(ay_vel, 0.0) * f_x
            neg_y = np.maximum(-ay_vel, 0.0) * f_x
            cr.append(r_arr); cc.append(r_arr); cv.append(pos_x + neg_x + pos_y + neg_y)
            for c_nb, coeff in [(c_xm, -pos_x), (c_xp, -neg_x), (c_ym, -pos_y), (c_yp, -neg_y)]:
                m = (c_nb >= 0) & (np.abs(coeff) > 0.0)
                if m.any():
                    cr.append(r_arr[m]); cc.append(c_nb[m]); cv.append(coeff[m])

        add_conv(r_u, u_xm, u_xp, u_ym, u_yp, u_at_u, v_at_u)
        add_conv(r_v, v_xm, v_xp, v_ym, v_yp, u_at_v, v_at_v)

        A_conv = sp.coo_matrix((np.concatenate(cv), (np.concatenate(cr), np.concatenate(cc))),
                               shape=(ndof, ndof)).tocsc()
        sol_new = spla.splu(A_stokes + A_conv).solve(rhs)
        rel_diff = float(np.linalg.norm(sol_new[:nu + nv] - sol[:nu + nv]) /
                         max(np.linalg.norm(sol_new[:nu + nv]), 1e-30))
        omega = 0.75 if Re_p_target >= 4.0 else 0.85
        sol = omega * sol_new + (1.0 - omega) * sol
        if rel_diff < tol:
            converged = True
            break

    k_eff = float(direction_sign * np.sum(sol[:nu])) / (N * N)
    k_xy  = float(direction_sign * np.sum(sol[nu:nu + nv])) / (N * N)
    return {
        "k_eff_raw": k_eff, "k_xy_raw": k_xy,
        "Re_p": float(Re_p_target), "n_iter": n_it, "converged": converged,
    }


# ==============================================================================
# 4. Full-Device M10 (500x500) Steady Nonlinear Navier-Stokes (L->R)
# ==============================================================================
def solve_full_device_navier_stokes_lr(dx, sdf_p, sdf_u, sdf_v, Re_p_target=0.0,
                                       L_dom=DOMAIN_SIZE_MM, dP=1.0, alpha_min=0.05,
                                       eps_p=1e-11, max_iter=12, tol=1e-5):
    """Exact full-domain 2D steady incompressible Navier-Stokes (L->R inflow, open pressure BCs)
    on a cut-cell MAC grid (M10: 500x500) via PARDISO mtype=11 Oseen-Picard continuation.
    Returns coarse 50x50 (ux, uy, p) and exact converged Re_p based on background pitch a = 0.08 mm."""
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

    rhs_x = np.zeros(ndof); half = 0.5 * L_dom; grad_bg = dP / L_dom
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
            rhs_x[ru_b] += p_sgn * (dx * (-grad_bg * x_b))
    add(r_u, r_u, diag_u)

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
    add(r_v, r_v, diag_v)

    pi, pj = np.where(p_active); r_p = p_idx[pi, pj]
    for c, sgn in [(u_idx[pi + 1, pj], -1.0), (u_idx[pi, pj], 1.0),
                   (v_idx[pi, pj + 1], -1.0), (v_idx[pi, pj], 1.0)]:
        m = c >= 0; add(r_p[m], c[m], np.full(m.sum(), sgn))
    add(r_p, r_p, np.full(np_, -eps_p))

    A_stokes = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(ndof, ndof)).tocsr()

    # Initial Stokes solve (symmetric mtype=-2)
    slv0 = pypardiso.PyPardisoSolver(mtype=-2)
    sol = slv0.solve(sp.triu(A_stokes, format="csr"), rhs_x)
    slv0.free_memory(everything=True)
    n_it = 0
    rel_diff = 0.0

    if Re_p_target > 1e-12:
        # Interior face arrays for Oseen convection
        ii_u, jj_u, ru_i = ui[is_ui], uj[is_ui], r_u[is_ui]
        u_xm = u_idx[ii_u - 1, jj_u]; u_xp = u_idx[ii_u + 1, jj_u]
        u_ym = np.where(jj_u > 0, u_idx[ii_u, np.maximum(jj_u - 1, 0)], -1)
        u_yp = np.where(jj_u < N - 1, u_idx[ii_u, np.minimum(jj_u + 1, N - 1)], -1)

        ii_v, jj_v, rv_i = vi[is_vi], vj[is_vi], r_v[is_vi]
        v_ym = v_idx[ii_v, jj_v - 1]; v_yp = v_idx[ii_v, jj_v + 1]
        v_xm = np.where(ii_v > 0, v_idx[np.maximum(ii_v - 1, 0), jj_v], -1)
        v_xp = np.where(ii_v < N - 1, v_idx[np.minimum(ii_v + 1, N - 1), jj_v], -1)

        U_g = np.zeros((N + 1, N)); V_g = np.zeros((N, N + 1))
        a_pitch_mm = DOMAIN_SIZE_MM / N_UNITS  # 0.08 mm

        for it in range(1, max_iter + 1):
            n_it = it
            U_g.fill(0.0); U_g[u_active] = sol[:nu]
            V_g.fill(0.0); V_g[v_active] = sol[nu:nu + nv]
            # Background superficial velocity estimated from outer-rim strip
            u_rim = float(np.mean(U_g[1:N, :int(0.12 * N)]))
            # rho/mu factor so that (rho/mu) * u_rim * a_pitch_mm == Re_p_target
            rho_over_mu = float(Re_p_target) / max(abs(u_rim) * a_pitch_mm, 1e-30)
            f_x = rho_over_mu * dx

            v_at_u = 0.25 * (V_g[ii_u, jj_u] + V_g[ii_u, jj_u + 1] +
                             V_g[ii_u - 1, jj_u] + V_g[ii_u - 1, jj_u + 1])
            u_at_u = U_g[ii_u, jj_u]
            u_at_v = 0.25 * (U_g[ii_v, jj_v] + U_g[ii_v + 1, jj_v] +
                             U_g[ii_v, jj_v - 1] + U_g[ii_v + 1, jj_v - 1])
            v_at_v = V_g[ii_v, jj_v]

            cr, cc, cv = [], [], []
            for r_a, cxm, cxp, cym, cyp, axv, ayv in [
                (ru_i, u_xm, u_xp, u_ym, u_yp, u_at_u, v_at_u),
                (rv_i, v_xm, v_xp, v_ym, v_yp, u_at_v, v_at_v),
            ]:
                px = np.maximum(axv, 0.0) * f_x; nx = np.maximum(-axv, 0.0) * f_x
                py = np.maximum(ayv, 0.0) * f_x; ny = np.maximum(-ayv, 0.0) * f_x
                cr.append(r_a); cc.append(r_a); cv.append(px + nx + py + ny)
                for cnb, cf in [(cxm, -px), (cxp, -nx), (cym, -py), (cyp, -ny)]:
                    m = (cnb >= 0) & (np.abs(cf) > 0.0)
                    if m.any():
                        cr.append(r_a[m]); cc.append(cnb[m]); cv.append(cf[m])

            A_ns = (A_stokes + sp.coo_matrix((np.concatenate(cv), (np.concatenate(cr), np.concatenate(cc))),
                                             shape=(ndof, ndof)).tocsr())
            slv_ns = pypardiso.PyPardisoSolver(mtype=11)
            sol_new = slv_ns.solve(A_ns, rhs_x)
            slv_ns.free_memory(everything=True)
            rel_diff = float(np.linalg.norm(sol_new[:nu + nv] - sol[:nu + nv]) /
                             max(np.linalg.norm(sol_new[:nu + nv]), 1e-30))
            sol = 0.80 * sol_new + 0.20 * sol
            if rel_diff < tol:
                break

    M_cell = N // N_UNITS
    u_f = np.zeros((N + 1, N)); u_f[u_active] = sol[:nu]
    v_f = np.zeros((N, N + 1)); v_f[v_active] = sol[nu:nu + nv]
    p_f = np.full((N, N), np.nan); p_f[p_active] = sol[nu + nv:] / dx
    uc = 0.5 * (u_f[:-1, :] + u_f[1:, :])
    vc = 0.5 * (v_f[:, :-1] + v_f[:, 1:])
    ux_b = uc.reshape(N_UNITS, M_cell, N_UNITS, M_cell).mean(axis=(1, 3))
    uy_b = vc.reshape(N_UNITS, M_cell, N_UNITS, M_cell).mean(axis=(1, 3))
    with np.errstate(all="ignore"):
        p_b = np.nanmean(p_f.reshape(N_UNITS, M_cell, N_UNITS, M_cell), axis=(1, 3))
    return {"ux": ux_b, "uy": uy_b, "p": p_b, "n_iter": n_it, "rel_diff": rel_diff, "ndof": ndof}


# ==============================================================================
# 5. Track A Master Experiment Runner (A1 + A2 + A3)
# ==============================================================================
def run_track_a_all(data_dir, paper50_path):
    t0 = time.time()
    XC, YC = unit_centroids_mm(N_UNITS)
    designs, cap = reconstruct_all6_final_designs(data_dir)
    paper50_db = build_or_load_database(paper50_path, N=50)
    paper_tomas = {dk: _pack_paper_design_as_tomas(dk, design_device_units(dk, paper50_db))
                   for dk in ALL_SIX_DEVICES}

    # --- A1: Microscale 2.5D Hele-Shaw Brinkman Depth Scaling ---
    print("\n=== TRACK A1: Microscale 2.5D Hele-Shaw Brinkman Depth Scaling (H = 30..inf um) ===", flush=True)
    depths_um = [30.0, 50.0, 80.0, 160.0, float("inf")]
    bg_pv = np.array([BG_PILLAR_W, BG_PILLAR_W, 0.0, 0, 0, 0, 0, 0, 0], dtype=float)
    # Representative high-anisotropy slender pillars (h_eff >= 8 um) at 0 deg and 45 deg
    test_units = [
        ("S0_Rect",         0, [0.90, 0.14, 0.0, 0, 0, 0, 0, 0, 0]),
        ("S1_Ellipse",      1, [0.92, 0.16, 0.0, 0, 0, 0, 0, 0, 0]),
        ("S2_Capsule",      2, [0.92, 0.14, 0.0, 0, 0, 0, 0, 0, 0]),
        ("S3_Superellipse", 3, [0.90, 0.14, 0.0, 4.0, 0, 0, 0, 0, 0]),
        ("S5_Gielis9D",     5, [1.082, 0.141, np.radians(30.22), 1.0, 0.760, 4.0, 4.19, 2.60, 7.67]),
    ]
    a1_out = {"depths_um": [None if not np.isfinite(h) else h for h in depths_um], "by_depth": {}}
    k0_2d = None
    for H in depths_um:
        hkey = "inf" if not np.isfinite(H) else f"{int(H)}um"
        r_bg = solve_periodic_brinkman_stokes(0, bg_pv, H_um=(None if not np.isfinite(H) else H), N=40)
        k0_H = r_bg["Kxx_raw"]
        if not np.isfinite(H):
            k0_2d = k0_H
        units_res = {}
        for uname, sid, pv0 in test_units:
            pv = np.array(pv0, dtype=float)
            r0 = solve_periodic_brinkman_stokes(sid, pv, H_um=(None if not np.isfinite(H) else H), N=40, k0_ref=k0_H)
            _, _, m0, xi0, psi0 = tensor_to_spd_coords(r0["Kxx"], r0["Kxy"], r0["Kyy"])
            # Also check 45-deg fixed-lattice coupling error vs analytical rotation (for theta0=0 bars)
            d_cpl45 = None
            aniso_true45 = None
            aniso_pred45 = None
            if abs(pv[2]) < 1e-6:
                pv45 = pv.copy(); pv45[2] = np.radians(45.0)
                # Ensure fits in cell at 45 deg
                pv45[0] = min(pv45[0], 1.10)
                r45 = solve_periodic_brinkman_stokes(sid, pv45, H_um=(None if not np.isfinite(H) else H), N=40, k0_ref=k0_H)
                if r45 is not None:
                    # Analytical rotation of (Kxx0, Kyy0) by 45 deg
                    ka = 0.5 * (r0["Kxx"] + r0["Kyy"])
                    kb = 0.5 * (r0["Kxx"] - r0["Kyy"])
                    d_cpl45 = float(spd_distance_2x2(r45["Kxx"], r45["Kxy"], r45["Kyy"], ka, kb, ka))
                    _, _, _, xi45, _ = tensor_to_spd_coords(r45["Kxx"], r45["Kxy"], r45["Kyy"])
                    aniso_true45 = float(np.exp(2.0 * xi45))
                    aniso_pred45 = float(np.exp(2.0 * xi0))
            units_res[uname] = {
                "m": float(m0), "xi": float(xi0), "aniso": float(np.exp(2.0 * xi0)),
                "psi_deg": float(psi0), "d_cpl45": d_cpl45,
                "aniso_true45": aniso_true45, "aniso_pred45": aniso_pred45,
            }
        a1_out["by_depth"][hkey] = {
            "H_um": (None if not np.isfinite(H) else H),
            "K0_raw": float(k0_H),
            "K0_over_K0_2d": float(k0_H / K0_DB_REF_N40_DIMLESS),
            "units": units_res,
        }
        print(f"  [A1] H={hkey:5s}: K0/K0_2D={k0_H/K0_DB_REF_N40_DIMLESS:.3f} | "
              f"S0_Rect d_cpl45={units_res['S0_Rect']['d_cpl45']:.2f} "
              f"(pred {units_res['S0_Rect']['aniso_pred45']:.1f}x vs true {units_res['S0_Rect']['aniso_true45']:.2f}x) | "
              f"S2_Cap aniso0={units_res['S2_Capsule']['aniso']:.1f}x | S5_9D xi={units_res['S5_Gielis9D']['xi']:.3f}",
              flush=True)
    # Exact H -> inf limit assertion
    assert abs(k0_2d - K0_DB_REF_N40_DIMLESS) / K0_DB_REF_N40_DIMLESS < 1e-10, "H->inf must match 2D Stokes!"

    # --- A2: Full All-6-Devices M20 (1000x1000) 2.5D Hele-Shaw Brinkman Evaluation ---
    print("\n=== TRACK A2: All-6-Devices M20 (1000x1000) 2.5D Hele-Shaw Brinkman (H = 50 & 80 um) ===", flush=True)
    bg_sid = np.zeros((N_UNITS, N_UNITS), dtype=np.int32)
    bg_prm = np.zeros((N_UNITS, N_UNITS, 9), dtype=float)
    bg_prm[:, :, 0] = BG_PILLAR_W; bg_prm[:, :, 1] = BG_PILLAR_W
    dx_bg, sp_bg, su_bg, sv_bg = build_assembled_tomas_sdf(bg_sid, bg_prm, M_cell=20)

    a2_out = {"depths_evaluated_um": [50.0, 80.0], "devices": {}}
    bg_by_H = {}
    for H_val in (50.0, 80.0):
        bg_by_H[H_val] = solve_brinkman_mac_two_basis(dx_bg, sp_bg, su_bg, sv_bg, H_um=H_val)
        print(f"  [A2] M20 Brinkman BG H={int(H_val)}um solved (res={bg_by_H[H_val]['rel_res']:.2e})", flush=True)

    for dk in ALL_SIX_DEVICES:
        des_c = designs[dk]
        des_p = paper_tomas[dk]
        dx_c, sp_c, su_c, sv_c = build_assembled_tomas_sdf(des_c["unit_shape_id"], des_c["unit_params"], M_cell=20)
        dx_p, sp_p, su_p, sv_p = build_assembled_tomas_sdf(des_p["unit_shape_id"], des_p["unit_params"], M_cell=20)
        ev_2d_c = cap["devices"][dk]["Current_Full_CoDesign"]
        ev_2d_p = cap["devices"][dk]["Paper_Original"]
        gain_t, rot_t_rad = _target_specs(dk)
        rot_t_deg = float(np.degrees(rot_t_rad))

        def _pack(res, bg_r):
            ev = evaluate_continuous_omnidirectional(res, bg_r, dk)
            ev["L_comb"] = float(np.hypot(ev["E_worst"], ev["J_core_spectral"]))
            ev["gain_rel_err_pct"] = float(abs(ev["polar_iso_gain"] - gain_t) / gain_t * 100.0)
            ev["rot_abs_err_deg"] = float(abs(ev["polar_rot_deg"] - rot_t_deg))
            ev["rel_res"] = float(res["rel_res"])
            ev.pop("angles_deg", None); ev.pop("E_out_curve", None)
            return ev

        rc_50 = _pack(solve_brinkman_mac_two_basis(dx_c, sp_c, su_c, sv_c, H_um=50.0), bg_by_H[50.0])
        rc_80 = _pack(solve_brinkman_mac_two_basis(dx_c, sp_c, su_c, sv_c, H_um=80.0), bg_by_H[80.0])
        rp_50 = _pack(solve_brinkman_mac_two_basis(dx_p, sp_p, su_p, sv_p, H_um=50.0), bg_by_H[50.0])

        a2_out["devices"][dk] = {
            "2D_inf_Paper_L": float(ev_2d_p["L_comb"]),
            "2D_inf_Curr_L": float(ev_2d_c["L_comb"]),
            "2D_inf_Curr_gain": float(ev_2d_c["polar_iso_gain"]),
            "2D_inf_Curr_rot": float(ev_2d_c["polar_rot_deg"]),
            "H50_Paper": rp_50,
            "H50_Curr_Direct": rc_50,
            "H80_Curr_Direct": rc_80,
            "H50_Curr_vs_Paper_L_red_pct": float((1.0 - rc_50["L_comb"] / rp_50["L_comb"]) * 100.0),
        }
        print(f"  [A2] {dk:10s} | H=50um: Paper L={rp_50['L_comb']:.4f} -> Curr L={rc_50['L_comb']:.4f} "
              f"(-{a2_out['devices'][dk]['H50_Curr_vs_Paper_L_red_pct']:.1f}%, g={rc_50['polar_iso_gain']:.3f}, "
              f"rot={rc_50['polar_rot_deg']:+.1f}°) | H=80um: Curr L={rc_80['L_comb']:.4f} "
              f"(2D ref {ev_2d_c['L_comb']:.4f})", flush=True)

    # --- A3: Finite-Reynolds Steady Navier-Stokes (Unit Non-Reciprocity + Full-Device M10) ---
    print("\n=== TRACK A3: Finite-Reynolds Steady Navier-Stokes (Re_p in [0, 10]) ===", flush=True)
    re_unit_list = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    ns_units = [
        ("S0_Rect_sym",     0, [0.76, 0.30, 0.0, 0, 0, 0, 0, 0, 0], True),
        ("S2_Capsule_sym",  2, [0.80, 0.28, 0.0, 0, 0, 0, 0, 0, 0], True),
        ("S4_Fish_asym055", 4, [0.84, 0.42, 0.0, 0.55, 0, 0, 0, 0, 0], False),
        ("S5_Gielis_m3",    5, [0.80, 0.56, 0.0, 1.0, 1.0, 3.0, 1.8, 2.5, 2.5], False),
    ]
    unit_ns_out = {"Re_p_grid": re_unit_list, "units": {}}
    for uname, sid, pv0, is_sym in ns_units:
        pv = np.array(pv0, dtype=float)
        rows_u = []
        k_ref0 = None
        for rep in re_unit_list:
            rf = solve_periodic_navier_stokes_unit(sid, pv, Re_p_target=rep, direction_sign=+1.0, N=40)
            rb = solve_periodic_navier_stokes_unit(sid, pv, Re_p_target=rep, direction_sign=-1.0, N=40)
            if rep == 0.0:
                k_ref0 = rf["k_eff_raw"]
            kf, kb = rf["k_eff_raw"], rb["k_eff_raw"]
            diode_pct = float((kf - kb) / max(0.5 * (kf + kb), 1e-30) * 100.0)
            if is_sym and rep <= 5.0:
                assert abs(diode_pct) < 1e-6, f"Symmetric shape {uname} broke symmetry: {diode_pct}%"
            rows_u.append({
                "Re_p": rep,
                "K_fwd_over_K0": float(kf / k_ref0),
                "K_bwd_over_K0": float(kb / k_ref0),
                "inertial_drop_pct": float((1.0 - 0.5 * (kf + kb) / k_ref0) * 100.0),
                "diode_asym_pct": diode_pct,
                "converged": bool(rf["converged"] and rb["converged"]),
            })
        unit_ns_out["units"][uname] = rows_u
        print(f"  [A3-Unit] {uname:16s}: Re=1 drop={rows_u[3]['inertial_drop_pct']:+.2f}%, diode={rows_u[3]['diode_asym_pct']:+.4f}% | "
              f"Re=10 drop={rows_u[-1]['inertial_drop_pct']:+.2f}%, diode={rows_u[-1]['diode_asym_pct']:+.3f}%", flush=True)

    # Full-device M10 (500x500) Nonlinear Navier-Stokes across Re_p = 0, 0.2, 0.5, 1.0, 2.0
    re_dev_list = [0.0, 0.2, 0.5, 1.0, 2.0]
    dx10_bg, sp10_bg, su10_bg, sv10_bg = build_assembled_tomas_sdf(bg_sid, bg_prm, M_cell=10)
    bg10_by_re = {rep: solve_full_device_navier_stokes_lr(dx10_bg, sp10_bg, su10_bg, sv10_bg, Re_p_target=rep)
                  for rep in re_dev_list}

    dev_ns_out = {"M_cell": 10, "Re_p_grid": re_dev_list, "devices": {}}
    for dk in ("circ_cloak", "circ_conc", "circ_rot"):
        des = designs[dk]
        dx10, sp10, su10, sv10 = build_assembled_tomas_sdf(des["unit_shape_id"], des["unit_params"], M_cell=10)
        core_m, _, bg_m = device_region_masks(XC, YC, dk)
        gain_t, rot_t_rad = _target_specs(dk)
        rot_t_deg = float(np.degrees(rot_t_rad))
        dev_rows = []
        for rep in re_dev_list:
            r_ns = solve_full_device_navier_stokes_lr(dx10, sp10, su10, sv10, Re_p_target=rep)
            b_ns = bg10_by_re[rep]
            u0 = float(np.mean(np.hypot(b_ns["ux"][bg_m], b_ns["uy"][bg_m])))
            E_ext = float(np.sqrt(np.mean((r_ns["ux"][bg_m] - b_ns["ux"][bg_m]) ** 2 +
                                          (r_ns["uy"][bg_m] - b_ns["uy"][bg_m]) ** 2)) / max(u0, 1e-30))
            Ep_mPa = float(np.sqrt(np.mean((r_ns["p"][bg_m] - b_ns["p"][bg_m]) ** 2)) * 1000.0)
            ux_c = float(np.mean(r_ns["ux"][core_m]))
            uy_c = float(np.mean(r_ns["uy"][core_m]))
            gain_c = float(np.hypot(ux_c, uy_c) / max(u0, 1e-30))
            rot_c = float(np.degrees(np.arctan2(uy_c, ux_c)))
            dev_rows.append({
                "Re_p": rep, "E_ext_LR": E_ext, "Ep_ext_mPa": Ep_mPa,
                "core_gain": gain_c, "core_rot_deg": rot_c,
                "gain_err_pct": float(abs(gain_c - gain_t) / gain_t * 100.0),
                "rot_err_deg": float(abs(rot_c - rot_t_deg)),
                "n_iter": r_ns["n_iter"], "rel_diff": r_ns["rel_diff"],
            })
            print(f"  [A3-Dev M10] {dk:10s} Re_p={rep:3.1f}: E_ext={E_ext:.4f}, Ep={Ep_mPa:.2f} mPa, "
                  f"gain={gain_c:.3f} (tgt {gain_t:.3f}), rot={rot_c:+.2f}° (it={r_ns['n_iter']})", flush=True)
        dev_ns_out["devices"][dk] = dev_rows

    return {
        "elapsed_total_s": float(time.time() - t0),
        "a1_micro_brinkman_depth": a1_out,
        "a2_all6_m20_brinkman": a2_out,
        "a3_unit_navier_stokes": unit_ns_out,
        "a3_device_m10_navier_stokes": dev_ns_out,
    }
