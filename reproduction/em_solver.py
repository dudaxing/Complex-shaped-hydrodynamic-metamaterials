"""Full-domain 2D incompressible Stokes (creeping flow) Effective Medium (EM) solver
for 50 x 50 assembled micropillar metamaterial devices and periodic functional unit arrays
(Figs. 4, 5, 7).

Solves steady 2D Stokes flow:
    -mu * laplacian(u) + grad(P) = 0,    div(u) = 0
in the fluid pore space of the 4 mm x 4 mm domain containing 50 x 50 rotated rectangular
micropillars, with:
  - Constant pressure boundaries (P_max = 1 Pa at inlet, P_min = 0 Pa at outlet)
  - No-slip boundary conditions on the remaining two domain walls and on all micropillars.

Discretization:
  - Uniform N x N staggered MAC grid (N = 50 * M_cell, e.g. M_cell = 20 -> 1000 x 1000).
  - Exact analytical signed-distance function (SDF) Shortley-Weller cut-cell wall distances
    on rotated rectangular micropillars to eliminate Cartesian staircasing bias.
  - O(1) nondimensional scaling + exact symmetric saddle-point assembly solved directly via
    Intel MKL PARDISO (symmetric indefinite mtype = -2, Bunch-Kaufman pivoting).
"""

import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

from .geometry import (
    DOMAIN_SIZE_MM, N_UNITS, MU_WATER, DP_APPLIED, device_region_masks,
)


def rect_sdf(X, Y, cx, cy, w, h, theta):
    """Exact signed distance to a rectangle centered at (cx, cy) of size (w, h)
    rotated CCW by theta. Negative inside solid, positive in fluid."""
    dx = X - cx
    dy = Y - cy
    c = np.cos(theta)
    s = np.sin(theta)
    lx =  c * dx + s * dy
    ly = -s * dx + c * dy
    qx = np.abs(lx) - 0.5 * w
    qy = np.abs(ly) - 0.5 * h
    return np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0)


def build_assembled_device_sdf(unit_w, unit_h, unit_th, M_cell=20, L_dom=DOMAIN_SIZE_MM):
    """Evaluate exact SDF on cell centers (p), u-faces, and v-faces for an assembled
    n_units x n_units array of rotated rectangular micropillars on [0, L_dom]^2.
    Each grid point checks its own unit cell and all 8 neighbors so rotated corners
    near cell boundaries are handled seamlessly.
    """
    n_units = unit_w.shape[0]
    N = n_units * M_cell
    dx = L_dom / N
    pitch = L_dom / n_units

    def eval_pts(X, Y):
        ix = np.clip((X / pitch).astype(int), 0, n_units - 1)
        iy = np.clip((Y / pitch).astype(int), 0, n_units - 1)
        sdf = np.full_like(X, 1e9)
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                nx = ix + ox
                ny = iy + oy
                valid = (nx >= 0) & (nx < n_units) & (ny >= 0) & (ny < n_units)
                nxc = np.clip(nx, 0, n_units - 1)
                nyc = np.clip(ny, 0, n_units - 1)
                cx = (nxc + 0.5) * pitch
                cy = (nyc + 0.5) * pitch
                w = unit_w[nxc, nyc] * pitch
                h = unit_h[nxc, nyc] * pitch
                th = unit_th[nxc, nyc]
                d = rect_sdf(X, Y, cx, cy, w, h, th)
                sdf = np.where(valid, np.minimum(sdf, d), sdf)
        return sdf

    xc = (np.arange(N) + 0.5) * dx
    xf = np.arange(N + 1) * dx
    XC, YC = np.meshgrid(xc, xc, indexing="ij")
    XU, YU = np.meshgrid(xf, xc, indexing="ij")
    XV, YV = np.meshgrid(xc, xf, indexing="ij")
    return dx, eval_pts(XC, YC), eval_pts(XU, YU), eval_pts(XV, YV)


def build_rotated_periodic_lattice_sdf(w_norm, h_norm, theta, M_cell=20,
                                       n_units=N_UNITS, L_dom=DOMAIN_SIZE_MM):
    """Evaluate exact SDF for an infinite periodic square lattice of rectangles
    (w_norm * pitch, h_norm * pitch) whose entire lattice is rotated CCW by theta
    and clipped to the L_dom x L_dom square domain (Fig. 4d-f).
    """
    N = n_units * M_cell
    dx = L_dom / N
    pitch = L_dom / n_units
    w = w_norm * pitch
    h = h_norm * pitch
    c = np.cos(theta)
    s = np.sin(theta)
    half = 0.5 * L_dom

    def eval_pts(X, Y):
        # Shift to domain center, rotate by -theta into lattice frame
        x0 = X - half
        y0 = Y - half
        xr =  c * x0 + s * y0
        yr = -s * x0 + c * y0
        # Fold into periodic cell [-pitch/2, pitch/2)^2
        u = np.mod(xr + 0.5 * pitch, pitch) - 0.5 * pitch
        v = np.mod(yr + 0.5 * pitch, pitch) - 0.5 * pitch
        qx = np.abs(u) - 0.5 * w
        qy = np.abs(v) - 0.5 * h
        return np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0)

    xc = (np.arange(N) + 0.5) * dx
    xf = np.arange(N + 1) * dx
    XC, YC = np.meshgrid(xc, xc, indexing="ij")
    XU, YU = np.meshgrid(xf, xc, indexing="ij")
    XV, YV = np.meshgrid(xc, xf, indexing="ij")
    return dx, eval_pts(XC, YC), eval_pts(XU, YU), eval_pts(XV, YV)


def _cutcell_alpha(d0, d1, alpha_min):
    """Exact 1D wall-crossing fraction alpha in [alpha_min, 1] along a grid link.

    When the deactivated neighbor face lies inside solid (d1 < 0), linearly interpolate
    to the exact sdf = 0 zero-crossing. When d1 >= 0 (neighbor face is in fluid and
    deactivated only because an adjacent pressure cell is solid), the solid surface has
    not crossed the segment, so enforce zero velocity at the deactivated face (alpha = 1).
    """
    raw = np.where(d1 < 0.0, d0 / np.maximum(d0 - d1, 1e-12), 1.0)
    return np.clip(raw, alpha_min, 1.0)


def solve_stokes_mac(dx, sdf_p, sdf_u, sdf_v, direction="LR", mu=MU_WATER, dP=DP_APPLIED,
                     use_cutcell=True, alpha_min=0.05, eps_p=1e-11, L_dom=DOMAIN_SIZE_MM):
    """Solve 2D incompressible Stokes flow on an N x N MAC grid with exact SDF walls.

    direction == 'LR': P = dP at x = 0 (left), P = 0 at x = L (right), no-slip top/bottom.
    direction == 'TB': P = dP at y = L (top),  P = 0 at y = 0 (bottom), no-slip left/right.
    """
    t0 = time.time()
    N = sdf_p.shape[0]
    solid = sdf_p <= 0.0
    p_active = ~solid

    u_active = np.zeros((N + 1, N), dtype=bool)
    u_active[1:N, :] = (~solid[:-1, :]) & (~solid[1:, :])
    if direction == "LR":
        u_active[0, :] = ~solid[0, :]
        u_active[N, :] = ~solid[N - 1, :]

    v_active = np.zeros((N, N + 1), dtype=bool)
    v_active[:, 1:N] = (~solid[:, :-1]) & (~solid[:, 1:])
    if direction == "TB":
        v_active[:, 0] = ~solid[:, 0]
        v_active[:, N] = ~solid[:, N - 1]

    if use_cutcell:
        u_active &= (sdf_u > 0.0)
        v_active &= (sdf_v > 0.0)

    # Keep only fluid pressure cells connected via active faces to the open pressure boundary
    ui_i, uj_i = np.where(u_active[1:N, :])
    ui_i += 1
    vi_i, vj_i = np.where(v_active[:, 1:N])
    vj_i += 1
    e_src = np.concatenate([(ui_i - 1) * N + uj_i, vi_i * N + (vj_i - 1)])
    e_dst = np.concatenate([ui_i * N + uj_i,       vi_i * N + vj_i])
    G = sp.coo_matrix((np.ones(len(e_src), dtype=np.int8), (e_src, e_dst)), shape=(N * N, N * N))
    _, labels = connected_components(G, directed=False)
    labels_2d = labels.reshape(N, N)
    if direction == "LR":
        open_labels = np.unique(labels_2d[0, np.where(u_active[0, :])[0]])
    else:
        open_labels = np.unique(labels_2d[np.where(v_active[:, N])[0], N - 1])

    p_active = np.isin(labels_2d, open_labels) & p_active
    u_active[1:N, :] &= p_active[:-1, :] & p_active[1:, :]
    u_active[0, :] &= p_active[0, :]
    u_active[N, :] &= p_active[N - 1, :]
    v_active[:, 1:N] &= p_active[:, :-1] & p_active[:, 1:]
    v_active[:, 0] &= p_active[:, 0]
    v_active[:, N] &= p_active[:, N - 1]

    nu, nv, np_ = int(u_active.sum()), int(v_active.sum()), int(p_active.sum())
    u_idx = -np.ones((N + 1, N), dtype=int); u_idx[u_active] = np.arange(nu)
    v_idx = -np.ones((N, N + 1), dtype=int); v_idx[v_active] = np.arange(nv) + nu
    p_idx = -np.ones((N, N), dtype=int);     p_idx[p_active] = np.arange(np_) + nu + nv
    ndof = nu + nv + np_

    rows, cols, vals = [], [], []
    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    # O(1) scaled symmetric system: -lap_h(u) + grad_h(p_tilde) = 0, -div_h(u) = 0
    # where p_tilde = dx * p (in Pa * mm), and physical velocity u_phys = u / mu (for dx in mm -> mm/s or m/s).
    rhs = np.zeros(ndof)

    # --- u-momentum ---
    ui, uj = np.where(u_active); r_u = u_idx[ui, uj]
    diag_u = np.full(nu, 4.0)
    is_ul = (ui == 0)
    is_ur = (ui == N)
    is_ui = (~is_ul) & (~is_ur)
    idx_iu = np.where(is_ui)[0]

    for di in (-1, 1):
        ii_m, jj_m, ru_m = ui[is_ui], uj[is_ui], r_u[is_ui]
        ni = ii_m + di
        c = u_idx[ni, jj_m]; m = c >= 0
        add(ru_m[m], c[m], np.full(m.sum(), -1.0))
        if use_cutcell and (~m).any():
            d0 = sdf_u[ii_m[~m], jj_m[~m]]
            d1 = sdf_u[ni[~m], jj_m[~m]]
            alpha = _cutcell_alpha(d0, d1, alpha_min)
            diag_u[idx_iu[~m]] += (1.0 / alpha - 1.0)

    for dj in (-1, 1):
        ii_m, jj_m, ru_m = ui[is_ui], uj[is_ui], r_u[is_ui]
        nj = jj_m + dj
        in_d = (nj >= 0) & (nj < N)
        diag_u[idx_iu[~in_d]] += (1.0 if direction == "LR" else -1.0)
        ii_i, jj_i, nj_i, ru_i = ii_m[in_d], jj_m[in_d], nj[in_d], ru_m[in_d]
        c = u_idx[ii_i, nj_i]; m = c >= 0
        add(ru_i[m], c[m], np.full(m.sum(), -1.0))
        if use_cutcell and (~m).any():
            d0 = sdf_u[ii_i[~m], jj_i[~m]]
            d1 = sdf_u[ii_i[~m], nj_i[~m]]
            alpha = _cutcell_alpha(d0, d1, alpha_min)
            diag_u[idx_iu[in_d][~m]] += (1.0 / alpha - 1.0)
        elif not use_cutcell:
            diag_u[idx_iu[in_d][~m]] += 1.0

    add(r_u[is_ui], p_idx[ui[is_ui], uj[is_ui]], np.ones(is_ui.sum()))
    add(r_u[is_ui], p_idx[ui[is_ui] - 1, uj[is_ui]], -np.ones(is_ui.sum()))

    for mask_b, ni_b, p_col, p_sgn, P_val in [
        (is_ul, 1, 0, 1.0, dP),
        (is_ur, N - 1, N - 1, -1.0, 0.0),
    ]:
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

    # --- v-momentum ---
    vi, vj = np.where(v_active); r_v = v_idx[vi, vj]
    diag_v = np.full(nv, 4.0)
    is_vb = (vj == 0)
    is_vt = (vj == N)
    is_vi = (~is_vb) & (~is_vt)
    idx_iv = np.where(is_vi)[0]

    for dj in (-1, 1):
        ii_m, jj_m, rv_m = vi[is_vi], vj[is_vi], r_v[is_vi]
        nj = jj_m + dj
        c = v_idx[ii_m, nj]; m = c >= 0
        add(rv_m[m], c[m], np.full(m.sum(), -1.0))
        if use_cutcell and (~m).any():
            d0 = sdf_v[ii_m[~m], jj_m[~m]]
            d1 = sdf_v[ii_m[~m], nj[~m]]
            alpha = _cutcell_alpha(d0, d1, alpha_min)
            diag_v[idx_iv[~m]] += (1.0 / alpha - 1.0)

    for di in (-1, 1):
        ii_m, jj_m, rv_m = vi[is_vi], vj[is_vi], r_v[is_vi]
        ni = ii_m + di
        in_d = (ni >= 0) & (ni < N)
        diag_v[idx_iv[~in_d]] += (1.0 if direction == "TB" else -1.0)
        ii_i, jj_i, ni_i, rv_i = ii_m[in_d], jj_m[in_d], ni[in_d], rv_m[in_d]
        c = v_idx[ni_i, jj_i]; m = c >= 0
        add(rv_i[m], c[m], np.full(m.sum(), -1.0))
        if use_cutcell and (~m).any():
            d0 = sdf_v[ii_i[~m], jj_i[~m]]
            d1 = sdf_v[ni_i[~m], jj_i[~m]]
            alpha = _cutcell_alpha(d0, d1, alpha_min)
            diag_v[idx_iv[in_d][~m]] += (1.0 / alpha - 1.0)
        elif not use_cutcell:
            diag_v[idx_iv[in_d][~m]] += 1.0

    add(r_v[is_vi], p_idx[vi[is_vi], vj[is_vi]], np.ones(is_vi.sum()))
    add(r_v[is_vi], p_idx[vi[is_vi], vj[is_vi] - 1], -np.ones(is_vi.sum()))

    for mask_b, nj_b, p_row, p_sgn, P_val in [
        (is_vb, 1, 0, 1.0, 0.0),
        (is_vt, N - 1, N - 1, -1.0, dP),
    ]:
        if mask_b.any():
            idx_b = np.where(mask_b)[0]
            ii_b, jj_b, rv_b = vi[mask_b], vj[mask_b], r_v[mask_b]
            diag_v[idx_b] = 2.0
            c_in = v_idx[ii_b, nj_b]; m_in = c_in >= 0
            add(rv_b[m_in], c_in[m_in], np.full(m_in.sum(), -1.0))
            for di in (-1, 1):
                ni = ii_b + di; in_d = (ni >= 0) & (ni < N)
                diag_v[idx_b[~in_d]] += 0.5
                c = v_idx[ni[in_d], jj_b[in_d]]; m = c >= 0
                add(rv_b[in_d][m], c[m], np.full(m.sum(), -0.5))
                diag_v[idx_b[in_d][~m]] += 0.5
            add(rv_b, p_idx[ii_b, p_row], np.full(mask_b.sum(), p_sgn))
            rhs[rv_b] += p_sgn * (dx * P_val)

    add(r_v, r_v, diag_v)

    # --- Continuity: -div_h(u) - eps_p * p_tilde = 0 ---
    pi, pj = np.where(p_active); r_p = p_idx[pi, pj]
    for c, sgn in [
        (u_idx[pi + 1, pj], -1.0),
        (u_idx[pi, pj],      1.0),
        (v_idx[pi, pj + 1], -1.0),
        (v_idx[pi, pj],      1.0),
    ]:
        m = c >= 0
        add(r_p[m], c[m], np.full(m.sum(), sgn))
    add(r_p, r_p, np.full(np_, -eps_p))

    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(ndof, ndof)).tocsr()
    t_asm = time.time() - t0
    t1 = time.time()
    A_upper = sp.triu(A, format="csr")
    try:
        import pypardiso
        solver = pypardiso.PyPardisoSolver(mtype=-2)
        sol = solver.solve(A_upper, rhs)
        solver.free_memory(everything=True)
    except ImportError as exc:
        if ndof <= 60000:
            sol = spla.spsolve(A.tocsc(), rhs)
        else:
            raise ModuleNotFoundError(
                "pypardiso (Intel MKL) is required for large-scale 2D Stokes EM solves "
                f"(ndof={ndof}). Install pypardiso or see README.md."
            ) from exc
    t_sol = time.time() - t1

    rel_res = float(np.linalg.norm(A @ sol - rhs) / np.linalg.norm(rhs))
    if not np.isfinite(rel_res) or rel_res > 1e-8:
        raise RuntimeError(
            f"EM Stokes linear solve failed residual gate (rel_res={rel_res:.2e}, required finite and <= 1e-8); "
            "aborting metric publication and check solver backend/conditioning."
        )

    u_grid = np.zeros((N + 1, N), dtype=float); u_grid[u_active] = sol[:nu] / mu
    v_grid = np.zeros((N, N + 1), dtype=float); v_grid[v_active] = sol[nu:nu + nv] / mu
    p_grid = np.full((N, N), np.nan, dtype=float); p_grid[p_active] = sol[nu + nv:] / dx

    uc = 0.5 * (u_grid[:-1, :] + u_grid[1:, :])
    vc = 0.5 * (v_grid[:, :-1] + v_grid[:, 1:])
    vmag = np.hypot(uc, vc)

    xc = (np.arange(N) + 0.5) * dx - 0.5 * L_dom
    yc = xc.copy()

    return {
        "xc": xc, "yc": yc, "dx": dx, "N": N,
        "P": p_grid, "uc": uc, "vc": vc, "vmag": vmag,
        "solid": ~p_active, "fluid": p_active,
        "direction": direction,
        "ndof": ndof, "t_asm": t_asm, "t_sol": t_sol, "rel_res": rel_res,
    }


def solve_device_em(design, direction="LR", M_cell=20, use_cutcell=True):
    """Run full-domain 2D Stokes EM simulation for an assembled 50 x 50 meta-device."""
    dx, sp_, su_, sv_ = build_assembled_device_sdf(
        design["unit_w"], design["unit_h"], design["unit_th"], M_cell=M_cell
    )
    res = solve_stokes_mac(dx, sp_, su_, sv_, direction=direction, use_cutcell=use_cutcell)
    device_key = design["device_key"]
    res["device_key"] = device_key

    # Normalize velocity by background Darcy velocity v_b (mean speed in unperturbed background)
    XC, YC = np.meshgrid(res["xc"], res["yc"], indexing="ij")
    core, shell, bg = device_region_masks(XC, YC, device_key)
    # Exclude wall boundary layers (within 0.16 mm = 2 units of no-slip side walls) when computing v_b
    if direction == "LR":
        bg_in = bg & (np.abs(YC) < 1.80)
        # Note: in pore channels, peak velocity is ~3.4x superficial Darcy velocity v_b;
        # superficial velocity v_b is mean(uc) over the total area (fluid + solid) in background!
        v_b_darcy = abs(float(np.mean(res["uc"][bg_in])))
        # Also compute pore-averaged velocity so colorbar matches Fig 5j-l (v/v_b ~ 1.8 peak in channels!)
        v_b_pore = float(np.mean(res["vmag"][bg_in & res["fluid"]]))
    else:
        bg_in = bg & (np.abs(XC) < 1.80)
        v_b_darcy = abs(float(np.mean(res["vc"][bg_in])))
        v_b_pore = float(np.mean(res["vmag"][bg_in & res["fluid"]]))

    # Normalize pore-scale speed by background pore-averaged speed v_b_pore (for colorbar parity
    # with Figs. 5j-l and 7a-c, g-i, where pore peaks reach ~1.8-2.0); superficial Darcy velocity
    # v_b_darcy = Q / A_total is retained separately for macroscopic core_vel_ratio metrics.
    res["v_b_darcy"] = v_b_darcy
    res["v_b_pore"] = v_b_pore
    res["vmag_n"] = res["vmag"] / max(v_b_pore, 1e-30)

    # Quantitative performance metrics (Section 3.2)
    grad_bg_ideal = DP_APPLIED / DOMAIN_SIZE_MM  # 0.25 Pa/mm
    core_f = core & res["fluid"]
    bg_f = bg & res["fluid"]

    # Unit-cell-averaged core pressure gradient along inflow direction via linear least-squares fit
    if direction == "LR":
        p_c = res["P"][core_f]
        x_c = XC[core_f]
        slope_core = -float(np.polyfit(x_c, p_c, 1)[0])
        # Also compute exact core-to-bg superficial velocity ratio
        vel_ratio = abs(float(np.mean(res["uc"][core]))) / max(v_b_darcy, 1e-30)
        core_rot_deg = float(np.degrees(np.arctan2(np.mean(res["vc"][core]), np.mean(res["uc"][core]))))
        P_bg = 0.5 * DP_APPLIED - grad_bg_ideal * XC
    else:
        p_c = res["P"][core_f]
        y_c = YC[core_f]
        slope_core = float(np.polyfit(y_c, p_c, 1)[0])
        vel_ratio = abs(float(np.mean(res["vc"][core]))) / max(v_b_darcy, 1e-30)
        core_rot_deg = float(np.degrees(np.arctan2(np.mean(res["uc"][core]), -np.mean(res["vc"][core]))))
        P_bg = 0.5 * DP_APPLIED + grad_bg_ideal * YC

    core_grad_ratio = slope_core / grad_bg_ideal
    ext_p_rms = float(np.sqrt(np.mean((res["P"][bg_f] - P_bg[bg_f]) ** 2)))

    res["metrics"] = {
        "core_grad_ratio": core_grad_ratio,
        "core_vel_ratio": vel_ratio,
        "core_rot_deg": core_rot_deg,
        "ext_p_rms": ext_p_rms,
    }
    return res


def solve_periodic_plate_em(match_info, M_cell=20, direction="LR", use_cutcell=True):
    """Run full-domain 2D Stokes EM simulation for a 50 x 50 rotated periodic array
    of a single matched functional unit (Fig. 4g-i).
    """
    dx, sp_, su_, sv_ = build_rotated_periodic_lattice_sdf(
        match_info["w"], match_info["h"], match_info["theta"], M_cell=M_cell
    )
    return solve_stokes_mac(dx, sp_, su_, sv_, direction=direction, use_cutcell=use_cutcell)


def extract_em_observation_line(res, device_key, n_samples=25):
    """Extract cell-averaged EM pressure along the paper's observation line
    (matching the blue dots in Figs. 5m-o and 7d-f, j-l).
    Averages over a 1-unit-wide strip (0.08 mm) centered on the midline to smooth
    pore-scale oscillations cleanly.
    """
    xc, yc, P = res["xc"], res["yc"], res["P"]
    N = res["N"]
    M_cell = N // N_UNITS
    half_strip = max(M_cell // 2, 1)
    direction = res["direction"]
    is_rot = "rot" in device_key

    if (direction == "LR" and not is_rot) or (direction == "TB" and is_rot):
        # Horizontal midline y = 0, L from 0 to 4 mm (x = -2 to +2)
        j0, j1 = N // 2 - half_strip, N // 2 + half_strip
        p_strip = np.nanmean(P[:, j0:j1], axis=1)
        L_full = xc + 0.5 * DOMAIN_SIZE_MM
    elif direction == "LR" and is_rot:
        # Vertical midline x = 0, L from 0 (bottom, y = -2) to 4 mm (top, y = +2), matching Figs. 5o & 7f
        i0, i1 = N // 2 - half_strip, N // 2 + half_strip
        p_strip = np.nanmean(P[i0:i1, :], axis=0)
        L_full = yc + 0.5 * DOMAIN_SIZE_MM
    else:
        # Vertical midline x = 0, L from 0 (top, y = +2) to 4 mm (bottom, y = -2), matching Figs. 7j-k
        i0, i1 = N // 2 - half_strip, N // 2 + half_strip
        p_strip = np.nanmean(P[i0:i1, :], axis=0)[::-1]
        L_full = 0.5 * DOMAIN_SIZE_MM - yc[::-1]

    valid = np.isfinite(p_strip)
    L_pts = np.linspace(0.08, DOMAIN_SIZE_MM - 0.08, n_samples)
    P_pts = np.interp(L_pts, L_full[valid], p_strip[valid])
    return L_full[valid], p_strip[valid], L_pts, P_pts


def extract_diagonal_profile(xc, yc, P, n_samples=26):
    """Extract pressure along the diagonal from bottom-left (-2, -2) to top-right (+2, +2),
    L in [0, 4*sqrt(2)] mm (Fig. 4j-l). Handles NaN solid pixels cleanly via local fluid averaging.
    """
    L_max = DOMAIN_SIZE_MM * np.sqrt(2.0)
    L_pts = np.linspace(0.06, L_max - 0.06, n_samples)
    half = 0.5 * DOMAIN_SIZE_MM
    dx = xc[1] - xc[0]
    rad = max(int(round(0.06 / dx)), 2)  # ~0.06 mm averaging radius across pore/pillar
    P_pts = np.empty(n_samples)
    N = len(xc)
    for k, L in enumerate(L_pts):
        s = L / L_max
        xq = -half + s * DOMAIN_SIZE_MM
        yq = -half + s * DOMAIN_SIZE_MM
        ix = int(np.clip(np.argmin(np.abs(xc - xq)), 0, N - 1))
        iy = int(np.clip(np.argmin(np.abs(yc - yq)), 0, N - 1))
        patch = P[max(0, ix - rad):min(N, ix + rad + 1),
                  max(0, iy - rad):min(N, iy + rad + 1)]
        P_pts[k] = float(np.nanmean(patch))
    return L_pts, P_pts
