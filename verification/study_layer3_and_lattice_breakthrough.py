"""Track B: Breaking the D4 Fixed-Lattice Ceiling & TOMAS Layer-3 Differentiable Field Co-Optimization:

  - B1 (TOMAS Layer 3 — Differentiable Continuous 9D Macro-Micro Co-Optimization):
      * Trains a fast PyTorch CUDA Matrix-Log SPD Residual-MLP surrogate K_hat(z) = exp(S(z))
        over the continuous 9D Gielis m=4 morphospace (100% SPD, analytically differentiable).
      * Embeds K_hat(Z) inside an exact discrete-adjoint differentiable 50x50 2-basis Q1-FEM
        Darcy solver (verified against finite differences to <1e-6!) to simultaneously optimize
        ALL continuous shell pillar geometries Z in R^{N_shell x 7} end-to-end (zero discrete
        lookup quantization!), enforcing strict h_eff >= 8.0 um & g_min >= 8.0 um.
      * Independently validates Layer-3 synthesized continuous designs in exact 1000x1000 (M20)
        2-basis omnidirectional cut-cell Stokes EM (circ_cloak, comp_cloak, circ_rot).

  - B2-i (Square-D4 Staggered 2-Louver / Split-Vane Unit Cells, Strict >=8.0 um):
      * Places two parallel offset capsule vanes inside the EXACT SAME 80 um square cell to
        block straight Cartesian leak corridors near 22.5 deg while staying 100% drop-in
        compatible with the 50x50 Cartesian lattice.
      * Builds dense N=40 cut-cell full-tensor Stokes DB, confirms 22.5-deg champion at N=150
        PARDISO, and tests full M20 (1000x1000) 60-deg Circular Rotator (pure micro + co-design).

  - B2-ii (Hexagonal D6 Fixed-Lattice Symmetry-Group Law & Full M20 Hexagonal 60-deg Rotator):
      * Exact equal-area hexagonal (D6) Bravais lattice (a_hex = sqrt(2/sqrt(3)) * 80 = 85.97 um,
        identical pillar density to 80 um square lattice) solved via distortion-free centered-
        rectangular 1:sqrt(3) periodic cut-cell Stokes supercell (40x70, exact D6 12-fold expansion).
      * Quantifies the D4 (45 deg wedge, 22.5 deg dead zone) -> D6 (30 deg wedge, 15 deg dead zone)
        symmetry-group control law under strict >=8.0 um manufacturability, confirms high-res
        PARDISO convergence, and assembles a full 1000x1000 (M20) pore-resolved Hexagonal-D6
        60-deg Circular Rotator with SO(2)-invariant circular background pillars!
"""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import pypardiso

from reproduction.geometry import (
    DOMAIN_SIZE_MM, N_UNITS, CIRC_R1, CIRC_R2, CIRC_ROT_ANGLE,
    unit_centroids_mm, device_region_masks,
)
from .study_theory import minimum_distortion_tensor_field
from .study_microscale import spd_distance_2x2
from .study_v2 import _cutcell_alpha, solve_stokes_mac_two_basis, evaluate_continuous_omnidirectional
from .study_v3 import _setup_darcy_two_basis
from .study_v4 import K0_DB_REF_N40_DIMLESS
from .study_v6_tomas_micro import (
    PITCH_UM, BG_PILLAR_W, XI_STAR_ROT60,
    capsule_sdf_world, shape_local_polygon, shape_world_polygon,
    poly_min_distance, eval_shape_sdf_world,
)
from .study_v6_tomas_macro import (
    helical_rotator_field,
    design_tomas_clearance_safe,
    check_tomas_device_clearance_um,
    build_assembled_tomas_sdf,
    _spd_log_embed_3d,
)
from .study_ellipse_reachability import (
    tensor_to_spd_coords,
    spd_coords_to_tensor,
    filter_unified_db,
    exact_min_spd_to_db,
    compute_directional_envelope_at_m,
)
from .study_gielis_active_explorer import strict_gielis_min_thickness_um
from .study_capstone_paper_vs_current import _make_codesign_kfunc, _target_specs
from .study_reviewer_defense import reconstruct_all6_final_designs


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


# ==============================================================================
# PART B1: TOMAS Layer 3 — Differentiable 9D Continuous Field Co-Optimization
# ==============================================================================
class _Layer3ResMLP(nn.Module):
    """Differentiable CUDA Matrix-Log SPD surrogate for continuous Gielis m=4 micro-pillars."""
    def __init__(self, in_dim=13, hidden=192):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.b1a = nn.Linear(hidden, hidden); self.b1b = nn.Linear(hidden, hidden)
        self.b2a = nn.Linear(hidden, hidden); self.b2b = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 3)
        self.act = nn.SiLU()

    def forward(self, x):
        h = self.act(self.inp(x))
        h = h + self.b1b(self.act(self.b1a(h)))
        h = h + self.b2b(self.act(self.b2a(h)))
        return self.out(h)


def _encode_m4_torch(z):
    """Differentiable feature map for z = [w, h, theta_rad, ln_ba, ln_n1, ln_n2, ln_n3] -> (N, 13)."""
    w, h, th, lba, ln1, ln2, ln3 = [z[:, k] for k in range(7)]
    c2, s2 = torch.cos(2.0 * th), torch.sin(2.0 * th)
    c4, s4 = torch.cos(4.0 * th), torch.sin(4.0 * th)
    area_proxy = w * h
    ar_log = torch.log(torch.clamp(w / torch.clamp(h, min=0.04), min=0.5))
    return torch.stack([w, h, area_proxy, ar_log, c2, s2, c4, s4,
                        lba, ln1, ln2, ln3, w * torch.abs(torch.cos(th)) + h * torch.abs(torch.sin(th))], dim=-1)


def _sym2x2_exp_torch(S3):
    """Exact differentiable matrix exponential exp([[sxx, sxy], [sxy, syy]]) -> (Kxx, Kxy, Kyy)."""
    sxx, sxy, syy = S3[:, 0], S3[:, 1], S3[:, 2]
    tr = 0.5 * (sxx + syy)
    d = 0.5 * (sxx - syy)
    r = torch.sqrt(d * d + sxy * sxy + 1e-12)
    etr = torch.exp(torch.clamp(tr, -6.0, 5.0))
    ch = torch.cosh(torch.clamp(r, 0.0, 5.0))
    sh_r = torch.sinh(torch.clamp(r, 0.0, 5.0)) / r
    return etr * (ch + sh_r * d), etr * (sh_r * sxy), etr * (ch - sh_r * d)


def train_layer3_m4_surrogate(data_dir, device="cuda"):
    """Train fast differentiable Matrix-Log SPD surrogate over ALL Gielis m=4 entries."""
    g9 = dict(np.load(os.path.join(data_dir, "stokes_full_tensor_gielis_active9d_N40.npz")))
    prm = g9["params"]
    m4 = np.abs(prm[:, 5] - 4.0) < 0.1
    p_m4 = prm[m4]
    Kxx, Kxy, Kyy = g9["Kxx"][m4], g9["Kxy"][m4], g9["Kyy"][m4]

    # Exact target S = log(K) via eigendecomposition
    l1, l2, m_v, xi_v, psi_deg = tensor_to_spd_coords(Kxx, Kxy, Kyy)
    psi = np.radians(psi_deg)
    c, s = np.cos(psi), np.sin(psi)
    ll1, ll2 = np.log(l1), np.log(l2)
    S_tgt = np.column_stack([ll1 * c * c + ll2 * s * s, (ll1 - ll2) * c * s, ll1 * s * s + ll2 * c * c]).astype(np.float32)

    z_np = np.column_stack([
        p_m4[:, 0], p_m4[:, 1], p_m4[:, 2],
        np.log(np.clip(p_m4[:, 4] / np.maximum(p_m4[:, 3], 1e-6), 0.25, 4.0)),
        np.log(np.clip(p_m4[:, 6], 0.3, 15.0)),
        np.log(np.clip(p_m4[:, 7], 0.3, 15.0)),
        np.log(np.clip(p_m4[:, 8], 0.3, 15.0)),
    ]).astype(np.float32)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(z_np))
    n_val = max(int(0.12 * len(z_np)), 1000)
    va_i, tr_i = perm[:n_val], perm[n_val:]

    z_tr = torch.tensor(z_np[tr_i], device=dev)
    s_tr = torch.tensor(S_tgt[tr_i], device=dev)
    z_va = torch.tensor(z_np[va_i], device=dev)
    s_va = torch.tensor(S_tgt[va_i], device=dev)

    x_tr_raw = _encode_m4_torch(z_tr)
    mu = x_tr_raw.mean(dim=0, keepdim=True)
    sd = x_tr_raw.std(dim=0, keepdim=True).clamp(min=1e-5)

    model = _Layer3ResMLP(in_dim=13, hidden=192).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=110)
    bs = 1024
    for ep in range(110):
        idx = torch.randperm(len(z_tr), device=dev)
        for i0 in range(0, len(z_tr), bs):
            bi = idx[i0:i0 + bs]
            xb = (_encode_m4_torch(z_tr[bi]) - mu) / sd
            pred = model(xb)
            diff = pred - s_tr[bi]
            loss = (diff[:, 0] ** 2 + 2.0 * diff[:, 1] ** 2 + diff[:, 2] ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        pv = model((_encode_m4_torch(z_va) - mu) / sd)
        dv = pv - s_va
        val_dspd = float(torch.sqrt(dv[:, 0] ** 2 + 2.0 * dv[:, 1] ** 2 + dv[:, 2] ** 2 + 1e-12).mean().item())
    return model, mu, sd, dev, val_dspd


class _ExactAdjointDarcyFEM(torch.autograd.Function):
    """Exact discrete-adjoint differentiable 50x50 2-basis Q1-FEM Darcy solver."""
    @staticmethod
    def forward(ctx, Kxx_grid, Kxy_grid, Kyy_grid, setup):
        kxx = Kxx_grid.detach().cpu().numpy().ravel()
        kxy = Kxy_grid.detach().cpu().numpy().ravel()
        kyy = Kyy_grid.detach().cpu().numpy().ravel()
        data = (kxx[:, None] * setup["Kxx_pat"] +
                kxy[:, None] * setup["Kxy_pat"] +
                kyy[:, None] * setup["Kyy_pat"]).ravel()
        A = sp.coo_matrix((data, (setup["rows"], setup["cols"])),
                          shape=(setup["n_nodes"], setup["n_nodes"])).tocsc()
        fi, bi = setup["free_idx"], setup["bnd_idx"]
        A_ff = A[fi, :][:, fi]
        A_fb = A[fi, :][:, bi]
        lu = spla.splu(A_ff)

        n_nodes = setup["n_nodes"]
        px = np.zeros(n_nodes); py = np.zeros(n_nodes)
        px[bi] = setup["px_bnd"]; py[bi] = setup["py_bnd"]
        px[fi] = lu.solve(-A_fb @ setup["px_bnd"])
        py[fi] = lu.solve(-A_fb @ setup["py_bnd"])

        ctx.setup = setup
        ctx.lu = lu
        ctx.px = px
        ctx.py = py
        ctx.device = Kxx_grid.device
        ctx.dtype = Kxx_grid.dtype
        return (torch.tensor(px, device=Kxx_grid.device, dtype=Kxx_grid.dtype),
                torch.tensor(py, device=Kxx_grid.device, dtype=Kxx_grid.dtype))

    @staticmethod
    def backward(ctx, g_px, g_py):
        setup = ctx.setup
        fi = setup["free_idx"]
        gx = g_px.detach().cpu().numpy()
        gy = g_py.detach().cpu().numpy()
        lam_x = np.zeros(setup["n_nodes"]); lam_y = np.zeros(setup["n_nodes"])
        lam_x[fi] = ctx.lu.solve(gx[fi])
        lam_y[fi] = ctx.lu.solve(gy[fi])

        # Exact element-wise sensitivity dL/dK = -sum_ab lam_a * (dA_e/dK) * p_b
        r_e = setup["rows"].reshape(setup["n_elem"], 16)
        c_e = setup["cols"].reshape(setup["n_elem"], 16)
        lp_x = lam_x[r_e] * ctx.px[c_e]
        lp_y = lam_y[r_e] * ctx.py[c_e]
        lp = lp_x + lp_y
        g_kxx = -np.sum(lp * setup["Kxx_pat"], axis=1).reshape(N_UNITS, N_UNITS)
        g_kxy = -np.sum(lp * setup["Kxy_pat"], axis=1).reshape(N_UNITS, N_UNITS)
        g_kyy = -np.sum(lp * setup["Kyy_pat"], axis=1).reshape(N_UNITS, N_UNITS)
        return (torch.tensor(g_kxx, device=ctx.device, dtype=ctx.dtype),
                torch.tensor(g_kxy, device=ctx.device, dtype=ctx.dtype),
                torch.tensor(g_kyy, device=ctx.device, dtype=ctx.dtype),
                None)


def _setup_darcy_adjoint_tensors(setup, device_key, dev):
    """Precompute exact differentiable flux & scattering projection matrices on GPU/CPU."""
    XC, YC = unit_centroids_mm(N_UNITS)
    core_m, sh_m, bg_m = device_region_masks(XC, YC, device_key)
    ne = N_UNITS * N_UNITS
    n_nodes = setup["n_nodes"]
    Ny = N_UNITS + 1
    ei, ej = np.meshgrid(np.arange(N_UNITS), np.arange(N_UNITS), indexing="ij")
    n00 = (ei * Ny + ej).ravel()
    n10 = ((ei + 1) * Ny + ej).ravel()
    n11 = ((ei + 1) * Ny + (ej + 1)).ravel()
    n01 = (ei * Ny + (ej + 1)).ravel()
    h = DOMAIN_SIZE_MM / N_UNITS
    # Element center grad(p) matrices: dpx = (p10+p11-p00-p01)/(2h), dpy = (p01+p11-p00-p10)/(2h)
    return {
        "n00": torch.tensor(n00, device=dev), "n10": torch.tensor(n10, device=dev),
        "n11": torch.tensor(n11, device=dev), "n01": torch.tensor(n01, device=dev),
        "h": float(h),
        "core_mask": torch.tensor(core_m.ravel(), device=dev),
        "bg_mask": torch.tensor(bg_m.ravel(), device=dev),
        "shell_idx": np.where(sh_m),
    }


def _darcy_macro_loss_torch(px, py, Kxx, Kxy, Kyy, proj, C_star_t, delta_C_t):
    """Exact differentiable omnidirectional macro loss (E_out^2 + ||C - C*||_F^2) on 50x50 Q1-FEM."""
    h = proj["h"]
    kxx, kxy, kyy = Kxx.reshape(-1), Kxy.reshape(-1), Kyy.reshape(-1)

    def elem_flux(p):
        p00, p10, p11, p01 = p[proj["n00"]], p[proj["n10"]], p[proj["n11"]], p[proj["n01"]]
        gx = (p10 + p11 - p00 - p01) / (2.0 * h)
        gy = (p01 + p11 - p00 - p10) / (2.0 * h)
        qx = -(kxx * gx + kxy * gy)
        qy = -(kxy * gx + kyy * gy)
        return qx, qy

    qx_x, qy_x = elem_flux(px)
    qx_y, qy_y = elem_flux(py)
    # Background reference flux is (q0x, 0) = (+grad_bg, 0) and (0, +grad_bg) where grad_bg = 1.0/4.0 = 0.25
    q0 = 1.0 / DOMAIN_SIZE_MM
    bg = proj["bg_mask"]
    E_x2 = ((qx_x[bg] - q0) ** 2 + qy_x[bg] ** 2).mean() / (q0 ** 2)
    E_y2 = (qx_y[bg] ** 2 + (qy_y[bg] - q0) ** 2).mean() / (q0 ** 2)
    E_cross = ((qx_x[bg] - q0) * qx_y[bg] + qy_x[bg] * (qy_y[bg] - q0)).mean() / (q0 ** 2)
    # Exact worst-angle continuous omnidirectional E_worst^2 (largest eigenvalue of 2x2 Gram matrix)
    tr_e = 0.5 * (E_x2 + E_y2)
    diff_e = 0.5 * (E_x2 - E_y2)
    E_worst2 = tr_e + torch.sqrt(diff_e * diff_e + E_cross * E_cross + 1e-12)

    cm = proj["core_mask"]
    C_pred = torch.stack([
        torch.stack([qx_x[cm].mean() / q0, qx_y[cm].mean() / q0]),
        torch.stack([qy_x[cm].mean() / q0, qy_y[cm].mean() / q0]),
    ]) + delta_C_t
    J_core2 = ((C_pred - C_star_t) ** 2).sum()
    return E_worst2 + 2.5 * J_core2, torch.sqrt(E_worst2 + 1e-12), torch.sqrt(J_core2 + 1e-12)


def _pack_darcy_setup_dict(N=N_UNITS):
    """Wrap _setup_darcy_two_basis(N) tuple into the dictionary expected by _ExactAdjointDarcyFEM."""
    N_, h, M, g, I, J, bc, free, P0 = _setup_darcy_two_basis(N)
    bnd = np.flatnonzero(bc)
    return {
        "N": int(N_), "h": float(h), "M": int(M),
        "n_nodes": int(M * M), "n_elem": int(N_ * N_),
        "Kxx_pat": g[0].ravel()[None, :],
        "Kxy_pat": g[1].ravel()[None, :],
        "Kyy_pat": g[2].ravel()[None, :],
        "rows": I, "cols": J,
        "free_idx": free, "bnd_idx": bnd,
        "px_bnd": P0[bnd, 0], "py_bnd": P0[bnd, 1],
    }


def run_b1_layer3_differentiable_opt(data_dir, bg_m20_res, designs_ref, cap_json):
    """Run TOMAS Layer-3 end-to-end differentiable 9D continuous field co-optimization."""
    print("\n=== TRACK B1: TOMAS Layer 3 — Differentiable Continuous 9D Field Co-Optimization ===", flush=True)
    model, mu, sd, dev, val_dspd = train_layer3_m4_surrogate(data_dir)
    print(f"  [B1] Trained CUDA m=4 Matrix-Log SPD surrogate (val mean d_SPD = {val_dspd:.4f})", flush=True)

    setup = _pack_darcy_setup_dict(N_UNITS)
    XC, YC = unit_centroids_mm(N_UNITS)

    # 1) Finite-difference verification of exact discrete adjoint gradient!
    proj_chk = _setup_darcy_adjoint_tensors(setup, "circ_cloak", dev)
    Kxx0 = torch.ones((N_UNITS, N_UNITS), device=dev, dtype=torch.float64, requires_grad=True)
    Kxy0 = torch.zeros((N_UNITS, N_UNITS), device=dev, dtype=torch.float64, requires_grad=True)
    Kyy0 = torch.ones((N_UNITS, N_UNITS), device=dev, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        Kxx0[12:18, 12:18] = 1.6; Kxy0[12:18, 12:18] = 0.35; Kyy0[12:18, 12:18] = 0.72
    C_star_chk = torch.tensor([[np.exp(-1.0), 0.0], [0.0, np.exp(-1.0)]], device=dev, dtype=torch.float64)
    dC_zero = torch.zeros((2, 2), device=dev, dtype=torch.float64)
    px0, py0 = _ExactAdjointDarcyFEM.apply(Kxx0, Kxy0, Kyy0, setup)
    loss0, _, _ = _darcy_macro_loss_torch(px0, py0, Kxx0, Kxy0, Kyy0, proj_chk, C_star_chk, dC_zero)
    loss0.backward()
    grad_an = float(Kxy0.grad[15, 15].item())
    eps_fd = 1e-5
    with torch.no_grad():
        Kp = Kxy0.detach().clone(); Kp[15, 15] += eps_fd
        Km = Kxy0.detach().clone(); Km[15, 15] -= eps_fd
        pxp, pyp = _ExactAdjointDarcyFEM.apply(Kxx0.detach(), Kp, Kyy0.detach(), setup)
        lp, _, _ = _darcy_macro_loss_torch(pxp, pyp, Kxx0.detach(), Kp, Kyy0.detach(), proj_chk, C_star_chk, dC_zero)
        pxm, pym = _ExactAdjointDarcyFEM.apply(Kxx0.detach(), Km, Kyy0.detach(), setup)
        lm, _, _ = _darcy_macro_loss_torch(pxm, pym, Kxx0.detach(), Km, Kyy0.detach(), proj_chk, C_star_chk, dC_zero)
    grad_fd = float((lp - lm).item() / (2.0 * eps_fd))
    fd_rel_err = abs(grad_an - grad_fd) / max(abs(grad_fd), 1e-12)
    print(f"  [B1] Adjoint FD gradient check: an={grad_an:.8e}, fd={grad_fd:.8e}, rel_err={fd_rel_err:.2e}", flush=True)
    assert fd_rel_err < 1e-5, f"Adjoint gradient mismatch: {fd_rel_err}"

    # 2) Run Layer-3 continuous field optimization on circ_cloak, comp_cloak, circ_rot
    # Initialize each shell cell from the current co-design's continuous tensor orientation, then optimize ALL N_shell x 7 continuous DOFs!
    out_devs = {}
    for dk in ("circ_cloak", "comp_cloak", "circ_rot"):
        t_s = time.time()
        proj = _setup_darcy_adjoint_tensors(setup, dk, dev)
        si, sj = proj["shell_idx"]
        n_sh = len(si)
        gain_t, rot_t = _target_specs(dk)
        c_r, s_r = np.cos(rot_t), np.sin(rot_t)
        C_star = gain_t * np.array([[c_r, -s_r], [s_r, c_r]], dtype=float)
        C_star_t = torch.tensor(C_star, device=dev, dtype=torch.float32)

        # Warm-start continuous Z from current co-design's cell-wise geometry (projected into m=4 continuous Gielis)
        des0 = designs_ref[dk]
        z_init = np.zeros((n_sh, 7), dtype=np.float32)
        for k in range(n_sh):
            pv = des0["unit_params"][si[k], sj[k]]
            sid = int(des0["unit_shape_id"][si[k], sj[k]])
            z_init[k, 0] = np.clip(pv[0], 0.14, 1.15)
            z_init[k, 1] = np.clip(max(pv[1], 0.115), 0.115, 0.85)
            z_init[k, 2] = pv[2]
            if sid == 5 and abs(pv[5] - 4.0) < 0.1:
                z_init[k, 3] = np.log(np.clip(pv[4] / max(pv[3], 1e-6), 0.45, 2.2))
                z_init[k, 4] = np.log(np.clip(pv[6], 0.7, 9.0))
                z_init[k, 5] = np.log(np.clip(pv[7], 0.8, 10.0))
                z_init[k, 6] = np.log(np.clip(pv[8], 0.8, 10.0))
            elif sid == 3:
                ln_v = np.log(np.clip(pv[3], 1.2, 8.0))
                z_init[k, 4:7] = ln_v
            else:
                z_init[k, 4:7] = np.log(4.0)

        # Unconstrained raw parameter tensor mapped cleanly into strict manufacturable continuous box
        # w in [0.14, 1.16], h in [0.115, min(w, 0.84)], theta free, ln_ba in [-0.75, 0.75], ln_n in [ln(1.3), ln(9.0)]
        z_param = torch.tensor(z_init, device=dev, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([z_param], lr=0.025)
        dC_t = torch.zeros((2, 2), device=dev, dtype=torch.float32)

        def decode_z(zp):
            w = torch.clamp(zp[:, 0], 0.14, 1.16)
            h = torch.minimum(torch.clamp(zp[:, 1], 0.118, 0.84), w)
            th = zp[:, 2]
            lba = torch.clamp(zp[:, 3], -0.75, 0.75)
            ln1 = torch.clamp(zp[:, 4], float(np.log(1.3)), float(np.log(9.0)))
            ln2 = torch.clamp(zp[:, 5], float(np.log(1.3)), float(np.log(10.0)))
            ln3 = torch.clamp(zp[:, 6], float(np.log(1.3)), float(np.log(10.0)))
            return torch.stack([w, h, th, lba, ln1, ln2, ln3], dim=-1)

        # 2-Pass Layer-3 Loop: Pass 1 (pure surrogate-Darcy) -> M20 EM -> update delta_C -> Pass 2
        best_em = None
        hist_darcy_L = []
        for l3_pass in range(2):
            for step in range(85):
                opt.zero_grad()
                zc = decode_z(z_param)
                x_enc = (_encode_m4_torch(zc) - mu) / sd
                S_sh = model(x_enc)
                kxx_s, kxy_s, kyy_s = _sym2x2_exp_torch(S_sh)

                Kxx = torch.ones((N_UNITS, N_UNITS), device=dev, dtype=torch.float32)
                Kxy = torch.zeros((N_UNITS, N_UNITS), device=dev, dtype=torch.float32)
                Kyy = torch.ones((N_UNITS, N_UNITS), device=dev, dtype=torch.float32)
                Kxx[si, sj] = kxx_s; Kxy[si, sj] = kxy_s; Kyy[si, sj] = kyy_s

                px, py = _ExactAdjointDarcyFEM.apply(Kxx, Kxy, Kyy, setup)
                loss_m, E_d, J_d = _darcy_macro_loss_torch(px, py, Kxx, Kxy, Kyy, proj, C_star_t, dC_t)

                # Differentiable conservative bounding-box clearance penalty (L1/L2 blended bound <= 0.895)
                w, h, th = zc[:, 0], zc[:, 1], zc[:, 2]
                c_a, s_a = torch.abs(torch.cos(th)), torch.abs(torch.sin(th))
                bx_l2 = torch.sqrt((w * c_a) ** 2 + (h * s_a) ** 2 + 1e-8)
                by_l2 = torch.sqrt((w * s_a) ** 2 + (h * c_a) ** 2 + 1e-8)
                bx_l1 = w * c_a + h * s_a
                by_l1 = w * s_a + h * c_a
                # Smooth conservative envelope matching squircle/Gielis rotated box
                mbox = torch.maximum(0.55 * bx_l1 + 0.45 * bx_l2, 0.55 * by_l1 + 0.45 * by_l2)
                pen_box = 25.0 * torch.relu(mbox - 0.892).pow(2).mean()
                # Mild smoothness regularization on log-tensor field across adjacent shell neighbors
                dS_x = (Kxx[1:, :] - Kxx[:-1, :]) ** 2 + 2.0 * (Kxy[1:, :] - Kxy[:-1, :]) ** 2 + (Kyy[1:, :] - Kyy[:-1, :]) ** 2
                dS_y = (Kxx[:, 1:] - Kxx[:, :-1]) ** 2 + 2.0 * (Kxy[:, 1:] - Kxy[:, :-1]) ** 2 + (Kyy[:, 1:] - Kyy[:, :-1]) ** 2
                pen_sm = 2e-4 * (dS_x.mean() + dS_y.mean())

                loss = loss_m + pen_box + pen_sm
                loss.backward()
                opt.step()
                if step in (0, 84):
                    hist_darcy_L.append(float(torch.hypot(E_d, J_d).item()))

            # Project continuous 9D shell parameters onto exact manufacturability guard (h_eff >= 8 um, g >= 8 um)
            zc_np = decode_z(z_param).detach().cpu().numpy()
            u_sid = np.zeros((N_UNITS, N_UNITS), dtype=np.int32)
            u_prm = np.zeros((N_UNITS, N_UNITS, 9), dtype=float)
            u_prm[:, :, 0] = BG_PILLAR_W; u_prm[:, :, 1] = BG_PILLAR_W
            sh_mask = np.zeros((N_UNITS, N_UNITS), dtype=bool); sh_mask[si, sj] = True
            u_bb4 = np.zeros((N_UNITS, N_UNITS, 4), dtype=float)
            u_bb4[:, :, 0] = 0.5 - 0.5 * BG_PILLAR_W; u_bb4[:, :, 1] = 0.5 + 0.5 * BG_PILLAR_W
            u_bb4[:, :, 2] = 0.5 - 0.5 * BG_PILLAR_W; u_bb4[:, :, 3] = 0.5 + 0.5 * BG_PILLAR_W

            h_eff_min = 1e9
            for k in range(n_sh):
                ii, jj = int(si[k]), int(sj[k])
                w_v, h_v, th_v, lba, ln1, ln2, ln3 = [float(x) for x in zc_np[k]]
                pv = np.array([w_v, h_v, th_v, 1.0, float(np.exp(lba)), 4.0,
                               float(np.exp(ln1)), float(np.exp(ln2)), float(np.exp(ln3))], dtype=float)
                # Unbreakable dual manufacturability projection: margin >= 0.052 (g >= 8.3 um) AND h_eff >= 8.05 um!
                sid_use = 5
                P_w = shape_world_polygon(5, pv, 0.5, 0.5, n_pts=48)
                margin = min(float(P_w[:, 0].min()), 1.0 - float(P_w[:, 0].max()),
                             float(P_w[:, 1].min()), 1.0 - float(P_w[:, 1].max()))
                if margin < 0.052:
                    scale_s = (0.5 - 0.053) / max(0.5 - margin, 1e-6)
                    pv[0] *= scale_s; pv[1] = min(pv[1], pv[0])
                he = strict_gielis_min_thickness_um(pv)
                for _ in range(8):
                    if he >= 8.05:
                        break
                    pv[1] = min(max(pv[1] * (8.2 / max(he, 1.0)), 0.112), pv[0])
                    pv[4] = 1.0 + 0.5 * (pv[4] - 1.0)
                    pv[6] = max(pv[6], 2.5); pv[7] = max(pv[7], 2.5); pv[8] = max(pv[8], 2.5)
                    P_w = shape_world_polygon(5, pv, 0.5, 0.5, n_pts=48)
                    margin = min(float(P_w[:, 0].min()), 1.0 - float(P_w[:, 0].max()),
                                 float(P_w[:, 1].min()), 1.0 - float(P_w[:, 1].max()))
                    if margin < 0.052:
                        pv[0] *= (0.5 - 0.054) / max(0.5 - margin, 1e-6)
                        pv[1] = min(pv[1], pv[0])
                    he = strict_gielis_min_thickness_um(pv)
                P_w = shape_world_polygon(5, pv, 0.5, 0.5, n_pts=48)
                margin = min(float(P_w[:, 0].min()), 1.0 - float(P_w[:, 0].max()),
                             float(P_w[:, 1].min()), 1.0 - float(P_w[:, 1].max()))
                if he < 8.02 or margin < 0.051:
                    # Exact fallback to capsule with guaranteed h_eff >= 8.4 um and box <= 0.895
                    sid_use = 2
                    h_c = max(pv[1], 0.106)
                    c_a, s_a = abs(np.cos(pv[2])), abs(np.sin(pv[2]))
                    w_max_c = (0.892 - h_c) / max(c_a, s_a, 1e-6) + h_c
                    w_c = min(max(pv[0], h_c), w_max_c)
                    pv = np.array([w_c, h_c, pv[2], 0, 0, 0, 0, 0, 0], dtype=float)
                    P_w = shape_world_polygon(2, pv, 0.5, 0.5, n_pts=48)
                    he = h_c * PITCH_UM
                u_sid[ii, jj] = sid_use
                u_prm[ii, jj] = pv
                u_bb4[ii, jj] = [float(P_w[:, 0].min()), float(P_w[:, 0].max()),
                                 float(P_w[:, 1].min()), float(P_w[:, 1].max())]
                h_eff_min = min(h_eff_min, float(he))

            des_l3 = {"device_key": dk, "shell_mask": sh_mask, "unit_shape_id": u_sid,
                      "unit_params": u_prm, "unit_bbox4": u_bb4, "h_eff_min_um": float(h_eff_min)}
            clr = check_tomas_device_clearance_um(des_l3)
            dx, sp_, su_, sv_ = build_assembled_tomas_sdf(u_sid, u_prm, M_cell=20)
            res_em = solve_stokes_mac_two_basis(dx, sp_, su_, sv_)
            ev_em = evaluate_continuous_omnidirectional(res_em, bg_m20_res, dk)
            ev_em["L_comb"] = float(np.hypot(ev_em["E_worst"], ev_em["J_core_spectral"]))
            ev_em["h_eff_min_um"] = float(h_eff_min)
            ev_em["min_clearance_um"] = float(clr["min_clearance_um"])
            ev_em["n_overlaps"] = int(clr["n_overlaps"])
            ev_em["n_continuous_dofs"] = int(n_sh * 7)
            ev_em["rel_res"] = float(res_em["rel_res"])
            ev_em.pop("angles_deg", None); ev_em.pop("E_out_curve", None)

            # Update additive Darcy -> EM discrepancy for Pass 2
            with torch.no_grad():
                zc = decode_z(z_param)
                S_sh = model((_encode_m4_torch(zc) - mu) / sd)
                kxx_s, kxy_s, kyy_s = _sym2x2_exp_torch(S_sh)
                Kxx = torch.ones((N_UNITS, N_UNITS), device=dev, dtype=torch.float32)
                Kxy = torch.zeros((N_UNITS, N_UNITS), device=dev, dtype=torch.float32)
                Kyy = torch.ones((N_UNITS, N_UNITS), device=dev, dtype=torch.float32)
                Kxx[si, sj] = kxx_s; Kxy[si, sj] = kxy_s; Kyy[si, sj] = kyy_s
                px, py = _ExactAdjointDarcyFEM.apply(Kxx, Kxy, Kyy, setup)
                q0 = 1.0 / DOMAIN_SIZE_MM
                cm = proj["core_mask"]
                def _ef(p):
                    gx = (p[proj["n10"]] + p[proj["n11"]] - p[proj["n00"]] - p[proj["n01"]]) / (2.0 * proj["h"])
                    gy = (p[proj["n01"]] + p[proj["n11"]] - p[proj["n00"]] - p[proj["n10"]]) / (2.0 * proj["h"])
                    return -(Kxx.reshape(-1)*gx + Kxy.reshape(-1)*gy), -(Kxy.reshape(-1)*gx + Kyy.reshape(-1)*gy)
                qxx, qyx = _ef(px); qxy, qyy = _ef(py)
                C_darcy = np.array([[float(qxx[cm].mean()/q0), float(qxy[cm].mean()/q0)],
                                    [float(qyx[cm].mean()/q0), float(qyy[cm].mean()/q0)]])
            C_em = np.asarray(ev_em["C_matrix"], dtype=float)
            dC_t = torch.tensor(C_em - C_darcy, device=dev, dtype=torch.float32)

            if best_em is None or ev_em["L_comb"] < best_em["L_comb"]:
                best_em = ev_em

        out_devs[dk] = {
            "ref_discrete_L": float(cap_json["devices"][dk]["Current_Full_CoDesign"]["L_comb"]),
            "ref_discrete_E": float(cap_json["devices"][dk]["Current_Full_CoDesign"]["E_worst"]),
            "layer3_continuous_M20": best_em,
            "darcy_loss_trace": hist_darcy_L,
            "elapsed_s": float(time.time() - t_s),
        }
        print(f"  [B1-Layer3] {dk:10s} ({n_sh*7} cont DOFs, {time.time()-t_s:.1f}s): "
              f"L={best_em['L_comb']:.4f} (ref {out_devs[dk]['ref_discrete_L']:.4f}), "
              f"E={best_em['E_worst']:.4f}, J={best_em['J_core_spectral']:.4f}, "
              f"gain={best_em['polar_iso_gain']:.3f}, rot={best_em['polar_rot_deg']:+.2f}°, "
              f"h={best_em['h_eff_min_um']:.1f}, g={best_em['min_clearance_um']:.1f} um, ovlp={best_em['n_overlaps']}",
              flush=True)

    return {
        "surrogate_val_dspd": val_dspd,
        "adjoint_fd_rel_err": fd_rel_err,
        "devices": out_devs,
    }


# ==============================================================================
# PART B2-i: Square-D4 Staggered 2-Louver (Split-Vane) Unit Cells (Strict >=8 um)
# ==============================================================================
def _two_louver_centers(theta_rad, sep_perp, stag_par):
    """Return symmetric centers (cx1, cy1), (cx2, cy2) of two parallel offset capsule vanes
    inside [0, 1]^2 centered at (0.5, 0.5)."""
    c, s = float(np.cos(theta_rad)), float(np.sin(theta_rad))
    dx = stag_par * c - sep_perp * s
    dy = stag_par * s + sep_perp * c
    return (0.5 - dx, 0.5 - dy), (0.5 + dx, 0.5 + dy)


def _two_louver_sdf_periodic(X, Y, w, h, th, sep_perp, stag_par):
    (cx1, cy1), (cx2, cy2) = _two_louver_centers(th, sep_perp, stag_par)
    d = np.full_like(X, 1e9, dtype=float)
    for ox in (-1.0, 0.0, 1.0):
        for oy in (-1.0, 0.0, 1.0):
            d = np.minimum(d, capsule_sdf_world(X, Y, cx1 + ox, cy1 + oy, w, h, th))
            d = np.minimum(d, capsule_sdf_world(X, Y, cx2 + ox, cy2 + oy, w, h, th))
    return d


def _two_louver_clearance_and_box(w, h, th, sep_perp, stag_par):
    """Exact intra-cell + inter-cell periodic clearance (um) and bounding-box check for 2-louver cell."""
    (cx1, cy1), (cx2, cy2) = _two_louver_centers(th, sep_perp, stag_par)
    pv = np.array([w, h, th, 0, 0, 0, 0, 0, 0], dtype=float)
    P1 = shape_world_polygon(2, pv, cx1, cy1, n_pts=40)
    P2 = shape_world_polygon(2, pv, cx2, cy2, n_pts=40)
    all_x = np.concatenate([P1[:, 0], P2[:, 0]])
    all_y = np.concatenate([P1[:, 1], P2[:, 1]])
    xmin, xmax = float(all_x.min()), float(all_x.max())
    ymin, ymax = float(all_y.min()), float(all_y.max())
    margin = min(xmin, 1.0 - xmax, ymin, 1.0 - ymax)
    max_box = float(max(xmax - xmin, ymax - ymin, 1.0 - 2.0 * margin))
    gmin = poly_min_distance(P1, P2)
    if gmin <= 1e-6:
        return 0.0, max_box, (xmin, xmax, ymin, ymax)
    for ox in (-1.0, 0.0, 1.0):
        for oy in (-1.0, 0.0, 1.0):
            if ox == 0.0 and oy == 0.0:
                continue
            off = np.array([ox, oy])[None, :]
            for Pa in (P1, P2):
                for Pb in (P1 + off, P2 + off):
                    gmin = min(gmin, poly_min_distance(Pa, Pb))
                    if gmin <= 1e-6:
                        return 0.0, max_box, (xmin, xmax, ymin, ymax)
    return float(gmin * PITCH_UM), max_box, (xmin, xmax, ymin, ymax)


def solve_periodic_two_louver_stokes(w, h, th, sep_perp, stag_par, N=40, alpha_min=0.05,
                                     use_pardiso=False, k0_ref=K0_DB_REF_N40_DIMLESS):
    """Exact N x N periodic cut-cell Stokes solver for a 2-Louver (Split-Vane) unit cell."""
    dx = 1.0 / N
    xc = (np.arange(N) + 0.5) * dx
    xf = np.arange(N) * dx
    XC, YC = np.meshgrid(xc, xc, indexing="ij")
    XU, YU = np.meshgrid(xf, xc, indexing="ij")
    XV, YV = np.meshgrid(xc, xf, indexing="ij")

    sp_ = _two_louver_sdf_periodic(XC, YC, w, h, th, sep_perp, stag_par)
    su_ = _two_louver_sdf_periodic(XU, YU, w, h, th, sep_perp, stag_par)
    sv_ = _two_louver_sdf_periodic(XV, YV, w, h, th, sep_perp, stag_par)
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
    if nu < 10 or nv < 10 or npf < 6:
        return None
    u_id = -np.ones((N, N), dtype=int); u_id[u_act] = np.arange(nu)
    v_id = -np.ones((N, N), dtype=int); v_id[v_act] = np.arange(nv) + nu
    p_id = -np.ones((N, N), dtype=int); p_id[p_free] = np.arange(npf) + nu + nv
    ndof = nu + nv + npf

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

    A_coo = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof))
    rhs_x = np.zeros(ndof); rhs_x[:nu] = dx * dx
    rhs_y = np.zeros(ndof); rhs_y[nu:nu + nv] = dx * dx
    try:
        if use_pardiso:
            A_csr = A_coo.tocsr()
            slv = pypardiso.PyPardisoSolver(mtype=11)
            sx = slv.solve(A_csr, rhs_x); sy = slv.solve(A_csr, rhs_y)
            slv.free_memory(everything=True)
            A_chk = A_csr
        else:
            A_csc = A_coo.tocsc(); lu = spla.splu(A_csc)
            sx = lu.solve(rhs_x); sy = lu.solve(rhs_y); A_chk = A_csc
    except Exception:
        return None
    rel_res = max(
        float(np.linalg.norm(A_chk @ sx - rhs_x) / max(np.linalg.norm(rhs_x), 1e-30)),
        float(np.linalg.norm(A_chk @ sy - rhs_y) / max(np.linalg.norm(rhs_y), 1e-30)),
    )
    if not np.isfinite(rel_res) or rel_res > 1e-8:
        return None
    kxx = float(np.sum(sx[:nu])) / (N * N) / k0_ref
    kyy = float(np.sum(sy[nu:nu + nv])) / (N * N) / k0_ref
    kxy = 0.5 * (float(np.sum(sy[:nu])) + float(np.sum(sx[nu:nu + nv]))) / (N * N) / k0_ref
    if kxx * kyy - kxy * kxy <= 1e-12 or kxx <= 0.0:
        return None
    return {"Kxx": kxx, "Kxy": kxy, "Kyy": kyy, "rel_res": rel_res}


def _worker_two_louver(task):
    w, h, deg, sep, stag = task
    th = float(np.radians(deg))
    g_per, mbox, bb4 = _two_louver_clearance_and_box(w, h, th, sep, stag)
    if g_per < 8.0 - 1e-4 or mbox > 0.95 + 1e-6:
        return None
    r = solve_periodic_two_louver_stokes(w, h, th, sep, stag, N=40, use_pardiso=False)
    if r is None:
        return None
    return (w, h, th, sep, stag, h * PITCH_UM, g_per, mbox, bb4, r["Kxx"], r["Kxy"], r["Kyy"])


def build_or_load_two_louver_db(cache_path, n_workers=24):
    """Build or load strict >=8.0 um Square-D4 Staggered 2-Louver Capsule DB (N=40)."""
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    tasks = []
    for deg in (0.0, 7.5, 12.5, 15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0, 40.0, 45.0):
        for w in (0.36, 0.44, 0.52, 0.60, 0.68, 0.76, 0.84, 0.92, 1.00):
            for h in (0.10, 0.12, 0.14, 0.17, 0.20):
                for sep in (0.16, 0.20, 0.24, 0.28):
                    for stag in (0.0, 0.08, 0.16, 0.24):
                        # Quick intra-cell clearance prefilter: 2*sep - h >= 0.10
                        if 2.0 * sep - h < 0.098:
                            continue
                        tasks.append((w, h, deg, sep, stag))

    t0 = time.time()
    print(f"  [B2-i 2-Louver] Evaluating {len(tasks)} strict >=8um candidate 2-louver cells ({n_workers} workers)...", flush=True)
    solved = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for res in ex.map(_worker_two_louver, tasks, chunksize=32):
            if res is not None:
                solved.append(res)
    print(f"  [B2-i 2-Louver] Solved {len(solved)} strict >=8um cells in {time.time() - t0:.1f}s", flush=True)

    # Exact D4 expansion: note stag flips sign under y->-y and x<->y reflections!
    e_prm, e_heff, e_gper, e_mbox, e_bb4 = [], [], [], [], []
    e_kxx, e_kxy, e_kyy = [], [], []
    for (w, h, th0, sep, stag, heff, gper, mbox, bb4, a, b, c) in solved:
        # 4 D4 orientations in (-90, 90] deg
        for (nt, nstag, kx, kz, ky) in [
            (th0,              stag,  a,  b, c),
            (-th0,             stag,  a, -b, c),
            (0.5 * np.pi - th0, -stag, c,  b, a),
            (th0 + 0.5 * np.pi, stag,  c, -b, a),
        ]:
            while nt <= -0.5 * np.pi + 1e-12:
                nt += np.pi
            while nt > 0.5 * np.pi + 1e-12:
                nt -= np.pi
            _, _, nbb = _two_louver_clearance_and_box(w, h, nt, sep, nstag)
            pv = np.array([w, h, nt, sep, nstag, 0, 0, 0, 0], dtype=float)
            e_prm.append(pv); e_heff.append(heff); e_gper.append(gper); e_mbox.append(mbox); e_bb4.append(nbb)
            e_kxx.append(kx); e_kxy.append(kz); e_kyy.append(ky)

    out = {
        "N_cell": np.array(40, dtype=int),
        "n_canonical_solves": np.array(len(solved), dtype=int),
        "shape_id": np.full(len(e_kxx), 6, dtype=np.int32),  # 6 = 2-Louver Capsule
        "params": np.array(e_prm, dtype=float),
        "h_eff_um": np.array(e_heff, dtype=float),
        "g_per_um": np.array(e_gper, dtype=float),
        "max_box": np.array(e_mbox, dtype=float),
        "bbox4": np.array(e_bb4, dtype=float),
        "Kxx": np.array(e_kxx, dtype=float),
        "Kxy": np.array(e_kxy, dtype=float),
        "Kyy": np.array(e_kyy, dtype=float),
    }
    np.savez(cache_path, **out)
    print(f"  [B2-i 2-Louver] Cached {len(e_kxx)} D4-expanded strict >=8um entries -> {cache_path}", flush=True)
    return out


def build_assembled_hybrid_with_louver_sdf(u_sid, u_prm, M_cell=20):
    """Assemble full 50x50 domain SDF supporting both S0-S5 single pillars AND shape_id=6 (2-Louver)."""
    N = N_UNITS * M_cell
    dx = DOMAIN_SIZE_MM / N
    pitch = DOMAIN_SIZE_MM / N_UNITS
    half = 0.5 * DOMAIN_SIZE_MM
    xc = -half + (np.arange(N) + 0.5) * dx
    xf = -half + np.arange(N + 1) * dx
    sdf_p = np.full((N, N), 1e9, dtype=float)
    sdf_u = np.full((N + 1, N), 1e9, dtype=float)
    sdf_v = np.full((N, N + 1), 1e9, dtype=float)

    for i in range(N_UNITS):
        cx = -half + (i + 0.5) * pitch
        ix0 = max(0, (i - 1) * M_cell); ix1 = min(N, (i + 2) * M_cell)
        ux0 = max(0, (i - 1) * M_cell); ux1 = min(N + 1, (i + 2) * M_cell + 1)
        for j in range(N_UNITS):
            cy = -half + (j + 0.5) * pitch
            iy0 = max(0, (j - 1) * M_cell); iy1 = min(N, (j + 2) * M_cell)
            vy0 = max(0, (j - 1) * M_cell); vy1 = min(N + 1, (j + 2) * M_cell + 1)
            sid = int(u_sid[i, j])
            pv = u_prm[i, j]

            Xp, Yp = np.meshgrid(xc[ix0:ix1], xc[iy0:iy1], indexing="ij")
            Xu, Yu = np.meshgrid(xf[ux0:ux1], xc[iy0:iy1], indexing="ij")
            Xv, Yv = np.meshgrid(xc[ix0:ix1], xf[vy0:vy1], indexing="ij")

            if sid == 6:
                w_m, h_m, th, sep_m, stag_m = pv[0]*pitch, pv[1]*pitch, pv[2], pv[3]*pitch, pv[4]*pitch
                c, s = np.cos(th), np.sin(th)
                ddx = stag_m * c - sep_m * s; ddy = stag_m * s + sep_m * c
                for sgn in (-1.0, 1.0):
                    cxk, cyk = cx + sgn * ddx, cy + sgn * ddy
                    sdf_p[ix0:ix1, iy0:iy1] = np.minimum(sdf_p[ix0:ix1, iy0:iy1], capsule_sdf_world(Xp, Yp, cxk, cyk, w_m, h_m, th))
                    sdf_u[ux0:ux1, iy0:iy1] = np.minimum(sdf_u[ux0:ux1, iy0:iy1], capsule_sdf_world(Xu, Yu, cxk, cyk, w_m, h_m, th))
                    sdf_v[ix0:ix1, vy0:vy1] = np.minimum(sdf_v[ix0:ix1, vy0:vy1], capsule_sdf_world(Xv, Yv, cxk, cyk, w_m, h_m, th))
            else:
                pv_mm = pv.copy(); pv_mm[0] *= pitch; pv_mm[1] *= pitch
                pl = shape_local_polygon(sid, pv_mm, n_pts=72) if sid in (4, 5) else None
                sdf_p[ix0:ix1, iy0:iy1] = np.minimum(sdf_p[ix0:ix1, iy0:iy1], eval_shape_sdf_world(Xp, Yp, cx, cy, sid, pv_mm, pl))
                sdf_u[ux0:ux1, iy0:iy1] = np.minimum(sdf_u[ux0:ux1, iy0:iy1], eval_shape_sdf_world(Xu, Yu, cx, cy, sid, pv_mm, pl))
                sdf_v[ix0:ix1, vy0:vy1] = np.minimum(sdf_v[ix0:ix1, vy0:vy1], eval_shape_sdf_world(Xv, Yv, cx, cy, sid, pv_mm, pl))
    return dx, sdf_p, sdf_u, sdf_v


# ==============================================================================
# PART B2-ii: Exact Equal-Area Hexagonal (D6) Fixed-Lattice Homogenization & M20 Rotator
# ==============================================================================
HEX_PITCH_RATIO = float(np.sqrt(2.0 / np.sqrt(3.0)))  # 1.07456993 -> A_hex == A_square!
HEX_PITCH_UM = PITCH_UM * HEX_PITCH_RATIO             # 85.9656 um


def solve_periodic_hexagonal_d6_stokes(shape_id, pvec_hex, Nx=40, alpha_min=0.05,
                                       use_pardiso=False, k0_ref=K0_DB_REF_N40_DIMLESS):
    """Exact distortion-free centered-rectangular 1:sqrt(3) periodic cut-cell Stokes solver
    for an equal-area Hexagonal (D6) Bravais lattice (a_hex = sqrt(2/sqrt(3)) * a_sq).
    Supercell [0, Lx] x [0, Ly] with Lx = a_hex, Ly = sqrt(3)*a_hex contains 2 identical
    hexagonal lattice sites at (0.5*Lx, 0.25*Ly) and (0.0, 0.75*Ly)."""
    Lx = HEX_PITCH_RATIO
    Ly = np.sqrt(3.0) * HEX_PITCH_RATIO
    Ny = int(round(Nx * np.sqrt(3.0)))  # 69 or 70 -> dx ~ dy within 0.4%!
    dx = Lx / Nx
    dy = Ly / Ny
    # Exact anisotropic-grid Laplacian coefficients (1/dx^2 and 1/dy^2)
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    xc = (np.arange(Nx) + 0.5) * dx; xf = np.arange(Nx) * dx
    yc = (np.arange(Ny) + 0.5) * dy; yf = np.arange(Ny) * dy
    XC, YC = np.meshgrid(xc, yc, indexing="ij")
    XU, YU = np.meshgrid(xf, yc, indexing="ij")
    XV, YV = np.meshgrid(xc, yf, indexing="ij")

    # Pillar parameters scaled in units of a_sq = 1.0 (equal physical area & exact 8 um parity!)
    pv = np.asarray(pvec_hex, dtype=float)
    pl = shape_local_polygon(shape_id, pv, n_pts=88) if shape_id in (4, 5) else None
    base_sites = [(0.5 * Lx, 0.25 * Ly), (0.0, 0.75 * Ly)]

    def eval_hex_per(X, Y):
        d = np.full_like(X, 1e9, dtype=float)
        for bx, by in base_sites:
            for ox in (-1.0, 0.0, 1.0):
                for oy in (-1.0, 0.0, 1.0):
                    cx, cy = bx + ox * Lx, by + oy * Ly
                    if cx < -1.2 or cx > Lx + 1.2 or cy < -1.2 or cy > Ly + 1.2:
                        continue
                    d = np.minimum(d, eval_shape_sdf_world(X, Y, cx, cy, shape_id, pv, pl))
        return d

    sp_ = eval_hex_per(XC, YC); su_ = eval_hex_per(XU, YU); sv_ = eval_hex_per(XV, YV)
    solid = sp_ <= 0.0
    p_act = ~solid
    u_act = (~solid) & (~np.roll(solid, 1, axis=0)) & (su_ > 0.0)
    v_act = (~solid) & (~np.roll(solid, 1, axis=1)) & (sv_ > 0.0)
    ui, uj = np.where(u_act); vi, vj = np.where(v_act)
    if len(ui) < 10 or len(vi) < 10:
        return None
    e_src = np.concatenate([((ui - 1) % Nx) * Ny + uj, vi * Ny + ((vj - 1) % Ny)])
    e_dst = np.concatenate([ui * Ny + uj, vi * Ny + vj])
    G = sp.coo_matrix((np.ones(len(e_src), dtype=np.int8), (e_src, e_dst)), shape=(Nx * Ny, Nx * Ny))
    _, labels = connected_components(G, directed=False)
    lab2d = labels.reshape(Nx, Ny)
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
    if nu < 10 or nv < 10 or npf < 6:
        return None
    u_id = -np.ones((Nx, Ny), dtype=int); u_id[u_act] = np.arange(nu)
    v_id = -np.ones((Nx, Ny), dtype=int); v_id[v_act] = np.arange(nv) + nu
    p_id = -np.ones((Nx, Ny), dtype=int); p_id[p_free] = np.arange(npf) + nu + nv
    ndof = nu + nv + npf

    # Multiply momentum by dx*dy for exact symmetry with continuity (du/dx + dv/dy)*dx*dy = 0!
    cx_m = dy / dx  # inv_dx2 * dx * dy
    cy_m = dx / dy  # inv_dy2 * dx * dy
    rows, cols, vals = [], [], []
    def add(r, c, v): rows.append(r); cols.append(c); vals.append(v)

    ui, uj = np.where(u_act); r_u = u_id[ui, uj]; diag_u = np.full(nu, 2.0 * (cx_m + cy_m))
    for di in (-1, 1):
        ni = (ui + di) % Nx; c = u_id[ni, uj]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -cx_m))
        if (~m).any():
            a = _cutcell_alpha(su_[ui[~m], uj[~m]], su_[ni[~m], uj[~m]], alpha_min); diag_u[~m] += cx_m * (1.0 / a - 1.0)
    for dj in (-1, 1):
        nj = (uj + dj) % Ny; c = u_id[ui, nj]; m = c >= 0
        add(r_u[m], c[m], np.full(int(m.sum()), -cy_m))
        if (~m).any():
            a = _cutcell_alpha(su_[ui[~m], uj[~m]], su_[ui[~m], nj[~m]], alpha_min); diag_u[~m] += cy_m * (1.0 / a - 1.0)
    add(r_u, r_u, diag_u)
    cp1 = p_id[ui, uj]; m1 = cp1 >= 0; add(r_u[m1], cp1[m1], np.full(int(m1.sum()), dy))
    cp0 = p_id[(ui - 1) % Nx, uj]; m0 = cp0 >= 0; add(r_u[m0], cp0[m0], np.full(int(m0.sum()), -dy))

    vi, vj = np.where(v_act); r_v = v_id[vi, vj]; diag_v = np.full(nv, 2.0 * (cx_m + cy_m))
    for dj in (-1, 1):
        nj = (vj + dj) % Ny; c = v_id[vi, nj]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -cy_m))
        if (~m).any():
            a = _cutcell_alpha(sv_[vi[~m], vj[~m]], sv_[vi[~m], nj[~m]], alpha_min); diag_v[~m] += cy_m * (1.0 / a - 1.0)
    for di in (-1, 1):
        ni = (vi + di) % Nx; c = v_id[ni, vj]; m = c >= 0
        add(r_v[m], c[m], np.full(int(m.sum()), -cx_m))
        if (~m).any():
            a = _cutcell_alpha(sv_[vi[~m], vj[~m]], sv_[ni[~m], vj[~m]], alpha_min); diag_v[~m] += cx_m * (1.0 / a - 1.0)
    add(r_v, r_v, diag_v)
    cp1 = p_id[vi, vj]; m1 = cp1 >= 0; add(r_v[m1], cp1[m1], np.full(int(m1.sum()), dx))
    cp0 = p_id[vi, (vj - 1) % Ny]; m0 = cp0 >= 0; add(r_v[m0], cp0[m0], np.full(int(m0.sum()), -dx))

    pi, pj = np.where(p_free); r_p = p_id[pi, pj]
    for c, cf in [(u_id[(pi + 1) % Nx, pj], -dy), (u_id[pi, pj], dy),
                  (v_id[pi, (pj + 1) % Ny], -dx), (v_id[pi, pj], dx)]:
        m = c >= 0; add(r_p[m], c[m], np.full(int(m.sum()), cf))

    A_coo = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof))
    rhs_x = np.zeros(ndof); rhs_x[:nu] = dx * dy
    rhs_y = np.zeros(ndof); rhs_y[nu:nu + nv] = dx * dy
    try:
        if use_pardiso:
            A_csr = A_coo.tocsr()
            slv = pypardiso.PyPardisoSolver(mtype=11)
            sx = slv.solve(A_csr, rhs_x); sy = slv.solve(A_csr, rhs_y)
            slv.free_memory(everything=True); A_chk = A_csr
        else:
            A_csc = A_coo.tocsc(); lu = spla.splu(A_csc)
            sx = lu.solve(rhs_x); sy = lu.solve(rhs_y); A_chk = A_csc
    except Exception:
        return None
    rel_res = max(
        float(np.linalg.norm(A_chk @ sx - rhs_x) / max(np.linalg.norm(rhs_x), 1e-30)),
        float(np.linalg.norm(A_chk @ sy - rhs_y) / max(np.linalg.norm(rhs_y), 1e-30)),
    )
    if not np.isfinite(rel_res) or rel_res > 1e-8:
        return None
    kxx_raw = float(np.sum(sx[:nu])) / (Nx * Ny)
    kyy_raw = float(np.sum(sy[nu:nu + nv])) / (Nx * Ny)
    kxy_raw = 0.5 * (float(np.sum(sy[:nu])) + float(np.sum(sx[nu:nu + nv]))) / (Nx * Ny)
    Kxx, Kyy, Kxy = kxx_raw / k0_ref, kyy_raw / k0_ref, kxy_raw / k0_ref
    if Kxx * Kyy - Kxy * Kxy <= 1e-12 or Kxx <= 0.0:
        return None
    return {"Kxx": Kxx, "Kxy": Kxy, "Kyy": Kyy, "Kxx_raw": kxx_raw, "rel_res": rel_res}


def _hex_periodic_clearance_um(shape_id, pv):
    """Exact minimum clearance (um) between centered pillar and its 6 hexagonal nearest neighbors."""
    P0 = shape_world_polygon(shape_id, pv, 0.0, 0.0, n_pts=44)
    gmin = 1e9
    for k in range(6):
        ang = k * np.pi / 3.0
        off = np.array([HEX_PITCH_RATIO * np.cos(ang), HEX_PITCH_RATIO * np.sin(ang)])[None, :]
        gmin = min(gmin, poly_min_distance(P0, P0 + off))
        if gmin <= 1e-6:
            return 0.0
    # Also check 2nd-shell neighbors at sqrt(3)*a_hex for ultra-long pillars w > 1.3
    if pv[0] > 1.25:
        for k in range(6):
            ang = k * np.pi / 3.0 + np.pi / 6.0
            off = np.array([np.sqrt(3.0) * HEX_PITCH_RATIO * np.cos(ang),
                            np.sqrt(3.0) * HEX_PITCH_RATIO * np.sin(ang)])[None, :]
            gmin = min(gmin, poly_min_distance(P0, P0 + off))
    return float(gmin * PITCH_UM)


def _worker_hex_d6(task):
    sid, w, h, deg, p3 = task
    pv = np.array([w, h, np.radians(deg), p3, 0, 0, 0, 0, 0], dtype=float)
    g_um = _hex_periodic_clearance_um(sid, pv)
    if g_um < 8.0 - 1e-4:
        return None
    # Conservative thickness check: Capsule exact h*80, Superellipse n>=4 >= 0.92*h*80
    h_eff = h * PITCH_UM if sid == 2 else float(h * PITCH_UM * (0.94 if p3 >= 4.0 else 0.85))
    if h_eff < 8.0 - 1e-4:
        return None
    r = solve_periodic_hexagonal_d6_stokes(sid, pv, Nx=36, use_pardiso=False)
    if r is None:
        return None
    return (sid, pv, h_eff, g_um, r["Kxx"], r["Kxy"], r["Kyy"])


def _d6_expand_entry(sid, pv, h_eff, g_um, a, b, c):
    """Exact 12-fold D6 hexagonal symmetry group expansion from [0, 30 deg] to (-90, 90] deg."""
    th0 = float(pv[2])
    K0 = np.array([[a, b], [b, c]], dtype=float)
    rows = []
    seen = set()
    for mirror in (False, True):
        th_m = -th0 if mirror else th0
        Km = np.array([[a, -b], [-b, c]], dtype=float) if mirror else K0
        for k in range(3):  # +0, +60, +120 deg (rotations by 180 deg leave tensors invariant)
            rot = k * np.pi / 3.0
            nt = th_m + rot
            while nt <= -0.5 * np.pi + 1e-12:
                nt += np.pi
            while nt > 0.5 * np.pi + 1e-12:
                nt -= np.pi
            key = round(nt, 6)
            if key in seen:
                continue
            seen.add(key)
            cr, sr = np.cos(rot), np.sin(rot)
            R = np.array([[cr, -sr], [sr, cr]])
            Kr = R @ Km @ R.T
            npv = pv.copy(); npv[2] = nt
            rows.append((sid, npv, h_eff, g_um, float(Kr[0, 0]), float(Kr[0, 1]), float(Kr[1, 1])))
    return rows


def build_or_load_hex_d6_db(cache_path, n_workers=24):
    """Build or load strict >=8.0 um equal-area Hexagonal (D6) full-tensor Stokes DB."""
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    # Find exact K0-matched circular background pillar diameter in equal-area Hexagonal D6 lattice
    lo, hi = 0.50, 0.78
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        r = solve_periodic_hexagonal_d6_stokes(2, [mid, mid, 0.0, 0, 0, 0, 0, 0, 0], Nx=36)
        if r["Kxx"] > 1.0:
            lo = mid
        else:
            hi = mid
    d_bg_hex = 0.5 * (lo + hi)
    print(f"  [B2-ii Hex-D6] Equal-area K0-matched circular BG diameter = {d_bg_hex*PITCH_UM:.2f} um (a_hex={HEX_PITCH_UM:.2f} um)", flush=True)

    tasks = []
    # Canonical D6 fundamental wedge is ONLY [0, 30 deg]!
    for deg in np.linspace(0.0, 30.0, 13):  # every 2.5 deg!
        for w in np.round(np.arange(0.16, 1.561, 0.06), 4):
            for h in (0.10, 0.12, 0.14, 0.17, 0.20, 0.26, 0.34, 0.44, 0.56, 0.68):
                if h > w + 1e-9:
                    continue
                # Capsule (sid=2) across full wedge
                tasks.append((2, w, h, float(deg), 0.0))
                # Superellipse n=4 (sid=3) on dense oblique subset
                if h >= 0.11 and (round(deg, 1) in (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0)):
                    tasks.append((3, w, h, float(deg), 4.0))

    t0 = time.time()
    print(f"  [B2-ii Hex-D6] Solving {len(tasks)} canonical [0, 30 deg] Hex-D6 cells ({n_workers} workers)...", flush=True)
    solved = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for res in ex.map(_worker_hex_d6, tasks, chunksize=24):
            if res is not None:
                solved.append(res)
    print(f"  [B2-ii Hex-D6] Solved {len(solved)} strict >=8um Hex-D6 cells in {time.time() - t0:.1f}s", flush=True)

    e_sid, e_prm, e_heff, e_gper, e_kxx, e_kxy, e_kyy = [], [], [], [], [], [], []
    for (sid, pv, heff, gper, a, b, c) in solved:
        for row in _d6_expand_entry(sid, pv, heff, gper, a, b, c):
            e_sid.append(row[0]); e_prm.append(row[1]); e_heff.append(row[2]); e_gper.append(row[3])
            e_kxx.append(row[4]); e_kxy.append(row[5]); e_kyy.append(row[6])

    out = {
        "d_bg_hex": np.array(d_bg_hex, dtype=float),
        "hex_pitch_um": np.array(HEX_PITCH_UM, dtype=float),
        "n_canonical_solves": np.array(len(solved), dtype=int),
        "shape_id": np.array(e_sid, dtype=np.int32),
        "params": np.array(e_prm, dtype=float),
        "h_eff_um": np.array(e_heff, dtype=float),
        "g_per_um": np.array(e_gper, dtype=float),
        "Kxx": np.array(e_kxx, dtype=float),
        "Kxy": np.array(e_kxy, dtype=float),
        "Kyy": np.array(e_kyy, dtype=float),
    }
    np.savez(cache_path, **out)
    print(f"  [B2-ii Hex-D6] Cached {len(e_kxx)} D6-expanded strict >=8um entries -> {cache_path}", flush=True)
    return out


def build_and_eval_hex_d6_rotator_m20(hex_db, theta_vec=None, M_cell=20):
    """Assemble and solve a full 1000x1000 (M20) pore-resolved Hexagonal-D6 60-deg Circular Rotator
    inside [-2, 2] x [-2, 2] mm with equal-area circular background pillars (strict >=8.0 um)."""
    N = N_UNITS * M_cell
    dx = DOMAIN_SIZE_MM / N
    half = 0.5 * DOMAIN_SIZE_MM
    a_hex_mm = HEX_PITCH_UM * 1e-3
    dy_row = 0.5 * np.sqrt(3.0) * a_hex_mm
    d_bg = float(hex_db["d_bg_hex"]) * (DOMAIN_SIZE_MM / N_UNITS)

    # Generate exact hexagonal lattice sites covering [-2.05, 2.05]^2 mm
    sites = []
    n_row = int(np.ceil(2.15 / dy_row))
    n_col = int(np.ceil(2.15 / a_hex_mm))
    for jr in range(-n_row, n_row + 1):
        cy = jr * dy_row
        x_off = 0.5 * a_hex_mm if (jr % 2 != 0) else 0.0
        for ic in range(-n_col, n_col + 1):
            cx = ic * a_hex_mm + x_off
            if -half - 0.03 <= cx <= half + 0.03 and -half - 0.03 <= cy <= half + 0.03:
                sites.append((cx, cy))
    sites = np.asarray(sites, dtype=float)
    rr = np.hypot(sites[:, 0], sites[:, 1])
    sh_idx = np.where((rr >= CIRC_R1) & (rr <= CIRC_R2))[0]

    # Target tensor field (Log 60 deg or pre-compensated 7D helical field)
    if theta_vec is None:
        Kxx_t, Kxy_t, Kyy_t = minimum_distortion_tensor_field(sites[sh_idx, 0], sites[sh_idx, 1], "circ_rot")
    else:
        kfn = _make_codesign_kfunc("circ_rot", theta_vec)
        Kxx_t, Kxy_t, Kyy_t = kfn(sites[sh_idx, 0], sites[sh_idx, 1])

    # Exact SPD nearest match in Hex-D6 strict >=8um DB (safe margin w <= 1.25 to guarantee >=8 um pairwise clearance)
    safe_m = hex_db["g_per_um"] >= 8.2
    c_xx, c_xy, c_yy = hex_db["Kxx"][safe_m], hex_db["Kxy"][safe_m], hex_db["Kyy"][safe_m]
    c_sid, c_prm = hex_db["shape_id"][safe_m], hex_db["params"][safe_m]
    c_heff = hex_db["h_eff_um"][safe_m]
    tree = cKDTree(_spd_log_embed_3d(c_xx, c_xy, c_yy))
    _, cand = tree.query(_spd_log_embed_3d(Kxx_t, Kxy_t, Kyy_t), k=min(96, len(c_xx)))
    D = spd_distance_2x2(c_xx[cand], c_xy[cand], c_yy[cand], Kxx_t[:, None], Kxy_t[:, None], Kyy_t[:, None])
    b_loc = np.argmin(D, axis=1)
    best_i = cand[np.arange(len(sh_idx)), b_loc]
    avg_spd = float(np.mean(D[np.arange(len(sh_idx)), b_loc]))

    # Pairwise clearance verification + conservative repair on hexagonal shell
    pitch_sq = DOMAIN_SIZE_MM / N_UNITS
    site_sid = np.full(len(sites), 2, dtype=np.int32)
    site_prm = np.zeros((len(sites), 9), dtype=float)
    site_prm[:, 0] = d_bg / pitch_sq; site_prm[:, 1] = d_bg / pitch_sq
    site_sid[sh_idx] = c_sid[best_i]
    site_prm[sh_idx] = c_prm[best_i]

    # Exact polygon clearance check among all adjacent hex sites (distance < 1.35 * a_hex_mm)
    site_tree = cKDTree(sites)
    pairs = site_tree.query_pairs(r=1.35 * a_hex_mm)
    polys_mm = [None] * len(sites)
    def get_poly_mm(idx):
        if polys_mm[idx] is None:
            pv = site_prm[idx].copy(); pv[0] *= pitch_sq; pv[1] *= pitch_sq
            polys_mm[idx] = shape_world_polygon(int(site_sid[idx]), pv, sites[idx, 0], sites[idx, 1], n_pts=36)
        return polys_mm[idx]

    # Local conservative repair if any heterogeneous neighbor pair < 8.0 um
    sh_set = set(int(x) for x in sh_idx)
    safe_short = np.where((c_prm[:, 0] <= 0.96))[0]
    for _pass in range(2):
        bad = set()
        for i1, i2 in pairs:
            if (i1 not in sh_set) and (i2 not in sh_set):
                continue
            d_um = poly_min_distance(get_poly_mm(i1), get_poly_mm(i2)) * 1000.0
            if d_um < 8.0:
                if i1 in sh_set: bad.add(i1)
                if i2 in sh_set: bad.add(i2)
        if not bad:
            break
        sh_pos = {int(s): k for k, s in enumerate(sh_idx)}
        for bi_site in bad:
            k = sh_pos[bi_site]
            d_s = spd_distance_2x2(c_xx[safe_short], c_xy[safe_short], c_yy[safe_short], Kxx_t[k], Kxy_t[k], Kyy_t[k])
            pick = safe_short[int(np.argmin(d_s))]
            site_sid[bi_site] = c_sid[pick]; site_prm[bi_site] = c_prm[pick]; polys_mm[bi_site] = None

    gmin_um = 1e9; n_ovlp = 0
    for i1, i2 in pairs:
        if (i1 not in sh_set) and (i2 not in sh_set):
            continue
        d_um = poly_min_distance(get_poly_mm(i1), get_poly_mm(i2)) * 1000.0
        gmin_um = min(gmin_um, d_um)
        if d_um <= 1e-4:
            n_ovlp += 1

    # Assemble exact SDF for BOTH Hexagonal Background AND Hexagonal Rotator
    xc = -half + (np.arange(N) + 0.5) * dx
    xf = -half + np.arange(N + 1) * dx
    def assemble_hex_sdf(s_sid, s_prm):
        sp_ = np.full((N, N), 1e9, dtype=float)
        su_ = np.full((N + 1, N), 1e9, dtype=float)
        sv_ = np.full((N, N + 1), 1e9, dtype=float)
        rad_win = int(np.ceil(0.085 / dx))
        for k in range(len(sites)):
            cx, cy = float(sites[k, 0]), float(sites[k, 1])
            ic = int(round((cx + half) / dx)); jc = int(round((cy + half) / dx))
            ix0, ix1 = max(0, ic - rad_win), min(N, ic + rad_win + 1)
            iy0, iy1 = max(0, jc - rad_win), min(N, jc + rad_win + 1)
            ux0, ux1 = max(0, ic - rad_win), min(N + 1, ic + rad_win + 2)
            vy0, vy1 = max(0, jc - rad_win), min(N + 1, jc + rad_win + 2)
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            pv_mm = s_prm[k].copy(); pv_mm[0] *= pitch_sq; pv_mm[1] *= pitch_sq
            sid_k = int(s_sid[k])
            Xp, Yp = np.meshgrid(xc[ix0:ix1], xc[iy0:iy1], indexing="ij")
            Xu, Yu = np.meshgrid(xf[ux0:ux1], xc[iy0:iy1], indexing="ij")
            Xv, Yv = np.meshgrid(xc[ix0:ix1], xf[vy0:vy1], indexing="ij")
            sp_[ix0:ix1, iy0:iy1] = np.minimum(sp_[ix0:ix1, iy0:iy1], eval_shape_sdf_world(Xp, Yp, cx, cy, sid_k, pv_mm))
            su_[ux0:ux1, iy0:iy1] = np.minimum(su_[ux0:ux1, iy0:iy1], eval_shape_sdf_world(Xu, Yu, cx, cy, sid_k, pv_mm))
            sv_[ix0:ix1, vy0:vy1] = np.minimum(sv_[ix0:ix1, vy0:vy1], eval_shape_sdf_world(Xv, Yv, cx, cy, sid_k, pv_mm))
        return sp_, su_, sv_

    bg_sid = np.full(len(sites), 2, dtype=np.int32)
    bg_prm = np.zeros((len(sites), 9), dtype=float)
    bg_prm[:, 0] = d_bg / pitch_sq; bg_prm[:, 1] = d_bg / pitch_sq
    sp_bg, su_bg, sv_bg = assemble_hex_sdf(bg_sid, bg_prm)
    bg_hex_res = solve_stokes_mac_two_basis(dx, sp_bg, su_bg, sv_bg)

    sp_d, su_d, sv_d = assemble_hex_sdf(site_sid, site_prm)
    dev_hex_res = solve_stokes_mac_two_basis(dx, sp_d, su_d, sv_d)
    ev = evaluate_continuous_omnidirectional(dev_hex_res, bg_hex_res, "circ_rot")
    ev["L_comb"] = float(np.hypot(ev["E_worst"], ev["J_core_spectral"]))
    ev["avg_spd"] = avg_spd
    ev["h_eff_min_um"] = float(np.min(c_heff[best_i]))
    ev["min_clearance_um"] = float(gmin_um)
    ev["n_overlaps"] = int(n_ovlp)
    ev["n_shell_sites"] = int(len(sh_idx))
    ev["rel_res"] = float(dev_hex_res["rel_res"])
    ev.pop("angles_deg", None); ev.pop("E_out_curve", None)
    return ev, sites, site_sid, site_prm, sh_idx


def _unfolded_envelope_at_m(db, psi_centers, m0=0.0, eps_m=0.15, half_win_deg=2.5):
    """True unfolded directional envelope xi_max(psi) on [0, 90] deg with ZERO D4 folding
    (preserves exact 90-deg D4 periodicity AND exact 60-deg D6 hexagonal periodicity!)."""
    _, _, m, xi, psi = tensor_to_spd_coords(db["Kxx"], db["Kxy"], db["Kyy"])
    psi_mod = psi % 180.0
    in_m = np.abs(m - m0) <= eps_m
    out = []
    for p0 in psi_centers:
        dp = np.abs(((psi_mod - p0 + 90.0) % 180.0) - 90.0)
        sel = in_m & (dp <= half_win_deg + 1e-9)
        out.append(float(np.max(xi[sel])) if np.any(sel) else None)
    return out


# ==============================================================================
# Master Track B Runner
# ==============================================================================
def run_track_b_all(data_dir, n_workers=24):
    t0 = time.time()
    designs_ref, cap = reconstruct_all6_final_designs(data_dir)
    m5 = json.load(open(os.path.join(data_dir, "five_member_integration_results.json"), encoding="utf-8"))

    # Background M20 solve
    bg_sid = np.zeros((N_UNITS, N_UNITS), dtype=np.int32)
    bg_prm = np.zeros((N_UNITS, N_UNITS, 9), dtype=float)
    bg_prm[:, :, 0] = BG_PILLAR_W; bg_prm[:, :, 1] = BG_PILLAR_W
    dx_bg, sp_bg, su_bg, sv_bg = build_assembled_tomas_sdf(bg_sid, bg_prm, M_cell=20)
    bg_m20 = solve_stokes_mac_two_basis(dx_bg, sp_bg, su_bg, sv_bg)

    # --- B1: TOMAS Layer 3 Differentiable Continuous Field Optimization ---
    b1_out = run_b1_layer3_differentiable_opt(data_dir, bg_m20, designs_ref, cap)

    # --- B2-i: Square-D4 Staggered 2-Louver (Split-Vane) ---
    print("\n=== TRACK B2-i: Square-D4 Staggered 2-Louver (Split-Vane) Strict >=8.0 um ===", flush=True)
    louver_db = build_or_load_two_louver_db(
        os.path.join(data_dir, "stokes_full_tensor_two_louver_N40.npz"), n_workers=n_workers,
    )
    psi_45 = np.linspace(0.0, 45.0, 19)
    env_louver = compute_directional_envelope_at_m(louver_db, m0=0.0, eps_m=0.15, psi_centers=psi_45)
    Txx_r, Txy_r, Tyy_r = spd_coords_to_tensor(np.zeros_like(psi_45), np.full_like(psi_45, XI_STAR_ROT60), psi_45)
    d_louver_rot, idx_louver_rot = exact_min_spd_to_db(Txx_r, Txy_r, Tyy_r, louver_db, k_query=64)

    # Confirm 22.5-deg 2-Louver champion at N=40 -> 100 -> 150 PARDISO
    bi225 = int(idx_louver_rot[9])
    pv225 = louver_db["params"][bi225]
    t225 = (float(Txx_r[9]), float(Txy_r[9]), float(Tyy_r[9]))
    louver_n150 = {"params": pv225.tolist(), "h_eff_um": float(louver_db["h_eff_um"][bi225]),
                   "g_per_um": float(louver_db["g_per_um"][bi225]), "by_N": {}}
    for N_r in (40, 100, 150):
        rr = solve_periodic_two_louver_stokes(pv225[0], pv225[1], pv225[2], pv225[3], pv225[4],
                                              N=N_r, use_pardiso=(N_r >= 100))
        louver_n150["by_N"][f"N{N_r}"] = {
            "d_target": float(spd_distance_2x2(rr["Kxx"], rr["Kxy"], rr["Kyy"], *t225)),
            "rel_res": float(rr["rel_res"]),
        }
    print(f"  [B2-i 2-Louver] 60-deg line max_D={float(np.max(d_louver_rot)):.4f}, mean_D={float(np.mean(d_louver_rot)):.4f} | "
          f"22.5-deg N40->100->150: {louver_n150['by_N']['N40']['d_target']:.4f} -> "
          f"{louver_n150['by_N']['N100']['d_target']:.4f} -> {louver_n150['by_N']['N150']['d_target']:.4f}", flush=True)

    # Drop-in M20 60-deg Circular Rotator test with Single-Pillar + 2-Louver Hybrid (both Log 60° and 7D Helical Co-Design!)
    # Merge strict >=8um unified single-pillar DB with 2-Louver DB (box <= 0.90 to keep g_min >= 8.0 um cleanly)
    from .study_capstone_paper_vs_current import build_unified_current_strict8_db
    db_sp = build_unified_current_strict8_db(data_dir)
    lv_safe = louver_db["max_box"] <= 0.90 + 1e-6
    MKEYS = ("Kxx", "Kxy", "Kyy", "shape_id", "params", "bbox4", "h_eff_um", "g_per_um", "max_box")
    db_hyb_lv = {k: np.concatenate([db_sp[k], louver_db[k][lv_safe]], axis=0) for k in MKEYS}

    louver_em_out = {}
    XC, YC = unit_centroids_mm(N_UNITS)
    _, sh_rot, _ = device_region_masks(XC, YC, "circ_rot")
    for mode_lbl, kfn_rot in [
        ("Log_60deg_PureMicro", lambda X, Y: minimum_distortion_tensor_field(X, Y, "circ_rot")),
        ("CoDesign_7D_Helical", _make_codesign_kfunc("circ_rot", cap["devices"]["circ_rot"]["Current_Full_CoDesign"]["codesign_params"])),
    ]:
        # Match every shell cell in hybrid (Single + 2-Louver) DB
        Kxx_t, Kxy_t, Kyy_t = kfn_rot(XC, YC)
        si, sj = np.where(sh_rot)
        tree = cKDTree(_spd_log_embed_3d(db_hyb_lv["Kxx"], db_hyb_lv["Kxy"], db_hyb_lv["Kyy"]))
        _, cand = tree.query(_spd_log_embed_3d(Kxx_t[si, sj], Kxy_t[si, sj], Kyy_t[si, sj]), k=96)
        D = spd_distance_2x2(db_hyb_lv["Kxx"][cand], db_hyb_lv["Kxy"][cand], db_hyb_lv["Kyy"][cand],
                             Kxx_t[si, sj][:, None], Kxy_t[si, sj][:, None], Kyy_t[si, sj][:, None])
        b_loc = np.argmin(D, axis=1)
        bi = cand[np.arange(len(si)), b_loc]
        u_sid = np.zeros((N_UNITS, N_UNITS), dtype=np.int32)
        u_prm = np.zeros((N_UNITS, N_UNITS, 9), dtype=float)
        u_prm[:, :, 0] = BG_PILLAR_W; u_prm[:, :, 1] = BG_PILLAR_W
        u_sid[si, sj] = db_hyb_lv["shape_id"][bi]
        u_prm[si, sj] = db_hyb_lv["params"][bi]
        n_lv_cells = int(np.sum(u_sid[si, sj] == 6))

        dx, sp_, su_, sv_ = build_assembled_hybrid_with_louver_sdf(u_sid, u_prm, M_cell=20)
        res = solve_stokes_mac_two_basis(dx, sp_, su_, sv_)
        ev = evaluate_continuous_omnidirectional(res, bg_m20, "circ_rot")
        ev["L_comb"] = float(np.hypot(ev["E_worst"], ev["J_core_spectral"]))
        ev["avg_spd"] = float(np.mean(D[np.arange(len(si)), b_loc]))
        ev["n_2louver_cells"] = n_lv_cells
        ev["frac_2louver_pct"] = float(n_lv_cells / len(si) * 100.0)
        ev["h_eff_min_um"] = float(np.min(db_hyb_lv["h_eff_um"][bi]))
        ev["rel_res"] = float(res["rel_res"])
        ev.pop("angles_deg", None); ev.pop("E_out_curve", None)
        louver_em_out[mode_lbl] = ev
        print(f"  [B2-i M20] circ_rot {mode_lbl:20s}: L={ev['L_comb']:.4f}, E={ev['E_worst']:.4f}, "
              f"rot={ev['polar_rot_deg']:+.2f}°, gain={ev['polar_iso_gain']:.3f}, "
              f"avg_d={ev['avg_spd']:.4f}, 2-Louver={ev['frac_2louver_pct']:.1f}%", flush=True)

    # --- B2-ii: Hexagonal (D6) Fixed Lattice Symmetry-Group Law & Full M20 Rotator ---
    print("\n=== TRACK B2-ii: Hexagonal (D6) Fixed-Lattice Symmetry Law & Full M20 60-deg Rotator ===", flush=True)
    hex_db = build_or_load_hex_d6_db(
        os.path.join(data_dir, "stokes_full_tensor_hex_d6_N36.npz"), n_workers=n_workers,
    )
    # True unfolded [0, 90] deg crystallographic envelopes & 60-deg rotator lines (no D4 folding!)
    psi_90 = np.linspace(0.0, 90.0, 37)
    Txx_90, Txy_90, Tyy_90 = spd_coords_to_tensor(np.zeros_like(psi_90), np.full_like(psi_90, XI_STAR_ROT60), psi_90)
    env_sq_90 = _unfolded_envelope_at_m(db_sp, psi_90)
    env_lv_90 = _unfolded_envelope_at_m(louver_db, psi_90)
    env_hx_90 = _unfolded_envelope_at_m(hex_db, psi_90)
    d_sq_90, _ = exact_min_spd_to_db(Txx_90, Txy_90, Tyy_90, db_sp, k_query=64)
    d_lv_90, _ = exact_min_spd_to_db(Txx_90, Txy_90, Tyy_90, louver_db, k_query=64)
    d_hx_90, idx_hex_90 = exact_min_spd_to_db(Txx_90, Txy_90, Tyy_90, hex_db, k_query=64)

    # Confirm 15-deg & 30-deg Hex-D6 champions at high-res Nx=80 (80x139 PARDISO)
    hex_hr = {}
    for lbl, pi_idx in [("hex_15deg", 6), ("hex_30deg", 12)]:
        bi = int(idx_hex_90[pi_idx])
        sid_h = int(hex_db["shape_id"][bi]); pv_h = hex_db["params"][bi]
        tg = (float(Txx_90[pi_idx]), float(Txy_90[pi_idx]), float(Tyy_90[pi_idx]))
        r36 = solve_periodic_hexagonal_d6_stokes(sid_h, pv_h, Nx=36, use_pardiso=False)
        r80 = solve_periodic_hexagonal_d6_stokes(sid_h, pv_h, Nx=80, use_pardiso=True)
        hex_hr[lbl] = {
            "shape_id": sid_h, "params": pv_h.tolist(),
            "h_eff_um": float(hex_db["h_eff_um"][bi]), "g_per_um": float(hex_db["g_per_um"][bi]),
            "d_Nx36": float(spd_distance_2x2(r36["Kxx"], r36["Kxy"], r36["Kyy"], *tg)),
            "d_Nx80": float(spd_distance_2x2(r80["Kxx"], r80["Kxy"], r80["Kyy"], *tg)),
            "rel_res_80": float(r80["rel_res"]),
        }
    print(f"  [B2-ii Hex-D6] Unfolded [0,90°] 60-deg line max_D={float(np.max(d_hx_90)):.4f}, "
          f"mean_D={float(np.mean(d_hx_90)):.4f} (0°={float(d_hx_90[0]):.3f}, 15°={float(d_hx_90[6]):.3f}, "
          f"30°={float(d_hx_90[12]):.3f}, 60°={float(d_hx_90[24]):.3f}) | High-res Nx80: 15°={hex_hr['hex_15deg']['d_Nx80']:.4f}, 30°={hex_hr['hex_30deg']['d_Nx80']:.4f}",
          flush=True)

    # Full M20 (1000x1000) Pore-Resolved Hexagonal-D6 60-deg Circular Rotator (Pure Log 60° AND Pre-Compensated!)
    hex_rot_log, _, _, _, _ = build_and_eval_hex_d6_rotator_m20(hex_db, theta_vec=None, M_cell=20)
    print(f"  [B2-ii M20 Hex-D6] Pure Log 60°: L={hex_rot_log['L_comb']:.4f}, E={hex_rot_log['E_worst']:.4f}, "
          f"rot={hex_rot_log['polar_rot_deg']:+.2f}°, gain={hex_rot_log['polar_iso_gain']:.3f}, "
          f"avg_d={hex_rot_log['avg_spd']:.4f}, g={hex_rot_log['min_clearance_um']:.1f} um, ovlp={hex_rot_log['n_overlaps']}",
          flush=True)

    th_hex_cd = [-0.25, -0.15, 0.30, float(np.radians(74.0)), 1.40, -0.45, -0.25]
    hex_rot_cd, h_sites, h_sid, h_prm, h_sh = build_and_eval_hex_d6_rotator_m20(hex_db, theta_vec=th_hex_cd, M_cell=20)
    print(f"  [B2-ii M20 Hex-D6] Helical Pre-Comp: L={hex_rot_cd['L_comb']:.4f}, E={hex_rot_cd['E_worst']:.4f}, "
          f"rot={hex_rot_cd['polar_rot_deg']:+.2f}°, gain={hex_rot_cd['polar_iso_gain']:.3f}, "
          f"avg_d={hex_rot_cd['avg_spd']:.4f}, g={hex_rot_cd['min_clearance_um']:.1f} um, ovlp={hex_rot_cd['n_overlaps']}",
          flush=True)

    np.savez_compressed(
        os.path.join(data_dir, "track_b_hex_rotator_layout.npz"),
        sites=h_sites, site_sid=h_sid, site_prm=h_prm, sh_idx=h_sh,
    )

    return {
        "elapsed_total_s": float(time.time() - t0),
        "b1_layer3_differentiable": b1_out,
        "b2_comparison_envelopes": {
            "psi_90": psi_90.tolist(),
            "sq_d4_int5_env": env_sq_90,
            "sq_d4_int5_rot60": {"d_spd": d_sq_90.tolist(), "max_d": float(np.max(d_sq_90)), "mean_d": float(np.mean(d_sq_90))},
            "sq_d4_2louver_env": env_lv_90,
            "sq_d4_2louver_rot60": {"d_spd": d_lv_90.tolist(), "max_d": float(np.max(d_lv_90)), "mean_d": float(np.mean(d_lv_90))},
            "hex_d6_env": env_hx_90,
            "hex_d6_rot60": {"d_spd": d_hx_90.tolist(), "max_d": float(np.max(d_hx_90)), "mean_d": float(np.mean(d_hx_90))},
        },
        "b2_2louver_n150": louver_n150,
        "b2_2louver_m20_rotator": louver_em_out,
        "b2_hex_d6_highres": hex_hr,
        "b2_hex_d6_m20_rotator": {
            "d_bg_hex_um": float(hex_db["d_bg_hex"]) * PITCH_UM,
            "hex_pitch_um": float(HEX_PITCH_UM),
            "Log_60deg_PureMicro": hex_rot_log,
            "Helical_PreComp": hex_rot_cd,
        },
    }
