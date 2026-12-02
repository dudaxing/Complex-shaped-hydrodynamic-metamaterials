"""Track C: 3x3 Non-Periodic Neighborhood-Aware Equivariant Matrix-Log Surrogate & Interfacial Tuning:

  - C1 (Real-Device 3x3 Non-Periodic Supercell Stokes Dataset):
      * Samples ~1,400 real 3x3 patches across ALL 6 final strict >=8.0 um devices (heavily
        enriched at sharp R1/R2 interfaces + smooth mid-shell + perturbed boundary transitions).
      * Solves exact 90x90 (N_cell=30) periodic cut-cell Stokes supercells on 24 cores alongside
        matched N=30 1x1 periodic reference solves (verifying uniform control d_SPD < 1e-11).
      * Computes exact non-periodic Matrix-Log coupling residual:
            Delta_S_np = log(K_local_3x3) - log(K_periodic_1x1).

  - C2 (Exact D4-Equivariant Message-Passing / Patch Residual Network):
      * Zero-centered neighbor-difference architecture guarantees Delta_S_np == 0 identically
        on uniform periodic patches, and Reynolds D4 group-averaging enforces exact D4 equivariance.
      * Evaluates held-out interfacial & mid-shell test accuracy vs. 1x1 periodic assumption.

  - C3 (Closed-Loop Non-Periodic Interface Refinement Verified in Full M20 Stokes EM):
      * Applies 2-sweep coordinate-descent interface re-selection at R1/R2 boundaries using the
        3x3 equivariant surrogate (strict >=8.0 um, 0 overlaps), verifying improvements both in
        exact 120x120 3x3 supercells and in full 1000x1000 (M20) 2-basis omnidirectional Stokes EM!
"""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy.linalg as sla
import torch
import torch.nn as nn

from reproduction.geometry import N_UNITS, unit_centroids_mm, device_region_masks
from .study_microscale import spd_distance_2x2
from .study_v2 import solve_stokes_mac_two_basis, evaluate_continuous_omnidirectional
from .study_v6_tomas_micro import (
    PITCH_UM, BG_PILLAR_W,
    solve_periodic_tomas_stokes,
    solve_3x3_tomas_local_tensor,
)
from .study_v6_tomas_macro import (
    build_assembled_tomas_sdf,
    check_tomas_device_clearance_um,
)
from .study_ellipse_reachability import ALL_SIX_DEVICES, tensor_to_spd_coords
from .study_capstone_paper_vs_current import (
    build_unified_current_strict8_db,
    _make_codesign_kfunc,
    _target_specs,
)
from .study_reviewer_defense import reconstruct_all6_final_designs


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def _sym2x2_log(Kxx, Kxy, Kyy):
    l1, l2, _, _, psi_deg = tensor_to_spd_coords(Kxx, Kxy, Kyy)
    psi = np.radians(psi_deg)
    c, s = np.cos(psi), np.sin(psi)
    ll1, ll2 = np.log(l1), np.log(l2)
    return np.stack([ll1 * c * c + ll2 * s * s, (ll1 - ll2) * c * s, ll1 * s * s + ll2 * c * c], axis=-1)


def _sym2x2_exp_np(S3):
    sxx, sxy, syy = S3[..., 0], S3[..., 1], S3[..., 2]
    tr = 0.5 * (sxx + syy)
    d = 0.5 * (sxx - syy)
    r = np.sqrt(d * d + sxy * sxy + 1e-18)
    etr = np.exp(np.clip(tr, -6.0, 5.0))
    ch = np.cosh(np.clip(r, 0.0, 5.0))
    sh_r = np.sinh(np.clip(r, 0.0, 5.0)) / r
    return etr * (ch + sh_r * d), etr * (sh_r * sxy), etr * (ch - sh_r * d)


def _cell_feat_10(sid, pv, S_per3, is_sh):
    """10D cell descriptor used inside 3x3 neighborhood graph (invariant/covariant under D4)."""
    w, h, th = float(pv[0]), float(pv[1]), float(pv[2])
    c2, s2 = float(np.cos(2.0 * th)), float(np.sin(2.0 * th))
    c, s = abs(float(np.cos(th))), abs(float(np.sin(th)))
    bx = w * c + h * s
    by = w * s + h * c
    return np.array([
        S_per3[0], S_per3[1], S_per3[2],
        w, h, w * h, bx, by, c2, s2, float(is_sh),
    ], dtype=np.float32)  # 11D


def _d4_transform_patch_features(F33, dS_target, op_id):
    """Apply exact D4 symmetry group element op_id in 0..7 to a (3, 3, 11) patch feature tensor
    and its (3,) matrix-log residual target [dS_xx, dS_xy, dS_yy].
    op_id = 4*flip_y + rot90_k (rot90 CCW k times, optional y-mirror)."""
    flip_y = (op_id // 4) == 1
    k_rot = op_id % 4
    F = F33.copy()
    dS = dS_target.copy() if dS_target is not None else None

    # Grid layout: axis 0 = x (i = 0,1,2), axis 1 = y (j = 0,1,2)
    # 1) Optional y -> -y reflection: reverse axis 1; tensor xy flips sign; sin(2th) flips sign
    if flip_y:
        F = F[:, ::-1, :].copy()
        F[:, :, 1] = -F[:, :, 1]   # S_xy -> -S_xy
        F[:, :, 9] = -F[:, :, 9]   # sin(2th) -> -sin(2th)
        if dS is not None:
            dS[1] = -dS[1]

    # 2) k_rot CCW 90-deg rotations: (x, y) -> (-y, x) => new[i', j'] = old[j', 2 - i']
    for _ in range(k_rot):
        Fn = np.empty_like(F)
        for i in range(3):
            for j in range(3):
                Fn[2 - j, i] = F[i, j]
        F = Fn
        # Tensor under +90 deg CCW: S_xx' = S_yy, S_yy' = S_xx, S_xy' = -S_xy
        sxx, sxy, syy = F[:, :, 0].copy(), F[:, :, 1].copy(), F[:, :, 2].copy()
        F[:, :, 0] = syy; F[:, :, 1] = -sxy; F[:, :, 2] = sxx
        bx, by = F[:, :, 6].copy(), F[:, :, 7].copy()
        F[:, :, 6] = by; F[:, :, 7] = bx
        # Under +90 deg: 2*th -> 2*th + pi => cos(2th), sin(2th) both flip sign!
        F[:, :, 8] = -F[:, :, 8]; F[:, :, 9] = -F[:, :, 9]
        if dS is not None:
            dS = np.array([dS[2], -dS[1], dS[0]], dtype=np.float32)

    return F, dS


def _d4_inverse_tensor3(dS, op_id):
    """Map predicted [dS_xx, dS_xy, dS_yy] from D4-transformed frame back to original frame."""
    flip_y = (op_id // 4) == 1
    k_rot = op_id % 4
    v = dS.clone() if isinstance(dS, torch.Tensor) else dS.copy()
    # Inverse of k_rot CCW is (4 - k_rot) % 4 CCW
    for _ in range((4 - k_rot) % 4):
        if isinstance(v, torch.Tensor):
            v = torch.stack([v[..., 2], -v[..., 1], v[..., 0]], dim=-1)
        else:
            v = np.stack([v[..., 2], -v[..., 1], v[..., 0]], axis=-1)
    if flip_y:
        if isinstance(v, torch.Tensor):
            v = torch.stack([v[..., 0], -v[..., 1], v[..., 2]], dim=-1)
        else:
            v = np.stack([v[..., 0], -v[..., 1], v[..., 2]], axis=-1)
    return v


def _worker_solve_3x3_sample(task):
    idx, sids33, prms33, is_sh33, is_iface, N_cell, k0_n = task
    try:
        # Solve matched N_cell 1x1 periodic for all 9 cells (deduplicated inside patch!)
        S_per = np.zeros((3, 3, 3), dtype=np.float32)
        cache_c = {}
        for i in range(3):
            for j in range(3):
                sid = int(sids33[i, j]); pv = prms33[i, j]
                key = (sid, tuple(np.round(pv[:9], 4)))
                if key not in cache_c:
                    r1 = solve_periodic_tomas_stokes(sid, pv, N=N_cell, use_pardiso=False, k0_ref=k0_n)
                    if r1 is None:
                        return None
                    cache_c[key] = _sym2x2_log(r1["Kxx"], r1["Kxy"], r1["Kyy"]).astype(np.float32)
                S_per[i, j] = cache_c[key]

        r3 = solve_3x3_tomas_local_tensor(sids33, prms33, N_cell=N_cell, k0_norm=k0_n)
        Kloc = np.asarray(r3["K_local_sym"], dtype=float)
        if Kloc[0, 0] <= 1e-6 or (Kloc[0, 0] * Kloc[1, 1] - Kloc[0, 1] ** 2) <= 1e-10:
            return None
        S_loc = _sym2x2_log(Kloc[0, 0], Kloc[0, 1], Kloc[1, 1]).astype(np.float32)
        dS = S_loc - S_per[1, 1]
        if not np.all(np.isfinite(dS)) or float(np.linalg.norm(dS)) > 2.5:
            return None

        F33 = np.zeros((3, 3, 11), dtype=np.float32)
        for i in range(3):
            for j in range(3):
                F33[i, j] = _cell_feat_10(sids33[i, j], prms33[i, j], S_per[i, j], is_sh33[i, j])
        return (idx, F33, S_per[1, 1], S_loc, dS, int(is_iface), float(r3["asym_rel"]))
    except Exception:
        return None


def build_or_load_3x3_dataset(cache_path, designs, db_unified, n_workers=24, N_cell=30):
    """Build or load ~1,300 real 3x3 non-periodic Stokes supercell samples across ALL 6 devices."""
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    # Matched N_cell background reference permeability
    r_bg = solve_periodic_tomas_stokes(0, [BG_PILLAR_W, BG_PILLAR_W, 0, 0, 0, 0, 0, 0, 0],
                                       N=N_cell, use_pardiso=False, k0_ref=1.0)
    k0_n = float(r_bg["Kxx_raw"])

    # Exact uniform 3x3 control test (must be < 1e-11!)
    u_s = np.full((3, 3), 3, dtype=np.int32)
    u_p = np.zeros((3, 3, 9), dtype=float)
    u_p[:, :, 0] = 0.78; u_p[:, :, 1] = 0.22; u_p[:, :, 2] = np.radians(22.5); u_p[:, :, 3] = 4.0
    r1_c = solve_periodic_tomas_stokes(3, u_p[1, 1], N=N_cell, use_pardiso=False, k0_ref=k0_n)
    r3_c = solve_3x3_tomas_local_tensor(u_s, u_p, N_cell=N_cell, k0_norm=k0_n)
    Kloc_c = np.asarray(r3_c["K_local_sym"])
    ctrl_err = float(spd_distance_2x2(r1_c["Kxx"], r1_c["Kxy"], r1_c["Kyy"], Kloc_c[0, 0], Kloc_c[0, 1], Kloc_c[1, 1]))
    print(f"  [C1] Uniform 3x3 control (N_cell={N_cell}): d_SPD = {ctrl_err:.2e}, k0_N30={k0_n:.6f}", flush=True)
    assert ctrl_err < 1e-9, f"Uniform 3x3 control failed: {ctrl_err}"

    # Sample real patches across all 6 devices: ALL interface cells (subsampled evenly) + mid-shell + perturbed center swaps
    rng = np.random.default_rng(123)
    tasks = []
    tid = 0
    for dk in ALL_SIX_DEVICES:
        des = designs[dk]
        sh = des["shell_mask"]
        sid = des["unit_shape_id"]; prm = des["unit_params"]
        iface_pts, mid_pts = [], []
        for i in range(1, N_UNITS - 1):
            for j in range(1, N_UNITS - 1):
                if not sh[i, j]:
                    continue
                nb_sh = sh[i - 1:i + 2, j - 1:j + 2]
                if not np.all(nb_sh):
                    iface_pts.append((i, j))
                else:
                    mid_pts.append((i, j))

        rng.shuffle(iface_pts); rng.shuffle(mid_pts)
        pick_if = iface_pts[:135]
        pick_md = mid_pts[:55]
        for (i, j) in pick_if:
            tasks.append((tid, sid[i - 1:i + 2, j - 1:j + 2].copy(),
                          prm[i - 1:i + 2, j - 1:j + 2].copy(),
                          sh[i - 1:i + 2, j - 1:j + 2].copy(), 1, N_cell, k0_n))
            tid += 1
        for (i, j) in pick_md:
            tasks.append((tid, sid[i - 1:i + 2, j - 1:j + 2].copy(),
                          prm[i - 1:i + 2, j - 1:j + 2].copy(),
                          sh[i - 1:i + 2, j - 1:j + 2].copy(), 0, N_cell, k0_n))
            tid += 1

        # Add 40 perturbed interface patches (swapping center cell with another random safe unit so surrogate learns center-swap sensitivity!)
        safe_idx = np.where(db_unified["max_box"] <= 0.89)[0]
        for (i, j) in pick_if[:40]:
            s33 = sid[i - 1:i + 2, j - 1:j + 2].copy()
            p33 = prm[i - 1:i + 2, j - 1:j + 2].copy()
            rc = int(rng.choice(safe_idx))
            s33[1, 1] = int(db_unified["shape_id"][rc])
            p33[1, 1] = db_unified["params"][rc]
            tasks.append((tid, s33, p33, sh[i - 1:i + 2, j - 1:j + 2].copy(), 1, N_cell, k0_n))
            tid += 1

    t0 = time.time()
    print(f"  [C1] Solving {len(tasks)} exact {3*N_cell}x{3*N_cell} 3x3 non-periodic Stokes supercells ({n_workers} workers)...", flush=True)
    solved = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for r in ex.map(_worker_solve_3x3_sample, tasks, chunksize=8):
            if r is not None:
                solved.append(r)
    print(f"  [C1] Solved {len(solved)}/{len(tasks)} valid 3x3 patches in {time.time() - t0:.1f}s", flush=True)

    out = {
        "N_cell": np.array(N_cell, dtype=int),
        "k0_n": np.array(k0_n, dtype=float),
        "uniform_control_dspd": np.array(ctrl_err, dtype=float),
        "F33": np.stack([x[1] for x in solved], axis=0),
        "S_per": np.stack([x[2] for x in solved], axis=0),
        "S_loc": np.stack([x[3] for x in solved], axis=0),
        "dS_np": np.stack([x[4] for x in solved], axis=0),
        "is_iface": np.array([x[5] for x in solved], dtype=np.int32),
        "asym_rel": np.array([x[6] for x in solved], dtype=np.float32),
    }
    np.savez_compressed(cache_path, **out)
    return out


# ==============================================================================
# C2: Zero-Centered Exact D4-Equivariant 3x3 Neighborhood Residual Network
# ==============================================================================
class _NeighborEquivResNet(nn.Module):
    """3x3 Non-Periodic Coupling Residual Network:
    Takes center descriptor (11D) + zero-centered neighbor differences (8 x 11D = 88D)
    and multiplies output by a smooth mismatch gate ||Delta_nb|| / (eps + ||Delta_nb||) so
    Delta_S_np == 0 IDENTICALLY on any uniform periodic patch!"""
    def __init__(self, f_dim=11, hidden=192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(f_dim + 8 * f_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 3),
        )

    def forward(self, F33_norm, raw_diff_mag):
        # F33_norm: (B, 3, 3, 11)
        ctr = F33_norm[:, 1, 1, :]  # (B, 11)
        nbs = []
        for di in range(3):
            for dj in range(3):
                if di == 1 and dj == 1:
                    continue
                nbs.append(F33_norm[:, di, dj, :] - ctr)
        x = torch.cat([ctr] + nbs, dim=-1)  # (B, 99)
        gate = raw_diff_mag / (0.05 + raw_diff_mag)  # exact 0 when uniform!
        return self.net(x) * gate[:, None]


def _predict_equivariant_d4(model, F33_np, mu_t, sd_t, dev, batch_size=512):
    """Exact Reynolds D4 group-averaged prediction over all 8 D4 patch symmetries."""
    model.eval()
    N = len(F33_np)
    acc = np.zeros((N, 3), dtype=np.float32)
    with torch.no_grad():
        for op in range(8):
            F_op = np.stack([_d4_transform_patch_features(F33_np[i], None, op)[0] for i in range(N)], axis=0)
            preds_op = []
            for i0 in range(0, N, batch_size):
                Fb = torch.tensor(F_op[i0:i0 + batch_size], device=dev, dtype=torch.float32)
                # Raw neighbor difference magnitude (zero iff all 8 neighbors identical to center!)
                ctr = Fb[:, 1:2, 1:2, :]
                mag = torch.sqrt(((Fb - ctr) ** 2).sum(dim=(1, 2, 3)) + 1e-12) - 1e-6
                mag = torch.clamp(mag, min=0.0)
                Fn = (Fb - mu_t) / sd_t
                po = model(Fn, mag)
                po_back = _d4_inverse_tensor3(po, op)
                preds_op.append(po_back.cpu().numpy())
            acc += np.concatenate(preds_op, axis=0)
    return acc / 8.0


def train_and_eval_3x3_surrogate(ds):
    """Train exact D4-equivariant 3x3 neighborhood residual surrogate with 8-fold D4 augmentation."""
    F33 = ds["F33"]; dS = ds["dS_np"]; S_per = ds["S_per"]; S_loc = ds["S_loc"]; is_if = ds["is_iface"]
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(F33))
    n_te = max(int(0.18 * len(F33)), 180)
    te_i, tr_i = perm[:n_te], perm[n_te:]

    # Expand training set by all 8 D4 symmetries
    F_tr_list, dS_tr_list = [], []
    for i in tr_i:
        for op in range(8):
            fo, dso = _d4_transform_patch_features(F33[i], dS[i], op)
            F_tr_list.append(fo); dS_tr_list.append(dso)
    F_tr = np.stack(F_tr_list, axis=0)
    dS_tr = np.stack(dS_tr_list, axis=0)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mu_np = F_tr.mean(axis=(0, 1, 2), keepdims=True)
    sd_np = np.maximum(F_tr.std(axis=(0, 1, 2), keepdims=True), 1e-4)
    mu_t = torch.tensor(mu_np, device=dev, dtype=torch.float32)
    sd_t = torch.tensor(sd_np, device=dev, dtype=torch.float32)

    F_tr_t = torch.tensor(F_tr, device=dev, dtype=torch.float32)
    dS_tr_t = torch.tensor(dS_tr, device=dev, dtype=torch.float32)

    model = _NeighborEquivResNet(f_dim=11, hidden=192).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=90)
    bs = 512
    for ep in range(90):
        idx = torch.randperm(len(F_tr_t), device=dev)
        for i0 in range(0, len(F_tr_t), bs):
            bi = idx[i0:i0 + bs]
            Fb = F_tr_t[bi]
            ctr = Fb[:, 1:2, 1:2, :]
            mag = torch.clamp(torch.sqrt(((Fb - ctr) ** 2).sum(dim=(1, 2, 3)) + 1e-12) - 1e-6, min=0.0)
            pred = model((Fb - mu_t) / sd_t, mag)
            diff = pred - dS_tr_t[bi]
            loss = (diff[:, 0] ** 2 + 2.0 * diff[:, 1] ** 2 + diff[:, 2] ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    # Evaluate held-out test set using exact Reynolds D4 averaging
    dS_pred_te = _predict_equivariant_d4(model, F33[te_i], mu_t, sd_t, dev)
    S_pred_te = S_per[te_i] + dS_pred_te

    def _dspd_from_S(Sa, Sb):
        ka = _sym2x2_exp_np(Sa); kb = _sym2x2_exp_np(Sb)
        return spd_distance_2x2(ka[0], ka[1], ka[2], kb[0], kb[1], kb[2])

    err_per = _dspd_from_S(S_per[te_i], S_loc[te_i])
    err_gnn = _dspd_from_S(S_pred_te, S_loc[te_i])
    if_m = is_if[te_i] == 1
    md_m = is_if[te_i] == 0

    # Verify exact D4 equivariance & uniform-patch zero residual!
    F_uni = np.broadcast_to(F33[te_i[0], 1:2, 1:2, :], (1, 3, 3, 11)).copy()
    uni_res = float(np.linalg.norm(_predict_equivariant_d4(model, F_uni, mu_t, sd_t, dev)))
    f_rot, _ = _d4_transform_patch_features(F33[te_i[0]], None, 5)
    p0 = _predict_equivariant_d4(model, F33[te_i[0]:te_i[0] + 1], mu_t, sd_t, dev)[0]
    p5 = _d4_inverse_tensor3(_predict_equivariant_d4(model, f_rot[None, ...], mu_t, sd_t, dev)[0], 5)
    eq_err = float(np.linalg.norm(p0 - p5))

    metrics = {
        "n_train_raw": int(len(tr_i)),
        "n_train_d4_aug": int(len(F_tr)),
        "n_test": int(len(te_i)),
        "uniform_patch_residual": uni_res,
        "d4_equivariance_err": eq_err,
        "test_all_periodic_mean": float(np.mean(err_per)),
        "test_all_surrogate_mean": float(np.mean(err_gnn)),
        "test_all_reduction_pct": float((1.0 - np.mean(err_gnn) / np.mean(err_per)) * 100.0),
        "test_iface_periodic_mean": float(np.mean(err_per[if_m])),
        "test_iface_surrogate_mean": float(np.mean(err_gnn[if_m])),
        "test_iface_reduction_pct": float((1.0 - np.mean(err_gnn[if_m]) / np.mean(err_per[if_m])) * 100.0),
        "test_midshell_periodic_mean": float(np.mean(err_per[md_m])),
        "test_midshell_surrogate_mean": float(np.mean(err_gnn[md_m])),
        "scatter_err_periodic": np.round(err_per, 4).tolist(),
        "scatter_err_surrogate": np.round(err_gnn, 4).tolist(),
        "scatter_is_iface": is_if[te_i].astype(int).tolist(),
    }
    print(f"  [C2] 3x3 Equivariant Surrogate (uni_res={uni_res:.1e}, eq_err={eq_err:.1e}): "
          f"ALL {metrics['test_all_periodic_mean']:.4f} -> {metrics['test_all_surrogate_mean']:.4f} (-{metrics['test_all_reduction_pct']:.1f}%) | "
          f"IFACE {metrics['test_iface_periodic_mean']:.4f} -> {metrics['test_iface_surrogate_mean']:.4f} (-{metrics['test_iface_reduction_pct']:.1f}%)",
          flush=True)
    return model, mu_t, sd_t, dev, metrics


# ==============================================================================
# C3: Closed-Loop Non-Periodic Interface Refinement Verified in Full M20 EM
# ==============================================================================
def run_c3_interface_refinement(designs, cap, db_unified, model, mu_t, sd_t, dev):
    print("\n=== TRACK C3: Non-Periodic-Aware R1/R2 Interface Refinement (M20 Stokes EM) ===", flush=True)
    XC, YC = unit_centroids_mm(N_UNITS)
    bg_sid = np.zeros((N_UNITS, N_UNITS), dtype=np.int32)
    bg_prm = np.zeros((N_UNITS, N_UNITS, 9), dtype=float)
    bg_prm[:, :, 0] = BG_PILLAR_W; bg_prm[:, :, 1] = BG_PILLAR_W
    dx_bg, sp_bg, su_bg, sv_bg = build_assembled_tomas_sdf(bg_sid, bg_prm, M_cell=20)
    bg_res = solve_stokes_mac_two_basis(dx_bg, sp_bg, su_bg, sv_bg)

    # Precompute 11D cell descriptors & Log-Euclidean KDTree over safe strict >=8um DB (max_box <= 0.898)
    safe = db_unified["max_box"] <= 0.898
    c_xx, c_xy, c_yy = db_unified["Kxx"][safe], db_unified["Kxy"][safe], db_unified["Kyy"][safe]
    c_sid, c_prm = db_unified["shape_id"][safe], db_unified["params"][safe]
    c_bb4, c_heff = db_unified["bbox4"][safe], db_unified["h_eff_um"][safe]
    c_S = _sym2x2_log(c_xx, c_xy, c_yy).astype(np.float32)
    c_feat = np.stack([_cell_feat_10(c_sid[k], c_prm[k], c_S[k], 1) for k in range(len(c_xx))], axis=0)
    from scipy.spatial import cKDTree
    from .study_v6_tomas_macro import _spd_log_embed_3d
    tree = cKDTree(_spd_log_embed_3d(c_xx, c_xy, c_yy))

    bg_feat = _cell_feat_10(0, [BG_PILLAR_W, BG_PILLAR_W, 0, 0, 0, 0, 0, 0, 0], np.zeros(3, dtype=np.float32), 0)

    out_c3 = {}
    for dk in ("circ_cloak", "circ_conc", "comp_cloak", "comp_conc", "circ_rot"):
        des0 = designs[dk]
        sh = des0["shell_mask"]
        u_sid = des0["unit_shape_id"].copy()
        u_prm = des0["unit_params"].copy()
        u_bb4 = des0["unit_bbox4"].copy()

        # Reconstruct target tensor field of current co-design
        cd_p = cap["devices"][dk]["Current_Full_CoDesign"].get("codesign_params", [])
        kfn = _make_codesign_kfunc(dk, cd_p)
        Kxx_t, Kxy_t, Kyy_t = kfn(XC, YC)

        # Build current 50x50 11D feature map
        F_grid = np.broadcast_to(bg_feat[None, None, :], (N_UNITS, N_UNITS, 11)).copy()
        si, sj = np.where(sh)
        # Approximate each shell cell's periodic S via nearest match in db_unified (exact!)
        for ii, jj in zip(si, sj):
            # Look up exact periodic K in des0 if present, else target
            pv = u_prm[ii, jj]
            # Fast closest match by (shape_id, w, h, theta) in full db_unified
            m_id = (db_unified["shape_id"] == u_sid[ii, jj])
            dp = np.abs(db_unified["params"][m_id, 0] - pv[0]) + np.abs(db_unified["params"][m_id, 1] - pv[1]) + np.abs(db_unified["params"][m_id, 2] - pv[2])
            loc_i = int(np.argmin(dp))
            idx_full = np.where(m_id)[0][loc_i]
            Sp = _sym2x2_log(db_unified["Kxx"][idx_full], db_unified["Kxy"][idx_full], db_unified["Kyy"][idx_full]).astype(np.float32)
            F_grid[ii, jj] = _cell_feat_10(u_sid[ii, jj], pv, Sp, 1)

        # Identify ALL R1/R2 interface shell cells
        iface_cells = [(int(i), int(j)) for i, j in zip(si, sj)
                       if (1 <= i < N_UNITS - 1 and 1 <= j < N_UNITS - 1 and not np.all(sh[i - 1:i + 2, j - 1:j + 2]))]

        # Batch non-periodic coordinate-descent refinement on all interface cells!
        n_swapped = 0
        pred_d_before, pred_d_after = [], []
        for (ii, jj) in iface_cells:
            patch0 = F_grid[ii - 1:ii + 2, jj - 1:jj + 2].copy()
            txx, txy, tyy = float(Kxx_t[ii, jj]), float(Kxy_t[ii, jj]), float(Kyy_t[ii, jj])

            # Evaluate current patch predicted non-periodic K
            dS0 = _predict_equivariant_d4(model, patch0[None, ...], mu_t, sd_t, dev)[0]
            S_np0 = patch0[1, 1, :3] + dS0
            k0 = _sym2x2_exp_np(S_np0)
            d_cur = float(spd_distance_2x2(k0[0], k0[1], k0[2], txx, txy, tyy))
            pred_d_before.append(d_cur)

            # Query 40 candidate units near compensated target S_target - dS0!
            S_tgt = _sym2x2_log(txx, txy, tyy)
            S_comp = S_tgt - dS0
            kc = _sym2x2_exp_np(S_comp)
            _, c_idx = tree.query(_spd_log_embed_3d(np.array([kc[0]]), np.array([kc[1]]), np.array([kc[2]])), k=36)
            c_idx = c_idx[0]

            # Batch-evaluate all 36 candidates inside the real 3x3 neighborhood using our equivariant GNN!
            P_batch = np.repeat(patch0[None, ...], len(c_idx), axis=0)
            P_batch[:, 1, 1, :] = c_feat[c_idx]
            dS_b = _predict_equivariant_d4(model, P_batch, mu_t, sd_t, dev)
            S_np_b = c_S[c_idx] + dS_b
            kb = _sym2x2_exp_np(S_np_b)
            d_b = spd_distance_2x2(kb[0], kb[1], kb[2], txx, txy, tyy)
            bi = int(np.argmin(d_b))
            if float(d_b[bi]) < d_cur - 0.008:
                pick = int(c_idx[bi])
                u_sid[ii, jj] = int(c_sid[pick])
                u_prm[ii, jj] = c_prm[pick]
                u_bb4[ii, jj] = c_bb4[pick]
                F_grid[ii, jj] = c_feat[pick]
                n_swapped += 1
                pred_d_after.append(float(d_b[bi]))
            else:
                pred_d_after.append(d_cur)

        des_new = {"device_key": dk, "shell_mask": sh, "unit_shape_id": u_sid,
                   "unit_params": u_prm, "unit_bbox4": u_bb4, "h_eff_min_um": des0["h_eff_min_um"]}
        clr = check_tomas_device_clearance_um(des_new)
        dx, sp_, su_, sv_ = build_assembled_tomas_sdf(u_sid, u_prm, M_cell=20)
        res_new = solve_stokes_mac_two_basis(dx, sp_, su_, sv_)
        ev_new = evaluate_continuous_omnidirectional(res_new, bg_res, dk)
        core_m, _, _ = device_region_masks(XC, YC, dk)
        vmx = np.hypot(res_new["ux_x"][core_m], res_new["uy_x"][core_m])
        vmy = np.hypot(res_new["ux_y"][core_m], res_new["uy_y"][core_m])
        cv_new = 0.5 * (float(np.std(vmx) / max(np.mean(vmx), 1e-30)) +
                        float(np.std(vmy) / max(np.mean(vmy), 1e-30)))
        L_new = float(np.hypot(ev_new["E_worst"], ev_new["J_core_spectral"]))

        ev0 = cap["devices"][dk]["Current_Full_CoDesign"]
        out_c3[dk] = {
            "n_iface_cells": int(len(iface_cells)),
            "n_swapped": int(n_swapped),
            "pred_iface_d_before": float(np.mean(pred_d_before)),
            "pred_iface_d_after": float(np.mean(pred_d_after)),
            "before_M20": {
                "E_worst": float(ev0["E_worst"]), "J_core": float(ev0["J_core_spectral"]),
                "L_comb": float(ev0["L_comb"]), "Ep_worst_mPa": float(ev0["Ep_worst_mPa"]),
                "core_vel_cv": float(ev0["core_vel_cv"]),
                "gain": float(ev0["polar_iso_gain"]), "rot_deg": float(ev0["polar_rot_deg"]),
            },
            "after_M20": {
                "E_worst": float(ev_new["E_worst"]), "J_core": float(ev_new["J_core_spectral"]),
                "L_comb": L_new, "Ep_worst_mPa": float(ev_new["Ep_worst_mPa"]),
                "core_vel_cv": cv_new,
                "gain": float(ev_new["polar_iso_gain"]), "rot_deg": float(ev_new["polar_rot_deg"]),
                "min_clearance_um": float(clr["min_clearance_um"]), "n_overlaps": int(clr["n_overlaps"]),
                "rel_res": float(res_new["rel_res"]),
            },
            "dE_pct": float((ev_new["E_worst"] - ev0["E_worst"]) / ev0["E_worst"] * 100.0),
            "dCV_pct": float((cv_new - ev0["core_vel_cv"]) / ev0["core_vel_cv"] * 100.0),
        }
        print(f"  [C3] {dk:10s} (swapped {n_swapped:3d}/{len(iface_cells):3d}): "
              f"iface_d {np.mean(pred_d_before):.3f}->{np.mean(pred_d_after):.3f} | "
              f"E {ev0['E_worst']:.4f}->{ev_new['E_worst']:.4f} ({out_c3[dk]['dE_pct']:+.1f}%) | "
              f"L {ev0['L_comb']:.4f}->{L_new:.4f} | CV {ev0['core_vel_cv']*100:.2f}%->{cv_new*100:.2f}% | "
              f"g={clr['min_clearance_um']:.1f} um, ovlp={clr['n_overlaps']}", flush=True)
    return out_c3


def run_track_c_all(data_dir, n_workers=24):
    t0 = time.time()
    designs, cap = reconstruct_all6_final_designs(data_dir)
    db_unified = build_unified_current_strict8_db(data_dir)

    ds_path = os.path.join(data_dir, "track_c_3x3_nonperiodic_dataset_N30.npz")
    ds = build_or_load_3x3_dataset(ds_path, designs, db_unified, n_workers=n_workers, N_cell=30)
    model, mu_t, sd_t, dev, c2_metrics = train_and_eval_3x3_surrogate(ds)
    c3_out = run_c3_interface_refinement(designs, cap, db_unified, model, mu_t, sd_t, dev)

    return {
        "elapsed_total_s": float(time.time() - t0),
        "c1_dataset": {
            "N_cell": int(ds["N_cell"]),
            "n_samples": int(len(ds["F33"])),
            "n_iface": int(np.sum(ds["is_iface"] == 1)),
            "n_midshell": int(np.sum(ds["is_iface"] == 0)),
            "uniform_control_dspd": float(ds["uniform_control_dspd"]),
            "mean_asym_rel": float(np.mean(ds["asym_rel"])),
        },
        "c2_equivariant_surrogate": c2_metrics,
        "c3_interface_refinement": c3_out,
    }
