"""Complete 5-Member Microscale Study: Independent Exploration & Head-to-Head Comparison
of S1 Ellipse, S2 Capsule, S3 Superellipse, S4 Fish, and S5 Gielis-9D (vs. S0 Rectangle Baseline),
Followed by Simultaneous 5-Member Integration (S1 U S2 U S3 U S4 U S5).

Modules:
  - Dense DB Builders (N=40 Cut-Cell Fixed-Lattice Full-Tensor Stokes, Exact D4 Expansion):
      * build_or_load_dense_s2_capsule_db      (NEW: parity-density ~33k entries)
      * build_or_load_dense_s3_superellipse_db (NEW: parity-density ~48k entries across n != 2)
      * Loads existing dense S0 Rect, S1 Ellipse, S4 Fish, S5 Gielis-9D
  - G1: Complete 3D (m, xi, psi) SPD(2) Manifold Exploration across Reg I / II / III,
        6x6 Pairwise IoU Matrix, 5-Member Exclusive Voxels, Greedy Addition Synergy Curve
        (1 -> 2 -> 3 -> 4 -> 5 members), and Leave-One-Out Marginal Contribution Audit.
  - G2: Directional Envelopes xi_max(psi; m=0), 60-deg Rotator Demand Line D(xi*, psi),
        and Strict Reg-III 5-Member 2D Winner-Territory Map.
  - G3: N=40 -> N=100 -> N=150 PARDISO Mesh Convergence on New Dense S2 & S3 Champions.
  - G4: All-6-Devices Strict >=8.0 um Unit-Cell Realizability & Clearance Audit
        (S0 Rect, each of S1..S5 individually, Int_5Member, and Int_All6).
  - G5: Controlled Full Pore-Scale 1000x1000 (M20, ~2M DOFs) 2-Basis Omnidirectional
        Stokes EM Benchmark across ALL 6 Devices:
          Part A (42 solves): Pure Microstructure Control (identical Min-Distortion map,
                              strict >=8.0 um) comparing S0, S1, S2, S3, S4, S5, and Int_5Member.
          Part B (6 solves):  Co-Design Full-System Check using pure 5-Member Integration
                              (S1..S5 with ZERO rectangles) vs. Full S0..S5 Integration.
"""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from reproduction.geometry import N_UNITS, unit_centroids_mm, device_region_masks
from .study_theory import minimum_distortion_tensor_field
from .study_microscale import spd_distance_2x2
from .study_v2 import solve_stokes_mac_two_basis, evaluate_continuous_omnidirectional
from .study_v4 import K0_DB_REF_N40_DIMLESS
from .study_v6_tomas_micro import (
    PITCH_UM, BG_PILLAR_W, XI_STAR_ROT60, SHAPE_NAMES,
    shape_local_polygon, conservative_min_thickness_um,
    periodic_clearance_and_bbox, solve_periodic_tomas_stokes,
    _d4_expand_shape_entry,
)
from .study_v6_tomas_macro import (
    design_tomas_clearance_safe,
    check_tomas_device_clearance_um,
    build_assembled_tomas_sdf,
)
from .study_ellipse_reachability import (
    ALL_SIX_DEVICES,
    tensor_to_spd_coords,
    spd_coords_to_tensor,
    convert_rect_db_to_unified,
    filter_unified_db,
    exact_min_spd_to_db,
    compute_directional_envelope_at_m,
)
from .study_four_family_reachability import (
    _poly_area,
    _fast_rotated_maxbox,
    _worker_solve_poly_shape_cell,
    _expand_and_save_poly_db,
)
from .study_capstone_paper_vs_current import (
    _make_codesign_kfunc,
    _target_specs,
)


FIVE_MEMBER_KEYS = [
    "S1_Ellipse",
    "S2_Capsule",
    "S3_Superellipse",
    "S4_Fish",
    "S5_Gielis9D",
]

ALL_COMPARE_KEYS = [
    "S0_Rect",
    "S1_Ellipse",
    "S2_Capsule",
    "S3_Superellipse",
    "S4_Fish",
    "S5_Gielis9D",
    "Int_5Member",
]

# Superellipse Lamé exponents strictly excluding n=2.0 (which is S1_Ellipse)
SUPERELL_N_LEVELS = [
    (1.2, "std"),
    (1.5, "std"),
    (2.5, "std"),
    (3.0, "std"),
    (4.0, "dense"),
    (6.0, "dense"),
    (8.0, "std"),
]

MERGE_KEYS = (
    "Kxx", "Kxy", "Kyy", "shape_id", "params", "w", "h", "theta",
    "h_nom_um", "h_eff_um", "g_per_um", "max_box", "bbox4", "porosity",
)


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def _capsule_exact_maxbox(w, h, theta_rad):
    """Exact rotated axis-aligned bounding box side of a capsule (stadium) of length w >= h."""
    L = max(float(w) - float(h), 0.0)
    c, s = abs(float(np.cos(theta_rad))), abs(float(np.sin(theta_rad)))
    return float(max(L * c + float(h), L * s + float(h)))


def merge_unified_dbs(db_list):
    """Concatenate multiple unified-schema DB dictionaries cleanly."""
    merged = {}
    for k in MERGE_KEYS:
        merged[k] = np.concatenate([np.asarray(d[k]) for d in db_list], axis=0)
    merged["N_cell"] = np.array(40, dtype=int)
    merged["k0_ref"] = np.array(K0_DB_REF_N40_DIMLESS, dtype=float)
    return merged


# ==============================================================================
# 1. Parity-Density Full-Domain Builders for S2 Capsule & S3 Superellipse (N=40)
# ==============================================================================
def build_or_load_dense_s2_capsule_db(cache_path, n_workers=24, force_rebuild=False):
    """Build or load full-domain parity-density S2 Capsule full-tensor Stokes DB (N=40).
    Matches the exact (w, h, theta) sampling richness of Dense S1 Ellipse (~33k D4 entries)."""
    if (not force_rebuild) and os.path.exists(cache_path):
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tasks = []
    seen = set()
    idx = 0

    def try_add(w, h, deg, box_ceil=0.95):
        nonlocal idx
        w = round(float(w), 4); h = round(float(h), 4); deg = round(float(deg), 3)
        if h > w + 1e-9:
            return
        th = float(np.radians(deg))
        if _capsule_exact_maxbox(w, h, th) > box_ceil + 1e-6:
            return
        key = (w, h, deg)
        if key in seen:
            return
        seen.add(key)
        pvec = np.array([w, h, th, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        tasks.append((idx, 2, pvec, 0))
        idx += 1

    # 1) Full 0-deg principal-value plane matching Ellipse Dense
    grid0 = sorted(set(list(np.round(np.arange(0.06, 0.941, 0.02), 4)) + [0.04, 0.96]))
    for w in grid0:
        for h in grid0:
            if h <= w + 1e-9:
                try_add(w, h, 0.0, box_ceil=0.961)

    # 2) Full 3D paper-range [0.06, 0.94] at 0.04 step & 5-deg angle grid
    sizes_3d = sorted(set(list(np.round(np.arange(0.06, 0.941, 0.04), 4)) + [0.08, 0.10, 0.12, 0.16, 0.20, 0.56]))
    for deg in np.arange(0.0, 45.01, 5.0):
        for w in sizes_3d:
            for h in sizes_3d:
                if h <= w + 1e-9:
                    try_add(w, h, deg, box_ceil=0.95)

    # 3) Angle-aware extended oblique long-axis w in [0.96, 1.34] at 0.02 step & 2.5-deg grid
    w_ext = np.round(np.arange(0.96, 1.341, 0.02), 4)
    h_ext = sorted(set([0.06, 0.08, 0.10, 0.11, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22,
                        0.24, 0.28, 0.32, 0.36, 0.40, 0.46, 0.52, 0.58, 0.64, 0.70]))
    for deg in np.arange(0.0, 45.01, 2.5):
        for w in w_ext:
            for h in h_ext:
                if h <= w + 1e-9:
                    try_add(w, h, deg, box_ceil=0.95)

    # 4) Hard-zone 15-42.5 deg fine refinement on [0.76, 0.94]
    for deg in (15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0, 37.5, 40.0, 42.5):
        for w in np.round(np.arange(0.76, 0.941, 0.02), 4):
            for h in (0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.24, 0.28, 0.32, 0.38, 0.44):
                if h <= w + 1e-9:
                    try_add(w, h, deg, box_ceil=0.95)

    t0 = time.time()
    print(f"  [S2 Capsule Dense] Solving {len(tasks)} canonical N=40 cut-cell Stokes cells ({n_workers} workers)...", flush=True)
    solved = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for res in ex.map(_worker_solve_poly_shape_cell, tasks, chunksize=24):
            if res is not None:
                solved.append(res)
    print(f"  [S2 Capsule Dense] Solved {len(solved)}/{len(tasks)} cells in {time.time() - t0:.1f}s", flush=True)
    return _expand_and_save_poly_db(solved, 2, cache_path, "S2 Capsule Dense")


def build_or_load_dense_s3_superellipse_db(cache_path, n_workers=24, force_rebuild=False):
    """Build or load full-domain parity-density S3 Superellipse full-tensor Stokes DB (N=40)
    spanning 7 Lamé exponents n in {1.2, 1.5, 2.5, 3.0, 4.0, 6.0, 8.0} (strictly n != 2)."""
    if (not force_rebuild) and os.path.exists(cache_path):
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tasks = []
    seen = set()
    idx = 0

    base_polys = {}
    for n_val, _ in SUPERELL_N_LEVELS:
        base_polys[n_val] = shape_local_polygon(3, [1.0, 1.0, 0.0, n_val, 0, 0, 0, 0, 0], n_pts=72)

    def try_add(w, h, deg, n_val, arch_id, box_ceil=0.95):
        nonlocal idx
        w = round(float(w), 4); h = round(float(h), 4); deg = round(float(deg), 3)
        if h > w + 1e-9:
            return
        th = float(np.radians(deg))
        bp = base_polys[n_val]
        scaled_poly = np.column_stack([bp[:, 0] * w, bp[:, 1] * h])
        if _fast_rotated_maxbox(scaled_poly, th) > box_ceil + 1e-6:
            return
        key = (w, h, deg, round(n_val, 3))
        if key in seen:
            return
        seen.add(key)
        pvec = np.array([w, h, th, n_val, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        tasks.append((idx, 3, pvec, arch_id))
        idx += 1

    grid0_dense = sorted(set(list(np.round(np.arange(0.06, 0.941, 0.04), 4)) + [0.04, 0.08, 0.10, 0.12, 0.56, 0.96]))
    sizes_dense = sorted(set(list(np.round(np.arange(0.06, 0.941, 0.06), 4)) + [0.08, 0.10, 0.12, 0.16, 0.20, 0.28, 0.36, 0.56, 0.94]))
    sizes_std   = sorted(set(list(np.round(np.arange(0.06, 0.941, 0.08), 4)) + [0.08, 0.10, 0.12, 0.16, 0.20, 0.28, 0.36, 0.56, 0.94]))

    for a_idx, (n_val, tier) in enumerate(SUPERELL_N_LEVELS):
        # 1) 0-deg full plane
        g0 = grid0_dense if tier == "dense" else sizes_std + [0.04, 0.96]
        for w in g0:
            for h in g0:
                if h <= w + 1e-9:
                    try_add(w, h, 0.0, n_val, a_idx, box_ceil=0.961)

        # 2) Full 3D paper-range [0.06, 0.94]
        sz = sizes_dense if tier == "dense" else sizes_std
        angs = (0.0, 5.0, 10.0, 15.0, 20.0, 22.5, 25.0, 30.0, 35.0, 40.0, 45.0) if tier == "dense" \
            else (0.0, 10.0, 15.0, 22.5, 30.0, 37.5, 45.0)
        for deg in angs:
            for w in sz:
                for h in sz:
                    if h <= w + 1e-9:
                        try_add(w, h, deg, n_val, a_idx, box_ceil=0.95)

        # 3) Angle-aware extended oblique long-axis w in [0.96, 1.34]
        if tier == "dense":
            w_ext = np.round(np.arange(0.96, 1.341, 0.03), 4)
            h_ext = [0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.20, 0.24, 0.30, 0.38, 0.48]
            a_ext = (0.0, 10.0, 15.0, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0, 40.0, 42.5, 45.0)
        else:
            w_ext = np.round(np.arange(0.96, 1.341, 0.04), 4)
            h_ext = [0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.28, 0.38, 0.48]
            a_ext = (0.0, 15.0, 20.0, 22.5, 25.0, 30.0, 35.0, 40.0, 45.0)
        for deg in a_ext:
            for w in w_ext:
                for h in h_ext:
                    if h <= w + 1e-9:
                        try_add(w, h, deg, n_val, a_idx, box_ceil=0.95)

        # 4) Hard-zone 17.5-42.5 deg refinement on [0.80, 0.94]
        for deg in (17.5, 22.5, 27.5, 32.5, 37.5, 42.5):
            for w in (0.80, 0.84, 0.88, 0.92, 0.94):
                for h in (0.08, 0.10, 0.12, 0.14, 0.16, 0.20, 0.26):
                    try_add(w, h, deg, n_val, a_idx, box_ceil=0.95)

    t0 = time.time()
    print(f"  [S3 Superellipse Dense] Solving {len(tasks)} canonical N=40 cut-cell Stokes cells ({n_workers} workers)...", flush=True)
    solved = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for res in ex.map(_worker_solve_poly_shape_cell, tasks, chunksize=24):
            if res is not None:
                solved.append(res)
    print(f"  [S3 Superellipse Dense] Solved {len(solved)}/{len(tasks)} cells in {time.time() - t0:.1f}s", flush=True)
    return _expand_and_save_poly_db(solved, 3, cache_path, "S3 Superellipse Dense")


def load_all_five_member_dbs(data_dir, n_workers=24):
    """Load/build all parity-density individual libraries + 5-member & 6-family integrations."""
    v2_rect = convert_rect_db_to_unified(os.path.join(data_dir, "stokes_full_tensor_3d_N40.npz"))
    s0_rect = convert_rect_db_to_unified(os.path.join(data_dir, "stokes_full_tensor_v3_extended_N40.npz"))
    s1_ell  = {k: v for k, v in np.load(os.path.join(data_dir, "stokes_full_tensor_ellipse_dense_N40.npz")).items()}
    s2_cap  = build_or_load_dense_s2_capsule_db(
        os.path.join(data_dir, "stokes_full_tensor_s2_capsule_dense_N40.npz"), n_workers=n_workers,
    )
    s3_se   = build_or_load_dense_s3_superellipse_db(
        os.path.join(data_dir, "stokes_full_tensor_s3_superellipse_dense_N40.npz"), n_workers=n_workers,
    )
    s4_fish = {k: v for k, v in np.load(os.path.join(data_dir, "stokes_full_tensor_s4_fish_dense_N40.npz")).items()}
    s5_g9d  = {k: v for k, v in np.load(os.path.join(data_dir, "stokes_full_tensor_gielis_active9d_N40.npz")).items()}

    raw_members = {
        "Paper_V2_Rect":   v2_rect,
        "S0_Rect":         s0_rect,
        "S1_Ellipse":      s1_ell,
        "S2_Capsule":      s2_cap,
        "S3_Superellipse": s3_se,
        "S4_Fish":         s4_fish,
        "S5_Gielis9D":     s5_g9d,
    }
    raw_members["Int_5Member"] = merge_unified_dbs([raw_members[k] for k in FIVE_MEMBER_KEYS])
    raw_members["Int_All6"]    = merge_unified_dbs([s0_rect] + [raw_members[k] for k in FIVE_MEMBER_KEYS])
    return raw_members


# ==============================================================================
# 2. Module G1: 3D SPD(2) Manifold, 6x6 IoU, Exclusive Voxels & Synergy Curves
# ==============================================================================
def run_g1_3d_manifold_and_synergy(raw_members):
    print("\n=== G1: 5-Member Independent 3D SPD(2) Exploration -> Simultaneous Integration ===", flush=True)
    m_grid   = np.linspace(-3.0, 2.0, 26)
    xi_grid  = np.linspace(0.0, 2.4, 25)
    psi_grid = np.linspace(0.0, 45.0, 10)
    MG, XG, PG = np.meshgrid(m_grid, xi_grid, psi_grid, indexing="ij")
    m_f, xi_f, psi_f = MG.ravel(), XG.ravel(), PG.ravel()
    Txx, Txy, Tyy = spd_coords_to_tensor(m_f, xi_f, psi_f)
    dm = float(m_grid[1] - m_grid[0])
    dxi = float(xi_grid[1] - xi_grid[0])
    dpsi_rad = float(np.radians(psi_grid[1] - psi_grid[0]))
    w_riem = np.maximum(np.sinh(2.0 * xi_f), 0.5 * dxi) * dm * dxi * dpsi_rad * 8.0

    regimes = {
        "RegI":   dict(h_nom_min_um=0.0, h_eff_min_um=0.0, g_per_min_um=0.0, max_box_ceil=0.95),
        "RegII":  dict(h_nom_min_um=8.0, h_eff_min_um=0.0, g_per_min_um=8.0, max_box_ceil=0.95),
        "RegIII": dict(h_nom_min_um=0.0, h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
    }

    def summarize_ext(db):
        l1, l2, m, xi, psi = tensor_to_spd_coords(db["Kxx"], db["Kxy"], db["Kyy"])
        m0 = np.abs(m) <= 0.15
        iso = xi <= 0.05
        ap = np.minimum(np.abs(psi), 90.0 - np.abs(psi))
        def smax(lo, hi):
            s = m0 & (ap >= lo) & (ap <= hi)
            return float(np.max(xi[s])) if np.any(s) else 0.0
        return {
            "n_entries": int(len(l1)),
            "m_min": float(np.min(m)), "m_max": float(np.max(m)),
            "K_iso_min": float(np.exp(np.min(m[iso]))) if np.any(iso) else None,
            "K_iso_max": float(np.exp(np.max(m[iso]))) if np.any(iso) else None,
            "xi_max_global": float(np.max(xi)),
            "aniso_max_global": float(np.exp(2.0 * np.max(xi))),
            "xi_m0_0deg": smax(0.0, 2.5),
            "xi_m0_22p5deg": smax(20.0, 25.0),
            "xi_m0_45deg": smax(42.5, 45.0),
        }

    out = {"n_grid_total": int(len(m_f)), "regimes": {}}
    indiv_keys = ["Paper_V2_Rect", "S0_Rect"] + FIVE_MEMBER_KEYS
    fam6_keys = ["S0_Rect"] + FIVE_MEMBER_KEYS

    for rname, rkwargs in regimes.items():
        d_map = {}
        ext_map = {}
        for k in indiv_keys:
            sub = filter_unified_db(raw_members[k], **rkwargs)
            ext_map[k] = summarize_ext(sub)
            d_map[k], _ = exact_min_spd_to_db(Txx, Txy, Tyy, sub, k_query=48)

        # Exact min across 5 members & all 6 families (mathematically identical to querying merged DB!)
        d_map["Int_5Member"] = np.minimum.reduce([d_map[k] for k in FIVE_MEMBER_KEYS])
        d_map["Int_All6"]    = np.minimum(d_map["S0_Rect"], d_map["Int_5Member"])
        ext_map["Int_5Member"] = summarize_ext(filter_unified_db(raw_members["Int_5Member"], **rkwargs))
        ext_map["Int_All6"]    = summarize_ext(filter_unified_db(raw_members["Int_All6"], **rkwargs))

        tol = 0.12
        masks = {k: (d <= tol) for k, d in d_map.items()}
        m_low = m_f < -0.5; m_mid = np.abs(m_f) <= 0.5; m_hi = m_f > 0.5
        p_ax = psi_f <= 15.0; p_ob = (psi_f > 15.0) & (psi_f < 30.0); p_dg = psi_f >= 30.0

        per_db = {}
        for k in indiv_keys + ["Int_5Member", "Int_All6"]:
            mk = masks[k]
            per_db[k] = {
                **ext_map[k],
                "n_voxels": int(np.sum(mk)),
                "voxel_frac": float(np.mean(mk)),
                "riemann_vol": float(np.sum(w_riem[mk])),
                "mean_d_spd_3d": float(np.mean(d_map[k])),
                "m_lo": int(np.sum(mk & m_low)), "m_mid": int(np.sum(mk & m_mid)), "m_hi": int(np.sum(mk & m_hi)),
                "psi_ax": int(np.sum(mk & p_ax)), "psi_ob": int(np.sum(mk & p_ob)), "psi_dg": int(np.sum(mk & p_dg)),
            }

        # 6x6 Pairwise IoU matrix (S0 + S1..S5)
        iou_mat = np.zeros((6, 6), dtype=float)
        for i, ka in enumerate(fam6_keys):
            for j, kb in enumerate(fam6_keys):
                ma, mb = masks[ka], masks[kb]
                iou_mat[i, j] = float(np.sum(ma & mb) / max(np.sum(ma | mb), 1))

        # 5-Member Exclusive Voxels & Leave-One-Out (LOO) Drop
        union5 = masks["Int_5Member"]
        exclusive_5 = {}
        loo_5 = {}
        for k in FIVE_MEMBER_KEYS:
            others = np.logical_or.reduce([masks[o] for o in FIVE_MEMBER_KEYS if o != k])
            excl = masks[k] & (~others)
            exclusive_5[k] = {
                "n_unique_voxels": int(np.sum(excl)),
                "unique_riem_vol": float(np.sum(w_riem[excl])),
                "unique_m_mean": float(np.mean(m_f[excl])) if np.any(excl) else None,
                "unique_xi_mean": float(np.mean(xi_f[excl])) if np.any(excl) else None,
                "unique_psi_mean": float(np.mean(psi_f[excl])) if np.any(excl) else None,
            }
            loo_5[k] = {
                "without_voxels": int(np.sum(others)),
                "without_riem_vol": float(np.sum(w_riem[others])),
                "drop_voxels": int(np.sum(union5) - np.sum(others)),
                "drop_riem_vol": float(np.sum(w_riem[union5]) - np.sum(w_riem[others])),
            }

        # S0 Rect marginal contribution beyond 5-member integration
        rect_beyond_5 = int(np.sum(masks["S0_Rect"] & (~union5)))

        # Greedy Addition Synergy Curve (starting from single best Riemannian volume member)
        rem = list(FIVE_MEMBER_KEYS)
        cur_mask = np.zeros_like(union5, dtype=bool)
        cur_d = np.full_like(d_map["S1_Ellipse"], 1e9)
        greedy_curve = []
        for step in range(1, 6):
            best_k = max(rem, key=lambda k: float(np.sum(w_riem[cur_mask | masks[k]])))
            rem.remove(best_k)
            cur_mask = cur_mask | masks[best_k]
            cur_d = np.minimum(cur_d, d_map[best_k])
            greedy_curve.append({
                "step": step,
                "added_member": best_k,
                "n_voxels": int(np.sum(cur_mask)),
                "voxel_frac": float(np.mean(cur_mask)),
                "riemann_vol": float(np.sum(w_riem[cur_mask])),
                "mean_d_spd_3d": float(np.mean(cur_d)),
            })

        # Fixed progressive scientific order: S1 -> +S2 -> +S3 -> +S4 -> +S5
        prog_mask = np.zeros_like(union5, dtype=bool)
        prog_d = np.full_like(d_map["S1_Ellipse"], 1e9)
        progressive_curve = []
        for step, k in enumerate(FIVE_MEMBER_KEYS, start=1):
            prog_mask = prog_mask | masks[k]
            prog_d = np.minimum(prog_d, d_map[k])
            progressive_curve.append({
                "step": step,
                "added_member": k,
                "n_voxels": int(np.sum(prog_mask)),
                "voxel_frac": float(np.mean(prog_mask)),
                "riemann_vol": float(np.sum(w_riem[prog_mask])),
                "mean_d_spd_3d": float(np.mean(prog_d)),
            })

        out["regimes"][rname] = {
            "per_db": per_db,
            "fam6_order": fam6_keys,
            "iou_6x6": np.round(iou_mat, 4).tolist(),
            "exclusive_5member": exclusive_5,
            "loo_5member": loo_5,
            "rect_unique_beyond_5member": rect_beyond_5,
            "greedy_synergy_curve": greedy_curve,
            "progressive_s1_to_s5_curve": progressive_curve,
        }
        print(f"  [G1 {rname}] Voxels / Vol: " +
              " | ".join(f"{k}={per_db[k]['n_voxels']}({per_db[k]['riemann_vol']:.1f})"
                         for k in ["S0_Rect"] + FIVE_MEMBER_KEYS + ["Int_5Member", "Int_All6"]), flush=True)
    return out


# ==============================================================================
# 3. Module G2: Directional Envelopes, 60-deg Line & 5-Member 2D Winner Map
# ==============================================================================
def run_g2_envelopes_and_winner_map(raw_members):
    print("\n=== G2: Directional Envelopes, 60-deg Rotator Line & 5-Member 2D Winner Map ===", flush=True)
    psi_45 = np.linspace(0.0, 45.0, 19)
    reg_specs = {
        "RegI":   dict(h_nom_min_um=0.0, h_eff_min_um=0.0, g_per_min_um=0.0, max_box_ceil=0.95),
        "RegIII": dict(h_nom_min_um=0.0, h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
    }

    env_out = {"psi_45": psi_45.tolist(), "regimes": {}}
    rot60_out = {"psi_45": psi_45.tolist(), "xi_star": float(XI_STAR_ROT60), "regimes": {}}

    Txx_r, Txy_r, Tyy_r = spd_coords_to_tensor(np.zeros_like(psi_45), np.full_like(psi_45, XI_STAR_ROT60), psi_45)

    for rname, rkwargs in reg_specs.items():
        env_out["regimes"][rname] = {}
        rot60_out["regimes"][rname] = {}
        dbs = {k: filter_unified_db(raw_members[k], **rkwargs)
               for k in ["Paper_V2_Rect", "S0_Rect"] + FIVE_MEMBER_KEYS + ["Int_5Member"]}
        for k, sub in dbs.items():
            env_out["regimes"][rname][k] = compute_directional_envelope_at_m(
                sub, m0=0.0, eps_m=0.15, psi_centers=psi_45,
            )
            d_r, _ = exact_min_spd_to_db(Txx_r, Txy_r, Tyy_r, sub, k_query=48)
            rot60_out["regimes"][rname][k] = {
                "d_spd": d_r.tolist(),
                "max_d": float(np.max(d_r)),
                "mean_d": float(np.mean(d_r)),
                "d_22p5": float(d_r[9]),
                "d_45": float(d_r[-1]),
            }
        print(f"  [G2 {rname}] 60-deg max_D / mean_D: " +
              " | ".join(f"{k}={rot60_out['regimes'][rname][k]['max_d']:.4f}/{rot60_out['regimes'][rname][k]['mean_d']:.4f}"
                         for k in ["S0_Rect"] + FIVE_MEMBER_KEYS + ["Int_5Member"]), flush=True)

    # 2D (m=0, xi in [0.3, 2.2], psi in [0, 45]) 5-Member Winner-Territory Map under Strict RegIII
    xi_2d = np.linspace(0.30, 2.20, 39)
    psi_2d = np.linspace(0.0, 45.0, 37)
    XI2, PSI2 = np.meshgrid(xi_2d, psi_2d, indexing="ij")
    Txx2, Txy2, Tyy2 = spd_coords_to_tensor(np.zeros_like(XI2).ravel(), XI2.ravel(), PSI2.ravel())

    d2_reg3 = {}
    for k in ["S0_Rect"] + FIVE_MEMBER_KEYS:
        sub = filter_unified_db(raw_members[k], h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
        d2_reg3[k], _ = exact_min_spd_to_db(Txx2, Txy2, Tyy2, sub, k_query=48)

    stack5 = np.vstack([d2_reg3[k] for k in FIVE_MEMBER_KEYS])  # (5, N)
    best_idx = np.argmin(stack5, axis=0)
    best_d = np.min(stack5, axis=0)
    second_d = np.partition(stack5, 1, axis=0)[1]
    winner = np.where((second_d - best_d) >= 0.005, best_idx, 5)  # 5 = tie (<0.005)
    shares = {k: float(np.mean(winner == i)) for i, k in enumerate(FIVE_MEMBER_KEYS)}
    shares["tie"] = float(np.mean(winner == 5))

    # Improvement of Int_5Member over S0_Rect & over Best Single Member (S5_Gielis9D)
    delta_vs_rect = d2_reg3["S0_Rect"] - best_d
    delta_vs_g9d  = d2_reg3["S5_Gielis9D"] - best_d

    winner_2d = {
        "xi_grid": xi_2d.tolist(),
        "psi_grid": psi_2d.tolist(),
        "member_order": FIVE_MEMBER_KEYS,
        "winner_id": winner.reshape(XI2.shape).astype(int).tolist(),
        "shares": shares,
        "int5_vs_rect_mean_gain": float(np.mean(delta_vs_rect)),
        "int5_vs_rect_max_gain": float(np.max(delta_vs_rect)),
        "int5_vs_rect_win_frac": float(np.mean(delta_vs_rect > 0.005)),
        "int5_vs_g9d_mean_gain": float(np.mean(delta_vs_g9d)),
        "int5_vs_g9d_max_gain": float(np.max(delta_vs_g9d)),
        "int5_vs_g9d_improve_frac": float(np.mean(delta_vs_g9d > 0.005)),
        "delta_vs_rect_2d": np.round(delta_vs_rect.reshape(XI2.shape), 4).tolist(),
    }
    print(f"  [G2 RegIII 5-Member Winner Shares]: { {k: round(v*100, 1) for k, v in shares.items()} }", flush=True)
    return {"envelopes_m0": env_out, "rotator_60_line": rot60_out, "winner_map_reg3": winner_2d}


# ==============================================================================
# 4. Module G3: N=40 -> N=100 -> N=150 PARDISO Verification of New S2 & S3 Champions
# ==============================================================================
def run_g3_n150_new_champions(raw_members):
    print("\n=== G3: N=40 -> N=100 -> N=150 PARDISO Confirmation (New Dense S2 & S3 Champions) ===", flush=True)
    t_225 = spd_coords_to_tensor(0.0, XI_STAR_ROT60, 22.5)
    t_45  = spd_coords_to_tensor(0.0, XI_STAR_ROT60, 45.0)
    targets = [("rot22p5_reg3", t_225), ("rot45_reg3", t_45)]
    out = {}
    for fam_k in ("S2_Capsule", "S3_Superellipse"):
        sub = filter_unified_db(raw_members[fam_k], h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
        for tname, (txx, txy, tyy) in targets:
            dists = spd_distance_2x2(sub["Kxx"], sub["Kxy"], sub["Kyy"], txx, txy, tyy)
            bi = int(np.argmin(dists))
            sid = int(sub["shape_id"][bi])
            pv = sub["params"][bi].astype(float)
            by_N = {}
            K_prev = None
            for N in (40, 100, 150):
                r = solve_periodic_tomas_stokes(sid, pv, N=N, use_pardiso=(N >= 100))
                d_t = float(spd_distance_2x2(r["Kxx"], r["Kxy"], r["Kyy"], txx, txy, tyy))
                _, _, m_v, xi_v, psi_v = tensor_to_spd_coords(r["Kxx"], r["Kxy"], r["Kyy"])
                by_N[f"N{N}"] = {
                    "Kxx": float(r["Kxx"]), "Kxy": float(r["Kxy"]), "Kyy": float(r["Kyy"]),
                    "m": float(m_v), "xi": float(xi_v), "psi_deg": float(psi_v),
                    "d_target": d_t, "rel_res": float(r["rel_res"]),
                }
                if N == 100:
                    K_prev = (r["Kxx"], r["Kxy"], r["Kyy"])
                elif N == 150:
                    by_N["d_N100_N150"] = float(spd_distance_2x2(r["Kxx"], r["Kxy"], r["Kyy"], *K_prev))
            key = f"{fam_k}_{tname}"
            out[key] = {
                "family": fam_k, "target": tname, "shape_id": sid,
                "params": pv.tolist(),
                "h_eff_um": float(sub["h_eff_um"][bi]),
                "g_per_um": float(sub["g_per_um"][bi]),
                "by_N": by_N,
            }
            print(f"  [G3] {key:28s}: d_N40={by_N['N40']['d_target']:.4f} -> "
                  f"N100={by_N['N100']['d_target']:.4f} -> N150={by_N['N150']['d_target']:.4f} "
                  f"(drift={by_N['d_N100_N150']:.4f}, h={sub['h_eff_um'][bi]:.1f}, g={sub['g_per_um'][bi]:.1f} um)",
                  flush=True)
    return out


# ==============================================================================
# 5. Module G4: All-6-Devices Strict >=8 um Unit-Cell Realizability Audit
# ==============================================================================
def run_g4_all6_unit_realizability(raw_members):
    print("\n=== G4: All-6-Devices Strict >=8.0 um Unit Realizability (Single Members vs. 5-Member Integration) ===", flush=True)
    reg3_dbs = {
        k: filter_unified_db(raw_members[k], h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
        for k in ["S0_Rect"] + FIVE_MEMBER_KEYS + ["Int_5Member", "Int_All6"]
    }

    out = {"devices": {}, "designs_reg3_min_dist": {}}
    for dk in ALL_SIX_DEVICES:
        kfn = lambda X, Y, _dk=dk: minimum_distortion_tensor_field(X, Y, _dk)
        dev_res = {}
        dev_des = {}
        for lib_k, db_sub in reg3_dbs.items():
            des = design_tomas_clearance_safe(dk, kfn, db_sub, enforce_gmin_um=8.15)
            clr = check_tomas_device_clearance_um(des)
            sh = des["shell_mask"]
            counts = {SHAPE_NAMES[s]: int(np.sum(des["unit_shape_id"][sh] == s)) for s in range(6)}
            dev_res[lib_k] = {
                "avg_spd": float(des["avg_spd"]),
                "max_spd": float(des["max_spd"]),
                "min_clearance_um": float(clr["min_clearance_um"]),
                "h_eff_min_um": float(des["h_eff_min_um"]),
                "n_overlaps": int(clr["n_overlaps"]),
                "shape_counts": counts,
            }
            if lib_k in ALL_COMPARE_KEYS:
                dev_des[lib_k] = des
        out["devices"][dk] = dev_res
        out["designs_reg3_min_dist"][dk] = dev_des
        print(f"  [G4] {dk:10s} avg_d: " +
              " | ".join(f"{k}={dev_res[k]['avg_spd']:.4f}" for k in ALL_COMPARE_KEYS + ["Int_All6"]), flush=True)
    return out


# ==============================================================================
# 6. Module G5: Controlled All-6-Devices M20 (1000x1000) 2-Basis Stokes EM
#               Single Members (S0, S1..S5) vs. 5-Member Integration (Int_5Member)
# ==============================================================================
def _eval_one_m20(dk, des, bg_res, XC, YC):
    t0 = time.time()
    clr = check_tomas_device_clearance_um(des)
    dx, sp, su, sv = build_assembled_tomas_sdf(des["unit_shape_id"], des["unit_params"], M_cell=20)
    res = solve_stokes_mac_two_basis(dx, sp, su, sv)
    ev = evaluate_continuous_omnidirectional(res, bg_res, dk)
    core_m, sh, _ = device_region_masks(XC, YC, dk)
    vmx = np.hypot(res["ux_x"][core_m], res["uy_x"][core_m])
    vmy = np.hypot(res["ux_y"][core_m], res["uy_y"][core_m])
    ev["core_vel_cv"] = 0.5 * (float(np.std(vmx) / max(np.mean(vmx), 1e-30)) +
                               float(np.std(vmy) / max(np.mean(vmy), 1e-30)))
    ev["L_comb"] = float(np.hypot(ev["E_worst"], ev["J_core_spectral"]))
    gain_t, rot_t_rad = _target_specs(dk)
    rot_t_deg = float(np.degrees(rot_t_rad))
    ev["target_gain"] = gain_t
    ev["target_rot_deg"] = rot_t_deg
    ev["gain_rel_err_pct"] = float(abs(ev["polar_iso_gain"] - gain_t) / gain_t * 100.0)
    ev["rot_abs_err_deg"] = float(abs(ev["polar_rot_deg"] - rot_t_deg))
    ev["parasitic_aniso_pct"] = float((ev["polar_parasitic_aniso"] - 1.0) * 100.0)
    ev["min_clearance_um"] = float(clr["min_clearance_um"])
    ev["n_overlaps"] = int(clr["n_overlaps"])
    ev["h_eff_min_um"] = float(des["h_eff_min_um"])
    ev["avg_spd"] = float(des["avg_spd"])
    ev["shape_counts"] = {SHAPE_NAMES[s]: int(np.sum(des["unit_shape_id"][sh] == s)) for s in range(6)}
    ev["rel_res"] = float(res["rel_res"])
    ev["solve_time_s"] = float(time.time() - t0)
    ev.pop("angles_deg", None)
    ev.pop("E_out_curve", None)
    return ev


def run_g5_all6_m20_em_benchmarks(raw_members, g4_designs, data_dir):
    print("\n=== G5: Controlled All-6-Devices M20 (1000x1000) 2-Basis Stokes EM (Single vs. 5-Member Integrated) ===", flush=True)
    XC, YC = unit_centroids_mm(N_UNITS)

    bg_sid = np.zeros((N_UNITS, N_UNITS), dtype=np.int32)
    bg_prm = np.zeros((N_UNITS, N_UNITS, 9), dtype=float)
    bg_prm[:, :, 0] = BG_PILLAR_W; bg_prm[:, :, 1] = BG_PILLAR_W
    dx_bg, sp_bg, su_bg, sv_bg = build_assembled_tomas_sdf(bg_sid, bg_prm, M_cell=20)
    bg_res = solve_stokes_mac_two_basis(dx_bg, sp_bg, su_bg, sv_bg)
    print(f"  [G5] M20 Background solved (res={bg_res['rel_res']:.2e})", flush=True)

    # Part A: Pure Microstructure Control across ALL 6 Devices x 7 Libraries (42 solves)
    pure_micro = {dk: {} for dk in ALL_SIX_DEVICES}
    for dk in ALL_SIX_DEVICES:
        for lib_k in ALL_COMPARE_KEYS:
            des = g4_designs[dk][lib_k]
            ev = _eval_one_m20(dk, des, bg_res, XC, YC)
            pure_micro[dk][lib_k] = ev
            print(f"  [G5-Pure] {dk:10s} | {lib_k:15s}: E={ev['E_worst']:.4f}, J={ev['J_core_spectral']:.4f}, "
                  f"L={ev['L_comb']:.4f} | gain={ev['polar_iso_gain']:.3f}, rot={ev['polar_rot_deg']:+.2f}° | "
                  f"h={ev['h_eff_min_um']:.1f}, g={ev['min_clearance_um']:.1f} um ({ev['solve_time_s']:.1f}s)", flush=True)

    # Compute 6-device summary averages per library
    summary_6dev = {}
    for lib_k in ALL_COMPARE_KEYS:
        summary_6dev[lib_k] = {
            "mean_L": float(np.mean([pure_micro[dk][lib_k]["L_comb"] for dk in ALL_SIX_DEVICES])),
            "mean_E": float(np.mean([pure_micro[dk][lib_k]["E_worst"] for dk in ALL_SIX_DEVICES])),
            "mean_J": float(np.mean([pure_micro[dk][lib_k]["J_core_spectral"] for dk in ALL_SIX_DEVICES])),
            "mean_Ep_mPa": float(np.mean([pure_micro[dk][lib_k]["Ep_worst_mPa"] for dk in ALL_SIX_DEVICES])),
            "mean_avg_spd": float(np.mean([pure_micro[dk][lib_k]["avg_spd"] for dk in ALL_SIX_DEVICES])),
            "mean_gmin_um": float(np.mean([pure_micro[dk][lib_k]["min_clearance_um"] for dk in ALL_SIX_DEVICES])),
            "all6_dual8_pass": bool(all(
                (pure_micro[dk][lib_k]["h_eff_min_um"] >= 8.0 - 1e-4) and
                (pure_micro[dk][lib_k]["min_clearance_um"] >= 8.0 - 1e-4) and
                (pure_micro[dk][lib_k]["n_overlaps"] == 0)
                for dk in ALL_SIX_DEVICES
            )),
            "wins_lowest_L_count": int(sum(
                pure_micro[dk][lib_k]["L_comb"] <= min(pure_micro[dk][o]["L_comb"] for o in ALL_COMPARE_KEYS) + 1e-6
                for dk in ALL_SIX_DEVICES
            )),
        }
    print("  [G5-Pure 6-Device Mean L]: " +
          " | ".join(f"{k}={summary_6dev[k]['mean_L']:.4f}" for k in ALL_COMPARE_KEYS), flush=True)

    # Part B: Pure 5-Member Integration (ZERO Rectangles!) on Final Co-Design Maps (All 6 Devices)
    cap_path = os.path.join(data_dir, "capstone_paper_vs_current_results.json")
    cap = json.load(open(cap_path, encoding="utf-8"))
    db_int5_reg3 = filter_unified_db(raw_members["Int_5Member"], h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
    db_all6_reg3 = filter_unified_db(raw_members["Int_All6"],    h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)

    codesign_check = {}
    for dk in ALL_SIX_DEVICES:
        cd_params = cap["devices"][dk]["Current_Full_CoDesign"].get("codesign_params", [])
        kfn = _make_codesign_kfunc(dk, cd_params) if cd_params else (
            lambda X, Y, _dk=dk: minimum_distortion_tensor_field(X, Y, _dk)
        )
        des5 = design_tomas_clearance_safe(dk, kfn, db_int5_reg3, enforce_gmin_um=8.15)
        ev5 = _eval_one_m20(dk, des5, bg_res, XC, YC)
        des6 = design_tomas_clearance_safe(dk, kfn, db_all6_reg3, enforce_gmin_um=8.15)
        ev6 = _eval_one_m20(dk, des6, bg_res, XC, YC)
        ev_paper = cap["devices"][dk]["Paper_Original"]
        codesign_check[dk] = {
            "Paper_Original_L": float(ev_paper["L_comb"]),
            "Int_5Member_CoDesign": ev5,
            "Int_All6_DenseS2S3_CoDesign": ev6,
            "Int_5Member_L_reduction_vs_Paper_pct": float((1.0 - ev5["L_comb"] / ev_paper["L_comb"]) * 100.0),
            "Int_All6_L_reduction_vs_Paper_pct": float((1.0 - ev6["L_comb"] / ev_paper["L_comb"]) * 100.0),
        }
        print(f"  [G5-CoDesign] {dk:10s}: Paper L={ev_paper['L_comb']:.4f} | "
              f"Int_5Member (0% Rect) L={ev5['L_comb']:.4f} (-{codesign_check[dk]['Int_5Member_L_reduction_vs_Paper_pct']:.1f}%) | "
              f"Int_All6 (Dense S2+S3) L={ev6['L_comb']:.4f} (rot={ev6['polar_rot_deg']:+.2f}°)", flush=True)

    # Save exact 50x50 showcase designs for figV41 (circ_rot & comp_cloak across S1..S5 + Int_5Member)
    showcase_npz = {}
    for dk in ("circ_rot", "comp_cloak"):
        for lib_k in ALL_COMPARE_KEYS:
            des = g4_designs[dk][lib_k]
            showcase_npz[f"{dk}_{lib_k}_sid"] = des["unit_shape_id"].astype(np.int32)
            showcase_npz[f"{dk}_{lib_k}_prm"] = des["unit_params"].astype(np.float32)
            showcase_npz[f"{dk}_{lib_k}_sh"]  = des["shell_mask"].astype(bool)

    return {
        "pure_micro_all6": pure_micro,
        "pure_micro_6dev_summary": summary_6dev,
        "codesign_5member_vs_all6": codesign_check,
    }, showcase_npz


def run_all_five_member_study(data_dir, n_workers=24):
    t0 = time.time()
    raw_members = load_all_five_member_dbs(data_dir, n_workers=n_workers)
    g1 = run_g1_3d_manifold_and_synergy(raw_members)
    g2 = run_g2_envelopes_and_winner_map(raw_members)
    g3 = run_g3_n150_new_champions(raw_members)
    g4_full = run_g4_all6_unit_realizability(raw_members)
    g5, showcase_npz = run_g5_all6_m20_em_benchmarks(raw_members, g4_full["designs_reg3_min_dist"], data_dir)

    showcase_path = os.path.join(data_dir, "five_member_showcase_designs.npz")
    np.savez_compressed(showcase_path, **showcase_npz)

    return {
        "elapsed_total_s": float(time.time() - t0),
        "db_raw_counts": {k: int(len(v["Kxx"])) for k, v in raw_members.items()},
        "g1_3d_manifold_and_synergy": g1,
        "g2_envelopes_and_winner": g2,
        "g3_n150_new_champions": g3,
        "g4_all6_unit_realizability": g4_full["devices"],
        "g5_all6_m20_em": g5,
    }
