"""Comprehensive Ellipse-Only vs. Original Paper (Zhu et al.) Reachable-Space Study.

Systematically compares the complete 3D SPD(2) permeability reachable manifold
(m = 0.5 ln det(K/K0), xi = ln(lam1/lam2), psi = principal-axis angle) of pure
elliptical micropillars against the original paper's rectangular micropillars across
ALL physical, geometric, and manufacturability dimensions:

  - Dense Full-Tensor Ellipse Database (N=40 exact cut-cell periodic Stokes, D4 expanded):
      Covers 0-deg full principal-value plane [0.04, 0.96], full paper-range [0.06, 0.94],
      and angle-aware extended oblique long-axis range w <= 1.34 exploiting the exact L2
      ellipse bounding box sqrt(w^2 cos^2 th + h^2 sin^2 th) <= 0.95.
  - Controlled Multi-Baseline & Multi-Regime Separation:
      * Paper50_Apparent      : Original 50x50 0-deg staircase Rect + analytical R(th)
      * Rect0_Apparent_N40    : N=40 cut-cell 0-deg Rect [0.06, 0.94] + analytical R(th)
      * Ell0_Apparent_N40     : N=40 cut-cell 0-deg Ellipse [0.06, 0.94] + analytical R(th)
      * Paper_V2_Rect         : True fixed-lattice N=40 Rect in paper range w,h <= 0.94 (V2 DB)
      * Ell_PaperRange        : True fixed-lattice N=40 Ellipse in paper range w,h <= 0.94
      * Ext_V3_Rect (Reg I)   : Angle-aware extended Rect w <= 1.28, h >= 4.8 um, box <= 0.95
      * Ext_Ell     (Reg I)   : Angle-aware extended Ellipse w <= 1.34, h >= 4.8 um, box <= 0.95
      * Rect_RegII / Ell_RegII: Nominal manufacturability h_nom >= 8.0 um, g_per >= 8.0 um
      * Ell_RegIII            : Strict conservative 70%-span thickness h_eff >= 8.0 um, g_per >= 8.0 um
  - Six Quantitative Modules:
      E1: 0-deg principal-value map, extremal bounds, background circle equivalent d_bg,
          and full 3D (m, xi, psi) SPD manifold volume / IoU / exclusive-zone decomposition.
      E2: Multi-scale directional envelopes xi_max(psi; m) for m in {-1, -0.5, 0, +0.5, +1},
          2D (xi, psi) gain/loss maps Delta_D = D_rect - D_ell, and 60-deg rotator demand line.
      E3: Controlled N=64 fixed-lattice rotation coupling & principal-axis locking physics
          (exact 0-deg tensor-matched Ellipse vs. Rect pairs + C4-invariant Circle vs. Square).
      E4: Realizability & exact 50x50 polygon clearance audit across ALL 6 original-paper devices
          (inferred exponential/Eq.10, corrected linear Eqs.3/8, and minimum-distortion maps),
          including true fixed-lattice error of the original paper's 50x50 matched designs.
      E5: High-resolution N=40 -> N=100 -> N=150 PARDISO mesh-convergence confirmation.
      E6: Full pore-scale 1000x1000 (M20) 2-basis continuous omnidirectional Stokes EM
          verification across circ_cloak, circ_conc, circ_rot, comp_cloak, plus a 100%
          corner-free all-ellipse/circle domain check on circ_cloak.
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree

from reproduction.geometry import (
    DOMAIN_SIZE_MM, N_UNITS, BG_PILLAR_N, CIRC_R1, CIRC_R2,
    unit_centroids_mm, device_region_masks,
)
from reproduction.transforms import permeability_tensor_field
from reproduction.homogenization import build_or_load_database, match_single_tensor

from .study_theory import minimum_distortion_tensor_field
from .study_microscale import spd_distance_2x2
from .study_v2 import solve_stokes_mac_two_basis, evaluate_continuous_omnidirectional
from .study_v4 import K0_DB_REF_N40_DIMLESS
from .study_v6_tomas_micro import (
    PITCH_UM, BG_PILLAR_W, XI_STAR_ROT60,
    shape_local_polygon, shape_world_polygon, poly_min_distance,
    conservative_min_thickness_um, periodic_clearance_and_bbox,
    solve_periodic_tomas_stokes, _d4_expand_shape_entry,
)
from .study_v6_tomas_macro import (
    _spd_log_embed_3d,
    design_tomas_clearance_safe,
    check_tomas_device_clearance_um,
    build_assembled_tomas_sdf,
)

ALL_SIX_DEVICES = ("circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot")


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


# ==============================================================================
# 0. Exact Analytical Bounding Box, SPD Decomposition & Helper Conversions
# ==============================================================================
def ellipse_exact_maxbox(w, h, theta):
    """Exact analytical Cartesian bounding box max(bx, by) of rotated ellipse (w, h, theta)."""
    c, s = np.cos(theta), np.sin(theta)
    bx = np.sqrt((w * c) ** 2 + (h * s) ** 2)
    by = np.sqrt((w * s) ** 2 + (h * c) ** 2)
    return np.maximum(bx, by), bx, by


def rect_exact_maxbox(w, h, theta):
    """Exact analytical Cartesian bounding box max(bx, by) of rotated rectangle (w, h, theta)."""
    c, s = np.abs(np.cos(theta)), np.abs(np.sin(theta))
    bx = w * c + h * s
    by = w * s + h * c
    return np.maximum(bx, by), bx, by


def tensor_to_spd_coords(Kxx, Kxy, Kyy):
    """Decompose symmetric positive-definite 2x2 tensor(s) into (lam1, lam2, m, xi, psi_deg),
    strictly following the V2-V6 repository convention:
      lam1 >= lam2 > 0
      m       = 0.5 * ln(lam1 * lam2) = 0.5 * ln(det K)
      xi      = 0.5 * ln(lam1 / lam2) >= 0   (so lam1 = exp(m+xi), lam2 = exp(m-xi), R = exp(2*xi))
      psi_deg = 0.5 * atan2(2 Kxy, Kxx - Kyy) in (-90, 90] deg
    """
    Kxx = np.asarray(Kxx, dtype=float)
    Kxy = np.asarray(Kxy, dtype=float)
    Kyy = np.asarray(Kyy, dtype=float)
    tr = Kxx + Kyy
    disc = np.sqrt(np.maximum((Kxx - Kyy) ** 2 + 4.0 * Kxy * Kxy, 0.0))
    lam1 = np.maximum(0.5 * (tr + disc), 1e-30)
    lam2 = np.maximum(0.5 * (tr - disc), 1e-30)
    m = 0.5 * np.log(lam1 * lam2)
    xi = 0.5 * np.log(lam1 / lam2)
    psi_deg = np.degrees(0.5 * np.arctan2(2.0 * Kxy, Kxx - Kyy))
    return lam1, lam2, m, xi, psi_deg


def spd_coords_to_tensor(m, xi, psi_deg):
    """Inverse map (m, xi, psi_deg) -> (Kxx, Kxy, Kyy) with det = exp(2m), lam1/lam2 = exp(2*xi)."""
    lam1 = np.exp(m + xi)
    lam2 = np.exp(m - xi)
    th = np.radians(psi_deg)
    c, s = np.cos(th), np.sin(th)
    return (
        lam1 * c * c + lam2 * s * s,
        (lam1 - lam2) * c * s,
        lam1 * s * s + lam2 * c * c,
    )


def convert_rect_db_to_unified(rect_npz_path):
    """Convert V2 or V3 rectangle .npz DB into unified TOMAS-compatible schema with exact
    h_nom_um, h_eff_um, g_per_um, max_box, bbox4, and porosity."""
    raw = dict(np.load(rect_npz_path))
    n = len(raw["w"])
    w = raw["w"].astype(float)
    h = raw["h"].astype(float)
    th = raw["theta"].astype(float)

    params = np.zeros((n, 9), dtype=float)
    params[:, 0] = w
    params[:, 1] = h
    params[:, 2] = th
    shape_id = np.zeros(n, dtype=np.int32)
    h_nom = np.minimum(w, h) * PITCH_UM
    h_eff = h_nom.copy()
    max_box, bx, by = rect_exact_maxbox(w, h, th)
    bbox4 = np.column_stack([0.5 - 0.5 * bx, 0.5 + 0.5 * bx, 0.5 - 0.5 * by, 0.5 + 0.5 * by])
    g_per = (1.0 - max_box) * PITCH_UM
    # Exact polygon clearance for tilted bars where box margin < 12 um
    tight = np.where((max_box > 0.85) & (np.abs(np.sin(2.0 * th)) > 1e-4))[0]
    for ki in tight:
        gp, _, _ = periodic_clearance_and_bbox(0, params[ki])
        g_per[ki] = gp
    porosity = 1.0 - w * h

    return {
        "N_cell": np.array(int(raw["N_cell"]), dtype=int),
        "k0_ref": np.array(float(raw["k0_ref"]), dtype=float),
        "shape_id": shape_id,
        "params": params,
        "w": w, "h": h, "theta": th,
        "h_nom_um": h_nom,
        "h_eff_um": h_eff,
        "g_per_um": g_per,
        "max_box": max_box,
        "bbox4": bbox4,
        "porosity": porosity,
        "Kxx": raw["Kxx"].astype(float),
        "Kxy": raw["Kxy"].astype(float),
        "Kyy": raw["Kyy"].astype(float),
    }


def filter_unified_db(db, h_nom_min_um=0.0, h_eff_min_um=0.0, g_per_min_um=0.0,
                      max_box_ceil=1.0, w_max=2.0, h_min=0.0, w_min=0.0, theta_zero_only=False):
    """Return filtered slice of a unified DB dictionary."""
    n = len(db["Kxx"])
    keep = np.ones(n, dtype=bool)
    if h_nom_min_um > 0.0:
        keep &= (db["h_nom_um"] >= h_nom_min_um - 1e-6)
    if h_eff_min_um > 0.0:
        keep &= (db["h_eff_um"] >= h_eff_min_um - 1e-6)
    if g_per_min_um > 0.0:
        keep &= (db["g_per_um"] >= g_per_min_um - 1e-6)
    if max_box_ceil < 1.0:
        keep &= (db["max_box"] <= max_box_ceil + 1e-6)
    if w_max < 2.0:
        keep &= (db["w"] <= w_max + 1e-6)
    if h_min > 0.0:
        keep &= (db["h"] >= h_min - 1e-6)
    if w_min > 0.0:
        keep &= (db["w"] >= w_min - 1e-6)
    if theta_zero_only:
        keep &= (np.abs(db["theta"]) < 1e-6)
    idx = np.where(keep)[0]
    out = {}
    for k, v in db.items():
        if k.startswith("_"):
            continue
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n:
            out[k] = v[idx]
        else:
            out[k] = v
    return out


# ==============================================================================
# 1. Dense Full-Tensor Ellipse Database Builder (N=40 Cut-Cell Stokes)
# ==============================================================================
def _worker_solve_ellipse_cell(task):
    idx, w, h, th, h_nom_um, h_eff_um, g_per_um, max_box = task
    pvec = np.array([w, h, th, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    r = solve_periodic_tomas_stokes(1, pvec, N=40, use_pardiso=False)
    if r is None:
        return None
    return (idx, w, h, th, h_nom_um, h_eff_um, g_per_um, max_box, r["Kxx"], r["Kxy"], r["Kyy"])


def find_equivalent_bg_circle(k0_ref=K0_DB_REF_N40_DIMLESS):
    """Find exact circle diameter d_bg (normalized by pitch a=80 um) whose N=40 cut-cell
    periodic Stokes permeability equals the paper's 0.56x0.56 background square pillar K0."""
    lo, hi = 0.56, 0.72
    pvec = np.zeros(9, dtype=float)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        pvec[0] = mid; pvec[1] = mid
        r = solve_periodic_tomas_stokes(1, pvec, N=40, use_pardiso=False, k0_ref=k0_ref)
        if r["Kxx"] > 1.0:
            lo = mid
        else:
            hi = mid
    d_bg = 0.5 * (lo + hi)
    pvec[0] = d_bg; pvec[1] = d_bg
    r40 = solve_periodic_tomas_stokes(1, pvec, N=40, use_pardiso=False, k0_ref=k0_ref)
    return {
        "d_bg_over_a": float(d_bg),
        "d_bg_um": float(d_bg * PITCH_UM),
        "gap_um": float((1.0 - d_bg) * PITCH_UM),
        "porosity": float(1.0 - 0.25 * np.pi * d_bg * d_bg),
        "K_norm_N40": float(r40["Kxx"]),
        "paper_sq_w_um": float(BG_PILLAR_W * PITCH_UM),
        "paper_sq_gap_um": float((1.0 - BG_PILLAR_W) * PITCH_UM),
        "paper_sq_porosity": float(1.0 - BG_PILLAR_W * BG_PILLAR_W),
    }


def build_or_load_dense_ellipse_db(cache_path, n_workers=24, force_rebuild=False):
    """Build or load the comprehensive dense full-tensor Ellipse database (N=40 cut-cell Stokes).

    Guaranteed superset of the V2/V3 rectangle sampling density:
      1) 0-deg full principal-value plane: w, h in [0.04, 0.96] (step 0.02)
      2) Full 3D paper-range sweep: w, h in [0.06, 0.94] (V2 0.04 grid + 0.02 thin/medium
         refinement), theta in [0, 45] deg (step 5 deg), max_box <= 0.95
      3) Full angle-aware extended oblique long-axis sweep: w in [0.96, 1.34] (step 0.02),
         h in [0.06, 0.56] (step 0.02), theta in [0, 45] deg (step 2.5 deg), max_box <= 0.95
      4) Angular transition-zone refinement: w in [0.50, 0.94] (step 0.04), h in [0.06, 0.42]
         (step 0.04), half-step angles {12.5, 17.5, 22.5, 27.5, 32.5, 37.5, 42.5} deg
      5) Exact K0-matched circular background pillar d_bg_circle
    Expanded via exact D4 square-lattice symmetries to full (-90, 90] deg.
    """
    if (not force_rebuild) and os.path.exists(cache_path):
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    bg_circ = find_equivalent_bg_circle()
    d_bg = round(bg_circ["d_bg_over_a"], 4)

    tasks = []
    seen = set()
    idx = 0
    # Ellipse 70%-span conservative thickness ratio sqrt(1 - 0.7^2) = sqrt(0.51)
    ELL_HEFF_FACTOR = float(np.sqrt(1.0 - 0.70 ** 2))

    def try_add(w, h, deg, box_ceil=0.95):
        nonlocal idx
        w = round(float(w), 4)
        h = round(float(h), 4)
        deg = round(float(deg), 3)
        if h > w + 1e-9:
            return
        if abs(w - h) < 1e-9 and deg > 0.0:
            return  # Exact SO(2) invariance of a circle!
        th = float(np.radians(deg))
        mbox, _, _ = ellipse_exact_maxbox(w, h, th)
        if float(mbox) > box_ceil + 1e-9:
            return
        key = (w, h, deg)
        if key in seen:
            return
        seen.add(key)
        pvec = np.array([w, h, th, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        if deg == 0.0:
            g_per = (1.0 - float(mbox)) * PITCH_UM
        elif float(mbox) <= 0.85:
            g_per = (1.0 - float(mbox)) * PITCH_UM
        else:
            g_per, _, _ = periodic_clearance_and_bbox(1, pvec)
        if g_per < 1.5:
            return
        h_nom = min(w, h) * PITCH_UM
        h_eff = h_nom * ELL_HEFF_FACTOR
        tasks.append((idx, w, h, th, h_nom, h_eff, float(g_per), float(mbox)))
        idx += 1

    # 1) Full 0-deg principal-value plane [0.04, 0.96] step 0.02 (for exact Fig. 3b vs Paper 50x50!)
    grid0 = np.round(np.arange(0.04, 0.961, 0.02), 4)
    for w in grid0:
        for h in grid0:
            if h <= w + 1e-9:
                try_add(w, h, 0.0, box_ceil=0.961)

    # Exact K0-matched circle
    try_add(d_bg, d_bg, 0.0, box_ceil=0.96)

    # 2) Full 3D paper-range sweep (exact superset of V2 Rect grid + thin/medium refinement)
    sizes_v2 = sorted(set(
        list(np.round(np.arange(0.06, 0.941, 0.04), 4))
        + [0.08, 0.10, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.56]
    ))
    for deg in np.arange(0.0, 45.01, 5.0):
        for w in sizes_v2:
            for h in sizes_v2:
                if h <= w + 1e-9:
                    try_add(w, h, deg, box_ceil=0.95)

    # 3) Angle-aware extended oblique long-axis sweep w in [0.96, 1.34] (full L2 box!)
    w_ext = np.round(np.arange(0.96, 1.341, 0.02), 4)
    h_ext = np.round(np.arange(0.06, 0.561, 0.02), 4)
    for deg in np.arange(0.0, 45.01, 2.5):
        for w in w_ext:
            for h in h_ext:
                if h <= w + 1e-9:
                    try_add(w, h, deg, box_ceil=0.95)

    # 4) Angular transition-zone refinement for oblique anisotropic paper-range ellipses
    for deg in (12.5, 17.5, 22.5, 27.5, 32.5, 37.5, 42.5):
        for w in np.round(np.arange(0.50, 0.941, 0.04), 4):
            for h in np.round(np.arange(0.06, 0.421, 0.04), 4):
                if h <= w + 1e-9:
                    try_add(w, h, deg, box_ceil=0.95)

    # Also dense fine w/h near the critical 22.5-deg & 15-35 deg hard zone for h in [0.06..0.24]
    for deg in (15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0):
        for w in np.round(np.arange(0.80, 0.951, 0.02), 4):
            for h in np.round(np.arange(0.06, 0.241, 0.02), 4):
                try_add(w, h, deg, box_ceil=0.95)

    t0 = time.time()
    print(f"  [Ellipse DB] Solving {len(tasks)} canonical ellipses at N=40 ({n_workers} workers)...", flush=True)
    solved = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for res in ex.map(_worker_solve_ellipse_cell, tasks, chunksize=24):
            if res is not None:
                solved.append(res)
    print(f"  [Ellipse DB] Solved {len(solved)}/{len(tasks)} valid ellipses in {time.time() - t0:.2f}s", flush=True)

    # Expand via exact D4 square-lattice symmetries
    e_w, e_h, e_th, e_hnom, e_heff, e_gper, e_mbox, e_bb4 = [], [], [], [], [], [], [], []
    e_kxx, e_kxy, e_kyy = [], [], []
    for (_, w, h, th, h_nom, h_eff, g_per, mbox, a, b, c) in solved:
        if abs(w - h) < 1e-9:
            # Circle is exact isotropic SO(2) invariant -> single theta=0 entry
            k_iso = 0.5 * (a + c)
            e_w.append(w); e_h.append(h); e_th.append(0.0)
            e_hnom.append(h_nom); e_heff.append(h_eff); e_gper.append(g_per); e_mbox.append(mbox)
            e_bb4.append((0.5 - 0.5 * w, 0.5 + 0.5 * w, 0.5 - 0.5 * h, 0.5 + 0.5 * h))
            e_kxx.append(k_iso); e_kxy.append(0.0); e_kyy.append(k_iso)
            continue
        pvec = np.array([w, h, th, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        for (_, epv, eheff, egper, embox, _, kx, kz, ky) in _d4_expand_shape_entry(1, pvec, h_eff, g_per, mbox, a, b, c):
            nt = float(epv[2])
            _, bx, by = ellipse_exact_maxbox(w, h, nt)
            e_w.append(w); e_h.append(h); e_th.append(nt)
            e_hnom.append(h_nom); e_heff.append(eheff); e_gper.append(egper); e_mbox.append(embox)
            e_bb4.append((0.5 - 0.5 * float(bx), 0.5 + 0.5 * float(bx),
                          0.5 - 0.5 * float(by), 0.5 + 0.5 * float(by)))
            e_kxx.append(kx); e_kxy.append(kz); e_kyy.append(ky)

    n_tot = len(e_w)
    e_w = np.array(e_w, dtype=float)
    e_h = np.array(e_h, dtype=float)
    e_th = np.array(e_th, dtype=float)
    params = np.zeros((n_tot, 9), dtype=float)
    params[:, 0] = e_w; params[:, 1] = e_h; params[:, 2] = e_th

    out = {
        "N_cell": np.array(40, dtype=int),
        "k0_ref": np.array(K0_DB_REF_N40_DIMLESS, dtype=float),
        "n_canonical_solves": np.array(len(solved), dtype=int),
        "d_bg_circle": np.array(bg_circ["d_bg_over_a"], dtype=float),
        "shape_id": np.ones(n_tot, dtype=np.int32),
        "params": params,
        "w": e_w, "h": e_h, "theta": e_th,
        "h_nom_um": np.array(e_hnom, dtype=float),
        "h_eff_um": np.array(e_heff, dtype=float),
        "g_per_um": np.array(e_gper, dtype=float),
        "max_box": np.array(e_mbox, dtype=float),
        "bbox4": np.array(e_bb4, dtype=float),
        "porosity": 1.0 - 0.25 * np.pi * e_w * e_h,
        "Kxx": np.array(e_kxx, dtype=float),
        "Kxy": np.array(e_kxy, dtype=float),
        "Kyy": np.array(e_kyy, dtype=float),
    }
    np.savez(cache_path, **out)
    print(f"  [Ellipse DB] Cached {n_tot} D4-expanded full-tensor ellipse entries at {cache_path}", flush=True)
    return out


# ==============================================================================
# 2. Fast Exact SPD Nearest-Neighbor Query (for 3D Voxels, 2D Maps & Apparent DBs)
# ==============================================================================
def exact_min_spd_to_db(Kxx_t, Kxy_t, Kyy_t, db, k_query=48):
    """Compute exact minimum Riemannian SPD distance from each target tensor in
    (Kxx_t, Kxy_t, Kyy_t) to `db` via Log-Euclidean cKDTree prefilter + exact evaluation."""
    c_xx, c_xy, c_yy = db["Kxx"], db["Kxy"], db["Kyy"]
    tree = cKDTree(_spd_log_embed_3d(c_xx, c_xy, c_yy))
    k_eff = min(k_query, len(c_xx))
    q_emb = _spd_log_embed_3d(Kxx_t, Kxy_t, Kyy_t)
    _, idx = tree.query(q_emb, k=k_eff)
    if k_eff == 1:
        idx = idx[:, None]
    d_cand = spd_distance_2x2(
        Kxx_t[:, None], Kxy_t[:, None], Kyy_t[:, None],
        c_xx[idx], c_xy[idx], c_yy[idx],
    )
    best_pos = np.argmin(d_cand, axis=1)
    best_d = d_cand[np.arange(len(Kxx_t)), best_pos]
    best_i = idx[np.arange(len(Kxx_t)), best_pos]
    return best_d, best_i


def exact_min_spd_to_apparent_0deg(Kxx_t, Kxy_t, Kyy_t, lam1_0, lam2_0):
    """Exact minimum Riemannian SPD distance from arbitrary target tensor(s) to an
    ANALYTICALLY ROTATABLE 0-deg database {(lam1_0, lam2_0)} (principal axes align identically,
    so d_SPD = min_i sqrt((ln(lam1_t/lam1_i))^2 + (ln(lam2_t/lam2_i))^2))!"""
    l1_t, l2_t, _, _, _ = tensor_to_spd_coords(Kxx_t, Kxy_t, Kyy_t)
    # Sort 0-deg principal permeabilities so l1 >= l2 (rotation by 90 deg swaps them freely)
    a1 = np.maximum(lam1_0, lam2_0)
    a2 = np.minimum(lam1_0, lam2_0)
    valid = (a1 > 1e-18) & (a2 > 1e-18)
    la1, la2 = np.log(a1[valid]), np.log(a2[valid])
    tree = cKDTree(np.column_stack([la1, la2]))
    dists, idx = tree.query(np.column_stack([np.log(l1_t), np.log(l2_t)]), k=1)
    return dists, idx


def build_paper50_apparent_arrays(paper50_npz_path, matched_range_only=False):
    """Extract (lam1, lam2) arrays from original paper's 50x50 0-deg Stokes database."""
    raw = np.load(paper50_npz_path)
    kx = raw["kx_dimless"]
    ky = raw["ky_dimless"]
    k0 = float(kx[BG_PILLAR_N - 1, BG_PILLAR_N - 1])
    knx = kx / k0
    kny = ky / k0
    if matched_range_only:
        # w, h in [0.06, 0.94] -> nx, ny in [3..47] (0-indexed 2..46)
        knx = knx[2:47, 2:47]
        kny = kny[2:47, 2:47]
    else:
        # Non-blocking 1..49 (0-indexed 0..48)
        knx = knx[:49, :49]
        kny = kny[:49, :49]
    mask = (knx > 1e-15) & (kny > 1e-15)
    return knx[mask].ravel(), kny[mask].ravel()


# ==============================================================================
# 3. Module E1: 0-deg Principal Plane, Extremal Bounds & Full 3D SPD Volume/IoU
# ==============================================================================
def run_e1_3d_space_comparison(ell_db, v2_rect_db, v3_rect_db, paper50_path):
    """Comprehensive 0-deg & 3D (m, xi, psi) reachable-space comparison."""
    # Prepare key subsets
    ell_0_full = filter_unified_db(ell_db, theta_zero_only=True, max_box_ceil=0.961)
    ell_0_m94  = filter_unified_db(ell_db, theta_zero_only=True, w_min=0.06, h_min=0.06, w_max=0.94, max_box_ceil=0.95)
    rect_0_m94 = filter_unified_db(v2_rect_db, theta_zero_only=True, w_min=0.06, h_min=0.06, w_max=0.94, max_box_ceil=0.95)

    ell_paper_range = filter_unified_db(ell_db, w_min=0.06, h_min=0.06, w_max=0.94, max_box_ceil=0.95)
    ell_regI        = filter_unified_db(ell_db, h_nom_min_um=4.8, max_box_ceil=0.95)
    rect_regI       = v3_rect_db
    rect_regII      = filter_unified_db(v3_rect_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
    ell_regII       = filter_unified_db(ell_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
    ell_regIII      = filter_unified_db(ell_db, h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
    rect_regII_b90  = filter_unified_db(v3_rect_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.90)
    ell_regII_b90   = filter_unified_db(ell_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.90)
    ell_regIII_b90  = filter_unified_db(ell_db, h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.90)

    p50_full_l1, p50_full_l2 = build_paper50_apparent_arrays(paper50_path, matched_range_only=False)
    p50_m94_l1,  p50_m94_l2  = build_paper50_apparent_arrays(paper50_path, matched_range_only=True)

    def summarize_extremes(name, Kxx, Kxy, Kyy, por=None):
        l1, l2, m, xi, psi = tensor_to_spd_coords(Kxx, Kxy, Kyy)
        m0 = np.abs(m) <= 0.15
        iso = xi <= 0.05
        # Sector maxima at m=0
        ap = np.abs(psi)
        ap = np.minimum(ap, 90.0 - ap)  # fold to [0, 45]
        def sector_max(lo, hi):
            sel = m0 & (ap >= lo) & (ap <= hi)
            return float(np.max(xi[sel])) if np.any(sel) else 0.0
        return {
            "name": name,
            "n_entries": int(len(l1)),
            "lam1_min": float(np.min(l1)), "lam1_max": float(np.max(l1)),
            "lam2_min": float(np.min(l2)), "lam2_max": float(np.max(l2)),
            "m_min": float(np.min(m)), "m_max": float(np.max(m)),
            "K_iso_min": float(np.exp(np.min(m[iso]))) if np.any(iso) else None,
            "K_iso_max": float(np.exp(np.max(m[iso]))) if np.any(iso) else None,
            "xi_max_global": float(np.max(xi)),
            "aniso_max_global": float(np.exp(2.0 * np.max(xi))),
            "xi_max_m0": float(np.max(xi[m0])) if np.any(m0) else 0.0,
            "aniso_max_m0": float(np.exp(2.0 * np.max(xi[m0]))) if np.any(m0) else 1.0,
            "xi_max_m0_0deg": sector_max(0.0, 2.5),
            "xi_max_m0_22p5deg": sector_max(20.0, 25.0),
            "xi_max_m0_45deg": sector_max(42.5, 45.0),
            "porosity_range": [float(np.min(por)), float(np.max(por))] if por is not None else None,
        }

    # Summarize all baselines
    extremes = {
        "Paper50_Full_0deg": summarize_extremes("Paper50_Full_0deg", p50_full_l1, np.zeros_like(p50_full_l1), p50_full_l2),
        "Paper50_M94_0deg": summarize_extremes("Paper50_M94_0deg", p50_m94_l1, np.zeros_like(p50_m94_l1), p50_m94_l2),
        "Rect0_M94_N40": summarize_extremes("Rect0_M94_N40", rect_0_m94["Kxx"], rect_0_m94["Kxy"], rect_0_m94["Kyy"], rect_0_m94["porosity"]),
        "Ell0_M94_N40": summarize_extremes("Ell0_M94_N40", ell_0_m94["Kxx"], ell_0_m94["Kxy"], ell_0_m94["Kyy"], ell_0_m94["porosity"]),
        "Ell0_Full96_N40": summarize_extremes("Ell0_Full96_N40", ell_0_full["Kxx"], ell_0_full["Kxy"], ell_0_full["Kyy"], ell_0_full["porosity"]),
        "Paper_V2_Rect": summarize_extremes("Paper_V2_Rect", v2_rect_db["Kxx"], v2_rect_db["Kxy"], v2_rect_db["Kyy"], v2_rect_db["porosity"]),
        "Ell_PaperRange": summarize_extremes("Ell_PaperRange", ell_paper_range["Kxx"], ell_paper_range["Kxy"], ell_paper_range["Kyy"], ell_paper_range["porosity"]),
        "Ext_V3_Rect_RegI": summarize_extremes("Ext_V3_Rect_RegI", rect_regI["Kxx"], rect_regI["Kxy"], rect_regI["Kyy"], rect_regI["porosity"]),
        "Ext_Ell_RegI": summarize_extremes("Ext_Ell_RegI", ell_regI["Kxx"], ell_regI["Kxy"], ell_regI["Kyy"], ell_regI["porosity"]),
        "Rect_RegII_b95": summarize_extremes("Rect_RegII_b95", rect_regII["Kxx"], rect_regII["Kxy"], rect_regII["Kyy"], rect_regII["porosity"]),
        "Ell_RegII_b95": summarize_extremes("Ell_RegII_b95", ell_regII["Kxx"], ell_regII["Kxy"], ell_regII["Kyy"], ell_regII["porosity"]),
        "Ell_RegIII_b95": summarize_extremes("Ell_RegIII_b95", ell_regIII["Kxx"], ell_regIII["Kxy"], ell_regIII["Kyy"], ell_regIII["porosity"]),
        "Rect_RegII_b90": summarize_extremes("Rect_RegII_b90", rect_regII_b90["Kxx"], rect_regII_b90["Kxy"], rect_regII_b90["Kyy"], rect_regII_b90["porosity"]),
        "Ell_RegII_b90": summarize_extremes("Ell_RegII_b90", ell_regII_b90["Kxx"], ell_regII_b90["Kxy"], ell_regII_b90["Kyy"], ell_regII_b90["porosity"]),
        "Ell_RegIII_b90": summarize_extremes("Ell_RegIII_b90", ell_regIII_b90["Kxx"], ell_regIII_b90["Kxy"], ell_regIII_b90["Kyy"], ell_regIII_b90["porosity"]),
    }

    # --- Full 3D (m, xi, psi) SPD Manifold Voxel & Riemannian Volume Decomposition ---
    m_grid   = np.linspace(-3.0, 2.0, 26)   # step 0.20 (det(K/K0) from e^-6 to e^+4)
    xi_grid  = np.linspace(0.0, 2.4, 25)    # step 0.10 (aniso ratio lam1/lam2 from 1x to 121.5x!)
    psi_grid = np.linspace(0.0, 45.0, 10)   # step 5.0 deg (exact D4 fundamental domain)
    MG, XG, PG = np.meshgrid(m_grid, xi_grid, psi_grid, indexing="ij")
    m_f, xi_f, psi_f = MG.ravel(), XG.ravel(), PG.ravel()
    Txx, Txy, Tyy = spd_coords_to_tensor(m_f, xi_f, psi_f)
    # Exact SPD(2) Riemannian volume element w_riem ~ sinh(2*xi) (with small floor at xi=0)
    dm = float(m_grid[1] - m_grid[0])
    dxi = float(xi_grid[1] - xi_grid[0])
    dpsi_rad = float(np.radians(psi_grid[1] - psi_grid[0]))
    w_riem = np.maximum(np.sinh(2.0 * xi_f), 0.5 * dxi) * dm * dxi * dpsi_rad * 8.0  # x8 for full D4 circle

    dbs_3d = {
        "Paper50_Full_Apparent": None,
        "Paper50_M94_Apparent": None,
        "Rect0_M94_Apparent": None,
        "Ell0_M94_Apparent": None,
        "Paper_V2_Rect": v2_rect_db,
        "Ell_PaperRange": ell_paper_range,
        "Ext_V3_Rect_RegI": rect_regI,
        "Ext_Ell_RegI": ell_regI,
        "Rect_RegII_b95": rect_regII,
        "Ell_RegII_b95": ell_regII,
        "Ell_RegIII_b95": ell_regIII,
    }
    d_3d = {}
    d_3d["Paper50_Full_Apparent"], _ = exact_min_spd_to_apparent_0deg(Txx, Txy, Tyy, p50_full_l1, p50_full_l2)
    d_3d["Paper50_M94_Apparent"],  _ = exact_min_spd_to_apparent_0deg(Txx, Txy, Tyy, p50_m94_l1, p50_m94_l2)
    r0_l1, r0_l2, _, _, _ = tensor_to_spd_coords(rect_0_m94["Kxx"], rect_0_m94["Kxy"], rect_0_m94["Kyy"])
    e0_l1, e0_l2, _, _, _ = tensor_to_spd_coords(ell_0_m94["Kxx"], ell_0_m94["Kxy"], ell_0_m94["Kyy"])
    d_3d["Rect0_M94_Apparent"], _ = exact_min_spd_to_apparent_0deg(Txx, Txy, Tyy, r0_l1, r0_l2)
    d_3d["Ell0_M94_Apparent"],  _ = exact_min_spd_to_apparent_0deg(Txx, Txy, Tyy, e0_l1, e0_l2)
    for k, sub in dbs_3d.items():
        if sub is not None:
            d_3d[k], _ = exact_min_spd_to_db(Txx, Txy, Tyy, sub, k_query=48)

    def volume_report(tol=0.12):
        rep = {"tol_spd": tol, "n_grid_total": int(len(m_f)), "per_db": {}, "pairwise": {}}
        masks = {k: (d <= tol) for k, d in d_3d.items()}
        # Breakdown masks by m-scale and psi-sector
        m_low = m_f < -0.5
        m_mid = np.abs(m_f) <= 0.5
        m_hi  = m_f > 0.5
        p_ax  = psi_f <= 15.0
        p_ob  = (psi_f > 15.0) & (psi_f < 30.0)
        p_dg  = psi_f >= 30.0
        for k, mk in masks.items():
            rep["per_db"][k] = {
                "n_voxels": int(np.sum(mk)),
                "voxel_frac": float(np.mean(mk)),
                "riemann_vol": float(np.sum(w_riem[mk])),
                "voxels_m_low": int(np.sum(mk & m_low)),
                "voxels_m_mid": int(np.sum(mk & m_mid)),
                "voxels_m_high": int(np.sum(mk & m_hi)),
                "voxels_psi_axial": int(np.sum(mk & p_ax)),
                "voxels_psi_oblique": int(np.sum(mk & p_ob)),
                "voxels_psi_diag": int(np.sum(mk & p_dg)),
            }

        pairs = [
            ("Ell0_vs_Rect0_Apparent",     "Ell0_M94_Apparent", "Rect0_M94_Apparent"),
            ("EllPaper_vs_PaperV2_True",   "Ell_PaperRange",    "Paper_V2_Rect"),
            ("ExtEll_vs_PaperV2_True",     "Ext_Ell_RegI",      "Paper_V2_Rect"),
            ("ExtEll_vs_ExtV3Rect_RegI",   "Ext_Ell_RegI",      "Ext_V3_Rect_RegI"),
            ("Ell_vs_Rect_RegII_8um",      "Ell_RegII_b95",     "Rect_RegII_b95"),
            ("EllRegIII_vs_RectRegII_8um", "Ell_RegIII_b95",    "Rect_RegII_b95"),
            ("ExtEll_vs_Paper50_Apparent", "Ext_Ell_RegI",      "Paper50_M94_Apparent"),
        ]
        for pname, k_ell, k_ref in pairs:
            me, mr = masks[k_ell], masks[k_ref]
            inter = me & mr
            union = me | mr
            ell_only = me & (~mr)
            ref_only = mr & (~me)
            rep["pairwise"][pname] = {
                "ell_key": k_ell, "ref_key": k_ref,
                "n_ell": int(np.sum(me)), "n_ref": int(np.sum(mr)),
                "n_overlap": int(np.sum(inter)),
                "n_ell_only": int(np.sum(ell_only)),
                "n_ref_only": int(np.sum(ref_only)),
                "jaccard_iou": float(np.sum(inter) / max(np.sum(union), 1)),
                "vol_ratio_ell_over_ref": float(np.sum(w_riem[me]) / max(np.sum(w_riem[mr]), 1e-12)),
                "riem_vol_ell_only": float(np.sum(w_riem[ell_only])),
                "riem_vol_ref_only": float(np.sum(w_riem[ref_only])),
                "ell_only_m_mean": float(np.mean(m_f[ell_only])) if np.any(ell_only) else None,
                "ell_only_xi_mean": float(np.mean(xi_f[ell_only])) if np.any(ell_only) else None,
                "ell_only_psi_mean": float(np.mean(psi_f[ell_only])) if np.any(ell_only) else None,
                "ref_only_m_mean": float(np.mean(m_f[ref_only])) if np.any(ref_only) else None,
                "ref_only_xi_mean": float(np.mean(xi_f[ref_only])) if np.any(ref_only) else None,
                "ref_only_psi_mean": float(np.mean(psi_f[ref_only])) if np.any(ref_only) else None,
                "ell_only_by_sector": {
                    "axial_0_15": int(np.sum(ell_only & p_ax)),
                    "oblique_15_30": int(np.sum(ell_only & p_ob)),
                    "diag_30_45": int(np.sum(ell_only & p_dg)),
                },
                "ref_only_by_sector": {
                    "axial_0_15": int(np.sum(ref_only & p_ax)),
                    "oblique_15_30": int(np.sum(ref_only & p_ob)),
                    "diag_30_45": int(np.sum(ref_only & p_dg)),
                },
            }
        return rep

    # 2D (m, xi) boundary envelopes (max xi vs m, and min/max m vs xi) for clean plotting
    m_bins = np.linspace(-3.4, 2.2, 57)  # step 0.10
    def mx_envelope_from_db(db, psi_max=90.0):
        _, _, m, xi, psi = tensor_to_spd_coords(db["Kxx"], db["Kxy"], db["Kyy"])
        ap = np.minimum(np.abs(psi), 90.0 - np.abs(psi))
        out_xi = []
        for mb in m_bins:
            sel = (np.abs(m - mb) <= 0.12) & (ap <= psi_max + 1e-6)
            out_xi.append(float(np.max(xi[sel])) if np.any(sel) else None)
        return out_xi

    def mx_envelope_from_l12(l1, l2):
        hi = np.maximum(l1, l2); lo = np.minimum(l1, l2)
        m = 0.5 * np.log(hi * lo); xi = 0.5 * np.log(hi / lo)
        out_xi = []
        for mb in m_bins:
            sel = np.abs(m - mb) <= 0.12
            out_xi.append(float(np.max(xi[sel])) if np.any(sel) else None)
        return out_xi

    # Also build 2D (m, xi) exclusive-zone grid (folded across all psi, plus at 0 deg and 45 deg)
    # Using our already-computed 3D distance arrays!
    n_m, n_x, n_p = len(m_grid), len(xi_grid), len(psi_grid)
    d3_ell_regI  = d_3d["Ext_Ell_RegI"].reshape(n_m, n_x, n_p)
    d3_rect_regI = d_3d["Ext_V3_Rect_RegI"].reshape(n_m, n_x, n_p)
    d3_v2_rect   = d_3d["Paper_V2_Rect"].reshape(n_m, n_x, n_p)
    d3_ell_regII = d_3d["Ell_RegII_b95"].reshape(n_m, n_x, n_p)
    d3_rect_regII = d_3d["Rect_RegII_b95"].reshape(n_m, n_x, n_p)

    # Save (m, xi) min-over-psi AND worst-over-psi (all-angle guaranteed!) reachability maps
    mx_maps = {
        "m_grid": m_grid.tolist(),
        "xi_grid": xi_grid.tolist(),
        "psi_grid": psi_grid.tolist(),
        # "All-angle guaranteed" = max_psi d_SPD <= tol (can be achieved at EVERY orientation!)
        "all_angle_maxd_Ext_Ell_RegI": np.max(d3_ell_regI, axis=2).tolist(),
        "all_angle_maxd_Ext_V3_Rect":  np.max(d3_rect_regI, axis=2).tolist(),
        "all_angle_maxd_Paper_V2_Rect": np.max(d3_v2_rect, axis=2).tolist(),
        "all_angle_maxd_Ell_RegII":    np.max(d3_ell_regII, axis=2).tolist(),
        "all_angle_maxd_Rect_RegII":   np.max(d3_rect_regII, axis=2).tolist(),
        # "0-deg" (psi index 0) and "45-deg" (psi index -1) slices
        "psi0_d_Ext_Ell_RegI":   d3_ell_regI[:, :, 0].tolist(),
        "psi0_d_Ext_V3_Rect":    d3_rect_regI[:, :, 0].tolist(),
        "psi45_d_Ext_Ell_RegI":  d3_ell_regI[:, :, -1].tolist(),
        "psi45_d_Ext_V3_Rect":   d3_rect_regI[:, :, -1].tolist(),
        "psi45_d_Paper_V2_Rect": d3_v2_rect[:, :, -1].tolist(),
    }

    # Exact (m, xi) boundary curves for plotting Fig V22(a-b)
    mx_envelopes = {
        "m_bins": m_bins.tolist(),
        "Paper50_Full_0deg": mx_envelope_from_l12(p50_full_l1, p50_full_l2),
        "Paper50_M94_0deg":  mx_envelope_from_l12(p50_m94_l1, p50_m94_l2),
        "Rect0_M94_N40":     mx_envelope_from_db(rect_0_m94),
        "Ell0_M94_N40":      mx_envelope_from_db(ell_0_m94),
        "Ell0_Full96_N40":   mx_envelope_from_db(ell_0_full),
        "Paper_V2_Rect_all": mx_envelope_from_db(v2_rect_db),
        "Ext_V3_Rect_all":   mx_envelope_from_db(rect_regI),
        "Ext_Ell_RegI_all":  mx_envelope_from_db(ell_regI),
        "Rect_RegII_all":    mx_envelope_from_db(rect_regII),
        "Ell_RegII_all":     mx_envelope_from_db(ell_regII),
        "Ell_RegIII_all":    mx_envelope_from_db(ell_regIII),
    }

    # Exact principal-value clouds (downsampled cleanly for scatter/boundary plotting of Fig V22a)
    def sample_l1l2_envelope(l1, l2, n_bins=80):
        hi = np.log10(np.maximum(l1, l2))
        lo = np.log10(np.minimum(l1, l2))
        xs = np.linspace(float(lo.min()), float(hi.max()), n_bins)
        upper, lower = [], []
        bw = (xs[-1] - xs[0]) / max(n_bins - 1, 1) * 1.15
        for xv in xs:
            m_sel = np.abs(lo - xv) <= bw
            upper.append(float(np.max(hi[m_sel])) if np.any(m_sel) else None)
            lower.append(float(np.min(hi[m_sel])) if np.any(m_sel) else None)
        return {"log10_l2_grid": xs.tolist(), "log10_l1_upper": upper, "log10_l1_lower": lower}

    principal_envelopes = {
        "Paper50_Full_0deg": sample_l1l2_envelope(p50_full_l1, p50_full_l2),
        "Rect0_M94_N40": sample_l1l2_envelope(*tensor_to_spd_coords(rect_0_m94["Kxx"], rect_0_m94["Kxy"], rect_0_m94["Kyy"])[:2]),
        "Ell0_M94_N40":  sample_l1l2_envelope(*tensor_to_spd_coords(ell_0_m94["Kxx"], ell_0_m94["Kxy"], ell_0_m94["Kyy"])[:2]),
        "Ell0_Full96_N40": sample_l1l2_envelope(*tensor_to_spd_coords(ell_0_full["Kxx"], ell_0_full["Kxy"], ell_0_full["Kyy"])[:2]),
    }

    # Matched-grid-density control (exact V2/V3 sampling spacing on Ellipse DB to separate
    # intrinsic L2-geometry gain from sampling density!)
    sizes_v2 = set(round(x, 4) for x in list(np.round(np.arange(0.06, 0.941, 0.04), 4)) + [0.56])
    ang_v2   = set(round(x, 2) for x in np.arange(0.0, 45.01, 5.0))
    ang_v3   = set(round(x, 2) for x in np.arange(0.0, 45.01, 2.5))
    w_v3ext  = set(round(x, 4) for x in np.round(np.arange(0.96, 1.341, 0.02), 4))
    h_v3all  = set(round(x, 4) for x in np.round(np.arange(0.06, 0.941, 0.02), 4))
    h_v3_42  = set(round(x, 4) for x in np.round(np.arange(0.06, 0.421, 0.02), 4))
    ew_r = np.round(ell_regI["w"], 4); eh_r = np.round(ell_regI["h"], 4)
    ed_r = np.abs(np.degrees(ell_regI["theta"]))
    ed_r = np.round(np.minimum(ed_r, 90.0 - ed_r), 2)
    kv2 = np.array([(wi in sizes_v2) and (hi in sizes_v2) and (di in ang_v2) for wi, hi, di in zip(ew_r, eh_r, ed_r)])
    kv3_all = kv2 | np.array([(wi in w_v3ext) and (hi in h_v3all) and (di in ang_v3) for wi, hi, di in zip(ew_r, eh_r, ed_r)])
    kv3_42  = kv2 | np.array([(wi in w_v3ext) and (hi in h_v3_42) and (di in ang_v3) for wi, hi, di in zip(ew_r, eh_r, ed_r)])

    def _slice_bool(db, mask):
        n_d = len(db["Kxx"])
        return {k: (v[mask] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n_d else v)
                for k, v in db.items() if not k.startswith("_")}

    matched_density = {}
    for m_name, m_db, ref_key in [
        ("Ell_MatchedV2Grid",       _slice_bool(ell_regI, kv2),     "Paper_V2_Rect"),
        ("Ell_MatchedV3Grid_h42",   _slice_bool(ell_regI, kv3_42),  "Ext_V3_Rect_RegI"),
        ("Ell_MatchedV3Grid_fullH", _slice_bool(ell_regI, kv3_all), "Ext_V3_Rect_RegI"),
    ]:
        dm_e, _ = exact_min_spd_to_db(Txx, Txy, Tyy, m_db, k_query=48)
        me = dm_e <= 0.12
        mr = d_3d[ref_key] <= 0.12
        matched_density[m_name] = {
            "n_entries": int(len(m_db["Kxx"])),
            "ref_key": ref_key,
            "n_voxels": int(np.sum(me)),
            "voxel_frac": float(np.mean(me)),
            "riemann_vol": float(np.sum(w_riem[me])),
            "ref_n_voxels": int(np.sum(mr)),
            "ref_riemann_vol": float(np.sum(w_riem[mr])),
            "jaccard_iou": float(np.sum(me & mr) / max(np.sum(me | mr), 1)),
            "vol_ratio_ell_over_ref": float(np.sum(w_riem[me]) / max(np.sum(w_riem[mr]), 1e-12)),
            "n_ell_only": int(np.sum(me & (~mr))),
            "n_ref_only": int(np.sum(mr & (~me))),
        }

    # Exact 0-deg matched 0.02-step comparison: Paper50_M94 vs Ell0_M94
    me0 = d_3d["Ell0_M94_Apparent"] <= 0.12
    mp50 = d_3d["Paper50_M94_Apparent"] <= 0.12
    matched_density["Ell0_vs_Paper50_M94_step002"] = {
        "ell_voxels": int(np.sum(me0)), "paper_voxels": int(np.sum(mp50)),
        "ell_riemann_vol": float(np.sum(w_riem[me0])), "paper_riemann_vol": float(np.sum(w_riem[mp50])),
        "vol_ratio_ell_over_paper": float(np.sum(w_riem[me0]) / max(np.sum(w_riem[mp50]), 1e-12)),
        "jaccard_iou": float(np.sum(me0 & mp50) / max(np.sum(me0 | mp50), 1)),
        "n_ell_only": int(np.sum(me0 & (~mp50))), "n_paper_only": int(np.sum(mp50 & (~me0))),
    }

    return {
        "bg_circle_equivalent": find_equivalent_bg_circle(),
        "extremes": extremes,
        "volume_3d_tol012": volume_report(tol=0.12),
        "volume_3d_tol008": volume_report(tol=0.08),
        "volume_3d_tol015": volume_report(tol=0.15),
        "matched_density_control": matched_density,
        "mx_envelopes": mx_envelopes,
        "mx_maps": mx_maps,
        "principal_envelopes": principal_envelopes,
    }


# ==============================================================================
# 4. Module E2: Multi-m Directional Envelopes, 2D (xi, psi) Gain Maps & Rotator Line
# ==============================================================================
def compute_directional_envelope_at_m(db, m0=0.0, eps_m=0.15, psi_centers=None, half_win_deg=2.5):
    """Centered-window directional realizable envelope xi_max(psi; m0, eps_m) on [0, 45] deg."""
    if psi_centers is None:
        psi_centers = np.linspace(0.0, 45.0, 19)  # every 2.5 deg
    _, _, m, xi, psi = tensor_to_spd_coords(db["Kxx"], db["Kxy"], db["Kyy"])
    ap = np.minimum(np.abs(psi), 90.0 - np.abs(psi))  # D4 fold into [0, 45]
    in_m = np.abs(m - m0) <= eps_m
    xi_env = []
    for p0 in psi_centers:
        sel = in_m & (np.abs(ap - p0) <= half_win_deg + 1e-9)
        xi_env.append(float(np.max(xi[sel])) if np.any(sel) else None)
    return xi_env


def run_e2_directional_and_2d_maps(ell_db, v2_rect_db, v3_rect_db, paper50_path):
    """Multi-m directional envelopes, 2D (xi, psi) Delta_D maps, and 60-deg rotator demand line."""
    psi_45 = np.linspace(0.0, 45.0, 19)  # every 2.5 deg

    ell_paper_range = filter_unified_db(ell_db, w_min=0.06, h_min=0.06, w_max=0.94, max_box_ceil=0.95)
    ell_regI        = filter_unified_db(ell_db, h_nom_min_um=4.8, max_box_ceil=0.95)
    rect_regI       = v3_rect_db
    rect_regII      = filter_unified_db(v3_rect_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
    ell_regII       = filter_unified_db(ell_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
    ell_regIII      = filter_unified_db(ell_db, h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
    rect_regII_b90  = filter_unified_db(v3_rect_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.90)
    ell_regII_b90   = filter_unified_db(ell_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.90)
    ell_regIII_b90  = filter_unified_db(ell_db, h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.90)

    # Paper-apparent m=0 ceiling (horizontal line in psi)
    p50_l1, p50_l2 = build_paper50_apparent_arrays(paper50_path, matched_range_only=False)
    p50_m94_l1, p50_m94_l2 = build_paper50_apparent_arrays(paper50_path, matched_range_only=True)
    def apparent_xi_at_m(l1, l2, m0=0.0, eps_m=0.15):
        hi = np.maximum(l1, l2); lo = np.minimum(l1, l2)
        m = 0.5 * np.log(hi * lo); xi = 0.5 * np.log(hi / lo)
        sel = np.abs(m - m0) <= eps_m
        return float(np.max(xi[sel])) if np.any(sel) else None

    rect_0_m94 = filter_unified_db(v2_rect_db, theta_zero_only=True, w_min=0.06, h_min=0.06, w_max=0.94, max_box_ceil=0.95)
    ell_0_m94  = filter_unified_db(ell_db, theta_zero_only=True, w_min=0.06, h_min=0.06, w_max=0.94, max_box_ceil=0.95)
    r0_l1, r0_l2, _, _, _ = tensor_to_spd_coords(rect_0_m94["Kxx"], rect_0_m94["Kxy"], rect_0_m94["Kyy"])
    e0_l1, e0_l2, _, _, _ = tensor_to_spd_coords(ell_0_m94["Kxx"], ell_0_m94["Kxy"], ell_0_m94["Kyy"])

    # 1) Primary m=0 directional envelopes across ALL baselines
    env_m0 = {
        "psi_deg": psi_45.tolist(),
        "Paper50_Full_Apparent_const": apparent_xi_at_m(p50_l1, p50_l2, 0.0),
        "Paper50_M94_Apparent_const":  apparent_xi_at_m(p50_m94_l1, p50_m94_l2, 0.0),
        "Rect0_M94_Apparent_const":    apparent_xi_at_m(r0_l1, r0_l2, 0.0),
        "Ell0_M94_Apparent_const":     apparent_xi_at_m(e0_l1, e0_l2, 0.0),
        "Paper_V2_Rect":     compute_directional_envelope_at_m(v2_rect_db, 0.0, 0.15, psi_45),
        "Ell_PaperRange":    compute_directional_envelope_at_m(ell_paper_range, 0.0, 0.15, psi_45),
        "Ext_V3_Rect_RegI":  compute_directional_envelope_at_m(rect_regI, 0.0, 0.15, psi_45),
        "Ext_Ell_RegI":      compute_directional_envelope_at_m(ell_regI, 0.0, 0.15, psi_45),
        "Rect_RegII_b95":    compute_directional_envelope_at_m(rect_regII, 0.0, 0.15, psi_45),
        "Ell_RegII_b95":     compute_directional_envelope_at_m(ell_regII, 0.0, 0.15, psi_45),
        "Ell_RegIII_b95":    compute_directional_envelope_at_m(ell_regIII, 0.0, 0.15, psi_45),
        "Rect_RegII_b90":    compute_directional_envelope_at_m(rect_regII_b90, 0.0, 0.15, psi_45),
        "Ell_RegII_b90":     compute_directional_envelope_at_m(ell_regII_b90, 0.0, 0.15, psi_45),
        "Ell_RegIII_b90":    compute_directional_envelope_at_m(ell_regIII_b90, 0.0, 0.15, psi_45),
    }

    # 2) Multi-m directional envelopes (m0 in {-1.0, -0.5, 0.0, +0.5, +1.0})
    multi_m = {}
    for m0 in (-1.0, -0.5, 0.0, 0.5, 1.0):
        key = f"m_{m0:+.1f}"
        multi_m[key] = {
            "m0": m0,
            "Paper_V2_Rect":    compute_directional_envelope_at_m(v2_rect_db, m0, 0.18, psi_45),
            "Ext_V3_Rect_RegI": compute_directional_envelope_at_m(rect_regI, m0, 0.18, psi_45),
            "Ext_Ell_RegI":     compute_directional_envelope_at_m(ell_regI, m0, 0.18, psi_45),
            "Rect_RegII_b95":   compute_directional_envelope_at_m(rect_regII, m0, 0.18, psi_45),
            "Ell_RegII_b95":    compute_directional_envelope_at_m(ell_regII, m0, 0.18, psi_45),
        }

    # 3) Exact 60-deg Rotator Target Line xi* = ln(3.61100664) at m=0 across psi in [0, 45]
    psi_rot = np.linspace(0.0, 45.0, 37)  # every 1.25 deg
    Rxx, Rxy, Ryy = spd_coords_to_tensor(np.zeros_like(psi_rot), np.full_like(psi_rot, XI_STAR_ROT60), psi_rot)
    rot_line = {"psi_deg": psi_rot.tolist(), "xi_star": XI_STAR_ROT60, "curves": {}}
    rot_dbs = {
        "Paper_V2_Rect":    v2_rect_db,
        "Ell_PaperRange":   ell_paper_range,
        "Ext_V3_Rect_RegI": rect_regI,
        "Ext_Ell_RegI":     ell_regI,
        "Rect_RegII_b95":   rect_regII,
        "Ell_RegII_b95":    ell_regII,
        "Ell_RegIII_b95":   ell_regIII,
        "Rect_RegII_b90":   rect_regII_b90,
        "Ell_RegII_b90":    ell_regII_b90,
        "Ell_RegIII_b90":   ell_regIII_b90,
    }
    for name, sub in rot_dbs.items():
        d_line, _ = exact_min_spd_to_db(Rxx, Rxy, Ryy, sub, k_query=64)
        iw = int(np.argmax(d_line))
        rot_line["curves"][name] = {
            "d_spd": d_line.tolist(),
            "mean_d": float(np.mean(d_line)),
            "max_d": float(np.max(d_line)),
            "worst_psi_deg": float(psi_rot[iw]),
            "d_at_0deg": float(d_line[0]),
            "d_at_22p5deg": float(d_line[18]),
            "d_at_45deg": float(d_line[-1]),
        }

    # 4) 2D (xi, psi) Reachability Error & Gain/Loss Maps at m = 0 (xi in [0, 2.2], psi in [0, 45])
    xi_2d = np.linspace(0.0, 2.2, 23)   # step 0.10 (aniso ratio lam1/lam2 from 1x to 81.5x)
    psi_2d = np.linspace(0.0, 45.0, 19)  # step 2.5 deg
    XG2, PG2 = np.meshgrid(xi_2d, psi_2d, indexing="ij")
    Txx2, Txy2, Tyy2 = spd_coords_to_tensor(np.zeros(XG2.size), XG2.ravel(), PG2.ravel())

    def eval_2d_pair(db_rect, db_ell):
        dr, _ = exact_min_spd_to_db(Txx2, Txy2, Tyy2, db_rect, k_query=64)
        de, _ = exact_min_spd_to_db(Txx2, Txy2, Tyy2, db_ell, k_query=64)
        DR = dr.reshape(XG2.shape)
        DE = de.reshape(XG2.shape)
        DD = DR - DE  # > 0 means Ellipse beats Rectangle!
        # Focus stats on nontrivial anisotropic region (xi >= 0.3, i.e., lam1/lam2 >= 1.82x)
        nt = XG2 >= 0.3
        return {
            "D_rect": DR.tolist(),
            "D_ell": DE.tolist(),
            "Delta_D_rect_minus_ell": DD.tolist(),
            "max_ell_gain": float(np.max(DD)),
            "max_rect_gain": float(np.max(-DD)),
            "mean_delta_D_all": float(np.mean(DD)),
            "mean_delta_D_xi_ge_0p3": float(np.mean(DD[nt])),
            "frac_ell_better_0p005": float(np.mean(DD[nt] > 0.005)),
            "frac_rect_better_0p005": float(np.mean(DD[nt] < -0.005)),
            "frac_tie": float(np.mean(np.abs(DD[nt]) <= 0.005)),
            "max_ell_gain_loc": {
                "xi": float(XG2.ravel()[int(np.argmax(DD))]),
                "psi_deg": float(PG2.ravel()[int(np.argmax(DD))]),
            },
            "max_rect_gain_loc": {
                "xi": float(XG2.ravel()[int(np.argmin(DD))]),
                "psi_deg": float(PG2.ravel()[int(np.argmin(DD))]),
            },
        }

    maps_2d = {
        "xi_grid": xi_2d.tolist(),
        "psi_grid": psi_2d.tolist(),
        "ExtEll_vs_PaperV2Rect":   eval_2d_pair(v2_rect_db, ell_regI),
        "ExtEll_vs_ExtV3Rect_RegI": eval_2d_pair(rect_regI, ell_regI),
        "Ell_vs_Rect_RegII_8um":   eval_2d_pair(rect_regII, ell_regII),
        "EllRegIII_vs_RectRegII":  eval_2d_pair(rect_regII, ell_regIII),
    }

    return {
        "env_m0": env_m0,
        "multi_m": multi_m,
        "rotator_60_line": rot_line,
        "maps_2d_m0": maps_2d,
    }


# ==============================================================================
# 5. Module E3: Controlled N=64 Fixed-Lattice Rotation Coupling Physics Audit
# ==============================================================================
def _worker_coupling_n64(args):
    idx, shape_id, w, h, deg = args
    pvec = np.array([w, h, float(np.radians(deg)), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    r = solve_periodic_tomas_stokes(shape_id, pvec, N=64, use_pardiso=False)
    return (idx, r["Kxx"], r["Kxy"], r["Kyy"], r["rel_res"])


def run_e3_rotation_coupling_physics(ell_db, bg_circ_info, n_workers=24):
    """High-resolution N=64 rotation sweep (0 -> 45 deg, step 5 deg) comparing Ellipse vs. Rect
    across 4 controlled physical regimes:
      1) bg_iso         : Paper 0.56x0.56 square vs. K0-matched Circle (SO(2) invariance!)
      2) cloak_k1_match : Paper cloak k1 rect (0.70x0.40) vs. 0-deg tensor-matched Ellipse
      3) mod_bar_match  : Moderate anisotropic rect (0.82x0.24) vs. 0-deg tensor-matched Ellipse
      4) rot_bar_match  : Slender rotator rect (0.84x0.16) vs. 0-deg tensor-matched Ellipse
                          AND same-(w, h) Ellipse (0.84x0.16)
    """
    ell_0 = filter_unified_db(ell_db, theta_zero_only=True, max_box_ceil=0.95)

    def find_0deg_matched_ellipse(w_r, h_r):
        pr = np.array([w_r, h_r, 0.0, 0, 0, 0, 0, 0, 0], dtype=float)
        rr = solve_periodic_tomas_stokes(0, pr, N=40, use_pardiso=False)
        d = spd_distance_2x2(ell_0["Kxx"], ell_0["Kxy"], ell_0["Kyy"], rr["Kxx"], rr["Kxy"], rr["Kyy"])
        bi = int(np.argmin(d))
        return float(ell_0["w"][bi]), float(ell_0["h"][bi]), float(d[bi])

    d_bg = bg_circ_info["d_bg_over_a"]
    k1_ew, k1_eh, k1_dm = find_0deg_matched_ellipse(0.70, 0.40)
    mb_ew, mb_eh, mb_dm = find_0deg_matched_ellipse(0.82, 0.24)
    rb_ew, rb_eh, rb_dm = find_0deg_matched_ellipse(0.84, 0.16)

    cases = [
        ("bg_square_056",       0, 0.56,  0.56,  "Paper 0.56x0.56 square"),
        ("bg_circle_matched",   1, d_bg,  d_bg,  f"K0-matched circle d={d_bg:.4f}"),
        ("cloak_k1_rect",       0, 0.70,  0.40,  "Paper cloak k1 rect (0.70, 0.40)"),
        ("cloak_k1_ell_match",  1, k1_ew, k1_eh, f"0-deg tensor-matched ellipse ({k1_ew:.2f}, {k1_eh:.2f}), d0={k1_dm:.4f}"),
        ("mod_bar_rect",        0, 0.82,  0.24,  "Anisotropic rect (0.82, 0.24)"),
        ("mod_bar_ell_match",   1, mb_ew, mb_eh, f"0-deg tensor-matched ellipse ({mb_ew:.2f}, {mb_eh:.2f}), d0={mb_dm:.4f}"),
        ("rot_bar_rect",        0, 0.84,  0.16,  "Rotator rect (0.84, 0.16)"),
        ("rot_bar_ell_match",   1, rb_ew, rb_eh, f"0-deg tensor-matched ellipse ({rb_ew:.2f}, {rb_eh:.2f}), d0={rb_dm:.4f}"),
        ("rot_bar_ell_samewh",  1, 0.84,  0.16,  "Same-(w,h) ellipse (0.84, 0.16)"),
    ]
    angles = [0.0, 5.0, 10.0, 15.0, 20.0, 22.5, 25.0, 30.0, 35.0, 40.0, 45.0]
    tasks = []
    meta = []
    idx = 0
    for cname, sid, w, h, desc in cases:
        for deg in angles:
            tasks.append((idx, sid, w, h, deg))
            meta.append((cname, sid, w, h, deg, desc))
            idx += 1

    raw = {}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for r_i, kxx, kxy, kyy, rres in ex.map(_worker_coupling_n64, tasks, chunksize=4):
            raw[r_i] = (kxx, kxy, kyy, rres)

    out = {"N_sweep": 64, "angles_deg": angles, "cases": {}}
    for cname, sid, w, h, desc in cases:
        i0 = next(i for i, m in enumerate(meta) if m[0] == cname and m[4] == 0.0)
        kx0, _, ky0, _ = raw[i0]
        aniso0 = max(kx0, ky0) / max(min(kx0, ky0), 1e-12)
        recs = []
        for i, m in enumerate(meta):
            if m[0] != cname:
                continue
            deg = m[4]
            th = np.radians(deg)
            kxx_t, kxy_t, kyy_t, rres = raw[i]
            # Ideal analytical rotation R(th) diag(kx0, ky0) R(th)^T
            c, s = np.cos(th), np.sin(th)
            kxx_i = kx0 * c * c + ky0 * s * s
            kyy_i = kx0 * s * s + ky0 * c * c
            kxy_i = (kx0 - ky0) * c * s
            l1_t, l2_t, m_t, xi_t, psi_t = tensor_to_spd_coords(kxx_t, kxy_t, kyy_t)
            # Align sign of psi_t when kx0 < ky0 (fast axis perpendicular to major axis!)
            fast_expected = deg if kx0 >= ky0 else (deg + 90.0 if deg <= 0 else deg - 90.0)
            # Smallest signed angular bias mod 180
            diff = float(psi_t) - fast_expected
            while diff > 90.0: diff -= 180.0
            while diff < -90.0: diff += 180.0
            ang_bias = 0.0 if abs(w - h) < 1e-9 else diff
            d_spd = float(spd_distance_2x2(kxx_t, kxy_t, kyy_t, kxx_i, kxy_i, kyy_i))
            recs.append({
                "theta_deg": float(deg),
                "K_true": [float(kxx_t), float(kxy_t), float(kyy_t)],
                "aniso_true": float(l1_t / l2_t),
                "aniso_retention": float((l1_t / l2_t) / aniso0),
                "xi_true": float(xi_t),
                "m_true": float(m_t),
                "psi_true_deg": float(psi_t),
                "angle_bias_deg": float(ang_bias),
                "d_spd_coupling": d_spd,
                "rel_res": float(rres),
            })
        out["cases"][cname] = {
            "shape": "Ellipse" if sid == 1 else "Rectangle",
            "w": float(w), "h": float(h), "desc": desc,
            "aniso_0deg": float(aniso0),
            "max_d_spd_coupling": float(max(r["d_spd_coupling"] for r in recs)),
            "d_spd_at_45deg": float(recs[-1]["d_spd_coupling"]),
            "aniso_retention_45deg": float(recs[-1]["aniso_retention"]),
            "max_abs_angle_bias_deg": float(max(abs(r["angle_bias_deg"]) for r in recs)),
            "sweep": recs,
        }
    return out


# ==============================================================================
# 6. Module E4: All 6 Original-Paper Devices Realizability & Clearance Audit
# ==============================================================================
def _worker_solve_paper50_rect_cell(item):
    w_m, h_m, deg = item
    pvec = np.array([w_m, h_m, float(np.radians(deg)), 0, 0, 0, 0, 0, 0], dtype=float)
    r = solve_periodic_tomas_stokes(0, pvec, N=40, use_pardiso=False)
    return (item, r)


def _eval_paper50_device_apparent_and_true(device_key, Kxx_t, Kxy_t, Kyy_t, sh, paper50_db, v2_rect_db, n_workers=24):
    """Evaluate what the original paper's 50x50 0-deg Euclidean/Log matching thinks it achieves
    (apparent error) vs. what those EXACT matched rectangles ACTUALLY produce inside the fixed
    square lattice (evaluated via exact N=40 periodic cut-cell Stokes for unique matched triples!)."""
    si, sj = np.where(sh)
    d_app_list, sig_app_list = [], []
    matched_w, matched_h, matched_th = [], [], []
    for i, j in zip(si, sj):
        Kmat = np.array([[Kxx_t[i, j], Kxy_t[i, j]], [Kxy_t[i, j], Kyy_t[i, j]]], dtype=float)
        m = match_single_tensor(Kmat, paper50_db, match_metric="euclidean")
        # Apparent rotated tensor R(th) diag(mx, my) R(th)^T
        c, s = np.cos(m["theta"]), np.sin(m["theta"])
        kxx_a = m["mx"] * c * c + m["my"] * s * s
        kyy_a = m["mx"] * s * s + m["my"] * c * c
        kxy_a = (m["mx"] - m["my"]) * c * s
        d_app_list.append(float(spd_distance_2x2(kxx_a, kxy_a, kyy_a, Kxx_t[i, j], Kxy_t[i, j], Kyy_t[i, j])))
        sig_app_list.append(float(m["sigma"]))
        # Store canonical (w>=h, theta in (-pi/2, pi/2]) for true fixed-lattice evaluation
        w_m, h_m, th_m = float(m["w"]), float(m["h"]), float(m["theta"])
        if h_m > w_m:
            w_m, h_m = h_m, w_m
            th_m += 0.5 * np.pi
        while th_m <= -0.5 * np.pi + 1e-9: th_m += np.pi
        while th_m > 0.5 * np.pi + 1e-9: th_m -= np.pi
        matched_w.append(w_m); matched_h.append(h_m); matched_th.append(th_m)

    # Evaluate true fixed-lattice tensor for each matched paper cell using fast exact Stokes
    # Deduplicate by (round(w,3), round(h,3), round(deg,1))!
    uniq_map = {}
    for w_m, h_m, th_m in zip(matched_w, matched_h, matched_th):
        # Clamp to max_box <= 0.98 only to avoid touching wall in Stokes cell, record collisions!
        key = (round(w_m, 4), round(h_m, 4), round(float(np.degrees(th_m)), 1))
        if key not in uniq_map:
            uniq_map[key] = None

    # Solve unique cells in parallel (typically ~200-350 unique cells per device -> ~3s!)
    keys_list = list(uniq_map.keys())
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for k_it, r in ex.map(_worker_solve_paper50_rect_cell, keys_list, chunksize=8):
            uniq_map[k_it] = r

    d_true_list = []
    n_blocked = 0
    for idx_c, (i, j) in enumerate(zip(si, sj)):
        key = (round(matched_w[idx_c], 4), round(matched_h[idx_c], 4), round(float(np.degrees(matched_th[idx_c])), 1))
        r = uniq_map[key]
        if r is None:
            n_blocked += 1
            d_true_list.append(5.0)  # penalized blocked/overlapping cell
        else:
            d_true_list.append(float(spd_distance_2x2(r["Kxx"], r["Kxy"], r["Kyy"], Kxx_t[i, j], Kxy_t[i, j], Kyy_t[i, j])))

    # Also build assembled polygon clearance of the paper's matched rectangles!
    u_sid = np.zeros((N_UNITS, N_UNITS), dtype=np.int32)
    u_prm = np.zeros((N_UNITS, N_UNITS, 9), dtype=float)
    u_prm[:, :, 0] = BG_PILLAR_W; u_prm[:, :, 1] = BG_PILLAR_W
    u_bb4 = np.zeros((N_UNITS, N_UNITS, 4), dtype=float)
    u_bb4[:, :, 0] = 0.5 - 0.5 * BG_PILLAR_W; u_bb4[:, :, 1] = 0.5 + 0.5 * BG_PILLAR_W
    u_bb4[:, :, 2] = 0.5 - 0.5 * BG_PILLAR_W; u_bb4[:, :, 3] = 0.5 + 0.5 * BG_PILLAR_W
    for idx_c, (i, j) in enumerate(zip(si, sj)):
        w_m, h_m, th_m = matched_w[idx_c], matched_h[idx_c], matched_th[idx_c]
        u_prm[i, j, 0] = w_m; u_prm[i, j, 1] = h_m; u_prm[i, j, 2] = th_m
        _, bx, by = rect_exact_maxbox(w_m, h_m, th_m)
        u_bb4[i, j] = [0.5 - 0.5 * bx, 0.5 + 0.5 * bx, 0.5 - 0.5 * by, 0.5 + 0.5 * by]
    clr = check_tomas_device_clearance_um({
        "shell_mask": sh, "unit_shape_id": u_sid, "unit_params": u_prm, "unit_bbox4": u_bb4,
    })

    d_app = np.array(d_app_list); d_tru = np.array(d_true_list)
    return {
        "apparent": {
            "mean_d_spd": float(np.mean(d_app)),
            "median_d_spd": float(np.median(d_app)),
            "p90_d_spd": float(np.percentile(d_app, 90)),
            "max_d_spd": float(np.max(d_app)),
            "mean_sigma": float(np.mean(sig_app_list)),
        },
        "true_fixed_lattice": {
            "mean_d_spd": float(np.mean(d_tru)),
            "median_d_spd": float(np.median(d_tru)),
            "p90_d_spd": float(np.percentile(d_tru, 90)),
            "max_d_spd": float(np.max(d_tru)),
            "n_blocked_cells": int(n_blocked),
            "min_clearance_um": clr["min_clearance_um"],
            "n_overlaps": clr["n_overlaps"],
        },
    }


def _eval_unified_db_on_device(device_key, Kxx_t, Kxy_t, Kyy_t, sh, db_sub, enforce_gmin_um=0.0):
    """Design 50x50 shell using `db_sub`, return full error distribution (d_SPD + sigma) & clearance."""
    des = design_tomas_clearance_safe(
        device_key, lambda _X, _Y: (Kxx_t, Kxy_t, Kyy_t), db_sub, enforce_gmin_um=enforce_gmin_um
    )
    si, sj = np.where(sh)
    d_arr = spd_distance_2x2(
        Kxx_t[si, sj], Kxy_t[si, sj], Kyy_t[si, sj],
        des["Kxx_matched"][si, sj], des["Kxy_matched"][si, sj], des["Kyy_matched"][si, sj],
    )
    # Paper's relative principal-permeability error sigma = 0.5*(|l1_m-l1_t|/l1_t + |l2_m-l2_t|/l2_t)
    l1_t, l2_t, _, _, _ = tensor_to_spd_coords(Kxx_t[si, sj], Kxy_t[si, sj], Kyy_t[si, sj])
    l1_m, l2_m, _, _, _ = tensor_to_spd_coords(des["Kxx_matched"][si, sj], des["Kxy_matched"][si, sj], des["Kyy_matched"][si, sj])
    sig = 0.5 * (np.abs(l1_m - l1_t) / l1_t + np.abs(l2_m - l2_t) / l2_t)
    clr = check_tomas_device_clearance_um(des)
    h_nom_min = float(np.min(np.minimum(des["unit_params"][si, sj, 0], des["unit_params"][si, sj, 1]) * PITCH_UM))
    return {
        "mean_d_spd": float(np.mean(d_arr)),
        "median_d_spd": float(np.median(d_arr)),
        "p90_d_spd": float(np.percentile(d_arr, 90)),
        "max_d_spd": float(np.max(d_arr)),
        "mean_sigma": float(np.mean(sig)),
        "min_clearance_um": clr["min_clearance_um"],
        "n_overlaps": clr["n_overlaps"],
        "h_nom_min_um": h_nom_min,
        "h_eff_min_um": des["h_eff_min_um"],
        "n_repaired": des["n_clearance_repaired_cells"],
    }, des


def run_e4_six_devices_audit(ell_db, v2_rect_db, v3_rect_db, paper50_path, n_workers=24):
    """Audit realizability & clearance across ALL 6 paper devices under:
      1) Paper inferred exponential / Eq. (10) target fields (exact Zhu et al. published devices)
      2) Minimum-distortion Power-Law / Log-Inverse target fields (V4)
      3) Paper corrected linear Eq. (3)/(8) fields (for cloaks/concentrators)
    Also record each device's target tensor cloud summary (m, xi, psi ranges) for Fig V22(a)!"""
    paper50_db = build_or_load_database(paper50_path, N=50)
    XC, YC = unit_centroids_mm()

    ell_paper_range = filter_unified_db(ell_db, w_min=0.06, h_min=0.06, w_max=0.94, max_box_ceil=0.95)
    ell_regI        = filter_unified_db(ell_db, h_nom_min_um=4.8, max_box_ceil=0.95)
    rect_regII      = filter_unified_db(v3_rect_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
    ell_regII       = filter_unified_db(ell_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
    ell_regIII      = filter_unified_db(ell_db, h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)

    dbs = [
        ("Paper_V2_Rect",    v2_rect_db,      0.0),
        ("Ell_PaperRange",   ell_paper_range, 0.0),
        ("Ext_V3_Rect_RegI", v3_rect_db,      0.0),
        ("Ext_Ell_RegI",     ell_regI,        0.0),
        ("Rect_RegII_8um",   rect_regII,      8.0),
        ("Ell_RegII_8um",    ell_regII,       8.0),
        ("Ell_RegIII_8um",   ell_regIII,      8.0),
    ]

    out = {"paper_fields": {}, "mindist_fields": {}, "linear_fields": {}, "target_clouds": {}}

    for dk in ALL_SIX_DEVICES:
        _, sh, _ = device_region_masks(XC, YC, dk)
        si, sj = np.where(sh)

        # 1) Original Paper's inferred exponential / Eq. (10) field
        Kxx_p, Kxy_p, Kyy_p = permeability_tensor_field(XC, YC, dk, mode="inferred_exponential")
        l1_p, l2_p, m_p, xi_p, psi_p = tensor_to_spd_coords(Kxx_p[si, sj], Kxy_p[si, sj], Kyy_p[si, sj])
        out["target_clouds"][dk] = {
            "n_shell": int(len(si)),
            "lam1_range": [float(np.min(l1_p)), float(np.max(l1_p))],
            "lam2_range": [float(np.min(l2_p)), float(np.max(l2_p))],
            "xi_max": float(np.max(xi_p)),
            "xi_mean": float(np.mean(xi_p)),
            "log10_l1": np.round(np.log10(l1_p), 4).tolist(),
            "log10_l2": np.round(np.log10(l2_p), 4).tolist(),
        }
        p50_res = _eval_paper50_device_apparent_and_true(dk, Kxx_p, Kxy_p, Kyy_p, sh, paper50_db, v2_rect_db, n_workers=n_workers)
        dev_rec = {
            "Paper50_Apparent": p50_res["apparent"],
            "Paper50_TrueLattice": p50_res["true_fixed_lattice"],
        }
        for name, sub, gmin in dbs:
            met, _ = _eval_unified_db_on_device(dk, Kxx_p, Kxy_p, Kyy_p, sh, sub, enforce_gmin_um=gmin)
            dev_rec[name] = met
        out["paper_fields"][dk] = dev_rec

        # 2) Minimum-Distortion Power-Law / Log-Inverse field
        Kxx_m, Kxy_m, Kyy_m = minimum_distortion_tensor_field(XC, YC, dk)
        md_rec = {}
        for name, sub, gmin in dbs:
            met, _ = _eval_unified_db_on_device(dk, Kxx_m, Kxy_m, Kyy_m, sh, sub, enforce_gmin_um=gmin)
            md_rec[name] = met
        out["mindist_fields"][dk] = md_rec

        # 3) Paper corrected linear Eqs. (3)/(8) on cloaks & concentrators
        if dk in ("circ_cloak", "circ_conc", "comp_cloak", "comp_conc"):
            Kxx_l, Kxy_l, Kyy_l = permeability_tensor_field(XC, YC, dk, mode="paper_equations_corrected")
            lin_rec = {}
            for name, sub, gmin in dbs:
                met, _ = _eval_unified_db_on_device(dk, Kxx_l, Kxy_l, Kyy_l, sh, sub, enforce_gmin_um=gmin)
                lin_rec[name] = met
            out["linear_fields"][dk] = lin_rec

    return out


# ==============================================================================
# 7. Module E5: N=40 -> N=100 -> N=150 PARDISO Mesh Convergence Audit
# ==============================================================================
def run_e5_mesh_convergence(ell_db, v3_rect_db, bg_circ_info):
    """Confirm key Ellipse vs. Rectangle frontier champions at N=40, N=100, and N=150 (PARDISO)."""
    # Compute exact reference k0 at N=40, 100, 150 for the background 0.56x0.56 square pillar
    k0_by_N = {}
    p_bg = np.array([BG_PILLAR_W, BG_PILLAR_W, 0.0, 0, 0, 0, 0, 0, 0], dtype=float)
    for N_g in (40, 100, 150):
        r0 = solve_periodic_tomas_stokes(0, p_bg, N=N_g, use_pardiso=(N_g >= 100), k0_ref=1.0)
        k0_by_N[N_g] = float(r0["Kxx"])

    # Pick top m=0 champions at 0, 22.5, 45 deg for Regime I (box<=0.95) and Regime II (h>=8, g>=8)
    def best_at_psi(db, target_psi, target_xi=XI_STAR_ROT60):
        Txx, Txy, Tyy = spd_coords_to_tensor(0.0, target_xi, target_psi)
        d = spd_distance_2x2(db["Kxx"], db["Kxy"], db["Kyy"], Txx, Txy, Tyy)
        bi = int(np.argmin(d))
        return db["params"][bi].copy(), float(d[bi]), float(db["h_nom_um"][bi]), float(db["h_eff_um"][bi]), float(db["g_per_um"][bi])

    ell_regI   = filter_unified_db(ell_db, h_nom_min_um=4.8, max_box_ceil=0.95)
    rect_regII = filter_unified_db(v3_rect_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
    ell_regII  = filter_unified_db(ell_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
    ell_regIII = filter_unified_db(ell_db, h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)

    # Also highest-anisotropy m=0 candidates at 0 deg and 45 deg (Regime I)
    def max_xi_at_psi(db, target_psi):
        _, _, m, xi, psi = tensor_to_spd_coords(db["Kxx"], db["Kxy"], db["Kyy"])
        ap = np.minimum(np.abs(psi), 90.0 - np.abs(psi))
        sel = (np.abs(m) <= 0.15) & (np.abs(ap - target_psi) <= 2.5)
        idxs = np.where(sel)[0]
        bi = int(idxs[np.argmax(xi[idxs])])
        return db["params"][bi].copy(), float(xi[bi]), float(db["h_nom_um"][bi]), float(db["h_eff_um"][bi]), float(db["g_per_um"][bi])

    p_r0, _, r0_hn, r0_he, r0_g = max_xi_at_psi(v3_rect_db, 0.0)
    p_e0, _, e0_hn, e0_he, e0_g = max_xi_at_psi(ell_regI, 0.0)
    p_r45, _, r45_hn, r45_he, r45_g = max_xi_at_psi(v3_rect_db, 45.0)
    p_e45, _, e45_hn, e45_he, e45_g = max_xi_at_psi(ell_regI, 45.0)

    p_r22_I, _, r22i_hn, r22i_he, r22i_g = best_at_psi(v3_rect_db, 22.5)
    p_e22_I, _, e22i_hn, e22i_he, e22i_g = best_at_psi(ell_regI, 22.5)
    p_r22_II, _, r22ii_hn, r22ii_he, r22ii_g = best_at_psi(rect_regII, 22.5)
    p_e22_II, _, e22ii_hn, e22ii_he, e22ii_g = best_at_psi(ell_regII, 22.5)
    p_e22_III, _, e22iii_hn, e22iii_he, e22iii_g = best_at_psi(ell_regIII, 22.5)

    d_bg = bg_circ_info["d_bg_over_a"]
    p_circ_bg = np.array([d_bg, d_bg, 0.0, 0, 0, 0, 0, 0, 0], dtype=float)

    check_list = [
        ("bg_circle_matched",  1, p_circ_bg, d_bg*PITCH_UM, d_bg*PITCH_UM*0.7141, (1-d_bg)*PITCH_UM, 0.0),
        ("maxxi_0deg_RectI",   0, p_r0,      r0_hn, r0_he, r0_g, 0.0),
        ("maxxi_0deg_EllI",    1, p_e0,      e0_hn, e0_he, e0_g, 0.0),
        ("maxxi_45deg_RectI",  0, p_r45,     r45_hn, r45_he, r45_g, 45.0),
        ("maxxi_45deg_EllI",   1, p_e45,     e45_hn, e45_he, e45_g, 45.0),
        ("rot22p5_Rect_RegI",  0, p_r22_I,   r22i_hn, r22i_he, r22i_g, 22.5),
        ("rot22p5_Ell_RegI",   1, p_e22_I,   e22i_hn, e22i_he, e22i_g, 22.5),
        ("rot22p5_Rect_RegII", 0, p_r22_II,  r22ii_hn, r22ii_he, r22ii_g, 22.5),
        ("rot22p5_Ell_RegII",  1, p_e22_II,  e22ii_hn, e22ii_he, e22ii_g, 22.5),
        ("rot22p5_Ell_RegIII", 1, p_e22_III, e22iii_hn, e22iii_he, e22iii_g, 22.5),
    ]

    T22_xx, T22_xy, T22_yy = spd_coords_to_tensor(0.0, XI_STAR_ROT60, 22.5)
    records = []
    for label, sid, pv, hn, he, gp, psi_ref in check_list:
        by_N = {}
        for N_g in (40, 100, 150):
            r = solve_periodic_tomas_stokes(sid, pv, N=N_g, use_pardiso=(N_g >= 100), k0_ref=k0_by_N[N_g])
            l1, l2, mv, xiv, psiv = tensor_to_spd_coords(r["Kxx"], r["Kxy"], r["Kyy"])
            d22 = float(spd_distance_2x2(r["Kxx"], r["Kxy"], r["Kyy"], T22_xx, T22_xy, T22_yy))
            by_N[f"N{N_g}"] = {
                "Kxx": float(r["Kxx"]), "Kxy": float(r["Kxy"]), "Kyy": float(r["Kyy"]),
                "m": float(mv), "xi": float(xiv), "aniso": float(l1 / l2),
                "psi_deg": float(psiv), "d_rot22p5": d22, "rel_res": float(r["rel_res"]),
            }
        d_40_150 = float(spd_distance_2x2(
            by_N["N40"]["Kxx"], by_N["N40"]["Kxy"], by_N["N40"]["Kyy"],
            by_N["N150"]["Kxx"], by_N["N150"]["Kxy"], by_N["N150"]["Kyy"],
        ))
        d_100_150 = float(spd_distance_2x2(
            by_N["N100"]["Kxx"], by_N["N100"]["Kxy"], by_N["N100"]["Kyy"],
            by_N["N150"]["Kxx"], by_N["N150"]["Kxy"], by_N["N150"]["Kyy"],
        ))
        records.append({
            "label": label, "shape": "Ellipse" if sid == 1 else "Rectangle",
            "w": float(pv[0]), "h": float(pv[1]), "theta_deg": float(np.degrees(pv[2])),
            "h_nom_um": float(hn), "h_eff_um": float(he), "g_per_um": float(gp),
            "by_N": by_N,
            "d_spd_N40_to_N150": d_40_150,
            "d_spd_N100_to_N150": d_100_150,
        })
    return {"k0_by_N": {f"N{k}": v for k, v in k0_by_N.items()}, "records": records}


# ==============================================================================
# 8. Module E6: Full Pore-Scale 1000x1000 (M20) 2-Basis Omnidirectional Stokes EM
# ==============================================================================
def run_e6_pore_scale_em_benchmark(ell_db, v2_rect_db, v3_rect_db, bg_circ_info, M_cell=20):
    """Run exact M20 (1000x1000) 2-basis continuous omnidirectional Stokes EM comparing
    Paper-Range Rect (V2), Extended Rect (V3), and Ellipse-Only (Regime I & Regime II),
    plus a 100% corner-free All-Circle/Ellipse domain check on circ_cloak!"""
    XC, YC = unit_centroids_mm()
    ell_regI   = filter_unified_db(ell_db, h_nom_min_um=4.8, max_box_ceil=0.95)
    rect_regII = filter_unified_db(v3_rect_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
    ell_regII  = filter_unified_db(ell_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)

    # Pre-solve both reference backgrounds (standard 0.56x0.56 square AND K0-matched circle!)
    print(f"  [E6 EM] Solving M={M_cell} ({N_UNITS*M_cell}x{N_UNITS*M_cell}) reference backgrounds...", flush=True)
    bg_sq_sid = np.zeros((N_UNITS, N_UNITS), dtype=np.int32)
    bg_sq_prm = np.zeros((N_UNITS, N_UNITS, 9), dtype=float)
    bg_sq_prm[:, :, 0] = BG_PILLAR_W; bg_sq_prm[:, :, 1] = BG_PILLAR_W
    dx_bg, sp_bg, su_bg, sv_bg = build_assembled_tomas_sdf(bg_sq_sid, bg_sq_prm, M_cell=M_cell)
    bg_sq_res = solve_stokes_mac_two_basis(dx_bg, sp_bg, su_bg, sv_bg)

    d_bg = bg_circ_info["d_bg_over_a"]
    bg_ci_sid = np.ones((N_UNITS, N_UNITS), dtype=np.int32)
    bg_ci_prm = np.zeros((N_UNITS, N_UNITS, 9), dtype=float)
    bg_ci_prm[:, :, 0] = d_bg; bg_ci_prm[:, :, 1] = d_bg
    dx_ci, sp_ci, su_ci, sv_ci = build_assembled_tomas_sdf(bg_ci_sid, bg_ci_prm, M_cell=M_cell)
    bg_ci_res = solve_stokes_mac_two_basis(dx_ci, sp_ci, su_ci, sv_ci)

    def eval_design_em(device_key, des, bg_res, use_circle_bg=False):
        t0 = time.time()
        u_sid = des["unit_shape_id"].copy()
        u_prm = des["unit_params"].copy()
        u_bb4 = des["unit_bbox4"].copy()
        if use_circle_bg:
            bg_mask = ~des["shell_mask"]
            u_sid[bg_mask] = 1
            u_prm[bg_mask] = 0.0
            u_prm[bg_mask, 0] = d_bg; u_prm[bg_mask, 1] = d_bg
            u_bb4[bg_mask] = [0.5 - 0.5 * d_bg, 0.5 + 0.5 * d_bg, 0.5 - 0.5 * d_bg, 0.5 + 0.5 * d_bg]
        clr = check_tomas_device_clearance_um({
            "shell_mask": des["shell_mask"], "unit_shape_id": u_sid,
            "unit_params": u_prm, "unit_bbox4": u_bb4,
        })
        dx, sdf_p, sdf_u, sdf_v = build_assembled_tomas_sdf(u_sid, u_prm, M_cell=M_cell)
        res = solve_stokes_mac_two_basis(dx, sdf_p, sdf_u, sdf_v)
        ev = evaluate_continuous_omnidirectional(res, bg_res, device_key)
        # Core flow spatial uniformity CV (same metric as V6-A/B)
        core_m, _, _ = device_region_masks(XC, YC, device_key)
        vmag_x = np.hypot(res["ux_x"][core_m], res["uy_x"][core_m])
        vmag_y = np.hypot(res["ux_y"][core_m], res["uy_y"][core_m])
        cv_x = float(np.std(vmag_x) / max(np.mean(vmag_x), 1e-30))
        cv_y = float(np.std(vmag_y) / max(np.mean(vmag_y), 1e-30))
        ev["core_vel_cv"] = 0.5 * (cv_x + cv_y)
        ev["L_comb"] = float(np.hypot(ev["E_worst"], ev["J_core_spectral"]))
        ev["avg_spd"] = des["avg_spd"]
        ev["max_spd"] = des["max_spd"]
        ev["min_clearance_um"] = clr["min_clearance_um"]
        ev["n_overlaps"] = clr["n_overlaps"]
        ev["h_eff_min_um"] = des["h_eff_min_um"]
        ev["rel_res"] = float(res["rel_res"])
        ev["solve_time_s"] = float(time.time() - t0)
        return ev, u_sid, u_prm

    benchmarks = [
        # (bench_id, device_key, field_mode, db_label, db_obj, gmin_um, use_circle_bg)
        ("circ_cloak_paper_V2Rect",   "circ_cloak", "paper",   "Paper_V2_Rect",    v2_rect_db, 0.0, False),
        ("circ_cloak_paper_V3Rect",   "circ_cloak", "paper",   "Ext_V3_Rect_RegI", v3_rect_db, 0.0, False),
        ("circ_cloak_paper_EllRegI",  "circ_cloak", "paper",   "Ext_Ell_RegI",     ell_regI,   0.0, False),
        ("circ_cloak_paper_AllEll",   "circ_cloak", "paper",   "All_Ellipse_Domain", ell_regI, 0.0, True),

        ("circ_conc_paper_V2Rect",    "circ_conc",  "paper",   "Paper_V2_Rect",    v2_rect_db, 0.0, False),
        ("circ_conc_paper_V3Rect",    "circ_conc",  "paper",   "Ext_V3_Rect_RegI", v3_rect_db, 0.0, False),
        ("circ_conc_paper_EllRegI",   "circ_conc",  "paper",   "Ext_Ell_RegI",     ell_regI,   0.0, False),

        ("circ_rot_paper_V2Rect",     "circ_rot",   "paper",   "Paper_V2_Rect",    v2_rect_db, 0.0, False),
        ("circ_rot_paper_V3Rect",     "circ_rot",   "paper",   "Ext_V3_Rect_RegI", v3_rect_db, 0.0, False),
        ("circ_rot_paper_EllRegI",    "circ_rot",   "paper",   "Ext_Ell_RegI",     ell_regI,   0.0, False),
        ("circ_rot_log_RectRegII",    "circ_rot",   "mindist", "Rect_RegII_8um",   rect_regII, 8.0, False),
        ("circ_rot_log_EllRegII",     "circ_rot",   "mindist", "Ell_RegII_8um",    ell_regII,  8.0, False),

        ("comp_cloak_paper_V2Rect",   "comp_cloak", "paper",   "Paper_V2_Rect",    v2_rect_db, 0.0, False),
        ("comp_cloak_paper_V3Rect",   "comp_cloak", "paper",   "Ext_V3_Rect_RegI", v3_rect_db, 0.0, False),
        ("comp_cloak_paper_EllRegI",  "comp_cloak", "paper",   "Ext_Ell_RegI",     ell_regI,   0.0, False),
        ("comp_cloak_paper_RectRegII","comp_cloak", "paper",   "Rect_RegII_8um",   rect_regII, 8.0, False),
        ("comp_cloak_paper_EllRegII", "comp_cloak", "paper",   "Ell_RegII_8um",    ell_regII,  8.0, False),
    ]

    results = {}
    patch_geoms = {}
    for bid, dk, fmode, dlab, db_obj, gmin, use_cbg in benchmarks:
        if fmode == "paper":
            Kxx_t, Kxy_t, Kyy_t = permeability_tensor_field(XC, YC, dk, mode="inferred_exponential")
        else:
            Kxx_t, Kxy_t, Kyy_t = minimum_distortion_tensor_field(XC, YC, dk)
        des = design_tomas_clearance_safe(
            dk, lambda _X, _Y: (Kxx_t, Kxy_t, Kyy_t), db_obj, enforce_gmin_um=gmin
        )
        ev, u_sid, u_prm = eval_design_em(dk, des, bg_ci_res if use_cbg else bg_sq_res, use_circle_bg=use_cbg)
        ev["device_key"] = dk
        ev["field_mode"] = fmode
        ev["db_label"] = dlab
        ev["use_circle_bg"] = use_cbg
        results[bid] = ev
        print(
            f"  [E6 EM] {bid:28s}: E={ev['E_worst']:.4f}, J={ev['J_core_spectral']:.4f}, "
            f"L={ev['L_comb']:.4f}, gain={ev['polar_iso_gain']:.4f}, rot={ev['polar_rot_deg']:+.2f} deg, "
            f"CV={ev['core_vel_cv']:.3f}, g_min={ev['min_clearance_um']:.1f} um, res={ev['rel_res']:.1e} ({ev['solve_time_s']:.1f}s)",
            flush=True,
        )
        # Save compact 12x12 shell-patch unit geometry for Fig V24(d) zoomed visual comparison!
        if bid in ("circ_rot_paper_V3Rect", "circ_rot_paper_EllRegI"):
            i0, i1, j0, j1 = 28, 40, 28, 40  # top-right 12x12 quadrant crossing R1 & R2!
            patch_geoms[bid] = {
                "i0": i0, "i1": i1, "j0": j0, "j1": j1,
                "shape_id": u_sid[i0:i1, j0:j1].tolist(),
                "w": np.round(u_prm[i0:i1, j0:j1, 0], 4).tolist(),
                "h": np.round(u_prm[i0:i1, j0:j1, 1], 4).tolist(),
                "theta": np.round(u_prm[i0:i1, j0:j1, 2], 4).tolist(),
                "shell": des["shell_mask"][i0:i1, j0:j1].tolist(),
            }

    return {
        "M_cell": M_cell,
        "bg_square_rel_res": float(bg_sq_res["rel_res"]),
        "bg_circle_rel_res": float(bg_ci_res["rel_res"]),
        "benchmarks": results,
        "patch_geoms": patch_geoms,
    }
