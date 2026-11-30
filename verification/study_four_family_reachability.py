"""Comprehensive 4-Family Reachable-Space Study:
Original Paper Rectangle vs. S1 Ellipse vs. S4 Fish vs. S5 Gielis Super-Shape.

Builds truly dense, full-domain N=40 cut-cell periodic Stokes databases for S4 Fish
and S5 General Gielis Super-Shape (matching the full (m, xi, psi) coverage and angle-aware
oblique bounding-box freedom of V3 Rect and Dense S1 Ellipse), then compares all four
shape families across six controlled quantitative modules (F1-F6):

  - F1: 0-deg principal-value plane, extremal bounds, K0-matched isotropic shapes,
        full 3D (m, xi, psi) SPD manifold coverage, Riemannian volume, pairwise IoU &
        exclusive zones (including S5 Gielis full vs. strictly non-superelliptic subset).
  - F2: Multi-scale directional envelopes xi_max(psi; m0), m=0 envelopes across all 3
        manufacturing regimes (Reg I geometric box<=0.95, Reg II h_nom>=8 & g>=8 um,
        Reg III strict conservative 70%-span thickness h_eff>=8 & g>=8 um), 4-family
        2D (xi, psi) winner-territory map, and 60-deg rotator demand line xi*=ln(3.611).
  - F3: Controlled N=64 fixed-lattice rotation coupling & principal-axis locking audit
        for 0-deg tensor-matched (Rect, Ellipse, Fish, Gielis) quartets.
  - F4: All 6 original-paper devices (Paper inferred exp/Eq10, Min-Distortion, and
        Corrected Linear) unit-cell realizability & exact 50x50 polygon clearance audit.
  - F5: N=40 -> N=100 -> N=150 PARDISO mesh-convergence confirmation on S4/S5 champions.
  - F6: Full pore-scale 1000x1000 (M20) 2-basis omnidirectional Stokes EM verification
        comparing Paper V2 Rect, Ext V3 Rect, S1 Ellipse, S4 Fish, and S5 Gielis across
        circ_cloak, circ_conc, circ_rot (Paper & Log 8 um), and comp_cloak.
"""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from reproduction.geometry import (
    DOMAIN_SIZE_MM, N_UNITS, BG_PILLAR_N,
    unit_centroids_mm, device_region_masks,
)
from reproduction.transforms import permeability_tensor_field
from reproduction.homogenization import build_or_load_database

from .study_theory import minimum_distortion_tensor_field
from .study_microscale import spd_distance_2x2
from .study_v2 import solve_stokes_mac_two_basis, evaluate_continuous_omnidirectional
from .study_v4 import K0_DB_REF_N40_DIMLESS
from .study_v6_tomas_micro import (
    PITCH_UM, BG_PILLAR_W, XI_STAR_ROT60,
    shape_local_polygon, shape_world_polygon,
    conservative_min_thickness_um, periodic_clearance_and_bbox,
    solve_periodic_tomas_stokes, _d4_expand_shape_entry,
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
    exact_min_spd_to_apparent_0deg,
    build_paper50_apparent_arrays,
    compute_directional_envelope_at_m,
    _eval_unified_db_on_device,
)


def _init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


# ==============================================================================
# 0. Exact Polygon Area & Gielis Archetype Definitions
# ==============================================================================
# 9 physically distinct Gielis super-shape archetypes spanning the entire Padhy et al. (2024)
# morphospace (p3..p8 = [a, b, m, n1, n2, n3]):
#   Index 0..4: Superelliptic / Diamond backbone (m=4, n1=n2=n3)
#   Index 5..8: Strictly non-superelliptic / concave / m=2 Gielis archetypes!
GIELIS_ARCHETYPES = [
    # (arch_id, short_name, is_non_superelliptic, (a, b, m, n1, n2, n3), dense_tier)
    (0, "G_Diamond_n1",      True,  (1.0, 1.0, 4.0, 1.0, 1.0, 1.0), "std"),
    (1, "G_SubEll_n1.5",     False, (1.0, 1.0, 4.0, 1.5, 1.5, 1.5), "std"),
    (2, "G_Ellipse_n2",      False, (1.0, 1.0, 4.0, 2.0, 2.0, 2.0), "std"),
    (3, "G_Squircle_n4",     False, (1.0, 1.0, 4.0, 4.0, 4.0, 4.0), "dense"),
    (4, "G_NearRect_n8",     False, (1.0, 1.0, 4.0, 8.0, 8.0, 8.0), "dense"),
    (5, "G_Beveled_3_5_5",   True,  (1.0, 1.0, 4.0, 3.0, 5.0, 5.0), "std"),
    (6, "G_Dogbone_0.7_1.4", True,  (1.0, 1.0, 4.0, 0.7, 1.4, 1.4), "dense"),
    (7, "G_Oval_m2_1.2",     True,  (1.0, 1.0, 2.0, 1.2, 2.0, 2.0), "dense"),
    (8, "G_Spindle_m2_0.8",  True,  (1.0, 1.0, 2.0, 0.8, 1.6, 1.6), "std"),
]

FISH_ASYM_LEVELS = [
    (0.20, "std"),
    (0.35, "dense"),
    (0.55, "std"),
]


def _poly_area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _fast_rotated_maxbox(poly_local, theta_rad):
    c, s = float(np.cos(theta_rad)), float(np.sin(theta_rad))
    rx = poly_local[:, 0] * c - poly_local[:, 1] * s + 0.5
    ry = poly_local[:, 0] * s + poly_local[:, 1] * c + 0.5
    xmin, xmax = float(rx.min()), float(rx.max())
    ymin, ymax = float(ry.min()), float(ry.max())
    margin = min(xmin, 1.0 - xmax, ymin, 1.0 - ymax)
    return float(max(xmax - xmin, ymax - ymin, 1.0 - 2.0 * margin))


def _worker_solve_poly_shape_cell(task):
    idx, shape_id, pvec, arch_id = task
    g_per, max_box, _ = periodic_clearance_and_bbox(shape_id, pvec)
    if g_per < 1.5:
        return None
    h_nom = float(min(pvec[0], pvec[1]) * PITCH_UM)
    h_eff = float(conservative_min_thickness_um(shape_id, pvec))
    poly_loc = shape_local_polygon(shape_id, pvec, n_pts=96)
    porosity = float(max(0.0, 1.0 - _poly_area(poly_loc)))
    r = solve_periodic_tomas_stokes(shape_id, pvec, N=40, use_pardiso=False)
    if r is None:
        return None
    return (idx, shape_id, pvec, arch_id, h_nom, h_eff, float(g_per), float(max_box), porosity,
            float(r["Kxx"]), float(r["Kxy"]), float(r["Kyy"]))


def _expand_and_save_poly_db(solved, shape_id, cache_path, label):
    """Expand canonical [0, 45 deg] solved cells via exact D4 square-lattice symmetries
    and save in unified schema compatible with filter_unified_db & design_tomas_clearance_safe."""
    e_sid, e_prm, e_arch = [], [], []
    e_w, e_h, e_th, e_hnom, e_heff, e_gper, e_mbox, e_bb4, e_por = [], [], [], [], [], [], [], [], []
    e_kxx, e_kxy, e_kyy = [], [], []

    for (_, sid, pv, arch_id, h_nom, h_eff, g_per, mbox, por, a, b, c) in solved:
        for (esid, epv, eheff, egper, embox, ebb4, kx, kz, ky) in _d4_expand_shape_entry(
            sid, pv, h_eff, g_per, mbox, a, b, c
        ):
            e_sid.append(esid)
            e_prm.append(epv)
            e_arch.append(arch_id)
            e_w.append(float(epv[0]))
            e_h.append(float(epv[1]))
            e_th.append(float(epv[2]))
            e_hnom.append(h_nom)
            e_heff.append(eheff)
            e_gper.append(egper)
            e_mbox.append(embox)
            e_bb4.append(ebb4)
            e_por.append(por)
            e_kxx.append(kx)
            e_kxy.append(kz)
            e_kyy.append(ky)

    out = {
        "N_cell": np.array(40, dtype=int),
        "k0_ref": np.array(K0_DB_REF_N40_DIMLESS, dtype=float),
        "n_canonical_solves": np.array(len(solved), dtype=int),
        "shape_id": np.array(e_sid, dtype=np.int32),
        "arch_id": np.array(e_arch, dtype=np.int32),
        "params": np.array(e_prm, dtype=float),
        "w": np.array(e_w, dtype=float),
        "h": np.array(e_h, dtype=float),
        "theta": np.array(e_th, dtype=float),
        "h_nom_um": np.array(e_hnom, dtype=float),
        "h_eff_um": np.array(e_heff, dtype=float),
        "g_per_um": np.array(e_gper, dtype=float),
        "max_box": np.array(e_mbox, dtype=float),
        "bbox4": np.array(e_bb4, dtype=float),
        "porosity": np.array(e_por, dtype=float),
        "Kxx": np.array(e_kxx, dtype=float),
        "Kxy": np.array(e_kxy, dtype=float),
        "Kyy": np.array(e_kyy, dtype=float),
    }
    np.savez(cache_path, **out)
    print(f"  [{label}] Cached {len(e_w)} D4-expanded entries ({len(solved)} canonical solves) -> {cache_path}", flush=True)
    return out


# ==============================================================================
# 1. Dense Full-Domain S4 Fish & S5 Gielis Database Builders (N=40 Cut-Cell)
# ==============================================================================
def build_or_load_dense_s4_fish_db(cache_path, n_workers=24, force_rebuild=False):
    """Build or load comprehensive full-domain S4 Fish full-tensor Stokes DB (N=40)."""
    if (not force_rebuild) and os.path.exists(cache_path):
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tasks = []
    seen = set()
    idx = 0

    # Precompute unit-scaled local base polygons for fast max_box prefiltering
    base_polys = {}
    for asym, _ in FISH_ASYM_LEVELS:
        base_polys[asym] = shape_local_polygon(4, [1.0, 1.0, 0.0, asym, 0, 0, 0, 0, 0], n_pts=64)

    def try_add(w, h, deg, asym, arch_id, box_ceil=0.95):
        nonlocal idx
        w = round(float(w), 4); h = round(float(h), 4); deg = round(float(deg), 3)
        if h > w + 1e-9:
            return
        th = float(np.radians(deg))
        bp = base_polys[asym]
        scaled_poly = np.column_stack([bp[:, 0] * w, bp[:, 1] * h])
        mbox = _fast_rotated_maxbox(scaled_poly, th)
        if mbox > box_ceil + 1e-6:
            return
        key = (w, h, deg, round(asym, 3))
        if key in seen:
            return
        seen.add(key)
        pvec = np.array([w, h, th, asym, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        tasks.append((idx, 4, pvec, arch_id))
        idx += 1

    # Grid definitions covering 0-deg full plane, 3D paper-range, oblique long-axis & 15-35 hard zone
    grid0_dense = sorted(set(list(np.round(np.arange(0.06, 0.941, 0.04), 4)) + [0.04, 0.08, 0.10, 0.12, 0.56, 0.96]))
    sizes_dense = sorted(set(list(np.round(np.arange(0.06, 0.941, 0.04), 4)) + [0.08, 0.10, 0.12, 0.16, 0.20, 0.56]))
    sizes_std   = sorted(set(list(np.round(np.arange(0.06, 0.941, 0.08), 4)) + [0.08, 0.10, 0.12, 0.16, 0.20, 0.28, 0.36, 0.56, 0.94]))

    for a_idx, (asym, tier) in enumerate(FISH_ASYM_LEVELS):
        # 1) Full 0-deg principal-value plane
        g0 = grid0_dense if tier == "dense" else sizes_std + [0.04, 0.96]
        for w in g0:
            for h in g0:
                if h <= w + 1e-9:
                    try_add(w, h, 0.0, asym, a_idx, box_ceil=0.961)

        # 2) Full 3D paper-range [0.06, 0.94]
        sz = sizes_dense if tier == "dense" else sizes_std
        angs = np.arange(0.0, 45.01, 5.0) if tier == "dense" else (0.0, 10.0, 15.0, 20.0, 22.5, 25.0, 30.0, 35.0, 40.0, 45.0)
        for deg in angs:
            for w in sz:
                for h in sz:
                    if h <= w + 1e-9:
                        try_add(w, h, deg, asym, a_idx, box_ceil=0.95)

        # 3) Angle-aware extended oblique long-axis w in [0.96, 1.34]
        if tier == "dense":
            w_ext = np.round(np.arange(0.96, 1.341, 0.02), 4)
            h_ext = [0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.24, 0.28, 0.32, 0.38, 0.44, 0.50, 0.56]
            a_ext = np.arange(0.0, 45.01, 2.5)
        else:
            w_ext = np.round(np.arange(0.96, 1.341, 0.04), 4)
            h_ext = [0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.26, 0.34, 0.44, 0.54]
            a_ext = (0.0, 10.0, 15.0, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0, 40.0, 42.5, 45.0)
        for deg in a_ext:
            for w in w_ext:
                for h in h_ext:
                    if h <= w + 1e-9:
                        try_add(w, h, deg, asym, a_idx, box_ceil=0.95)

        # 4) Hard-zone 15-35 deg fine refinement on [0.80, 0.94]
        for deg in (17.5, 22.5, 27.5, 32.5, 37.5, 42.5):
            for w in (0.76, 0.82, 0.86, 0.90, 0.94):
                for h in (0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.24):
                    try_add(w, h, deg, asym, a_idx, box_ceil=0.95)

    t0 = time.time()
    print(f"  [S4 Fish DB] Solving {len(tasks)} canonical Fish cells at N=40 ({n_workers} workers)...", flush=True)
    solved = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for res in ex.map(_worker_solve_poly_shape_cell, tasks, chunksize=24):
            if res is not None:
                solved.append(res)
    print(f"  [S4 Fish DB] Solved {len(solved)}/{len(tasks)} valid cells in {time.time() - t0:.2f}s", flush=True)
    return _expand_and_save_poly_db(solved, 4, cache_path, "S4 Fish DB")


def build_or_load_dense_s5_gielis_db(cache_path, n_workers=24, force_rebuild=False):
    """Build or load comprehensive full-domain S5 General Gielis Super-Shape Stokes DB (N=40)
    covering all 9 distinct Padhy et al. (2024) morphospace archetypes."""
    if (not force_rebuild) and os.path.exists(cache_path):
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tasks = []
    seen = set()
    idx = 0

    base_polys = {}
    for arch_id, _, _, g6, _ in GIELIS_ARCHETYPES:
        base_polys[arch_id] = shape_local_polygon(5, [1.0, 1.0, 0.0, *g6], n_pts=64)

    def try_add(w, h, deg, arch_id, g6, box_ceil=0.95):
        nonlocal idx
        w = round(float(w), 4); h = round(float(h), 4); deg = round(float(deg), 3)
        if h > w + 1e-9:
            return
        th = float(np.radians(deg))
        bp = base_polys[arch_id]
        scaled_poly = np.column_stack([bp[:, 0] * w, bp[:, 1] * h])
        mbox = _fast_rotated_maxbox(scaled_poly, th)
        if mbox > box_ceil + 1e-6:
            return
        key = (arch_id, w, h, deg)
        if key in seen:
            return
        seen.add(key)
        pvec = np.array([w, h, th, *g6], dtype=float)
        tasks.append((idx, 5, pvec, arch_id))
        idx += 1

    sizes_dense = [0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.24, 0.30, 0.36, 0.42, 0.48, 0.56, 0.64, 0.72, 0.80, 0.86, 0.90, 0.94]
    sizes_std   = [0.06, 0.10, 0.14, 0.18, 0.24, 0.32, 0.42, 0.56, 0.68, 0.78, 0.86, 0.94]

    for arch_id, aname, _, g6, tier in GIELIS_ARCHETYPES:
        # 1) Full 0-deg principal-value plane
        g0 = ([0.04] + sizes_dense + [0.96]) if tier == "dense" else ([0.04] + sizes_std + [0.96])
        for w in g0:
            for h in g0:
                if h <= w + 1e-9:
                    try_add(w, h, 0.0, arch_id, g6, box_ceil=0.961)

        # 2) Full 3D paper-range [0.06, 0.94]
        sz = sizes_dense if tier == "dense" else sizes_std
        angs = (0.0, 5.0, 10.0, 15.0, 20.0, 22.5, 25.0, 30.0, 35.0, 40.0, 45.0) if tier == "dense" \
            else (0.0, 10.0, 15.0, 22.5, 30.0, 35.0, 40.0, 45.0)
        for deg in angs:
            for w in sz:
                for h in sz:
                    if h <= w + 1e-9:
                        try_add(w, h, deg, arch_id, g6, box_ceil=0.95)

        # 3) Angle-aware extended oblique long-axis w in [0.96, 1.34]
        if tier == "dense":
            w_ext = np.round(np.arange(0.96, 1.341, 0.04), 4)
            h_ext = [0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.26, 0.34, 0.44, 0.54]
            a_ext = (0.0, 10.0, 15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0, 37.5, 40.0, 42.5, 45.0)
        else:
            w_ext = np.round(np.arange(0.96, 1.341, 0.06), 4)
            h_ext = [0.06, 0.10, 0.14, 0.18, 0.24, 0.34, 0.46]
            a_ext = (0.0, 15.0, 20.0, 22.5, 25.0, 30.0, 32.5, 35.0, 40.0, 42.5, 45.0)
        for deg in a_ext:
            for w in w_ext:
                for h in h_ext:
                    if h <= w + 1e-9:
                        try_add(w, h, deg, arch_id, g6, box_ceil=0.95)

        # 4) Fine 22.5-deg & 45-deg hard-zone reinforcement for high-anisotropy rotator frontier
        for deg in (20.0, 22.5, 25.0, 27.5, 30.0, 32.5, 35.0, 42.5, 45.0):
            for w in (0.98, 1.02, 1.06, 1.10, 1.14, 1.18, 1.22, 1.26, 1.30):
                for h in (0.08, 0.10, 0.12, 0.14, 0.18, 0.22):
                    try_add(w, h, deg, arch_id, g6, box_ceil=0.95)

    t0 = time.time()
    print(f"  [S5 Gielis DB] Solving {len(tasks)} canonical Gielis cells at N=40 ({n_workers} workers)...", flush=True)
    solved = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for res in ex.map(_worker_solve_poly_shape_cell, tasks, chunksize=24):
            if res is not None:
                solved.append(res)
    print(f"  [S5 Gielis DB] Solved {len(solved)}/{len(tasks)} valid cells in {time.time() - t0:.2f}s", flush=True)
    return _expand_and_save_poly_db(solved, 5, cache_path, "S5 Gielis DB")


def filter_gielis_non_superelliptic(gielis_db):
    """Filter S5 Gielis DB to strictly non-superelliptic archetypes (Diamond, Beveled, Dogbone, m=2 Oval/Spindle)."""
    non_se_ids = [a[0] for a in GIELIS_ARCHETYPES if a[2]]
    keep = np.isin(gielis_db["arch_id"], non_se_ids)
    n = len(gielis_db["Kxx"])
    return {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n else v)
            for k, v in gielis_db.items() if not k.startswith("_")}


# ==============================================================================
# 2. Module F1: 4-Family 0-deg Plane, Extremes & Full 3D SPD Volume/Exclusive Zones
# ==============================================================================
def run_f1_four_family_3d_space(v2_rect, v3_rect, ell_db, fish_db, gielis_db, paper50_path):
    """Compare Paper Rect, S1 Ellipse, S4 Fish, and S5 Gielis (+ Non-SE Gielis) across
    0-deg principal plane, extremal bounds, and full 3D (m, xi, psi) SPD manifold."""
    gielis_nonse = filter_gielis_non_superelliptic(gielis_db)

    # Build consistent constraint regimes for all 4 families
    fams_regI = {
        "Paper_V2_Rect":    v2_rect,
        "Ext_V3_Rect":      v3_rect,
        "S1_Ellipse":       filter_unified_db(ell_db,    h_nom_min_um=4.8, max_box_ceil=0.95),
        "S4_Fish":          filter_unified_db(fish_db,   h_nom_min_um=4.8, max_box_ceil=0.95),
        "S5_Gielis":        filter_unified_db(gielis_db, h_nom_min_um=4.8, max_box_ceil=0.95),
        "S5_Gielis_NonSE":  filter_unified_db(gielis_nonse, h_nom_min_um=4.8, max_box_ceil=0.95),
    }
    fams_regII = {
        "Rect_RegII":       filter_unified_db(v3_rect,   h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
        "Ell_RegII":        filter_unified_db(ell_db,    h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
        "Fish_RegII":       filter_unified_db(fish_db,   h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
        "Gielis_RegII":     filter_unified_db(gielis_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
    }
    fams_regIII = {
        "Ell_RegIII":       filter_unified_db(ell_db,    h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
        "Fish_RegIII":      filter_unified_db(fish_db,   h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
        "Gielis_RegIII":    filter_unified_db(gielis_db, h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
    }
    # Paper-range [0.06, 0.94] 0-deg apparent subsets
    p50_m94_l1, p50_m94_l2 = build_paper50_apparent_arrays(paper50_path, matched_range_only=True)
    ell0_m94  = filter_unified_db(ell_db,    theta_zero_only=True, w_min=0.06, h_min=0.06, w_max=0.94, max_box_ceil=0.95)
    fish0_m94 = filter_unified_db(fish_db,   theta_zero_only=True, w_min=0.06, h_min=0.06, w_max=0.94, max_box_ceil=0.95)
    giel0_m94 = filter_unified_db(gielis_db, theta_zero_only=True, w_min=0.06, h_min=0.06, w_max=0.94, max_box_ceil=0.95)

    def summarize_ext(name, db):
        l1, l2, m, xi, psi = tensor_to_spd_coords(db["Kxx"], db["Kxy"], db["Kyy"])
        m0 = np.abs(m) <= 0.15
        iso = xi <= 0.05
        ap = np.minimum(np.abs(psi), 90.0 - np.abs(psi))
        def smax(lo, hi):
            s = m0 & (ap >= lo) & (ap <= hi)
            return float(np.max(xi[s])) if np.any(s) else 0.0
        return {
            "name": name, "n_entries": int(len(l1)),
            "m_min": float(np.min(m)), "m_max": float(np.max(m)),
            "K_iso_min": float(np.exp(np.min(m[iso]))) if np.any(iso) else None,
            "K_iso_max": float(np.exp(np.max(m[iso]))) if np.any(iso) else None,
            "xi_max_global": float(np.max(xi)),
            "aniso_max_global": float(np.exp(2.0 * np.max(xi))),
            "xi_max_m0": float(np.max(xi[m0])) if np.any(m0) else 0.0,
            "xi_m0_0deg": smax(0.0, 2.5),
            "xi_m0_22p5deg": smax(20.0, 25.0),
            "xi_m0_45deg": smax(42.5, 45.0),
            "porosity_range": [float(np.min(db["porosity"])), float(np.max(db["porosity"]))],
        }

    all_dbs = {}
    all_dbs.update(fams_regI)
    all_dbs.update(fams_regII)
    all_dbs.update(fams_regIII)
    extremes = {k: summarize_ext(k, v) for k, v in all_dbs.items()}

    # --- Full 3D (m, xi, psi) SPD Grid (identical 26x25x10 = 6500 voxels to E1!) ---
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

    d_3d = {}
    d_3d["Paper50_M94_Apparent"], _ = exact_min_spd_to_apparent_0deg(Txx, Txy, Tyy, p50_m94_l1, p50_m94_l2)
    for aname, db0 in [("Ell0_Apparent", ell0_m94), ("Fish0_Apparent", fish0_m94), ("Gielis0_Apparent", giel0_m94)]:
        l1_0, l2_0 = tensor_to_spd_coords(db0["Kxx"], db0["Kxy"], db0["Kyy"])[:2]
        d_3d[aname], _ = exact_min_spd_to_apparent_0deg(Txx, Txy, Tyy, l1_0, l2_0)
    for k, sub in all_dbs.items():
        d_3d[k], _ = exact_min_spd_to_db(Txx, Txy, Tyy, sub, k_query=48)

    def volume_report(tol=0.12):
        masks = {k: (d <= tol) for k, d in d_3d.items()}
        m_low = m_f < -0.5; m_mid = np.abs(m_f) <= 0.5; m_hi = m_f > 0.5
        p_ax = psi_f <= 15.0; p_ob = (psi_f > 15.0) & (psi_f < 30.0); p_dg = psi_f >= 30.0

        per_db = {}
        for k, mk in masks.items():
            per_db[k] = {
                "n_voxels": int(np.sum(mk)),
                "voxel_frac": float(np.mean(mk)),
                "riemann_vol": float(np.sum(w_riem[mk])),
                "m_lo": int(np.sum(mk & m_low)), "m_mid": int(np.sum(mk & m_mid)), "m_hi": int(np.sum(mk & m_hi)),
                "psi_ax": int(np.sum(mk & p_ax)), "psi_ob": int(np.sum(mk & p_ob)), "psi_dg": int(np.sum(mk & p_dg)),
            }

        # Pairwise vs Paper V2 Rect, vs Ext V3 Rect, and vs S1 Ellipse
        pairs = [
            ("S1_Ell_vs_PaperV2",     "S1_Ellipse",      "Paper_V2_Rect"),
            ("S4_Fish_vs_PaperV2",    "S4_Fish",         "Paper_V2_Rect"),
            ("S5_Gielis_vs_PaperV2",  "S5_Gielis",       "Paper_V2_Rect"),
            ("S1_Ell_vs_V3Rect",      "S1_Ellipse",      "Ext_V3_Rect"),
            ("S4_Fish_vs_V3Rect",     "S4_Fish",         "Ext_V3_Rect"),
            ("S5_Gielis_vs_V3Rect",   "S5_Gielis",       "Ext_V3_Rect"),
            ("S5_NonSE_vs_V3Rect",    "S5_Gielis_NonSE", "Ext_V3_Rect"),
            ("S4_Fish_vs_S1_Ell",     "S4_Fish",         "S1_Ellipse"),
            ("S5_Gielis_vs_S1_Ell",   "S5_Gielis",       "S1_Ellipse"),
            ("Fish_RegII_vs_RectII",  "Fish_RegII",      "Rect_RegII"),
            ("Gielis_RegII_vs_RectII","Gielis_RegII",    "Rect_RegII"),
            ("Fish_RegIII_vs_RectII", "Fish_RegIII",     "Rect_RegII"),
            ("Gielis_RegIII_vs_RectII","Gielis_RegIII",  "Rect_RegII"),
        ]
        pairwise = {}
        for pname, ka, kb in pairs:
            ma, mb = masks[ka], masks[kb]
            a_only = ma & (~mb); b_only = mb & (~ma)
            pairwise[pname] = {
                "a": ka, "b": kb,
                "n_a": int(np.sum(ma)), "n_b": int(np.sum(mb)),
                "n_overlap": int(np.sum(ma & mb)),
                "n_a_only": int(np.sum(a_only)), "n_b_only": int(np.sum(b_only)),
                "jaccard_iou": float(np.sum(ma & mb) / max(np.sum(ma | mb), 1)),
                "vol_ratio_a_over_b": float(np.sum(w_riem[ma]) / max(np.sum(w_riem[mb]), 1e-12)),
                "a_only_m_mean": float(np.mean(m_f[a_only])) if np.any(a_only) else None,
                "a_only_xi_mean": float(np.mean(xi_f[a_only])) if np.any(a_only) else None,
                "a_only_psi_mean": float(np.mean(psi_f[a_only])) if np.any(a_only) else None,
            }

        # Unique-exclusive voxels across all 4 Reg-I families (what ONLY family X reaches that NONE of the other 3 reach!)
        m_r, m_e, m_f4, m_g = masks["Ext_V3_Rect"], masks["S1_Ellipse"], masks["S4_Fish"], masks["S5_Gielis"]
        union4 = m_r | m_e | m_f4 | m_g
        unique_4way = {
            "union_4fam_voxels": int(np.sum(union4)),
            "union_4fam_frac": float(np.mean(union4)),
            "union_4fam_riem_vol": float(np.sum(w_riem[union4])),
            "all_4_common": int(np.sum(m_r & m_e & m_f4 & m_g)),
            "only_Rect": int(np.sum(m_r & (~m_e) & (~m_f4) & (~m_g))),
            "only_Ellipse": int(np.sum(m_e & (~m_r) & (~m_f4) & (~m_g))),
            "only_Fish": int(np.sum(m_f4 & (~m_r) & (~m_e) & (~m_g))),
            "only_Gielis": int(np.sum(m_g & (~m_r) & (~m_e) & (~m_f4))),
            "gielis_beyond_rect_union_ell": int(np.sum(m_g & (~(m_r | m_e)))),
            "gielis_nonse_beyond_rect_union_ell": int(np.sum(masks["S5_Gielis_NonSE"] & (~(m_r | m_e)))),
            "fish_beyond_rect_union_ell": int(np.sum(m_f4 & (~(m_r | m_e)))),
        }
        return {"tol_spd": tol, "n_grid_total": int(len(m_f)), "per_db": per_db,
                "pairwise": pairwise, "unique_4way": unique_4way}

    # All-angle guaranteed (m, xi) maps (max_psi d_SPD) for Fig V25(b)
    n_m, n_x, n_p = len(m_grid), len(xi_grid), len(psi_grid)
    mx_all_angle = {
        "m_grid": m_grid.tolist(), "xi_grid": xi_grid.tolist(),
    }
    for k in ("Paper_V2_Rect", "Ext_V3_Rect", "S1_Ellipse", "S4_Fish", "S5_Gielis", "S5_Gielis_NonSE"):
        mx_all_angle[k] = np.max(d_3d[k].reshape(n_m, n_x, n_p), axis=2).tolist()

    # S5 Gielis archetype breakdown (which presets cover the most 3D volume individually!)
    arch_vol = {}
    for aid, aname, is_nse, g6, _ in GIELIS_ARCHETYPES:
        sub_mask = (fams_regI["S5_Gielis"]["arch_id"] == aid)
        n_g = len(fams_regI["S5_Gielis"]["Kxx"])
        sub_db = {k: (v[sub_mask] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n_g else v)
                  for k, v in fams_regI["S5_Gielis"].items() if not k.startswith("_")}
        da, _ = exact_min_spd_to_db(Txx, Txy, Tyy, sub_db, k_query=48)
        mk = da <= 0.12
        arch_vol[aname] = {
            "arch_id": aid, "is_non_se": is_nse, "n_entries": int(len(sub_db["Kxx"])),
            "n_voxels": int(np.sum(mk)), "voxel_frac": float(np.mean(mk)),
            "riemann_vol": float(np.sum(w_riem[mk])),
        }

    return {
        "extremes": extremes,
        "volume_3d_tol012": volume_report(0.12),
        "volume_3d_tol008": volume_report(0.08),
        "volume_3d_tol015": volume_report(0.15),
        "mx_all_angle": mx_all_angle,
        "gielis_archetype_volumes": arch_vol,
    }


# ==============================================================================
# 3. Module F2: Multi-m Envelopes, 4-Family 2D Winner Map & 60-deg Demand Line
# ==============================================================================
def run_f2_directional_and_winner_map(v2_rect, v3_rect, ell_db, fish_db, gielis_db, paper50_path):
    """Directional envelopes across m0, 4-family 2D winner-territory map, and 60-deg rotator line."""
    psi_45 = np.linspace(0.0, 45.0, 19)
    gielis_nonse = filter_gielis_non_superelliptic(gielis_db)

    dbs = {
        "Paper_V2_Rect":    v2_rect,
        "Ext_V3_Rect":      v3_rect,
        "S1_Ellipse":       filter_unified_db(ell_db,    h_nom_min_um=4.8, max_box_ceil=0.95),
        "S4_Fish":          filter_unified_db(fish_db,   h_nom_min_um=4.8, max_box_ceil=0.95),
        "S5_Gielis":        filter_unified_db(gielis_db, h_nom_min_um=4.8, max_box_ceil=0.95),
        "S5_Gielis_NonSE":  filter_unified_db(gielis_nonse, h_nom_min_um=4.8, max_box_ceil=0.95),
        "Rect_RegII":       filter_unified_db(v3_rect,   h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
        "Ell_RegII":        filter_unified_db(ell_db,    h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
        "Fish_RegII":       filter_unified_db(fish_db,   h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
        "Gielis_RegII":     filter_unified_db(gielis_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
        "Ell_RegIII":       filter_unified_db(ell_db,    h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
        "Fish_RegIII":      filter_unified_db(fish_db,   h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
        "Gielis_RegIII":    filter_unified_db(gielis_db, h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95),
    }

    p50_m94_l1, p50_m94_l2 = build_paper50_apparent_arrays(paper50_path, matched_range_only=True)
    hi = np.maximum(p50_m94_l1, p50_m94_l2); lo = np.minimum(p50_m94_l1, p50_m94_l2)
    m_p = 0.5 * np.log(hi * lo); xi_p = 0.5 * np.log(hi / lo)
    paper_app_m0 = float(np.max(xi_p[np.abs(m_p) <= 0.15]))

    env_m0 = {"psi_deg": psi_45.tolist(), "Paper50_M94_Apparent_const": paper_app_m0}
    for k, sub in dbs.items():
        env_m0[k] = compute_directional_envelope_at_m(sub, 0.0, 0.15, psi_45)

    # Multi-m envelopes for the 4 Reg-I families at m0 in {-1.0, 0.0, +1.0}
    multi_m = {}
    for m0 in (-1.0, -0.5, 0.0, 0.5, 1.0):
        mk = f"m_{m0:+.1f}"
        multi_m[mk] = {
            k: compute_directional_envelope_at_m(dbs[k], m0, 0.18, psi_45)
            for k in ("Ext_V3_Rect", "S1_Ellipse", "S4_Fish", "S5_Gielis")
        }

    # Exact 60-deg Rotator Target Line xi* = ln(3.61100664)
    psi_rot = np.linspace(0.0, 45.0, 37)
    Rxx, Rxy, Ryy = spd_coords_to_tensor(np.zeros_like(psi_rot), np.full_like(psi_rot, XI_STAR_ROT60), psi_rot)
    rot_line = {"psi_deg": psi_rot.tolist(), "xi_star": XI_STAR_ROT60, "curves": {}}
    for k, sub in dbs.items():
        dl, _ = exact_min_spd_to_db(Rxx, Rxy, Ryy, sub, k_query=64)
        iw = int(np.argmax(dl))
        rot_line["curves"][k] = {
            "d_spd": dl.tolist(),
            "mean_d": float(np.mean(dl)),
            "max_d": float(np.max(dl)),
            "worst_psi_deg": float(psi_rot[iw]),
            "d_0deg": float(dl[0]),
            "d_22p5deg": float(dl[18]),
            "d_45deg": float(dl[-1]),
        }

    # 2D (xi, psi) 4-Family Winner-Territory Map & Pairwise Delta_D at m = 0
    xi_2d = np.linspace(0.0, 2.2, 23)
    psi_2d = np.linspace(0.0, 45.0, 19)
    XG2, PG2 = np.meshgrid(xi_2d, psi_2d, indexing="ij")
    Txx2, Txy2, Tyy2 = spd_coords_to_tensor(np.zeros(XG2.size), XG2.ravel(), PG2.ravel())

    def build_winner_map(key_list):
        D_stack = []
        for k in key_list:
            dk, _ = exact_min_spd_to_db(Txx2, Txy2, Tyy2, dbs[k], k_query=64)
            D_stack.append(dk.reshape(XG2.shape))
        D_arr = np.stack(D_stack, axis=0)  # (4, n_xi, n_psi)
        order = np.argsort(D_arr, axis=0)
        best_i = order[0]
        d_best = np.take_along_axis(D_arr, order[0:1], axis=0)[0]
        d_2nd  = np.take_along_axis(D_arr, order[1:2], axis=0)[0]
        margin = d_2nd - d_best
        # winner_code: 0=Tie (margin <= 0.005), 1..4 = unique winner (1=Rect, 2=Ell, 3=Fish, 4=Gielis)
        wcode = np.where(margin > 0.005, best_i + 1, 0)
        nt = XG2 >= 0.3  # nontrivial anisotropic zone
        shares = {
            "Tie": float(np.mean(wcode[nt] == 0)),
        }
        for ci, k in enumerate(key_list, start=1):
            shares[k] = float(np.mean(wcode[nt] == ci))
        # Also pairwise vs Rect (index 0)
        vs_rect = {}
        for ci in range(1, len(key_list)):
            dd = D_arr[0] - D_arr[ci]
            vs_rect[key_list[ci]] = {
                "mean_delta_D_xi_ge_0p3": float(np.mean(dd[nt])),
                "frac_better_than_rect": float(np.mean(dd[nt] > 0.005)),
                "frac_worse_than_rect": float(np.mean(dd[nt] < -0.005)),
                "max_gain_over_rect": float(np.max(dd)),
                "max_loss_vs_rect": float(np.max(-dd)),
            }
        return {
            "families": key_list,
            "winner_code": wcode.tolist(),
            "margin": np.round(margin, 4).tolist(),
            "win_shares_xi_ge_0p3": shares,
            "pairwise_vs_rect": vs_rect,
        }

    winner_maps = {
        "xi_grid": xi_2d.tolist(),
        "psi_grid": psi_2d.tolist(),
        "RegI":   build_winner_map(["Ext_V3_Rect", "S1_Ellipse", "S4_Fish", "S5_Gielis"]),
        "RegII":  build_winner_map(["Rect_RegII",  "Ell_RegII",  "Fish_RegII", "Gielis_RegII"]),
        "RegIII": build_winner_map(["Rect_RegII",  "Ell_RegIII", "Fish_RegIII", "Gielis_RegIII"]),
    }

    return {
        "env_m0": env_m0,
        "multi_m": multi_m,
        "rotator_60_line": rot_line,
        "winner_maps": winner_maps,
    }


# ==============================================================================
# 4. Module F3: N=64 Fixed-Lattice Rotation Coupling Audit (4-Family Quartets)
# ==============================================================================
def _worker_coupling_any_n64(args):
    idx, shape_id, pvec = args
    r = solve_periodic_tomas_stokes(shape_id, pvec, N=64, use_pardiso=False)
    return (idx, r["Kxx"], r["Kxy"], r["Kyy"], r["rel_res"])


def run_f3_rotation_coupling_quartet(ell_db, fish_db, gielis_db, n_workers=24):
    """Compare 0-deg tensor-matched (Rect, S1 Ellipse, S4 Fish, S5 Gielis) rotated 0->45 deg at N=64."""
    ell_0  = filter_unified_db(ell_db,    theta_zero_only=True, max_box_ceil=0.95)
    fish_0 = filter_unified_db(fish_db,   theta_zero_only=True, max_box_ceil=0.95)
    giel_0 = filter_unified_db(gielis_db, theta_zero_only=True, max_box_ceil=0.95)
    # Also strictly non-superelliptic Gielis (Dogbone / Oval) for genuine shape contrast
    giel_nse_0 = filter_unified_db(filter_gielis_non_superelliptic(gielis_db), theta_zero_only=True, max_box_ceil=0.95)

    def match_0deg(db0, kxx0, kyy0):
        d = spd_distance_2x2(db0["Kxx"], db0["Kxy"], db0["Kyy"], kxx0, 0.0, kyy0)
        bi = int(np.argmin(d))
        return db0["params"][bi].copy(), float(d[bi])

    anchors = [
        ("cloak_k1", 0.70, 0.40),
        ("rot_bar",  0.84, 0.16),
    ]
    angles = [0.0, 5.0, 10.0, 15.0, 20.0, 22.5, 25.0, 30.0, 35.0, 40.0, 45.0]
    cases = []
    for aname, wr, hr in anchors:
        pr = np.array([wr, hr, 0.0, 0, 0, 0, 0, 0, 0], dtype=float)
        rr = solve_periodic_tomas_stokes(0, pr, N=40, use_pardiso=False)
        pe, de = match_0deg(ell_0,      rr["Kxx"], rr["Kyy"])
        pf, df = match_0deg(fish_0,     rr["Kxx"], rr["Kyy"])
        pg, dg = match_0deg(giel_0,     rr["Kxx"], rr["Kyy"])
        pn, dn = match_0deg(giel_nse_0, rr["Kxx"], rr["Kyy"])
        cases.extend([
            (f"{aname}_Rect",         0, pr, 0.0),
            (f"{aname}_S1_Ellipse",   1, pe, de),
            (f"{aname}_S4_Fish",      4, pf, df),
            (f"{aname}_S5_Gielis",    5, pg, dg),
            (f"{aname}_S5_NonSE",     5, pn, dn),
        ])

    tasks, meta = [], []
    idx = 0
    for cname, sid, pv0, d0 in cases:
        for deg in angles:
            pv = pv0.copy()
            pv[2] = float(np.radians(deg))
            tasks.append((idx, sid, pv))
            meta.append((cname, sid, pv0, deg, d0))
            idx += 1

    raw = {}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for r_i, kxx, kxy, kyy, rres in ex.map(_worker_coupling_any_n64, tasks, chunksize=4):
            raw[r_i] = (kxx, kxy, kyy, rres)

    out = {"N_sweep": 64, "angles_deg": angles, "cases": {}}
    for cname, sid, pv0, d0 in cases:
        i0 = next(i for i, m in enumerate(meta) if m[0] == cname and m[3] == 0.0)
        kx0, _, ky0, _ = raw[i0]
        aniso0 = max(kx0, ky0) / max(min(kx0, ky0), 1e-12)
        recs = []
        for i, m in enumerate(meta):
            if m[0] != cname:
                continue
            deg = m[3]; th = np.radians(deg)
            kxx_t, kxy_t, kyy_t, rres = raw[i]
            c, s = np.cos(th), np.sin(th)
            kxx_i = kx0 * c * c + ky0 * s * s
            kyy_i = kx0 * s * s + ky0 * c * c
            kxy_i = (kx0 - ky0) * c * s
            l1_t, l2_t, m_t, xi_t, psi_t = tensor_to_spd_coords(kxx_t, kxy_t, kyy_t)
            fast_exp = deg if kx0 >= ky0 else (deg + 90.0 if deg <= 0 else deg - 90.0)
            diff = float(psi_t) - fast_exp
            while diff > 90.0: diff -= 180.0
            while diff < -90.0: diff += 180.0
            d_spd = float(spd_distance_2x2(kxx_t, kxy_t, kyy_t, kxx_i, kxy_i, kyy_i))
            recs.append({
                "theta_deg": float(deg),
                "aniso_true": float(l1_t / l2_t),
                "aniso_retention": float((l1_t / l2_t) / aniso0),
                "angle_bias_deg": float(diff),
                "d_spd_coupling": d_spd,
                "rel_res": float(rres),
            })
        out["cases"][cname] = {
            "shape_id": int(sid), "params_0deg": [round(float(x), 4) for x in pv0],
            "d0_match": float(d0), "aniso_0deg": float(aniso0),
            "d_spd_at_45deg": float(recs[-1]["d_spd_coupling"]),
            "aniso_retention_45deg": float(recs[-1]["aniso_retention"]),
            "max_abs_angle_bias_deg": float(max(abs(r["angle_bias_deg"]) for r in recs)),
            "sweep": recs,
        }
    return out


# ==============================================================================
# 5. Module F4: All 6 Original-Paper Devices Realizability & Clearance Audit
# ==============================================================================
def run_f4_six_devices_four_family(v2_rect, v3_rect, ell_db, fish_db, gielis_db, prev_ell_json):
    """Evaluate S4 Fish and S5 Gielis (+ Non-SE Gielis) on all 6 original-paper devices
    (Paper, MinDist, Linear fields) and merge cleanly with previously audited Paper50/V2/V3/S1!"""
    XC, YC = unit_centroids_mm()
    gielis_nonse = filter_gielis_non_superelliptic(gielis_db)

    new_dbs = [
        ("S4_Fish_RegI",      filter_unified_db(fish_db,      h_nom_min_um=4.8, max_box_ceil=0.95), 0.0),
        ("S5_Gielis_RegI",    filter_unified_db(gielis_db,    h_nom_min_um=4.8, max_box_ceil=0.95), 0.0),
        ("S5_NonSE_RegI",     filter_unified_db(gielis_nonse, h_nom_min_um=4.8, max_box_ceil=0.95), 0.0),
        ("S4_Fish_RegII_8um", filter_unified_db(fish_db,      h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95), 8.0),
        ("S5_Gielis_RegII_8um", filter_unified_db(gielis_db,  h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95), 8.0),
        ("S4_Fish_RegIII_8um",  filter_unified_db(fish_db,    h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95), 8.0),
        ("S5_Gielis_RegIII_8um",filter_unified_db(gielis_db,  h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95), 8.0),
    ]

    e4_prev = prev_ell_json["e4_six_devices"]
    out = {"paper_fields": {}, "mindist_fields": {}, "linear_fields": {}}

    for dk in ALL_SIX_DEVICES:
        _, sh, _ = device_region_masks(XC, YC, dk)

        # 1) Paper fields
        Kxx_p, Kxy_p, Kyy_p = permeability_tensor_field(XC, YC, dk, mode="inferred_exponential")
        rec_p = dict(e4_prev["paper_fields"][dk])
        for name, sub, gmin in new_dbs:
            met, _ = _eval_unified_db_on_device(dk, Kxx_p, Kxy_p, Kyy_p, sh, sub, enforce_gmin_um=gmin)
            rec_p[name] = met
        out["paper_fields"][dk] = rec_p

        # 2) MinDist fields
        Kxx_m, Kxy_m, Kyy_m = minimum_distortion_tensor_field(XC, YC, dk)
        rec_m = dict(e4_prev["mindist_fields"][dk])
        for name, sub, gmin in new_dbs:
            met, _ = _eval_unified_db_on_device(dk, Kxx_m, Kxy_m, Kyy_m, sh, sub, enforce_gmin_um=gmin)
            rec_m[name] = met
        out["mindist_fields"][dk] = rec_m

        # 3) Linear fields
        if dk in ("circ_cloak", "circ_conc", "comp_cloak", "comp_conc"):
            Kxx_l, Kxy_l, Kyy_l = permeability_tensor_field(XC, YC, dk, mode="paper_equations_corrected")
            rec_l = dict(e4_prev["linear_fields"][dk])
            for name, sub, gmin in new_dbs:
                met, _ = _eval_unified_db_on_device(dk, Kxx_l, Kxy_l, Kyy_l, sh, sub, enforce_gmin_um=gmin)
                rec_l[name] = met
            out["linear_fields"][dk] = rec_l

    return out


# ==============================================================================
# 6. Module F5: N=40 -> N=100 -> N=150 PARDISO Confirmation (S4 Fish & S5 Gielis)
# ==============================================================================
def run_f5_mesh_convergence_s4_s5(fish_db, gielis_db, prev_ell_json):
    """Confirm S4 Fish and S5 Gielis 0-deg, 22.5-deg, and 45-deg champions at N=40, 100, 150."""
    k0_by_N = {int(k[1:]): float(v) for k, v in prev_ell_json["e5_mesh_convergence"]["k0_by_N"].items()}

    fish_rI   = filter_unified_db(fish_db,   h_nom_min_um=4.8, max_box_ceil=0.95)
    giel_rI   = filter_unified_db(gielis_db, h_nom_min_um=4.8, max_box_ceil=0.95)
    fish_rII  = filter_unified_db(fish_db,   h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
    giel_rII  = filter_unified_db(gielis_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
    giel_rIII = filter_unified_db(gielis_db, h_eff_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)

    def max_xi_at_psi(db, target_psi):
        _, _, m, xi, psi = tensor_to_spd_coords(db["Kxx"], db["Kxy"], db["Kyy"])
        ap = np.minimum(np.abs(psi), 90.0 - np.abs(psi))
        idxs = np.where((np.abs(m) <= 0.15) & (np.abs(ap - target_psi) <= 2.5))[0]
        bi = int(idxs[np.argmax(xi[idxs])])
        return int(db["shape_id"][bi]), db["params"][bi].copy(), float(db["h_nom_um"][bi]), float(db["h_eff_um"][bi]), float(db["g_per_um"][bi])

    def best_rot22(db):
        Txx, Txy, Tyy = spd_coords_to_tensor(0.0, XI_STAR_ROT60, 22.5)
        d = spd_distance_2x2(db["Kxx"], db["Kxy"], db["Kyy"], Txx, Txy, Tyy)
        bi = int(np.argmin(d))
        return int(db["shape_id"][bi]), db["params"][bi].copy(), float(db["h_nom_um"][bi]), float(db["h_eff_um"][bi]), float(db["g_per_um"][bi])

    checks = [
        ("maxxi_0deg_S4_Fish",     *max_xi_at_psi(fish_rI, 0.0)),
        ("maxxi_0deg_S5_Gielis",   *max_xi_at_psi(giel_rI, 0.0)),
        ("maxxi_45deg_S4_Fish",    *max_xi_at_psi(fish_rI, 45.0)),
        ("maxxi_45deg_S5_Gielis",  *max_xi_at_psi(giel_rI, 45.0)),
        ("rot22p5_S4_Fish_RegI",   *best_rot22(fish_rI)),
        ("rot22p5_S4_Fish_RegII",  *best_rot22(fish_rII)),
        ("rot22p5_S5_Gielis_RegI", *best_rot22(giel_rI)),
        ("rot22p5_S5_Gielis_RegII",*best_rot22(giel_rII)),
        ("rot22p5_S5_Gielis_RegIII",*best_rot22(giel_rIII)),
    ]

    T22_xx, T22_xy, T22_yy = spd_coords_to_tensor(0.0, XI_STAR_ROT60, 22.5)
    recs = []
    for label, sid, pv, hn, he, gp in checks:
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
        d40 = float(spd_distance_2x2(by_N["N40"]["Kxx"], by_N["N40"]["Kxy"], by_N["N40"]["Kyy"],
                                     by_N["N150"]["Kxx"], by_N["N150"]["Kxy"], by_N["N150"]["Kyy"]))
        d100 = float(spd_distance_2x2(by_N["N100"]["Kxx"], by_N["N100"]["Kxy"], by_N["N100"]["Kyy"],
                                      by_N["N150"]["Kxx"], by_N["N150"]["Kxy"], by_N["N150"]["Kyy"]))
        recs.append({
            "label": label, "shape_id": sid, "params": [round(float(x), 4) for x in pv],
            "h_nom_um": hn, "h_eff_um": he, "g_per_um": gp,
            "by_N": by_N, "d_spd_N40_to_N150": d40, "d_spd_N100_to_N150": d100,
        })
    return {
        "k0_by_N": prev_ell_json["e5_mesh_convergence"]["k0_by_N"],
        "rect_and_ell_records": prev_ell_json["e5_mesh_convergence"]["records"],
        "fish_and_gielis_records": recs,
    }


# ==============================================================================
# 7. Module F6: Full Pore-Scale 1000x1000 (M20) 2-Basis Stokes EM (S4 Fish & S5 Gielis)
# ==============================================================================
def run_f6_pore_scale_em_s4_s5(fish_db, gielis_db, prev_ell_json, M_cell=20):
    """Run exact M20 (1000x1000) 2-basis continuous omnidirectional Stokes EM for S4 Fish & S5 Gielis
    across circ_cloak, circ_conc, circ_rot (Paper & Log 8 um), and comp_cloak, merging directly
    with the identical-background V2/V3 Rect & S1 Ellipse M20 results from ellipse_reachability_results.json."""
    XC, YC = unit_centroids_mm()
    fish_rI  = filter_unified_db(fish_db,   h_nom_min_um=4.8, max_box_ceil=0.95)
    giel_rI  = filter_unified_db(gielis_db, h_nom_min_um=4.8, max_box_ceil=0.95)
    fish_rII = filter_unified_db(fish_db,   h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)
    giel_rII = filter_unified_db(gielis_db, h_nom_min_um=8.0, g_per_min_um=8.0, max_box_ceil=0.95)

    # Solve standard 0.56x0.56 background reference
    print(f"  [F6 EM] Solving M={M_cell} ({N_UNITS*M_cell}x{N_UNITS*M_cell}) reference square background...", flush=True)
    bg_sq_sid = np.zeros((N_UNITS, N_UNITS), dtype=np.int32)
    bg_sq_prm = np.zeros((N_UNITS, N_UNITS, 9), dtype=float)
    bg_sq_prm[:, :, 0] = BG_PILLAR_W; bg_sq_prm[:, :, 1] = BG_PILLAR_W
    dx_bg, sp_bg, su_bg, sv_bg = build_assembled_tomas_sdf(bg_sq_sid, bg_sq_prm, M_cell=M_cell)
    bg_sq_res = solve_stokes_mac_two_basis(dx_bg, sp_bg, su_bg, sv_bg)

    benchmarks = [
        ("circ_cloak_paper_FishRegI",    "circ_cloak", "paper",   "S4_Fish_RegI",   fish_rI,  0.0),
        ("circ_cloak_paper_GielisRegI",  "circ_cloak", "paper",   "S5_Gielis_RegI", giel_rI,  0.0),

        ("circ_conc_paper_FishRegI",     "circ_conc",  "paper",   "S4_Fish_RegI",   fish_rI,  0.0),
        ("circ_conc_paper_GielisRegI",   "circ_conc",  "paper",   "S5_Gielis_RegI", giel_rI,  0.0),

        ("circ_rot_paper_FishRegI",      "circ_rot",   "paper",   "S4_Fish_RegI",   fish_rI,  0.0),
        ("circ_rot_paper_GielisRegI",    "circ_rot",   "paper",   "S5_Gielis_RegI", giel_rI,  0.0),
        ("circ_rot_log_FishRegII",       "circ_rot",   "mindist", "S4_Fish_RegII",  fish_rII, 8.0),
        ("circ_rot_log_GielisRegII",     "circ_rot",   "mindist", "S5_Gielis_RegII",giel_rII, 8.0),

        ("comp_cloak_paper_FishRegII",   "comp_cloak", "paper",   "S4_Fish_RegII",  fish_rII, 8.0),
        ("comp_cloak_paper_GielisRegII", "comp_cloak", "paper",   "S5_Gielis_RegII",giel_rII, 8.0),
    ]

    results = dict(prev_ell_json["e6_pore_scale_em"]["benchmarks"])
    patch_geoms = dict(prev_ell_json["e6_pore_scale_em"]["patch_geoms"])

    for bid, dk, fmode, dlab, db_obj, gmin in benchmarks:
        t0 = time.time()
        if fmode == "paper":
            Kxx_t, Kxy_t, Kyy_t = permeability_tensor_field(XC, YC, dk, mode="inferred_exponential")
        else:
            Kxx_t, Kxy_t, Kyy_t = minimum_distortion_tensor_field(XC, YC, dk)
        des = design_tomas_clearance_safe(dk, lambda _X, _Y: (Kxx_t, Kxy_t, Kyy_t), db_obj, enforce_gmin_um=gmin)
        clr = check_tomas_device_clearance_um(des)
        dx, sdf_p, sdf_u, sdf_v = build_assembled_tomas_sdf(des["unit_shape_id"], des["unit_params"], M_cell=M_cell)
        res = solve_stokes_mac_two_basis(dx, sdf_p, sdf_u, sdf_v)
        ev = evaluate_continuous_omnidirectional(res, bg_sq_res, dk)
        core_m, _, _ = device_region_masks(XC, YC, dk)
        vmx = np.hypot(res["ux_x"][core_m], res["uy_x"][core_m])
        vmy = np.hypot(res["ux_y"][core_m], res["uy_y"][core_m])
        ev["core_vel_cv"] = 0.5 * (float(np.std(vmx) / max(np.mean(vmx), 1e-30)) +
                                   float(np.std(vmy) / max(np.mean(vmy), 1e-30)))
        ev["L_comb"] = float(np.hypot(ev["E_worst"], ev["J_core_spectral"]))
        ev["avg_spd"] = des["avg_spd"]
        ev["max_spd"] = des["max_spd"]
        ev["min_clearance_um"] = clr["min_clearance_um"]
        ev["n_overlaps"] = clr["n_overlaps"]
        ev["h_eff_min_um"] = des["h_eff_min_um"]
        ev["rel_res"] = float(res["rel_res"])
        ev["solve_time_s"] = float(time.time() - t0)
        ev["device_key"] = dk
        ev["field_mode"] = fmode
        ev["db_label"] = dlab
        results[bid] = ev
        print(
            f"  [F6 EM] {bid:30s}: E={ev['E_worst']:.4f}, J={ev['J_core_spectral']:.4f}, "
            f"L={ev['L_comb']:.4f}, gain={ev['polar_iso_gain']:.4f}, rot={ev['polar_rot_deg']:+.2f} deg, "
            f"CV={ev['core_vel_cv']:.3f}, g={ev['min_clearance_um']:.1f} um, res={ev['rel_res']:.1e} ({ev['solve_time_s']:.1f}s)",
            flush=True,
        )
        if bid in ("circ_rot_paper_FishRegI", "circ_rot_paper_GielisRegI"):
            i0, i1, j0, j1 = 28, 40, 28, 40
            patch_geoms[bid] = {
                "i0": i0, "i1": i1, "j0": j0, "j1": j1,
                "shape_id": des["unit_shape_id"][i0:i1, j0:j1].tolist(),
                "params": np.round(des["unit_params"][i0:i1, j0:j1, :], 4).tolist(),
                "shell": des["shell_mask"][i0:i1, j0:j1].tolist(),
            }

    return {"M_cell": M_cell, "bg_square_rel_res": float(bg_sq_res["rel_res"]),
            "benchmarks": results, "patch_geoms": patch_geoms}
