"""Parametric 40 mm x 40 mm (10x scaled) Industrial CAD Export Pipeline & QA Gate
for Complex-Shaped Hydrodynamic Metamaterials.

Directly reuses the repository's verified microscale geometry constructors
(S0 Rectangle, S1 Ellipse, S2 Capsule, S3 Superellipse, S4 Fish, S5 Gielis-9D)
and the paper's SHA-256 locked designs. The original V6 co-design reconstruction
is an explicit control. No tensor rematching or optimization is used for paper layouts.

Outputs per device under `--output-dir` (default: `output/CAD_Package_40mm_paper_common_free/`):
  1. `DXF/<stem>.dxf`
       AutoCAD R2010 vector photomask / CAD (`$INSUNITS = 4`, mm) with 5 color-coded
       semantic layers, native CIRCLE / ELLIPSE / arc-bulge capsule LWPOLYLINE,
       and chord-error-bounded (`<= 0.5 um`) closed LWPOLYLINEs for S3/S4/S5.
  2. `STEP/<stem>_pillars_only_compound.step`
     `STEP/<stem>_plugin_insert_with_base.step`
       ISO 10303-21 AP214 3D B-Rep models (unit: mm) generated via Gmsh's built-in
       OpenCASCADE kernel using analytical ellipses/arcs and smooth axis/cusp-split
       cubic B-splines (zero slow 3D boolean union loops).
  3. `STL/<stem>_plugin_insert_with_base.stl`
       True single-shell watertight 2-manifold (`euler_number == 2`, `bodies == 1`)
       Binary STL (unit: mm, chord error `<= 1.0 um`) constructed analytically via
       cell-by-cell 2D constrained ear-clipping triangulation.
  4. `previews/<stem>_40mm_blueprint.{png,pdf}`
       High-resolution engineering verification blueprints with millimeter scales,
       microstructure detail, +X inflow arrow, and top-left 45-deg
       foolproof chamfer callout.
  5. `QA_Verification_Report.{md,json}`
       Independent geometry, manufacturability, chirality, and file-integrity QA gate.
  6. `README_40mm实验样件CAD与水力参数说明.md`
       One-page partner assembly & hydraulic operating window guide auto-computed
       from the repository's verified normalized permeability `K0_norm`.
  7. replay.json and delivery_manifest.json for layout identity and file integrity.
  8. Distribution ZIPs next to the package, only after all formats pass.

Usage:
    python scripts/export_partner_cad_package.py
    python scripts/export_partner_cad_package.py --all-devices --source both --boundary both --jobs 4
    python scripts/export_partner_cad_package.py --replay output/RUN/replay.json
    python scripts/export_partner_cad_package.py --scale-mm 40.0 --pillar-height-mm 1.6 \\
        --base-thickness-mm 2.0 --base-margin-mm 2.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verification.cad_provenance import (
    EXPORTER, capture_provenance, check_provenance, source_snapshot, verify_v6_data,
)

# Every spawned worker takes its own snapshot before loading the CAD stack.
IMPORT_SOURCES = source_snapshot()

import ezdxf
import gmsh
import mapbox_earcut as earcut
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, Patch, Polygon as MplPolygon, Rectangle
import numpy as np
from PIL import Image
from scipy.interpolate import make_interp_spline
from shapely.geometry import Polygon as ShpPolygon
import trimesh
import shapely

from reproduction.geometry import (
    BG_PILLAR_N,
    CIRC_R1,
    CIRC_R2,
    DOMAIN_SIZE_MM,
    N_UNITS,
    UNIT_SIZE_MM,
    device_region_masks,
    get_device_boundaries,
    unit_centroids_mm,
)
from reproduction.homogenization import build_or_load_database, design_device_units
from verification.study_lattice_mfdco import REV, archived_workflow
from verification.study_v4 import K0_DB_REF_N40_DIMLESS
from verification.neighbor_fields import geometry_id
from verification.cad_layout import (
    ROBUST_HEIGHT_MM, ROBUST_SIDE_MM, load_paper_layout, load_robust_layout, reference_dimensions,
)
from verification.cad_manufacturing import audit_manufacturing
from verification.cad_readback import (
    FLOOR_TOLERANCE_UM, array_layer, audit_dxf, audit_stl, profile_thickness_um,
)
from verification.cad_delivery import package_delivery, zip_paths
from verification.cad_partner import (
    blueprint_performance, compute_hydraulic_table, readback_text, readback_value,
    review_status, write_partner_readme,
)
from verification.cad_replay import apply_replay, write_replay
from verification.cad_step import normalize_step_schema
from verification.paper_design import INSPECT_POLICIES


# ==============================================================================
# Device Registry & Visual Constants
# ==============================================================================
@dataclass(frozen=True)
class DeviceSpec:
    stem: str
    device_key: str
    mode: str  # paper_locked, ours_codesign (V6) or paper_baseline_rect
    title_zh: str
    title_en: str
    role_zh: str
    strict_8um_required: bool
    zoom_box_4mm: tuple[float, float, float, float]
    boundary: str = ""


DEFAULT_CORE_DEVICES: tuple[DeviceSpec, ...] = (
    DeviceSpec(
        stem="01_Circular_Rotator60_Ours_Supershape",
        device_key="circ_rot",
        mode="ours_codesign",
        title_zh="60° 圆形旋转器（本文严格 ≥0.1a 超形状 MF-DCO 实验组）",
        title_en="Circular 60° Rotator — Ours Strict ≥0.1a Supershape MF-DCO",
        role_zh="旗舰实验 A 实验组（+X 来流下核心区偏转 +60°）",
        strict_8um_required=True,
        zoom_box_4mm=(0.32, 1.12, 0.32, 1.12),
    ),
    DeviceSpec(
        stem="02_Circular_Rotator60_Baseline_Rect",
        device_key="circ_rot",
        mode="paper_baseline_rect",
        title_zh="60° 圆形旋转器（原文 Zhu et al., 2026 旋转矩形对照组）",
        title_en="Circular 60° Rotator — Baseline Rotated Rectangle (Zhu et al., 2026)",
        role_zh="旗舰实验 A 同槽 A/B 对照组",
        strict_8um_required=False,
        zoom_box_4mm=(0.32, 1.12, 0.32, 1.12),
    ),
    DeviceSpec(
        stem="03_Complex_3Lobe_Cloak_Ours",
        device_key="comp_cloak",
        mode="ours_codesign",
        title_zh="三叶异形全向隐身斗篷（本文严格 ≥0.1a 超形状 MF-DCO）",
        title_en="Complex 3-Lobe Omnidirectional Cloak — Ours Supershape MF-DCO",
        role_zh="旗舰实验 B 候选 1（支持 0° / 90° 正交来流全向隐身测试）",
        strict_8um_required=True,
        zoom_box_4mm=(0.32, 1.12, 0.16, 0.96),
    ),
    DeviceSpec(
        stem="04_Complex_3Lobe_Rotator22p5_Ours",
        device_key="comp_rot",
        mode="ours_codesign",
        title_zh="三叶异形 22.5° 旋转器（本文严格 ≥0.1a 超形状 MF-DCO）",
        title_en="Complex 3-Lobe 22.5° Rotator — Ours Supershape MF-DCO",
        role_zh="旗舰实验 B 候选 2（异形边界 +22.5° 旋转偏转）",
        strict_8um_required=True,
        zoom_box_4mm=(0.32, 1.12, 0.16, 0.96),
    ),
)

EXTRA_DEVICES: tuple[DeviceSpec, ...] = (
    DeviceSpec(
        stem="05_Circular_Cloak_Ours_Supershape",
        device_key="circ_cloak",
        mode="ours_codesign",
        title_zh="圆形隐身斗篷（本文严格 ≥0.1a 超形状 MF-DCO）",
        title_en="Circular Cloak — Ours Strict ≥0.1a Supershape MF-DCO",
        role_zh="补充全套器件（圆形斗篷）",
        strict_8um_required=True,
        zoom_box_4mm=(0.32, 1.12, 0.32, 1.12),
    ),
    DeviceSpec(
        stem="06_Circular_Concentrator_Ours_Supershape",
        device_key="circ_conc",
        mode="ours_codesign",
        title_zh="圆形聚流器（本文严格 ≥0.1a 超形状 MF-DCO）",
        title_en="Circular Concentrator — Ours Strict ≥0.1a Supershape MF-DCO",
        role_zh="补充全套器件（圆形聚流器）",
        strict_8um_required=True,
        zoom_box_4mm=(0.32, 1.12, 0.32, 1.12),
    ),
    DeviceSpec(
        stem="07_Complex_3Lobe_Concentrator_Ours",
        device_key="comp_conc",
        mode="ours_codesign",
        title_zh="三叶异形聚流器（本文严格 ≥0.1a 超形状 MF-DCO）",
        title_en="Complex 3-Lobe Concentrator — Ours Supershape MF-DCO",
        role_zh="补充全套器件（三叶异形聚流器）",
        strict_8um_required=True,
        zoom_box_4mm=(0.32, 1.12, 0.16, 0.96),
    ),
)

# Colorblind-safe palette matching paper/build_device_gallery.py (FigS1/S2/S3)
DEV_SHAPE_PAL = {
    0: "#5D6D7E",  # S0 Rectangle
    1: "#0072B2",  # S1 Ellipse
    2: "#009E73",  # S2 Capsule
    3: "#6C5CE7",  # S3 Superellipse
    4: "#F0B429",  # S4 Fish
    5: "#C0392B",  # S5 Gielis-9D
}

V6_REQUIRED_DATA_FILES = (
    "capstone_paper_vs_current_results.json",
    "reviewer_defense_results.json",
    "track_a_brinkman_reynolds_results.json",
    "stokes_full_tensor_v6_tomas_enriched_N40.npz",
    "stokes_full_tensor_ellipse_dense_N40.npz",
    "stokes_full_tensor_s4_fish_dense_N40.npz",
    "stokes_full_tensor_gielis_active9d_N40.npz",
)

DENSE_CURVE_PTS = 2880  # Divisible by 2,3,4,5,6,8,10,12,16,24,48,60,72,96,120,144 -> hits all Gielis cusps!


# ==============================================================================
# Stage 1: Exact Repository Geometry & Data Loader
# ==============================================================================
def ensure_v6_data_dir(work_dir: Path) -> Path:
    """Return a directory containing the exact pinned V6 verification data files.

    Uses local `verification/data/` directly if all files exist there (e.g., on
    branch `v6-tomas-supershapes`), otherwise extracts them cleanly from pinned
    Git commit `REV` (`38a13bf...`) without modifying the working tree.
    """
    local_data = REPO_ROOT / "verification" / "data"
    if all((local_data / fn).is_file() for fn in V6_REQUIRED_DATA_FILES):
        return local_data

    cache_dir = work_dir / "v6_data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for fn in V6_REQUIRED_DATA_FILES:
        dst = cache_dir / fn
        if not dst.is_file():
            try:
                blob = subprocess.check_output(
                    ["git", "show", f"{REV}:verification/data/{fn}"],
                    cwd=REPO_ROOT,
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                raise RuntimeError(
                    f"Required V6 data file '{fn}' not found in {local_data} and could not be read "
                    f"from Git commit {REV[:7]}. Run 'git fetch origin v6-tomas-supershapes' first."
                ) from exc
            dst.write_bytes(blob)
    return cache_dir


def strict_gielis_min_thickness_um(micro, pvec: np.ndarray, pitch_um: float, poly: np.ndarray | None = None) -> float:
    """Verbatim multi-crossing-safe strict minimum solid feature thickness (um) from
    `v6-tomas-supershapes:verification/study_gielis_active_explorer.py`, scaled to `pitch_um`.
    Checks individual solid chord segments along 9 vertical x-stations (central 70% of x span)
    and 5 horizontal y-stations (central 70% of y span).
    """
    if poly is None:
        poly = micro.shape_local_polygon(5, pvec, n_pts=128)
    ax, ay = poly[:, 0], poly[:, 1]
    bx, by = np.roll(ax, -1), np.roll(ay, -1)

    xmin, xmax = float(ax.min()), float(ax.max())
    ymin, ymax = float(ay.min()), float(ay.max())
    xspan, yspan = xmax - xmin, ymax - ymin
    if xspan < 1e-6 or yspan < 1e-6:
        return 0.0

    min_seg = min(xspan, yspan)

    for xv in np.linspace(xmin + 0.15 * xspan, xmax - 0.15 * xspan, 9):
        cross = ((ax <= xv) & (bx > xv)) | ((bx <= xv) & (ax > xv))
        n_c = int(np.sum(cross))
        if n_c < 2 or (n_c % 2 != 0):
            return 0.0
        t = (xv - ax[cross]) / (bx[cross] - ax[cross])
        ys = np.sort(ay[cross] + t * (by[cross] - ay[cross]))
        segs = ys[1::2] - ys[0::2]
        if len(segs) == 0:
            return 0.0
        min_seg = min(min_seg, float(np.min(segs)))

    for yv in np.linspace(ymin + 0.15 * yspan, ymax - 0.15 * yspan, 5):
        cross = ((ay <= yv) & (by > yv)) | ((by <= yv) & (ay > yv))
        n_c = int(np.sum(cross))
        if n_c < 2 or (n_c % 2 != 0):
            return 0.0
        t = (yv - ay[cross]) / (by[cross] - ay[cross])
        xs = np.sort(ax[cross] + t * (bx[cross] - ax[cross]))
        segs = xs[1::2] - xs[0::2]
        if len(segs) == 0:
            return 0.0
        min_seg = min(min_seg, float(np.min(segs)))

    return float(min_seg * pitch_um)


def reconstruct_device_design(
    spec: DeviceSpec,
    micro,
    macro,
    cap_mod,
    db_unified: dict[str, Any],
    paper50_db: dict[str, Any],
    cap_json: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministically reconstruct the exact 50x50 pillar layout using frozen repository functions."""
    if spec.mode == "ours_codesign":
        ref_ev = cap_json["devices"][spec.device_key]["Current_Full_CoDesign"]
        cd_params = ref_ev.get("codesign_params", [])
        if cd_params:
            kfn = cap_mod._make_codesign_kfunc(spec.device_key, cd_params)
        else:
            from verification.study_theory import minimum_distortion_tensor_field
            kfn = lambda X, Y, _dk=spec.device_key: minimum_distortion_tensor_field(X, Y, _dk)
        des = macro.design_tomas_clearance_safe(spec.device_key, kfn, db_unified, enforce_gmin_um=8.15)
        return des, ref_ev
    if spec.mode == "paper_baseline_rect":
        ref_ev = cap_json["devices"][spec.device_key]["Paper_Original"]
        p_raw = design_device_units(spec.device_key, paper50_db, mode="paper", match_metric="euclidean")
        des = cap_mod._pack_paper_design_as_tomas(spec.device_key, p_raw)
        return des, ref_ev
    raise ValueError(f"Unsupported device mode: {spec.mode}")


# ==============================================================================
# Exact High-Fidelity Curve Sampling, RDP Simplification & Smooth Spline Fitting
# ==============================================================================
def ensure_ccw(pts: np.ndarray) -> np.ndarray:
    """Guarantee counter-clockwise winding for a 2D closed polygon (M, 2)."""
    area2 = float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
    return pts if area2 >= 0.0 else pts[::-1].copy()


def simplify_closed_rdp(pts: np.ndarray, tol: float) -> np.ndarray:
    """Exact chord-error-bounded closed-loop Ramer-Douglas-Peucker simplification.

    Preserves all bounding-box extrema and sharp corners (> 15 deg turn angle).
    Every retained vertex is an exact vertex from `pts`, and maximum Euclidean
    deviation of `pts` from the simplified polyline is strictly `<= tol`.
    """
    n = len(pts)
    if n <= 8:
        return pts.copy()

    e_next = np.roll(pts, -1, axis=0) - pts
    e_prev = pts - np.roll(pts, 1, axis=0)
    en = e_next / np.maximum(np.linalg.norm(e_next, axis=1, keepdims=True), 1e-15)
    ep = e_prev / np.maximum(np.linalg.norm(e_prev, axis=1, keepdims=True), 1e-15)
    turn = np.arccos(np.clip(np.sum(en * ep, axis=1), -1.0, 1.0))

    anchors = {
        int(np.argmin(pts[:, 0])),
        int(np.argmax(pts[:, 0])),
        int(np.argmin(pts[:, 1])),
        int(np.argmax(pts[:, 1])),
    }
    for idx in np.where(turn > np.radians(15.0))[0]:
        anchors.add(int(idx))
    anchors_sorted = sorted(anchors)
    if len(anchors_sorted) < 4:
        anchors_sorted = sorted(set(anchors_sorted) | {0, n // 4, n // 2, (3 * n) // 4})

    def rdp_chain(chain: np.ndarray) -> list[int]:
        m = len(chain)
        if m <= 2:
            return [0, m - 1]
        a, b = chain[0], chain[-1]
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        if ab2 < 1e-24:
            d = np.linalg.norm(chain[1:-1] - a, axis=1)
        else:
            t = np.clip(((chain[1:-1] - a) @ ab) / ab2, 0.0, 1.0)
            proj = a + t[:, None] * ab[None, :]
            d = np.linalg.norm(chain[1:-1] - proj, axis=1)
        imax = int(np.argmax(d))
        if float(d[imax]) <= tol:
            return [0, m - 1]
        mid = imax + 1
        left = rdp_chain(chain[: mid + 1])
        right = rdp_chain(chain[mid:])
        return left[:-1] + [mid + k for k in right]

    kept: list[int] = []
    for k in range(len(anchors_sorted)):
        i0 = anchors_sorted[k]
        i1 = anchors_sorted[(k + 1) % len(anchors_sorted)]
        if i1 > i0:
            idxs = np.arange(i0, i1 + 1)
        else:
            idxs = np.concatenate([np.arange(i0, n), np.arange(0, i1 + 1)])
        rel = rdp_chain(pts[idxs])
        for r in rel[:-1]:
            kept.append(int(idxs[r]))

    out = pts[kept]
    # Remove any consecutive micro-duplicate vertices (< 1 nm = 1e-6 mm)
    d_adj = np.linalg.norm(np.roll(out, -1, axis=0) - out, axis=1)
    out = out[d_adj > 1e-6]
    return ensure_ccw(out)


def max_polyline_chord_error(dense_pts: np.ndarray, poly: np.ndarray) -> float:
    """Maximum Euclidean distance from `dense_pts` to edges of closed `poly`."""
    ax, ay = poly[:, 0], poly[:, 1]
    bx, by = np.roll(ax, -1), np.roll(ay, -1)
    abx, aby = bx - ax, by - ay
    ab2 = np.maximum(abx * abx + aby * aby, 1e-30)
    px, py = dense_pts[:, 0][:, None], dense_pts[:, 1][:, None]
    t = np.clip(((px - ax[None, :]) * abx[None, :] + (py - ay[None, :]) * aby[None, :]) / ab2[None, :], 0.0, 1.0)
    d2 = (px - (ax[None, :] + t * abx[None, :])) ** 2 + (py - (ay[None, :] + t * aby[None, :])) ** 2
    return float(np.sqrt(np.min(d2, axis=1)).max())


def _dense_local_curve_mm(micro, sid: int, pv: np.ndarray, pitch_mm: float, cache: dict) -> np.ndarray:
    """Return dense exact local polygon (mm) directly from `micro.shape_local_polygon`."""
    key = (sid, float(pv[0]), float(pv[1]), tuple(pv[3:]), pitch_mm)
    if key not in cache:
        if sid == 0:
            w, h = float(pv[0]) * pitch_mm, float(pv[1]) * pitch_mm
            pts = np.array([[-0.5 * w, -0.5 * h], [0.5 * w, -0.5 * h], [0.5 * w, 0.5 * h], [-0.5 * w, 0.5 * h]], dtype=np.float64)
        else:
            pts = micro.shape_local_polygon(sid, pv, n_pts=DENSE_CURVE_PTS) * pitch_mm
        cache[key] = ensure_ccw(pts)
    return cache[key]


def _get_rdp_local_mm(micro, sid: int, pv: np.ndarray, pitch_mm: float, tol_mm: float, dense_cache: dict, rdp_cache: dict) -> np.ndarray:
    """Return cached exact chord-error-bounded local polygon (mm)."""
    if sid == 0:
        return _dense_local_curve_mm(micro, sid, pv, pitch_mm, dense_cache)
    key = (sid, float(pv[0]), float(pv[1]), tuple(pv[3:]), pitch_mm, tol_mm)
    if key not in rdp_cache:
        dense = _dense_local_curve_mm(micro, sid, pv, pitch_mm, dense_cache)
        # Chord error alone does not preserve width at the prescribed stations.
        # Protect every dense reference admitted by the QA tolerance. Do not
        # force clearly sub-floor designs (including controls) into dense output.
        floor_um = 100.0 * pitch_mm
        poly = simplify_closed_rdp(dense, tol_mm)
        reference_um = profile_thickness_um(sid, dense)
        if reference_um >= floor_um - FLOOR_TOLERANCE_UM:
            while profile_thickness_um(sid, poly) < min(reference_um, floor_um):
                if tol_mm <= 1e-5:
                    poly = dense
                    break
                tol_mm *= 0.25
                poly = simplify_closed_rdp(dense, tol_mm)
        rdp_cache[key] = poly
    return rdp_cache[key]


def _get_step_spline_local_mm(micro, sid: int, pv: np.ndarray, pitch_mm: float, dense_cache: dict, sp_cache: dict, tol_mm: float = 0.00008):
    """Pass explicit clamped cubic B-spline poles and knots to OCC.

    Splitting at axes and Gielis absolute-value junctions avoids a periodic
    end-condition overshoot. Use arc length to handle very uneven angular
    samples. No second interpolation of the fitted curve by the CAD kernel.
    """
    key = (sid, float(pv[0]), float(pv[1]), tuple(pv[3:]), pitch_mm, tol_mm)
    if key in sp_cache:
        return sp_cache[key]
    dense = _dense_local_curve_mm(micro, sid, pv, pitch_mm, dense_cache)
    if profile_thickness_um(sid, dense) < 100 * pitch_mm + 1.0:
        tol_mm = min(tol_mm, 0.000008)
    n = len(dense)
    cuts = set(range(0, n, n // 4))
    if sid == 5:
        m = int(round(pv[5]))
        cuts.update(round(j * n / m) for j in range(m))
    cuts = sorted(cuts) + [n]
    segments = []
    for start, end in zip(cuts, cuts[1:]):
        arc = dense[np.arange(start, end + 1) % n]
        t = np.r_[0., np.linalg.norm(np.diff(arc, axis=0), axis=1).cumsum()]
        t /= t[-1]
        # Locally refine using actual samples, including any tightly curved tips.
        indices = np.unique(np.searchsorted(t, np.linspace(0., 1., 12)))
        for _ in range(24):
            fit = make_interp_spline(t[indices], arc[indices], k=3)
            err = np.linalg.norm(fit(t) - arc, axis=1)
            if err.max() <= tol_mm:
                break
            added = [a + int(np.argmax(err[a:b])) for a, b in zip(indices, indices[1:])
                     if err[a:b].max() > tol_mm]
            indices = np.unique(np.r_[indices, added]).astype(int)
        else:
            raise ValueError(f"STEP profile fit failed for shape {sid}")
        knots, mult = np.unique(fit.t, return_counts=True)
        segments.append((fit.c, knots, mult))
    sp_cache[key] = segments
    return segments


def chamfered_base_polygon_mm(scale_mm: float, base_margin_mm: float, chamfer_mm: float) -> np.ndarray:
    """CCW 5-vertex outer contour of the plugin base plate with a 45-deg foolproof chamfer
    at the top-left corner (-X, +Y) = (-B, +B)."""
    B = 0.5 * scale_mm + base_margin_mm
    ch = float(chamfer_mm)
    if ch <= 0.0:
        return np.array([[-B, -B], [B, -B], [B, B], [-B, B]], dtype=np.float64)
    return np.array(
        [
            [-B, -B],
            [B, -B],
            [B, B],
            [-B + ch, B],
            [-B, B - ch],
        ],
        dtype=np.float64,
    )


# ==============================================================================
# Stage 3A: 2D AutoCAD R2010 DXF Exporter
# ==============================================================================
def export_device_dxf(
    out_path: Path,
    spec: DeviceSpec,
    des: dict[str, Any],
    micro,
    scale_mm: float,
    base_margin_mm: float,
    chamfer_mm: float,
    dense_cache: dict,
    rdp_dxf_cache: dict,
) -> dict[str, Any]:
    """Export 2D AutoCAD R2010 DXF with $INSUNITS=4 (mm) and 5 semantic layers."""
    t0 = time.time()
    doc = ezdxf.new("R2010", setup=True)
    doc.header["$INSUNITS"] = 4     # Millimeters
    doc.header["$MEASUREMENT"] = 1  # Metric
    doc.header["$LTSCALE"] = 1.0

    unit = scale_mm / 40.
    # Define 5 semantic color-coded layers
    layers = [
        (array_layer(scale_mm), 5, "Continuous"),  # Blue
        ("01_R1_R2_REF_CURVES", 1, "DASHED"),           # Red dashed (reference only)
        ("02_PILLARS_SHELL", 3, "Continuous"),          # Green (machining)
        ("03_PILLARS_BG_AND_CORE", 4, "Continuous"),    # Cyan (machining)
        ("04_ORIENTATION_MARK", 6, "Continuous"),       # Magenta (engraving/annotation)
    ]
    for lname, col, lt in layers:
        if lname not in doc.layers:
            doc.layers.add(lname, color=col, linetype=lt)
        else:
            lyr = doc.layers.get(lname)
            lyr.color = col
            lyr.dxf.linetype = lt

    msp = doc.modelspace()
    half = 0.5 * scale_mm
    B = half + base_margin_mm
    pitch_mm = scale_mm / N_UNITS
    scale_factor = scale_mm / DOMAIN_SIZE_MM

    # Layer 00: active array box, chamfered base outline, center crosshairs
    array_box = [(-half, -half), (half, -half), (half, half), (-half, half)]
    msp.add_lwpolyline(array_box, close=True, dxfattribs={"layer": array_layer(scale_mm)})

    base_poly = chamfered_base_polygon_mm(scale_mm, base_margin_mm, chamfer_mm)
    msp.add_lwpolyline(
        [(float(x), float(y)) for x, y in base_poly],
        close=True,
        dxfattribs={"layer": array_layer(scale_mm)},
    )
    msp.add_line((-B - 1.5 * unit, 0.0), (B + 1.5 * unit, 0.0), dxfattribs={"layer": array_layer(scale_mm), "linetype": "CENTER"})
    msp.add_line((0.0, -B - 1.5 * unit), (0.0, B + 1.5 * unit), dxfattribs={"layer": array_layer(scale_mm), "linetype": "CENTER"})

    # Layer 01: Theoretical R1(theta), R2(theta) reference curves (non-machining)
    r1_fn, r2_fn, _, _ = get_device_boundaries(spec.device_key)
    if spec.device_key.startswith("circ_"):
        msp.add_circle((0.0, 0.0), CIRC_R1 * scale_factor, dxfattribs={"layer": "01_R1_R2_REF_CURVES"})
        msp.add_circle((0.0, 0.0), CIRC_R2 * scale_factor, dxfattribs={"layer": "01_R1_R2_REF_CURVES"})
    else:
        th_ref = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
        for rfn in (r1_fn, r2_fn):
            rr = rfn(th_ref) * scale_factor
            pts_r = [(float(r * math.cos(t)), float(r * math.sin(t))) for r, t in zip(rr, th_ref)]
            msp.add_lwpolyline(pts_r, close=True, dxfattribs={"layer": "01_R1_R2_REF_CURVES"})

    # Layers 02 & 03: All 2,500 micro-pillars
    XC, YC = unit_centroids_mm(N_UNITS, scale_mm)
    sh = des["shell_mask"]
    u_sid = des["unit_shape_id"]
    u_prm = des["unit_params"]
    tol_dxf_mm = 0.00035  # 0.35 um <= 0.5 um spec

    entity_counts = {"CIRCLE": 0, "ELLIPSE": 0, "LWPOLYLINE_RECT": 0, "LWPOLYLINE_CAPSULE_BULGE": 0, "LWPOLYLINE_CURVED": 0}
    for i in range(N_UNITS):
        for j in range(N_UNITS):
            cx, cy = float(XC[i, j]), float(YC[i, j])
            sid = int(u_sid[i, j])
            pv = u_prm[i, j]
            w = float(pv[0]) * pitch_mm
            h = float(pv[1]) * pitch_mm
            th = float(pv[2])
            layer = "02_PILLARS_SHELL" if sh[i, j] else "03_PILLARS_BG_AND_CORE"

            if sid == 0:
                hw, hh = 0.5 * w, 0.5 * h
                c, s = math.cos(th), math.sin(th)
                pts = [
                    (cx + lx * c - ly * s, cy + lx * s + ly * c)
                    for lx, ly in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))
                ]
                msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": layer})
                entity_counts["LWPOLYLINE_RECT"] += 1
            elif sid == 1:
                rx, ry = 0.5 * w, 0.5 * h
                if abs(rx - ry) < 1e-6:
                    msp.add_circle((cx, cy), 0.5 * (rx + ry), dxfattribs={"layer": layer})
                    entity_counts["CIRCLE"] += 1
                else:
                    if rx >= ry:
                        maj_r, min_r, ang = rx, ry, th
                    else:
                        maj_r, min_r, ang = ry, rx, th + 0.5 * math.pi
                    maj_vec = (maj_r * math.cos(ang), maj_r * math.sin(ang), 0.0)
                    ratio = min_r / maj_r
                    msp.add_ellipse(
                        center=(cx, cy, 0.0),
                        major_axis=maj_vec,
                        ratio=ratio,
                        start_param=0.0,
                        end_param=2.0 * math.pi,
                        dxfattribs={"layer": layer},
                    )
                    entity_counts["ELLIPSE"] += 1
            elif sid == 2:
                r = 0.5 * min(w, h)
                L = max(0.5 * abs(w - h), 0.0)
                if L < 1e-6:
                    msp.add_circle((cx, cy), r, dxfattribs={"layer": layer})
                    entity_counts["CIRCLE"] += 1
                else:
                    th_eff = th if w >= h else th + 0.5 * math.pi
                    c, s = math.cos(th_eff), math.sin(th_eff)
                    def to_w(lx: float, ly: float) -> tuple[float, float]:
                        return (cx + lx * c - ly * s, cy + lx * s + ly * c)
                    # CCW closed LWPOLYLINE with exact semicircular bulge = +1.0 on ends
                    p0 = to_w(-L, -r)
                    p1 = to_w(L, -r)
                    p2 = to_w(L, r)
                    p3 = to_w(-L, r)
                    msp.add_lwpolyline(
                        [
                            (p0[0], p0[1], 0.0, 0.0, 0.0),
                            (p1[0], p1[1], 0.0, 0.0, 1.0),
                            (p2[0], p2[1], 0.0, 0.0, 0.0),
                            (p3[0], p3[1], 0.0, 0.0, 1.0),
                        ],
                        format="xyseb",
                        close=True,
                        dxfattribs={"layer": layer},
                    )
                    entity_counts["LWPOLYLINE_CAPSULE_BULGE"] += 1
            else:
                pl = _get_rdp_local_mm(micro, sid, pv, pitch_mm, tol_dxf_mm, dense_cache, rdp_dxf_cache)
                c, s = math.cos(th), math.sin(th)
                pts = [(float(cx + x * c - y * s), float(cy + x * s + y * c)) for x, y in pl]
                msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": layer})
                entity_counts["LWPOLYLINE_CURVED"] += 1

    # Layer 04: Orientation marks, +X primary inflow arrow, TOP VIEW (NO MIRROR), chamfer label
    ax0, ax1 = -B - 9 * unit, -B - 1.5 * unit
    mark = {"layer": "04_ORIENTATION_MARK"}
    msp.add_line((ax0, 0), (ax1, 0), dxfattribs=mark)
    msp.add_lwpolyline(
        [(ax1 - 2 * unit, unit), (ax1, 0), (ax1 - 2 * unit, -unit)],
        close=False, dxfattribs=mark,
    )

    def label(text, height, x, y):
        msp.add_text(text, dxfattribs={**mark, "height": height * unit, "insert": (x, y)})

    label("+X Primary Inflow", 1., ax0 - 5 * unit, 1.8 * unit)
    label("TOP VIEW (NO MIRROR) | UNITS: mm", 1.4, -B, B + 2 * unit)
    label(f"{spec.stem} | Active {scale_mm:g}x{scale_mm:g} mm (50x50, a={pitch_mm:g} mm)",
          1.15, -B, -B - 3 * unit)
    label(f"CHAMFER {chamfer_mm:g}mm x 45deg (-X, +Y)", 1., -B, B + 4.5 * unit)
    label("NOTE: Layer 01_R1_R2_REF_CURVES is optical/needle alignment REF ONLY (non-machining)",
          .9, -B, -B - 5 * unit)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(out_path))
    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "elapsed_s": round(time.time() - t0, 3),
        "entity_counts": entity_counts,
    }


# ==============================================================================
# Stage 3B: 3D AP214 STEP Exporter (Gmsh OpenCASCADE, Zero 3D Boolean Loops)
# ==============================================================================
def export_device_step(
    out_path: Path,
    spec: DeviceSpec,
    des: dict[str, Any],
    micro,
    scale_mm: float,
    pillar_height_mm: float,
    base_thickness_mm: float,
    base_margin_mm: float,
    chamfer_mm: float,
    include_base: bool,
    dense_cache: dict,
    sp_cache: dict,
) -> dict[str, Any]:
    """Export ISO 10303-21 AP214 STEP (mm) using Gmsh OpenCASCADE analytical & smooth B-spline faces."""
    t0 = time.time()
    pitch_mm = scale_mm / N_UNITS
    XC, YC = unit_centroids_mm(N_UNITS, scale_mm)
    u_sid = des["unit_shape_id"]
    u_prm = des["unit_params"]

    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.model.add(spec.stem + ("_insert" if include_base else "_pillars"))
        occ = gmsh.model.occ

        if include_base:
            base_poly = chamfered_base_polygon_mm(scale_mm, base_margin_mm, chamfer_mm)
            b_pts = [occ.addPoint(float(x), float(y), -base_thickness_mm) for x, y in base_poly]
            b_lns = [occ.addLine(b_pts[k], b_pts[(k + 1) % len(b_pts)]) for k in range(len(b_pts))]
            b_sf = occ.addPlaneSurface([occ.addCurveLoop(b_lns)])
            occ.extrude([(2, b_sf)], 0.0, 0.0, base_thickness_mm)

        pillar_surfs: list[tuple[int, int]] = []
        for i in range(N_UNITS):
            for j in range(N_UNITS):
                cx, cy = float(XC[i, j]), float(YC[i, j])
                sid = int(u_sid[i, j])
                pv = u_prm[i, j]
                w = float(pv[0]) * pitch_mm
                h = float(pv[1]) * pitch_mm
                th = float(pv[2])

                if sid == 0:
                    hw, hh = 0.5 * w, 0.5 * h
                    c, s = math.cos(th), math.sin(th)
                    pts = [
                        occ.addPoint(cx + lx * c - ly * s, cy + lx * s + ly * c, 0.0)
                        for lx, ly in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))
                    ]
                    lns = [occ.addLine(pts[k], pts[(k + 1) % 4]) for k in range(4)]
                    pillar_surfs.append((2, occ.addPlaneSurface([occ.addCurveLoop(lns)])))
                elif sid == 1:
                    rx, ry = 0.5 * w, 0.5 * h
                    if abs(rx - ry) < 1e-6:
                        c_tag = occ.addCircle(cx, cy, 0.0, 0.5 * (rx + ry))
                    elif rx >= ry:
                        c_tag = occ.addEllipse(cx, cy, 0.0, rx, ry)
                        if abs(th) > 1e-12:
                            occ.rotate([(1, c_tag)], cx, cy, 0.0, 0.0, 0.0, 1.0, th)
                    else:
                        c_tag = occ.addEllipse(cx, cy, 0.0, ry, rx)
                        occ.rotate([(1, c_tag)], cx, cy, 0.0, 0.0, 0.0, 1.0, th + 0.5 * math.pi)
                    pillar_surfs.append((2, occ.addPlaneSurface([occ.addCurveLoop([c_tag])])))
                elif sid == 2:
                    r = 0.5 * min(w, h)
                    L = max(0.5 * abs(w - h), 0.0)
                    if L < 1e-6:
                        c_tag = occ.addCircle(cx, cy, 0.0, r)
                        pillar_surfs.append((2, occ.addPlaneSurface([occ.addCurveLoop([c_tag])])))
                    else:
                        th_eff = th if w >= h else th + 0.5 * math.pi
                        c, s = math.cos(th_eff), math.sin(th_eff)
                        def to_w(lx: float, ly: float) -> tuple[float, float]:
                            return (cx + lx * c - ly * s, cy + lx * s + ly * c)
                        p_rb = occ.addPoint(*to_w(L, -r), 0.0)
                        p_rc = occ.addPoint(*to_w(L, 0.0), 0.0)
                        p_rt = occ.addPoint(*to_w(L, r), 0.0)
                        p_right = occ.addPoint(*to_w(L + r, 0.0), 0.0)
                        p_left = occ.addPoint(*to_w(-L - r, 0.0), 0.0)
                        p_lt = occ.addPoint(*to_w(-L, r), 0.0)
                        p_lc = occ.addPoint(*to_w(-L, 0.0), 0.0)
                        p_lb = occ.addPoint(*to_w(-L, -r), 0.0)
                        loop = occ.addCurveLoop([
                            occ.addLine(p_lb, p_rb),
                            occ.addCircleArc(p_rb, p_rc, p_right),
                            occ.addCircleArc(p_right, p_rc, p_rt),
                            occ.addLine(p_rt, p_lt),
                            occ.addCircleArc(p_lt, p_lc, p_left),
                            occ.addCircleArc(p_left, p_lc, p_lb),
                        ])
                        pillar_surfs.append((2, occ.addPlaneSurface([loop])))
                else:
                    segments = _get_step_spline_local_mm(micro, sid, pv, pitch_mm, dense_cache, sp_cache)
                    c, s = math.cos(th), math.sin(th)

                    def point(xy):
                        x, y = xy
                        return occ.addPoint(cx + x*c - y*s, cy + x*s + y*c, 0.)

                    corners = [point(poles[0]) for poles, _, _ in segments]
                    curves = []
                    for k, (poles, knots, mult) in enumerate(segments):
                        ids = [corners[k]] + [point(xy) for xy in poles[1:-1]]
                        ids.append(corners[(k + 1) % len(corners)])
                        curves.append(occ.addBSpline(ids, degree=3, knots=knots, multiplicities=mult))
                    pillar_surfs.append((2, occ.addPlaneSurface([occ.addCurveLoop(curves)])))

        occ.extrude(pillar_surfs, 0.0, 0.0, pillar_height_mm)
        occ.synchronize()
        vols = gmsh.model.getEntities(3)
        bbox = list(gmsh.model.getBoundingBox(-1, -1))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(out_path))
    finally:
        gmsh.finalize()

    schema = normalize_step_schema(out_path)
    return {
        "path": str(out_path),
        "schema": schema,
        "bytes": out_path.stat().st_size,
        "elapsed_s": round(time.time() - t0, 3),
        "n_solids": len(vols),
        "bbox_mm": [round(float(v), 6) for v in bbox],
    }


# ==============================================================================
# Stage 3C: True Single-Shell Watertight 2.5D Binary STL Exporter
# ==============================================================================
def export_device_stl(
    out_path: Path,
    des: dict[str, Any],
    micro,
    scale_mm: float,
    pillar_height_mm: float,
    base_thickness_mm: float,
    base_margin_mm: float,
    chamfer_mm: float,
    dense_cache: dict,
    rdp_stl_cache: dict,
) -> dict[str, Any]:
    """Construct a true single-shell 100% watertight 2-manifold (`euler == 2`, `bodies == 1`)
    2.5D Binary STL (unit: mm) via per-cell 1-hole constrained ear-clipping triangulation."""
    t0 = time.time()
    pitch_mm = scale_mm / N_UNITS
    half = 0.5 * scale_mm
    tol_stl_mm = 0.00075  # 0.75 um <= 1.0 um spec

    # Shared 51x51 lattice grid at z = 0
    gx = np.linspace(-half, half, N_UNITS + 1)
    gy = np.linspace(-half, half, N_UNITS + 1)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    grid_v = np.column_stack([GX.ravel(), GY.ravel(), np.zeros((N_UNITS + 1) ** 2)])

    def gidx(ix: int, iy: int) -> int:
        return ix * (N_UNITS + 1) + iy

    verts_list: list[np.ndarray] = [grid_v]
    faces_list: list[np.ndarray] = []
    v_off = len(grid_v)

    # Outer chamfered base plate vertices at z = -base_thickness_mm and z = 0
    outer_pts = chamfered_base_polygon_mm(scale_mm, base_margin_mm, chamfer_mm)
    n_out = len(outer_pts)
    idx_bbot = v_off
    verts_list.append(np.column_stack([outer_pts, np.full(n_out, -base_thickness_mm)]))
    v_off += n_out
    idx_btop = v_off
    verts_list.append(np.column_stack([outer_pts, np.zeros(n_out)]))
    v_off += n_out

    # Base bottom cap (normal -Z, convex fan)
    bot_tris = [[idx_bbot, idx_bbot + k + 1, idx_bbot + k] for k in range(1, n_out - 1)]
    faces_list.append(np.array(bot_tris, dtype=np.int64))

    # Base outer side walls (outward normals)
    for k in range(n_out):
        kn = (k + 1) % n_out
        faces_list.append(
            np.array(
                [
                    [idx_bbot + k, idx_bbot + kn, idx_btop + kn],
                    [idx_bbot + k, idx_btop + kn, idx_btop + k],
                ],
                dtype=np.int64,
            )
        )

    # Analytic z = 0 outer margin frame connecting outer_pts to 50x50 grid perimeter
    # Zero collinear hole artifacts, exact manifold edge sharing!
    m_faces: list[list[int]] = []
    if n_out == 5:
        # 0:(-B,-B), 1:(B,-B), 2:(B,B), 3:(-B+ch,B), 4:(-B,B-ch)
        m_faces.append([idx_btop + 0, idx_btop + 1, gidx(N_UNITS, 0)])
        for ix in range(N_UNITS):
            m_faces.append([idx_btop + 0, gidx(ix + 1, 0), gidx(ix, 0)])
        m_faces.append([idx_btop + 1, idx_btop + 2, gidx(N_UNITS, N_UNITS)])
        for iy in range(N_UNITS):
            m_faces.append([idx_btop + 1, gidx(N_UNITS, iy + 1), gidx(N_UNITS, iy)])
        m_faces.append([idx_btop + 2, idx_btop + 3, gidx(0, N_UNITS)])
        for ix in range(N_UNITS):
            m_faces.append([idx_btop + 2, gidx(ix, N_UNITS), gidx(ix + 1, N_UNITS)])
        m_faces.append([idx_btop + 3, idx_btop + 4, gidx(0, N_UNITS)])
        m_faces.append([idx_btop + 4, idx_btop + 0, gidx(0, 0)])
        for iy in range(N_UNITS):
            m_faces.append([idx_btop + 4, gidx(0, iy), gidx(0, iy + 1)])
    else:
        # Unchamfered 4-corner fallback
        m_faces.append([idx_btop + 0, idx_btop + 1, gidx(N_UNITS, 0)])
        for ix in range(N_UNITS):
            m_faces.append([idx_btop + 0, gidx(ix + 1, 0), gidx(ix, 0)])
        m_faces.append([idx_btop + 1, idx_btop + 2, gidx(N_UNITS, N_UNITS)])
        for iy in range(N_UNITS):
            m_faces.append([idx_btop + 1, gidx(N_UNITS, iy + 1), gidx(N_UNITS, iy)])
        m_faces.append([idx_btop + 2, idx_btop + 3, gidx(0, N_UNITS)])
        for ix in range(N_UNITS):
            m_faces.append([idx_btop + 2, gidx(ix, N_UNITS), gidx(ix + 1, N_UNITS)])
        m_faces.append([idx_btop + 3, idx_btop + 0, gidx(0, 0)])
        for iy in range(N_UNITS):
            m_faces.append([idx_btop + 3, gidx(0, iy), gidx(0, iy + 1)])
    faces_list.append(np.array(m_faces, dtype=np.int64))

    # Pillars + per-cell z = 0 floor with 1 exact hole
    XC, YC = unit_centroids_mm(N_UNITS, scale_mm)
    u_sid = des["unit_shape_id"]
    u_prm = des["unit_params"]
    analytic_pillar_area_mm2 = 0.0

    for i in range(N_UNITS):
        for j in range(N_UNITS):
            sid = int(u_sid[i, j])
            pv = u_prm[i, j]
            pl = _get_rdp_local_mm(micro, sid, pv, pitch_mm, tol_stl_mm, dense_cache, rdp_stl_cache)
            th = float(pv[2])
            c, s = math.cos(th), math.sin(th)
            cx, cy = float(XC[i, j]), float(YC[i, j])
            pts = np.column_stack([cx + pl[:, 0] * c - pl[:, 1] * s, cy + pl[:, 0] * s + pl[:, 1] * c])
            pts = ensure_ccw(pts)
            area = 0.5 * float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
            analytic_pillar_area_mm2 += area

            # Guard strict cell containment
            c_x0, c_x1 = float(gx[i]), float(gx[i + 1])
            c_y0, c_y1 = float(gy[j]), float(gy[j + 1])
            if pts[:, 0].min() <= c_x0 or pts[:, 0].max() >= c_x1 or pts[:, 1].min() <= c_y0 or pts[:, 1].max() >= c_y1:
                raise RuntimeError(f"Pillar ({i},{j}) crosses cell boundary; cannot use per-cell floor triangulation.")

            m = len(pts)
            idx_pbot = v_off
            verts_list.append(np.column_stack([pts, np.zeros(m)]))
            v_off += m
            idx_ptop = v_off
            verts_list.append(np.column_stack([pts, np.full(m, pillar_height_mm)]))
            v_off += m

            # Pillar top cap (+Z)
            t_cap = earcut.triangulate_float64(pts, np.array([m], dtype=np.uint32)).reshape(-1, 3)
            faces_list.append(idx_ptop + t_cap)

            # Pillar side walls (outward)
            ks = np.arange(m, dtype=np.int64)
            kns = (ks + 1) % m
            faces_list.append(np.column_stack([idx_pbot + ks, idx_pbot + kns, idx_ptop + kns]))
            faces_list.append(np.column_stack([idx_pbot + ks, idx_ptop + kns, idx_ptop + ks]))

            # Cell floor at z = 0 with 1 hole (CW hole shares exact idx_pbot vertices)
            c_vidx = np.array([gidx(i, j), gidx(i + 1, j), gidx(i + 1, j + 1), gidx(i, j + 1)], dtype=np.int64)
            c_xy = grid_v[c_vidx, :2]
            cell_2d = np.vstack([c_xy, pts[::-1]])
            cell_vidx = np.concatenate([c_vidx, idx_pbot + np.arange(m - 1, -1, -1, dtype=np.int64)])
            t_flr = earcut.triangulate_float64(cell_2d, np.array([4, 4 + m], dtype=np.uint32)).reshape(-1, 3)
            faces_list.append(cell_vidx[t_flr])

    V = np.vstack(verts_list)
    F = np.vstack(faces_list)
    mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_path), file_type="stl")

    # Compute exact theoretical volume (base + extruded pillars) for QA cross-check
    base_area = 0.5 * float(np.sum(outer_pts[:, 0] * np.roll(outer_pts[:, 1], -1) - np.roll(outer_pts[:, 0], -1) * outer_pts[:, 1]))
    analytic_vol_mm3 = base_area * base_thickness_mm + analytic_pillar_area_mm2 * pillar_height_mm

    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "elapsed_s": round(time.time() - t0, 3),
        "n_vertices": int(len(V)),
        "n_faces": int(len(F)),
        "analytic_volume_mm3": round(analytic_vol_mm3, 4),
    }


# ==============================================================================
# Stage 4: Automated Geometry, Manufacturability, Chirality & File QA Gate
# ==============================================================================
def dense_clearance(polygons):
    """Global minimum over disjoint cell pairs via AABB lower bounds (mm to µm)."""
    cells, polys = list(polygons), list(polygons.values())
    boxes = shapely.bounds(polys)
    # Any one pair supplies an upper bound. Query all box pairs within that
    # bound including diagonals and possible nonlocal collisions.
    upper = polys[0].distance(polys[1])
    window = shapely.box(*(boxes + [-upper, -upper, upper, upper]).T)
    i, j = shapely.STRtree(polys).query(window)
    i, j = i[i < j], j[i < j]
    delta = np.maximum(boxes[i, :2] - boxes[j, 2:], boxes[j, :2] - boxes[i, 2:])
    lower = np.linalg.norm(np.maximum(0., delta), axis=1)
    best, pair, overlaps = upper, (cells[0], cells[1]), 0
    for k in np.argsort(lower):
        if lower[k] > max(best, 1e-9):
            break
        d = polys[i[k]].distance(polys[j[k]])
        if d < best:
            best, pair = d, (cells[i[k]], cells[j[k]])
        overlaps += int(d <= 1e-9)
    return best * 1000., pair, overlaps


def run_device_qa(
    spec: DeviceSpec,
    des: dict[str, Any],
    ref_ev: dict[str, Any],
    micro,
    macro,
    scale_mm: float,
    pillar_height_mm: float,
    base_thickness_mm: float,
    base_margin_mm: float,
    chamfer_mm: float,
    dxf_path: Path,
    step_pillars_path: Path | None,
    step_insert_path: Path | None,
    stl_path: Path | None,
    stl_info: dict[str, Any] | None,
    dense_cache: dict,
    rdp_dxf_cache: dict,
    rdp_stl_cache: dict,
) -> dict[str, Any]:
    """Run independent geometry, manufacturability, chirality, and CAD file verification."""
    pitch_mm = scale_mm / N_UNITS
    pitch_um = pitch_mm * 1000.0
    scale_factor = scale_mm / DOMAIN_SIZE_MM
    half = 0.5 * scale_mm
    B = half + base_margin_mm
    XC, YC = unit_centroids_mm(N_UNITS, scale_mm)

    u_sid = des["unit_shape_id"]
    u_prm = des["unit_params"]
    sh = des["shell_mask"]
    n_pillars = int(u_sid.size)
    n_shell = int(sh.sum())
    n_bg_core = n_pillars - n_shell

    # 1. Exhaustive Shapely + Repository polygon audit at target scale (mm / um)
    shapely_polys: dict[tuple[int, int], ShpPolygon] = {}
    n_self_intersect = 0
    gielis_m3_checked = 0
    gielis_m3_sym_err_max = 0.0
    dense_min = math.inf
    dense_min_cell = None
    min_heff_um = 1e9
    min_heff_cell: tuple[int, int] | None = None
    max_dxf_chord_um = 0.0
    max_stl_chord_um = 0.0
    p_xmin, p_xmax, p_ymin, p_ymax = 1e9, -1e9, 1e9, -1e9

    checked_chord_keys = set()
    for i in range(N_UNITS):
        for j in range(N_UNITS):
            sid = int(u_sid[i, j])
            pv = u_prm[i, j]
            cx, cy = float(XC[i, j]), float(YC[i, j])
            th = float(pv[2])
            c, s = math.cos(th), math.sin(th)

            # Chord error check on unique curved shapes
            if sid >= 3:
                ck = (sid, float(pv[0]), float(pv[1]), tuple(pv[3:]))
                if ck not in checked_chord_keys:
                    checked_chord_keys.add(ck)
                    dense = _dense_local_curve_mm(micro, sid, pv, pitch_mm, dense_cache)
                    dxf_p = _get_rdp_local_mm(micro, sid, pv, pitch_mm, 0.00035, dense_cache, rdp_dxf_cache)
                    stl_p = _get_rdp_local_mm(micro, sid, pv, pitch_mm, 0.00075, dense_cache, rdp_stl_cache)
                    max_dxf_chord_um = max(max_dxf_chord_um, max_polyline_chord_error(dense, dxf_p) * 1000.0)
                    max_stl_chord_um = max(max_stl_chord_um, max_polyline_chord_error(dense, stl_p) * 1000.0)

            # Exact m=3 Gielis closure & y-mirror symmetry audit
            if sid == 5 and abs(float(pv[5]) - 3.0) < 1e-6:
                gielis_m3_checked += 1
                assert abs(float(pv[4]) - 1.0) < 1e-6 and abs(float(pv[7]) - float(pv[8])) < 1e-6, (
                    f"m=3 Gielis closure/symmetry violated at ({i},{j}): {pv}"
                )
                dense_loc = _dense_local_curve_mm(micro, 5, pv, pitch_mm, dense_cache)
                # Verify y -> -y mirror invariance
                sym_err = float(np.max(np.abs(dense_loc[1:, 0] - dense_loc[:0:-1, 0]) + np.abs(dense_loc[1:, 1] + dense_loc[:0:-1, 1])))
                gielis_m3_sym_err_max = max(gielis_m3_sym_err_max, sym_err)

            # Dense reference, computed before DXF/STL simplification or STEP fitting.
            pl = _dense_local_curve_mm(micro, sid, pv, pitch_mm, dense_cache)
            if sh[i, j]:
                width = profile_thickness_um(sid, pl)
                if width < dense_min:
                    dense_min, dense_min_cell = width, [i, j]
            pts_w = np.column_stack([cx + pl[:, 0] * c - pl[:, 1] * s, cy + pl[:, 0] * s + pl[:, 1] * c])
            p_xmin = min(p_xmin, float(pts_w[:, 0].min()))
            p_xmax = max(p_xmax, float(pts_w[:, 0].max()))
            p_ymin = min(p_ymin, float(pts_w[:, 1].min()))
            p_ymax = max(p_ymax, float(pts_w[:, 1].max()))

            sp = ShpPolygon(pts_w)
            if not (sp.is_valid and sp.is_simple and sp.area > 0.0):
                n_self_intersect += 1
            shapely_polys[(i, j)] = sp

            # Minimum solid thickness h_eff (strict multi-crossing check for Gielis, exact repository rule for S0-S4)
            if sh[i, j]:
                if sid == 5:
                    h_val = strict_gielis_min_thickness_um(micro, pv, pitch_um)
                else:
                    h_val = micro.conservative_min_thickness_um(sid, pv) * scale_factor
                if h_val < min_heff_um:
                    min_heff_um = h_val
                    min_heff_cell = (i, j)

    # 2. Exhaustive neighbor clearance & zero-overlap audit (both repository & independent Shapely)
    clr_repo = macro.check_tomas_device_clearance_um(des)
    g_min_repo_um = float(clr_repo["min_clearance_um"]) * scale_factor

    g_min_shapely_um, g_min_pair, n_overlaps_shapely = dense_clearance(shapely_polys)

    # 3. Chirality check against Fig. S2 / Fig. S3
    chirality_note = ""
    chirality_ok = True
    if spec.device_key == "circ_rot":
        # In Quadrant I (+X, +Y, x > 0.35*half, y > 0.35*half), a +60 deg CCW rotator has pillars
        # inclined negatively (sin(2*theta) < 0, matching Fig. S2i/k/l!).
        q1 = sh & (XC > 0.0) & (YC > 0.0) & (np.hypot(XC, YC) > 0.9 * CIRC_R1 * scale_factor)
        mean_sin2 = float(np.mean(np.sin(2.0 * u_prm[q1, 2])))
        chirality_ok = mean_sin2 < -0.1
        chirality_note = f"Q1 mean sin(2*theta) = {mean_sin2:+.4f} (< 0 confirms +60 deg CCW swirl matching Fig. S2i/k/l, NO mirror)"
    elif spec.device_key.startswith("comp_"):
        r1_fn, r2_fn, _, _ = get_device_boundaries(spec.device_key)
        r1_top = float(r1_fn(0.5 * math.pi)) * scale_factor
        r1_bot = float(r1_fn(-0.5 * math.pi)) * scale_factor
        # Eq. (11)/(12): R1(+pi/2) > R1(-pi/2) because -2*sin(3*pi/2) = +2 > -2
        lobe_ok = r1_top > r1_bot + 0.5 * (scale_mm / 40.)
        chirality_ok = lobe_ok
        extra = ""
        if spec.device_key == "comp_rot":
            q1 = sh & (XC > 0.0) & (YC > 0.0)
            mean_sin2 = float(np.mean(np.sin(2.0 * u_prm[q1, 2])))
            chirality_ok = lobe_ok and (mean_sin2 < -0.1)
            extra = f"; Q1 mean sin(2*theta) = {mean_sin2:+.4f} (< 0 confirms +22.5 deg CCW swirl matching Fig. S3i/k)"
        chirality_note = f"R1(+pi/2)={r1_top:.3f} mm > R1(-pi/2)={r1_bot:.3f} mm (top lobe +Y matching Fig. S3{extra})"
    else:
        chirality_note = "Axisymmetric circular cloak/concentrator (mirror-invariant; top-left chamfer locks +X/+Y reference)"

    # 4. Reload & verify DXF
    dxf_doc = ezdxf.readfile(str(dxf_path))
    dxf_units = int(dxf_doc.header.get("$INSUNITS", -1))
    dxf_layers = {lyr.dxf.name for lyr in dxf_doc.layers}
    req_layers = {
        array_layer(scale_mm),
        "01_R1_R2_REF_CURVES",
        "02_PILLARS_SHELL",
        "03_PILLARS_BG_AND_CORE",
        "04_ORIENTATION_MARK",
    }
    dxf_shell_n = sum(1 for e in dxf_doc.modelspace() if e.dxf.layer == "02_PILLARS_SHELL")
    dxf_bg_n = sum(1 for e in dxf_doc.modelspace() if e.dxf.layer == "03_PILLARS_BG_AND_CORE")
    dxf_qa = {
        "exists_nonempty": dxf_path.stat().st_size > 0,
        "size_mb": round(dxf_path.stat().st_size / 1e6, 3),
        "insunits": dxf_units,
        "insunits_mm_ok": dxf_units == 4,
        "layers_complete": req_layers.issubset(dxf_layers),
        "pillar_entities": dxf_shell_n + dxf_bg_n,
        "shell_entities": dxf_shell_n,
        "bg_core_entities": dxf_bg_n,
        "pillar_count_ok": (dxf_shell_n + dxf_bg_n) == 2500 and dxf_shell_n == n_shell,
    }

    # 5. Reload & verify STEP files
    from verification.cad_step import audit_step
    base = chamfered_base_polygon_mm(scale_mm, base_margin_mm, chamfer_mm)
    inputs = dict(des=des, micro=micro, scale_mm=scale_mm)
    dxf_qa["readback"] = audit_dxf(dxf_doc, des, micro, scale_mm, base)
    step_pillars_qa = audit_step(step_pillars_path, pillar_height_mm, **inputs)
    step_insert_qa = audit_step(step_insert_path, pillar_height_mm, ShpPolygon(base),
                                base_thickness_mm, **inputs)

    # 6. Reload & verify Binary STL
    stl_qa: dict[str, Any] = {"skipped": True}
    if stl_path is not None and stl_path.is_file():
        m_stl = trimesh.load(str(stl_path), force="mesh")
        bounds = m_stl.bounds
        b_ok = (
            abs(float(bounds[0, 0]) - (-B)) < 1e-4
            and abs(float(bounds[1, 0]) - B) < 1e-4
            and abs(float(bounds[0, 1]) - (-B)) < 1e-4
            and abs(float(bounds[1, 1]) - B) < 1e-4
            and abs(float(bounds[0, 2]) - (-base_thickness_mm)) < 1e-4
            and abs(float(bounds[1, 2]) - pillar_height_mm) < 1e-4
        )
        vol_mesh = float(m_stl.volume)
        vol_ref = float(stl_info["analytic_volume_mm3"]) if stl_info else vol_mesh
        vol_rel_err_pct = abs(vol_mesh - vol_ref) / max(vol_ref, 1e-12) * 100.0
        stl_qa = {
            "exists_nonempty": stl_path.stat().st_size > 0,
            "size_mb": round(stl_path.stat().st_size / 1e6, 3),
            "readback": audit_stl(m_stl, des, micro, scale_mm, base, pillar_height_mm, base_thickness_mm),
            "is_watertight": bool(m_stl.is_watertight),
            "is_winding_consistent": bool(m_stl.is_winding_consistent),
            "euler_number": int(m_stl.euler_number),
            "body_count": int(m_stl.body_count),
            "faces": int(len(m_stl.faces)),
            "bounds_mm": np.round(bounds, 5).tolist(),
            "bounds_exact_ok": bool(b_ok),
            "volume_mm3": round(vol_mesh, 4),
            "analytic_volume_mm3": round(vol_ref, 4),
            "volume_rel_err_pct": round(vol_rel_err_pct, 6),
            "watertight_manifold_ok": bool(
                m_stl.is_watertight
                and m_stl.is_winding_consistent
                and m_stl.euler_number == 2
                and m_stl.body_count == 1
                and b_ok
                and vol_rel_err_pct < 0.05
            ),
        }

    # Manufacturing floor check (80.0 um at 40 mm scale; proportional if user changes --scale-mm)
    floor_um = 0.1 * pitch_um  # 80.0 um at a = 800 um
    # Allow tiny 0.05 um numeric margin on strict check from floating-point discretization
    readbacks = [dxf_qa["readback"]]
    if not stl_qa.get("skipped"):
        readbacks.append(stl_qa["readback"])
    for check in (step_pillars_qa, step_insert_qa):
        if not check.get("skipped"):
            readbacks.append(check)
    files_ok = all(check["ok"] and check["checked_cells"] == n_pillars
                   and all(math.isfinite(check.get(k, math.nan))
                           for k in ("h_eff_min_um", "g_min_um", "max_profile_error_um"))
                   for check in readbacks)
    widths = [min_heff_um, dense_min] + [r["h_eff_min_um"] for r in readbacks if "h_eff_min_um" in r]
    gaps = [g_min_shapely_um, g_min_repo_um] + [r["g_min_um"] for r in readbacks if "g_min_um" in r]
    manufacturing = audit_manufacturing(des, micro, pitch_mm, min(gaps))
    manufacturing["process_qualification"] = "unverified"
    short_cells = {tuple(w["cell"]) for w in manufacturing["gielis_short_cells"]}
    for r in readbacks:
        short_cells.update(tuple(w["cell"]) for w in r.get("gielis_short_cells", []))
    manufacturing["all_short_cells"] = [list(c) for c in sorted(short_cells)]
    manufacturing["requires_geometry_review"] = (
        not manufacturing["probe_topology_ok"] or bool(short_cells)
        or any(not p["positive_area_core_ok"] for p in manufacturing["probes"]))
    files_ok = files_ok and all(q.get("skipped") or q.get("prism_ok", False)
                                for q in (step_pillars_qa, step_insert_qa))
    heff_pass = all(math.isfinite(h) and h >= floor_um - FLOOR_TOLERANCE_UM for h in widths)
    gmin_pass = all(math.isfinite(g) and g >= floor_um - FLOOR_TOLERANCE_UM for g in gaps)
    shape_counts = {micro.SHAPE_NAMES[k]: int(np.sum(u_sid[sh] == k)) for k in range(6)}
    key = geometry_id(u_sid, u_prm)
    layout_ok = (ref_ev["provenance"]["key"] == key
                 and shape_counts == ref_ev["shape_counts"]
                 and np.array_equal(sh, device_region_masks(*unit_centroids_mm(), spec.device_key)[1]))

    core_bbox_inside_domain = (p_xmin >= -half) and (p_xmax <= half) and (p_ymin >= -half) and (p_ymax <= half)
    overall_pass = bool(
        n_pillars == 2500
        and layout_ok and files_ok
        and core_bbox_inside_domain
        and n_overlaps_shapely == 0
        and clr_repo["n_overlaps"] == 0
        and n_self_intersect == 0
        and chirality_ok
        and max_dxf_chord_um <= 0.5
        and (stl_qa.get("skipped") or max_stl_chord_um <= 1.0)
        and dxf_qa["insunits_mm_ok"]
        and dxf_qa["layers_complete"]
        and dxf_qa["pillar_count_ok"]
        and (stl_qa.get("skipped") or stl_qa["watertight_manifold_ok"])
        and ((not spec.strict_8um_required) or (heff_pass and gmin_pass))
    )

    return {
        "stem": spec.stem,
        "device_key": spec.device_key,
        "mode": spec.mode,
        "strict_floor_required_um": floor_um if spec.strict_8um_required else None,
        "n_pillars_total": n_pillars,
        "n_pillars_shell": n_shell,
        "n_pillars_bg_core": n_bg_core,
        "shape_counts": shape_counts,
        "shape_counts_match_reference": shape_counts == ref_ev["shape_counts"],
        "provenance": ref_ev["provenance"],
        "layout_sha256": key,
        "layout_match": bool(layout_ok),
        "files_match": bool(files_ok),
        "manufacturing": manufacturing,
        "h_dense_um": dense_min,
        "h_dense_cell": dense_min_cell,
        "min_width_all_checks_um": min(widths),
        "min_gap_all_checks_um": min(gaps),
        "floor_tolerance_um": FLOOR_TOLERANCE_UM,
        "nominal_margin_um": min(min(widths), min(gaps)) - floor_um,
        "core_array_domain_mm": [-half, half, -half, half],
        "pillar_envelope_mm": [round(p_xmin, 5), round(p_xmax, 5), round(p_ymin, 5), round(p_ymax, 5)],
        "core_bbox_inside_domain_ok": core_bbox_inside_domain,
        "base_plate_domain_mm": [-B, B, -B, B],
        "z_range_insert_mm": [-base_thickness_mm, pillar_height_mm],
        "h_eff_min_um": round(min_heff_um, 4),
        "h_eff_min_cell": list(min_heff_cell) if min_heff_cell else None,
        **reference_dimensions(ref_ev, scale_mm),
        "h_eff_pass_floor": heff_pass,
        "g_min_shapely_um": round(g_min_shapely_um, 4),
        "g_min_repo_um": round(g_min_repo_um, 4),
        "g_min_pair": [list(g_min_pair[0]), list(g_min_pair[1])] if g_min_pair else None,
        "g_min_pass_floor": gmin_pass,
        "n_overlaps_shapely": n_overlaps_shapely,
        "n_overlaps_repo": int(clr_repo["n_overlaps"]),
        "n_self_intersections": n_self_intersect,
        "gielis_m3_pillar_count": gielis_m3_checked,
        "gielis_m3_y_symmetry_max_err_mm": gielis_m3_sym_err_max,
        "max_dxf_chord_error_um": round(max_dxf_chord_um, 4),
        "max_stl_chord_error_um": None if stl_qa.get("skipped") else round(max_stl_chord_um, 4),
        "chirality_ok": chirality_ok,
        "chirality_note": chirality_note,
        "dxf_qa": dxf_qa,
        "step_pillars_qa": step_pillars_qa,
        "step_insert_qa": step_insert_qa,
        "stl_qa": stl_qa,
        "overall_qa_pass": overall_pass,
    }


# ==============================================================================
# Stage 5A: High-Resolution Engineering Blueprint Previews (PNG & PDF)
# ==============================================================================
def _qa_status(qa):
    if not qa["overall_qa_pass"]:
        return "FAIL"
    return "PASS" if qa["complete"] else "PARTIAL"


def render_device_blueprint(
    out_png: Path,
    out_pdf: Path,
    spec: DeviceSpec,
    des: dict[str, Any],
    qa: dict[str, Any],
    ref_ev: dict[str, Any],
    micro,
    scale_mm: float,
    pillar_height_mm: float,
    base_thickness_mm: float,
    base_margin_mm: float,
    chamfer_mm: float,
    dense_cache: dict,
    rdp_dxf_cache: dict,
) -> None:
    """Render 300-DPI partner verification blueprint (PNG + PDF):
    Chamfered top view, microstructure detail and spec card."""
    unit = scale_mm / 40.
    pitch_mm = scale_mm / N_UNITS
    scale_factor = scale_mm / DOMAIN_SIZE_MM
    half = 0.5 * scale_mm
    B = half + base_margin_mm
    XC, YC = unit_centroids_mm(N_UNITS, scale_mm)
    sh = des["shell_mask"]
    u_sid = des["unit_shape_id"]
    u_prm = des["unit_params"]
    zbox = tuple(v * scale_factor for v in spec.zoom_box_4mm)
    zx0, zx1, zy0, zy1 = zbox

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    fig = plt.figure(figsize=(14.5, 7.8), dpi=300)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.12, 1.0], height_ratios=[1.0, 0.28],
                  left=0.055, right=0.975, top=0.855, bottom=0.065, wspace=0.14, hspace=0.17)

    ax_full = fig.add_subplot(gs[:, 0])
    ax_zoom = fig.add_subplot(gs[0, 1])
    ax_spec = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        f"{spec.stem}   |   {spec.title_en}",
        fontsize=11.5, fontweight="bold", y=0.968, color="#0F172A",
    )
    fig.text(
        0.5, 0.922,
        f"{scale_factor:g}× in-plane scale | Active Array {scale_mm:g}×{scale_mm:g} mm (50×50, a={pitch_mm:g} mm, H={pillar_height_mm:g} mm) | "
        f"Base Insert {2*B:g}×{2*B:g}×{base_thickness_mm:g} mm | TOP VIEW (NO MIRROR, Pillars Facing +Z)",
        ha="center", va="center", fontsize=8.8, color="#334155",
    )

    def draw_pillars(ax, x_lim, y_lim, edge_lw=0.22, show_grid=False):
        x0, x1 = x_lim
        y0, y1 = y_lim
        pad = 1.2 * pitch_mm
        if show_grid:
            for g in np.arange(-half, half + 1e-6, pitch_mm):
                if x0 <= g <= x1:
                    ax.axvline(g, color="#CBD5E1", ls=":", lw=0.55, zorder=1)
                if y0 <= g <= y1:
                    ax.axhline(g, color="#CBD5E1", ls=":", lw=0.55, zorder=1)

        bg_polys = []
        by_shape = {k: [] for k in range(6)}
        for i in range(N_UNITS):
            cx = float(XC[i, 0])
            if cx < x0 - pad or cx > x1 + pad:
                continue
            for j in range(N_UNITS):
                cy = float(YC[i, j])
                if cy < y0 - pad or cy > y1 + pad:
                    continue
                sid = int(u_sid[i, j])
                pv = u_prm[i, j]
                pl = _get_rdp_local_mm(micro, sid, pv, pitch_mm, 0.00075, dense_cache, rdp_dxf_cache)
                th = float(pv[2])
                c, s = math.cos(th), math.sin(th)
                pts = np.column_stack([cx + pl[:, 0] * c - pl[:, 1] * s, cy + pl[:, 0] * s + pl[:, 1] * c])
                poly = MplPolygon(pts, closed=True)
                if sh[i, j]:
                    by_shape[sid].append(poly)
                else:
                    bg_polys.append(poly)

        if bg_polys:
            ax.add_collection(PatchCollection(
                bg_polys, facecolor="#CBD5E1", edgecolor="#64748B", linewidths=max(edge_lw * 0.7, 0.12), zorder=3,
            ))
        for sid in range(6):
            if by_shape[sid]:
                fc = "#8B5A2B" if spec.mode == "paper_baseline_rect" else DEV_SHAPE_PAL[sid]
                ax.add_collection(PatchCollection(
                    by_shape[sid], facecolor=fc, edgecolor="#0F172A", linewidths=edge_lw, zorder=4,
                ))

        # Overlay R1/R2 theoretical reference curves
        r1_fn, r2_fn, _, _ = get_device_boundaries(spec.device_key)
        th_c = np.linspace(0.0, 2.0 * np.pi, 500)
        for rfn in (r1_fn, r2_fn):
            rr = rfn(th_c) * scale_factor
            ax.plot(rr * np.cos(th_c), rr * np.sin(th_c), color="#DC2626", lw=1.05, ls="--", zorder=6)

    # --- Left Panel: Chamfered base and active array ---
    ax_full.set_facecolor("#F8FAFC")
    base_poly = chamfered_base_polygon_mm(scale_mm, base_margin_mm, chamfer_mm)
    ax_full.add_patch(MplPolygon(
        base_poly, closed=True, facecolor="#E2E8F0", edgecolor="#0F172A", lw=1.4, zorder=1,
    ))
    ax_full.add_patch(Rectangle(
        (-half, -half), scale_mm, scale_mm,
        facecolor="#F1F5F9", edgecolor="#1D4ED8", lw=1.0, ls="-.", zorder=2,
    ))
    draw_pillars(ax_full, (-half, half), (-half, half), edge_lw=0.14, show_grid=False)

    # Zoom rectangle indicator
    ax_full.add_patch(Rectangle(
        (zx0, zy0), zx1 - zx0, zy1 - zy0,
        fill=False, edgecolor="#E11D48", lw=1.8, zorder=10,
    ))
    ax_full.text(
        zx0 + 0.3*unit, zy1 + 0.6*unit, "Detail B",
        color="#E11D48", fontsize=8.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#E11D48", lw=0.8, alpha=0.92),
        zorder=11,
    )

    # Top-left 45 deg foolproof chamfer callout
    ax_full.annotate(
        f"Foolproof Chamfer\n{chamfer_mm:g} mm × 45°\n(-{B:g}, +{B:g}) mm",
        xy=(-B + 0.5 * chamfer_mm, B - 0.5 * chamfer_mm),
        xytext=(-B - 5.2*unit, B + 1.8*unit),
        fontsize=7.8, fontweight="bold", color="#991B1B", ha="left", va="bottom",
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#991B1B", lw=0.9),
        zorder=15,
    )

    # +X Primary Inflow arrow on left
    arr = FancyArrowPatch(
        (-B - 5.2*unit, 0.0), (-B - 0.6*unit, 0.0),
        arrowstyle="Simple,tail_width=4.0,head_width=10.0,head_length=8.0",
        color="#0369A1", zorder=15,
    )
    ax_full.add_patch(arr)
    ax_full.text(
        -B - 2.9*unit, -2.5*unit, "+X Primary\nInflow",
        ha="center", va="top", fontsize=8.2, fontweight="bold", color="#0369A1",
        bbox=dict(boxstyle="round,pad=0.2", fc="#F0F9FF", ec="#0369A1", lw=0.8),
        zorder=15,
    )

    def scale_bar(ax, x, y, length):
        # All coordinates in data space, including the bar endpoints.
        ax.add_patch(Rectangle((x - .09*length, y - .08*length), 1.18*length, .34*length,
                               fc="white", ec="#475569", lw=.7, alpha=.92, zorder=14))
        ax.plot([x, x + length], [y, y], color="#0F172A", lw=2.2, solid_capstyle="butt", zorder=15)
        ax.text(x + .5*length, y + .04*length, f"{length:g} mm", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", zorder=15)

    scale_bar(ax_full, half - 11.2*unit, -B + .9*unit, scale_mm / 4)
    ax_full.text(
        B, B + 1.1*unit, "TOP VIEW (NO MIRROR)  |  +Z Pillars Up",
        ha="right", va="bottom", fontsize=8.0, fontweight="bold", color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.2", fc="#FEF9C3", ec="#CA8A04", lw=0.8),
        zorder=15,
    )

    ax_full.set_xlim(-B - 6.2*unit, B + 2.2*unit)
    ax_full.set_ylim(-B - 2.2*unit, B + 5.8*unit)
    ax_full.set_aspect("equal", adjustable="box")
    ax_full.set_xlabel(f"X (mm) — Active [−{half:g}, +{half:g}] mm, Base [−{B:g}, +{B:g}] mm", fontsize=8.8)
    ax_full.set_ylabel("Y coordinate (mm)", fontsize=8.8)
    ax_full.set_title(f"A. Insert {2*B:g}×{2*B:g} mm & Active Array {scale_mm:g}×{scale_mm:g} mm", fontsize=10.0, fontweight="bold", pad=6)

    # --- Top-Right Panel: Microstructure detail ---
    ax_zoom.set_facecolor("#F1F5F9")
    draw_pillars(ax_zoom, (zx0, zx1), (zy0, zy1), edge_lw=0.55, show_grid=True)
    ax_zoom.set_xlim(zx0, zx1)
    ax_zoom.set_ylim(zy0, zy1)
    ax_zoom.set_aspect("equal", adjustable="box")
    ax_zoom.set_xlabel(f"X (mm) — Lattice pitch a = {pitch_mm:g} mm ({pitch_mm*1000:g} μm)", fontsize=8.5)
    ax_zoom.set_ylabel("Y (mm)", fontsize=8.5)
    ax_zoom.set_title(
        f"B. Microstructure ({zx1-zx0:g}×{zy1-zy0:g} mm = 10×10 Cells)",
        fontsize=10.0, fontweight="bold", pad=6,
    )
    for spn in ax_zoom.spines.values():
        spn.set_edgecolor("#E11D48")
        spn.set_linewidth(1.5)

    scale_bar(ax_zoom, zx1 - 2.42*unit, zy0 + .48*unit, (zx1 - zx0) / 4)

    # Min thickness / clearance badge inside zoom (strictest across all audited formats)
    h_disp = qa.get("min_width_all_checks_um", qa["h_eff_min_um"])
    g_disp = qa.get("min_gap_all_checks_um", qa["g_min_shapely_um"])
    badge_txt = (
        f"Min solid wall h_eff = {h_disp:.4f} μm\n"
        f"Min channel gap g_min = {g_disp:.4f} μm\n"
        f"Overlaps = {qa['n_overlaps_shapely']}  |  Self-int = {qa['n_self_intersections']}"
    )
    ax_zoom.text(
        zx0 + 0.22*unit, zy1 - 0.22*unit, badge_txt,
        ha="left", va="top", fontsize=7.8, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#0F172A", lw=0.85, alpha=0.93),
        zorder=16,
    )

    # --- Bottom-Right Panel: Spec Card & Legend ---
    ax_spec.axis("off")
    ax_spec.set_xlim(0.0, 1.0)
    ax_spec.set_ylim(0.0, 1.0)
    ax_spec.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, fc="#F8FAFC", ec="#94A3B8", lw=1.0))

    if spec.mode == "paper_baseline_rect":
        leg_handles = [
            Patch(fc="#CBD5E1", ec="#64748B", lw=0.7, label=f"BG/Core Square ({micro.BG_PILLAR_W*pitch_mm*1000:g} μm)"),
            Patch(fc="#8B5A2B", ec="#0F172A", lw=0.7, label=f"Baseline Rotated Rect ({qa['n_pillars_shell']})"),
        ]
    else:
        sc = qa["shape_counts"]
        leg_handles = [
            Patch(fc="#CBD5E1", ec="#64748B", lw=0.7, label=f"BG/Core ({qa['n_pillars_bg_core']})"),
            Patch(fc=DEV_SHAPE_PAL[0], ec="#0F172A", lw=0.7, label=f"S0 Rect ({sc['Rectangle']})"),
            Patch(fc=DEV_SHAPE_PAL[1], ec="#0F172A", lw=0.7, label=f"S1 Ell ({sc['Ellipse']})"),
            Patch(fc=DEV_SHAPE_PAL[2], ec="#0F172A", lw=0.7, label=f"S2 Cap ({sc['Capsule']})"),
            Patch(fc=DEV_SHAPE_PAL[3], ec="#0F172A", lw=0.7, label=f"S3 SE ({sc['Superellipse']})"),
            Patch(fc=DEV_SHAPE_PAL[4], ec="#0F172A", lw=0.7, label=f"S4 Fish ({sc['Fish']})"),
            Patch(fc=DEV_SHAPE_PAL[5], ec="#0F172A", lw=0.7, label=f"S5 Gielis ({sc['Gielis']})"),
        ]
    ax_spec.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 0.96),
        ncol=4, frameon=False, fontsize=7.6, handlelength=1.2, columnspacing=0.9,
    )

    stl = qa["stl_qa"]
    stl_wt = "SKIP" if stl.get("skipped") else ("PASS" if stl.get("watertight_manifold_ok") else "FAIL")
    ch_tag = "PASS" if qa["chirality_ok"] else "FAIL"
    process = ("Review profile / process pending" if qa["manufacturing"]["requires_geometry_review"]
               else "Process qualification pending")
    spec_lines = [
        f"CAD {_qa_status(qa)}   |   Pillars {qa['n_pillars_total']}   |   STL watertight {stl_wt}"
        f"   |   Orientation {ch_tag}   |   {process}",
        blueprint_performance(ref_ev),
        readback_text(qa),
    ]
    ax_spec.text(
        0.025, 0.44, "\n".join(spec_lines),
        ha="left", va="top", fontsize=7.4, color="#1E293B", linespacing=1.42,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=300)
    fig.savefig(str(out_pdf))
    plt.close(fig)
    # Optimize 300-DPI vector-style PNG via 256-color adaptive palette (crisp edges, ~3x smaller for email ZIP)
    with Image.open(out_png) as im:
        im.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
            out_png, format="PNG", optimize=True
        )


# ==============================================================================
# Stage 5B: Machine-readable and human-readable QA
# ==============================================================================
def write_qa_report(
    out_dir: Path,
    qa_list: list[dict[str, Any]],
    args: argparse.Namespace,
    hyd: dict[str, Any],
) -> None:
    """Write `QA_Verification_Report.json` and `QA_Verification_Report.md`."""
    all_pass = all(q["overall_qa_pass"] for q in qa_list)
    status = "FAILED" if not all_pass else ("ALL PASS" if all(q["complete"] for q in qa_list) else "PARTIAL")
    payload = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pinned_v6_commit": REV,
        "parameters": {
            "scale_mm": args.scale_mm,
            "pitch_mm": args.scale_mm / N_UNITS,
            "pillar_height_mm": args.pillar_height_mm,
            "base_thickness_mm": args.base_thickness_mm,
            "base_margin_mm": args.base_margin_mm,
            "chamfer_mm": args.chamfer_mm,
        },
        "all_devices_pass": status == "ALL PASS",
        "status": status,
        "complete": all(q["complete"] for q in qa_list),
        "gmsh_version": gmsh.__version__,
        "source": args.source,
        "exporter_sha256": args.run_provenance["sources"][EXPORTER],
        "run_provenance": args.run_provenance,
        "replay_origin": getattr(args, "replay_origin", None),
        "hydraulics_reference": hyd,
        "devices": qa_list,
    }
    (out_dir / "QA_Verification_Report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    B = 0.5 * args.scale_mm + args.base_margin_mm
    lines = [
        f"# {args.scale_mm:g} mm × {args.scale_mm:g} mm（面内 {args.scale_mm/DOMAIN_SIZE_MM:g}×）流体超构材料 CAD 几何与可制造性质检报告",
        "",
        f"- 几何与文件验收 `{status}`。工艺能力、成品良率和实机水力性能尚未验证。"
        "标注暂缓的研究样件仅供复核，请勿作为功能达标件放行。",
        f"- 运行摘要 `{args.run_provenance['run_sha256']}`，"
        f"源码摘要 `{args.run_provenance['source_sha256']}`，"
        f"输入摘要 `{args.run_provenance['inputs_sha256']}`。",
        f"- 布局源见逐件记录。几何构造版本 `{REV[:10]}`，Gmsh `{gmsh.__version__}`。",
        f"- 阵列 {args.scale_mm:g} × {args.scale_mm:g} mm（50 × 50，节距 {args.scale_mm/N_UNITS:g} mm），"
        f"底板 {2*B:g} × {2*B:g} × {args.base_thickness_mm:g} mm，柱高 {args.pillar_height_mm:g} mm，"
        f"左上角倒角 {args.chamfer_mm:g} mm × 45°。",
        f"- 优化件按 0.1 倍节距（{args.scale_mm*100/N_UNITS:g} μm）判定，数值容差 {FLOOR_TOLERANCE_UM:g} μm。"
        "矩形基准单列，不设该下限。表中取已完成检查的最小值，SKIP 表示没有回读，PARTIAL 不可交付。",
        "",
        "## 1. 逐器件几何、制造红线与流形质检汇总",
        "",
        "| 器件代号 | 微柱总数 | 布局哈希及壳层 | 最小有效厚度 (μm) | 最小流道净距 (μm) | 重叠 / 自交 | DXF / STEP 柱阵 / STEP 插件 / STL 最大回读误差 (μm) | STL 水密流形 (`Euler/Bodies`) | 手性校验 | 几何与文件 | 功能筛查与工艺复核 |",
        "|---|---:|:---:|---:|---:|:---:|---:|:---:|:---:|:---:|---|",
    ]
    for q in qa_list:
        stl_s = (
            f"PASS (`{q['stl_qa']['euler_number']}` / `{q['stl_qa']['body_count']}`)"
            if q["stl_qa"].get("watertight_manifold_ok")
            else ("SKIP" if q["stl_qa"].get("skipped") else "FAIL")
        )
        floor = q["strict_floor_required_um"]
        floor_tag = f"名义 {floor:g}" if floor is not None else "矩形基准"
        errors = " / ".join(readback_value(q, k) for k in ("dxf", "pillars", "insert", "stl"))
        lines.append(
            f"| `{q['stem']}` | {q['n_pillars_total']} | {'YES' if q['layout_match'] else 'NO'} "
            f"| {q['min_width_all_checks_um']:.4f} ({floor_tag}) "
            f"| {q['min_gap_all_checks_um']:.4f} "
            f"| {q['n_overlaps_shapely']} / {q['n_self_intersections']} "
            f"| {errors} "
            f"| {stl_s} | {'PASS' if q['chirality_ok'] else 'FAIL'} "
            f"| **{_qa_status(q)}** | {review_status(q)} |"
        )

    lines += [
        "",
        "## 2. 工业文件完整性与手性核验明细",
        "",
    ]
    for q in qa_list:
        dq = q["dxf_qa"]
        spq = q["step_pillars_qa"]
        siq = q["step_insert_qa"]
        stq = q["stl_qa"]
        lines += [
            f"### `{q['stem']}`",
            f"- 来源 `{q['provenance']['source']}`，布局 SHA-256 `{q['layout_sha256']}`。",
            f"- 已导出格式逐柱回读 {'通过' if q['files_match'] else '未通过'}。各检查最小有效厚度 "
            f"{q['min_width_all_checks_um']:.4f} µm，最小间距 {q['min_gap_all_checks_um']:.4f} µm。",
            f"- **阵列与底板包围盒**：核心微柱包络 `X ∈ [{q['pillar_envelope_mm'][0]:.3f}, {q['pillar_envelope_mm'][1]:.3f}] mm`, `Y ∈ [{q['pillar_envelope_mm'][2]:.3f}, {q['pillar_envelope_mm'][3]:.3f}] mm`，阵列 `[-{0.5*args.scale_mm:g}, +{0.5*args.scale_mm:g}]² mm`，包络检查 {q['core_bbox_inside_domain_ok']}。底板 `[-{B:g}, +{B:g}]² mm`，`Z ∈ [-{args.base_thickness_mm:g}, +{args.pillar_height_mm:g}] mm`。",
            f"- **Gielis `m=3` 闭合与对称检查**：本器件含 `{q['gielis_m3_pillar_count']}` 根 `m=3` 异形柱，局部 `y → -y` 对称残差上限 `{q['gielis_m3_y_symmetry_max_err_mm']:.2e} mm`。",
            f"- **手性方向（对照 Fig. S2 / S3）**：{q['chirality_note']}。",
            f"- **DXF**：`{dq['size_mb']:.3f} MB`，`$INSUNITS = {dq['insunits']}`（mm），5 语义图层完整={dq['layers_complete']}，微柱实体 `{dq['pillar_entities']}`（壳层 `{dq['shell_entities']}` + 背景/核心 `{dq['bg_core_entities']}`）。",
        ]
        if not spq.get("skipped"):
            lines.append(
                f"- **STEP (Pillars Only)**：`{spq['size_mb']:.3f} MB`，AP214={spq['ap214_ok']}，mm 单位={spq['unit_mm_ok']}，`MANIFOLD_SOLID_BREP` = `{spq['manifold_solid_brep_count']}`。"
            )
        if not siq.get("skipped"):
            lines.append(
                f"- **STEP (Plugin Insert w/ Base)**：`{siq['size_mb']:.3f} MB`，AP214={siq['ap214_ok']}，mm 单位={siq['unit_mm_ok']}，`MANIFOLD_SOLID_BREP` = `{siq['manifold_solid_brep_count']}`。"
            )
        for name, step in (("柱阵", spq), ("插件", siq)):
            if step.get("prism_ok"):
                p = step["prism_qa"]
                lines.append(
                    f"- {name}三维验证覆盖 {p['solids_checked']} 个实体、{p['side_faces']} 个侧面。"
                    f"最大截面偏差 {p['max_section_error_um']:.3g} μm，"
                    f"体积和侧面积最大相对差 {p['max_volume_rel_error']:.3g}、{p['max_side_area_rel_error']:.3g}。"
                    f"OCC 默认积分最大体积差 {100*p['max_occ_raw_volume_rel_error']:.5g}%（单列诊断）。")
        if not stq.get("skipped"):
            lines.append(
                f"- **Binary STL**：`{stq['size_mb']:.3f} MB`，面片 `{stq['faces']:,}`，水密={stq['is_watertight']}，法向一致={stq['is_winding_consistent']}，`Euler = {stq['euler_number']}`，`Bodies = {stq['body_count']}`，体积 `{stq['volume_mm3']:.2f} mm³`（解析对照 `{stq['analytic_volume_mm3']:.2f} mm³`，相对差 `{stq['volume_rel_err_pct']:.4f}%`）。"
            )
        for name, row in (("DXF", dq["readback"]), ("STEP 柱阵", spq),
                          ("STEP 插件", siq), ("STL", stq.get("readback", stq))):
            if row.get("skipped"):
                lines.append(f"- {name} SKIP")
            elif row.get("error"):
                lines.append(f"- {name} 回读失败，{row['error']}")
            elif "checked_cells" in row:
                lines.append(
                    f"- {name} 回读 {row['checked_cells']} 柱，最大双向采样偏差 "
                    f"{row['max_profile_error_um']:.4f} μm，最小有效厚度 "
                    f"{row['h_eff_min_um']:.4f} μm，最小净距 {row['g_min_um']:.4f} μm。"
                )
        m = q["manufacturing"]
        lines.extend([
            f"- 工艺筛查检查 {m['checked_cells']} 根柱、{m['unique_profiles']} 个不同局部轮廓。"
            f"双侧等幅偏移的名义净距裕量为每侧 {m['bilateral_gap_margin_um']:.6f} μm。"
            f"源轮廓加密截面检出 {m['gielis_short_count']} 根 Gielis 短弦柱，"
            f"合并文件读回后共 {len(m['all_short_cells'])} 根。短弦不代表承力颈厚。",
        ])
        for probe in m["probes"]:
            state = {True: "连通", False: "存在孤立分量", None: "未证实"}[probe["fluid_connected"]]
            lines.append(
                f"- 圆盘半径 {probe['radius_um']:g} μm，侵蚀后 {probe['eroded_empty_count']} 根为空、"
                f"{probe['eroded_degenerate_count']} 根退化为线或点、"
                f"{probe['eroded_split_count']} 根分裂。流道探针中心域{state}，"
                f"最大开运算面积损失 {probe['max_opening_loss_pct']:.5f}%。")
        for label, check in (("DXF", dq["readback"]), ("STEP 柱阵", spq),
                             ("STEP 插件", siq), ("STL", stq.get("readback", stq))):
            for cell in check.get("gielis_short_cells", []):
                lines.append(f"- {label} 零基单元 {cell['cell']} 加密截面短弦 {cell['chord_um']:.5f} μm。")
        for warning in m["gielis_short_cells"]:
            lines.append(f"- 复查零基单元 {warning['cell']}，规定截面 {warning['prescribed_um']:.5f} μm，"
                         f"局部 {warning['station_axis']} 跨度 {100*warning['station_fraction']:.4g}% "
                         f"处的短弦为 {warning['chord_um']:.5f} μm。")
        lines.append("")

    (out_dir / "QA_Verification_Report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ==============================================================================
# Main CLI Entry Point
# ==============================================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Export a parametric CAD partner package (DXF, AP214 STEP, Watertight STL)."
    )
    p.add_argument("--scale-mm", type=float, default=40.0, help="Active 50x50 porous array side length in mm (default: 40.0)")
    p.add_argument("--pillar-height-mm", type=float, default=1.6, help="Vertical micropillar height H in mm (default: 1.6)")
    p.add_argument("--base-thickness-mm", type=float, default=2.0, help="Anti-warp plugin base plate thickness in mm (default: 2.0)")
    p.add_argument("--base-margin-mm", type=float, default=2.0, help="Flat mounting flange margin around active array in mm (default: 2.0)")
    p.add_argument("--chamfer-mm", type=float, default=2.0, help="Top-left (-X, +Y) 45-deg foolproof chamfer leg length in mm (default: 2.0)")
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--all-devices", action="store_true", help="All six devices and the rectangle baseline")
    selection.add_argument("--device", choices=sorted({s.device_key for s in DEFAULT_CORE_DEVICES + EXTRA_DEVICES}),
                           help="One optimized device, without the rectangular baseline")
    p.add_argument("--source", choices=("paper", "robust", "v6", "both"), default="paper",
                   help="Locked paper layouts (default), robust research specimens (40 mm / 1.6 mm only), V6, or both (paper+v6)")
    p.add_argument("--boundary", choices=("free", "matched", "both"), default="free")
    p.add_argument("--policy", choices=INSPECT_POLICIES, default="common")
    p.add_argument("--layout-npz", type=Path, help="Verify a paper_design NPZ against the named device, boundary and policy")
    p.add_argument("--jobs", type=int, default=1, help="Independent CAD processes (default 1)")
    p.add_argument("--output-dir", type=Path, help="Fresh directory under the repo or an absolute path")
    p.add_argument("--skip-step", action="store_true", help="Partial QA only, no distribution ZIP")
    p.add_argument("--skip-stl", action="store_true", help="Partial QA only, no distribution ZIP")
    p.add_argument("--replay", type=Path, help="Restore a delivery from its replay.json in a fresh directory")
    args = p.parse_args(argv)
    apply_replay(p, args, argv)
    if args.source == "robust" and (args.scale_mm, args.pillar_height_mm) != (ROBUST_SIDE_MM, ROBUST_HEIGHT_MM):
        p.error("robust archive requires --scale-mm 40 --pillar-height-mm 1.6, including replay")
    if args.layout_npz and (not args.device or args.boundary == "both" or args.source != "paper"):
        p.error("--layout-npz requires --device and a single paper boundary")
    if args.source in ("v6", "robust") and (args.boundary != "free" or args.policy != "common"):
        p.error(f"{args.source} source has no selectable paper policy or boundary")
    if args.jobs < 1 or not all(math.isfinite(x) and x > 0 for x in (
            args.scale_mm, args.pillar_height_mm, args.base_thickness_mm, args.base_margin_mm, args.chamfer_mm)):
        p.error("dimensions and job count must be positive and finite")
    if args.chamfer_mm > args.base_margin_mm:
        p.error("chamfer must fit within the flange")
    return args


def selected_specs(args):
    choices = DEFAULT_CORE_DEVICES + (EXTRA_DEVICES if args.device or args.all_devices else ())
    specs = []
    for sp in choices:
        if sp.mode == "paper_baseline_rect":
            if not args.device:
                specs.append(sp)
            continue
        if args.device and args.device != sp.device_key:
            continue
        label = sp.stem.split("_Ours")[0]
        title = sp.title_en.split(" — ")[0]
        if args.source in ("paper", "both"):
            for boundary in (("free", "matched") if args.boundary == "both" else (args.boundary,)):
                specs.append(replace(
                    sp, mode="paper_locked", boundary=boundary,
                    stem=f"{label}_MF_DCO_{args.policy}_{boundary}",
                    title_en=f"{title} — MF-DCO {args.policy} / {boundary}",
                    role_zh=f"论文 MF-DCO · {args.policy} · {boundary}",
                ))
        if args.source == "robust":
            specs.append(replace(
                sp, mode="robust_locked", boundary="",
                stem=f"{label}_Robust_2p5D",
                title_en=f"{title} — Robust 2.5D / Research only",
                role_zh="40 mm 制造稳健研究样件 · 2.5D 预测",
            ))
        if args.source in ("v6", "both"):
            specs.append(replace(sp, stem=label + "_V6", title_en=title + " — V6 control",
                                 role_zh="V6 Current_Full_CoDesign 对照"))
    return tuple(specs)


def prepare_designs(specs, args, td, controls):
    """Prepare input arrays once. Paper arrays never enter V6 matching."""
    micro, macro, cap = archived_workflow(td / "v6_mods")
    if controls["pinned_v6_commit"] != REV:
        raise ValueError("Mismatched CAD control version")
    db = paper = None
    cap_json = {"devices": {"circ_rot": {"Paper_Original": controls["baseline"]}}}
    if any(sp.mode == "ours_codesign" for sp in specs):
        folder = ensure_v6_data_dir(td)
        verify_v6_data(folder)
        db = cap.build_unified_current_strict8_db(str(folder))
        cap_json = json.loads((folder / "capstone_paper_vs_current_results.json").read_bytes())
    if any(sp.mode == "paper_baseline_rect" for sp in specs):
        paper = build_or_load_database(str(REPO_ROOT / "reproduction/data/stokes_database_50x50.npz"), N=50)
    jobs = []
    for sp in specs:
        if sp.mode == "paper_locked":
            des, ref = load_paper_layout(sp.device_key, micro, matched=sp.boundary == "matched",
                                         policy=args.policy, layout_path=args.layout_npz)
        elif sp.mode == "robust_locked":
            des, ref = load_robust_layout(sp.device_key, micro)
        else:
            des, ref = reconstruct_device_design(sp, micro, macro, cap, db, paper, cap_json)
            baseline = sp.mode == "paper_baseline_rect"
            pin = controls["baseline"] if baseline else controls["v6"][sp.device_key]
            if any(ref[k] != val for k, val in pin.items() if k != "key"):
                raise ValueError(f"Control data changed for {sp.stem}")
            ref = dict(pin, provenance=dict(
                source="Paper_Original" if baseline else "Current_Full_CoDesign",
                V6=REV, key=pin["key"], device=sp.device_key,
                metrics=[dict(mesh=20, C=pin["C_matrix"], **{k: pin[k] for k in
                              ("E_worst", "J_core_spectral", "polar_iso_gain", "polar_rot_deg")})],
            ))
        if geometry_id(des["unit_shape_id"], des["unit_params"]) != ref["provenance"]["key"]:
            raise ValueError(f"Unexpected source layout for {sp.stem}")
        jobs.append((sp, des, ref))
    return jobs


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def export_one(task):
    sp, des, ref, args, out, work = task
    check_provenance(args.run_provenance, layout_path=args.layout_npz, import_sources=IMPORT_SOURCES)
    micro, macro, _ = archived_workflow(work)
    prov = ref["provenance"]
    print(f"[START] {sp.stem} {prov['key']}", flush=True)
    layout = out / "layouts" / f"{sp.stem}.npz"
    arrays = dict(unit_shape_id=des["unit_shape_id"], unit_params=des["unit_params"],
                  shell=des["shell_mask"], key=prov["key"])
    if sp.mode == "paper_locked":
        arrays.update(idx=des["idx"], **{k: prov[k] for k in ("arm", "stage", "policy", "limit_method")})
    elif sp.mode == "robust_locked":
        arrays.update({k: prov[k] for k in ("source", "archive_commit", "source_variant",
                                             "target_scale_mm", "target_height_mm", "tolerance_um")})
        arrays.update(metrics_sha256=prov["archive_sha256"]["robust_40mm_metrics.json"],
                      reconfirm_sha256=prov["archive_sha256"]["cad_reconfirm.json"])
    np.savez_compressed(layout, **arrays)
    with np.load(layout, allow_pickle=False) as frozen:
        if not all(np.array_equal(frozen[k], value) for k, value in arrays.items()):
            raise ValueError(f"Serialized layout mismatch for {sp.stem}")

    files = [layout]
    dense, dxf_cache, stl_cache, splines = {}, {}, {}, {}
    dims = (args.scale_mm, args.pillar_height_mm, args.base_thickness_mm,
            args.base_margin_mm, args.chamfer_mm)
    dxf = out / "DXF" / f"{sp.stem}.dxf"
    export_device_dxf(dxf, sp, des, micro, dims[0], *dims[3:], dense, dxf_cache)
    files.append(dxf)
    step_paths = [None, None]
    schema = {}
    if not args.skip_step:
        for i, suffix in enumerate(("pillars_only_compound", "plugin_insert_with_base")):
            path = out / "STEP" / f"{sp.stem}_{suffix}.step"
            stats = export_device_step(path, sp, des, micro, *dims, bool(i), dense, splines)
            schema[("step_pillars_qa", "step_insert_qa")[i]] = stats["schema"]
            step_paths[i] = path
            files.append(path)
    stl = stl_info = None
    if not args.skip_stl:
        stl = out / "STL" / f"{sp.stem}_plugin_insert_with_base.stl"
        stl_info = export_device_stl(stl, des, micro, *dims, dense, stl_cache)
        files.append(stl)
    print(f"[READBACK] {sp.stem}", flush=True)
    qa = run_device_qa(sp, des, ref, micro, macro, *dims, dxf, *step_paths,
                       stl, stl_info, dense, dxf_cache, stl_cache)
    for key, method in schema.items():
        qa[key]["schema_action"] = method
    qa["complete"] = not (args.skip_step or args.skip_stl)
    qa["worker_source_sha256"] = args.run_provenance["source_sha256"]
    qa["run_sha256"] = args.run_provenance["run_sha256"]
    print(f"[QA] {sp.stem} pass={qa['overall_qa_pass']} "
          f"min width={qa['min_width_all_checks_um']:.4f} gap={qa['min_gap_all_checks_um']:.4f} um", flush=True)
    prefix = out / "previews" / f"{sp.stem}_{args.scale_mm:g}mm_blueprint"
    png, pdf = Path(f"{prefix}.png"), Path(f"{prefix}.pdf")
    render_device_blueprint(png, pdf, sp, des, qa, ref, micro, *dims, dense, dxf_cache)
    files.extend((png, pdf))
    check_provenance(args.run_provenance, layout_path=args.layout_npz, import_sources=IMPORT_SOURCES)
    qa["sha256"] = {p.relative_to(out).as_posix(): file_sha256(p) for p in files}
    (out / "checks" / f"{sp.stem}.json").write_text(json.dumps(qa, indent=2, allow_nan=False) + "\n",
                                                    encoding="utf8")
    return qa


def main(argv: list[str] | None = None) -> int:
    t0 = time.time()
    args = parse_args(argv)
    args._import_sources = IMPORT_SOURCES
    args.run_provenance = capture_provenance(REV, layout_path=args.layout_npz, import_sources=IMPORT_SOURCES,
                                             include_v6=args.source in ("v6", "both"),
                                             include_robust=args.source == "robust")
    specs = selected_specs(args)
    name = f"CAD_Package_{args.scale_mm:g}mm_{args.source}"
    if args.source not in ("v6", "robust"):
        name += f"_{args.policy}_{args.boundary}"
    name += "_all" if args.all_devices else "_" + (args.device or "core")
    out = REPO_ROOT / (args.output_dir or Path("output", name))
    if ((out.exists() and any(out.iterdir())) or any(p.exists() for p in zip_paths(out))):
        raise FileExistsError(f"Use a fresh --output-dir to keep previous deliveries separate: {out}")
    controls = json.loads((REPO_ROOT / "verification/data/cad_controls.json").read_bytes())
    print(f"[CAD] {out} | {len(specs)} designs | Gmsh {gmsh.__version__}", flush=True)
    with tempfile.TemporaryDirectory(prefix="hydrometa_cad_") as td:
        work = Path(td)
        prepared = prepare_designs(specs, args, work, controls)
        check_provenance(args.run_provenance, layout_path=args.layout_npz, import_sources=IMPORT_SOURCES)
        out.mkdir(parents=True, exist_ok=True)
        write_replay(out, args, prepared)
        for folder in ("layouts", "checks", "DXF", "STEP", "STL", "previews"):
            (out / folder).mkdir()
        tasks = [(*job, args, out, work / "v6_mods") for job in prepared]
        if args.jobs == 1:
            reports = list(map(export_one, tasks))
        else:
            with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks))) as pool:
                reports = list(pool.map(export_one, tasks))
    hyd = compute_hydraulic_table(args.scale_mm, args.pillar_height_mm, {
        "a1_micro_brinkman_depth": {"by_depth": {"160um": controls["track_a_160um"]}}})
    check_provenance(args.run_provenance, layout_path=args.layout_npz, import_sources=IMPORT_SOURCES)
    return finish_package(out, specs, args, reports, hyd, t0)


def finish_package(out, specs, args, reports, hyd, t0):
    write_qa_report(out, reports, args, hyd)
    if not all(q["overall_qa_pass"] for q in reports):
        print("[FAIL] QA failed. No distribution ZIP written.", file=sys.stderr)
        return 1
    if not all(q["complete"] for q in reports):
        print("[PARTIAL] Skipped formats. No distribution ZIP written.")
        return 0
    qa_map = {q["stem"]: q for q in reports}

    def write_readme(step_names):
        write_partner_readme(out, specs, qa_map, args, hyd, step_names)

    info = package_delivery(out, specs, args, write_readme)
    print(f"[PASS] {len(reports)} designs in {time.time()-t0:.1f}s | {info}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
