"""Recheck selected MF-DCO layouts against 320-point TOMAS contours.

Run from the repository root with python -m verification.check_mfdco_clearance WORK.
Only cases with a final M25 record are read. Cell indices are zero-based (x, y).
"""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np

from reproduction.geometry import device_region_masks, unit_centroids_mm
from .study_lattice_mfdco import archived_workflow


N_PTS = 320
ANGLES = np.arange(32) * (np.pi / 32)
DIRECTIONS = np.stack((np.cos(ANGLES), np.sin(ANGLES)))


def _neighbors(shape):
    """All unordered horizontal, vertical and diagonal neighbours, including background."""
    xy = np.indices(shape).reshape(2, -1).T
    steps = np.array([[1, 0], [0, 1], [1, 1], [1, -1]])
    a = np.repeat(xy, len(steps), axis=0)
    b = a + np.tile(steps, (len(xy), 1))
    keep = np.all((b >= 0) & (b < shape), axis=1)
    return a[keep], b[keep]


def _minimum(grid, pairs, polygon, micro):
    rows, inverse = np.unique(grid, return_inverse=True)
    labels = inverse.reshape(grid.shape)
    polys, lo, hi = zip(*(polygon(i) for i in rows))
    lo, hi = np.asarray(lo), np.asarray(hi)
    a, b = pairs
    u, v = labels[tuple(a.T)], labels[tuple(b.T)]
    shift = b - a
    # Every 1D projection gap is a lower bound on Euclidean distance, also
    # for nonconvex polygons. Multiple axes quickly reject oblique neighbours.
    offset = shift @ DIRECTIONS
    lower = np.maximum(lo[u] - hi[v] - offset, lo[v] + offset - hi[u]).max(axis=1)
    best, winner = np.inf, None
    for j in np.argsort(lower, kind="stable"):
        if lower[j] >= best:
            break
        d = micro.poly_min_distance(polys[u[j]], polys[v[j]] + shift[j])
        if d < best:
            best, winner = d, j
    if not best < 1.:
        raise ValueError("The neighbour bound could not certify the minimum")
    gap = float(best * micro.PITCH_UM)
    return dict(min_gap_um=gap, pass_8um=gap >= 8., n_pts=N_PTS,
                closest_cells=[a[winner].tolist(), b[winner].tolist()])


def check_all(work: Path) -> dict:
    """Return one geometry-only audit per completed case in the panel and full catalog."""
    work = Path(work).resolve()
    micro, _, _ = archived_workflow(work)
    xy = unit_centroids_mm()
    pairs = _neighbors(xy[0].shape)
    bg = np.zeros(9)
    bg[:2] = micro.BG_PILLAR_W
    result = {}
    for folder in (work, work / "full"):
        cases = sorted(folder.glob("*_final.json"))
        if not cases:
            continue
        with np.load(folder / "geometry.npz") as db:
            sid, params = db["shape_id"], db["params"]

        @lru_cache(maxsize=None)
        def polygon(i):
            shape, p = (0, bg) if i == -1 else (int(sid[i]), params[i])
            poly = micro.shape_world_polygon(shape, p, 0., 0., n_pts=N_PTS)
            # Strict cell containment rules out segment crossings and bounds
            # distances to all non-neighbours from below by one pitch.
            if not np.all(np.abs(poly) < .5):
                raise ValueError(f"Contour outside its cell in {folder}, row {i}")
            proj = poly @ DIRECTIONS
            return poly, proj.min(axis=0), proj.max(axis=0)

        for file in cases:
            case = json.loads(file.read_text(encoding="utf8"))
            tag = f"{case['device']}_{case['model']}"
            if tag in result or file.name != f"{tag}_final.json":
                raise ValueError(f"Duplicate or inconsistent case name: {file}")
            shell = device_region_masks(*xy, case["device"])[1]
            layouts = np.load(folder / f"{tag}_layout.npy")
            stage = case["selected"] - 1
            if layouts.shape != (2, shell.sum()) or stage not in (0, 1):
                raise ValueError(f"Invalid selected layout: {tag}")
            idx = layouts[stage]
            digest = hashlib.sha256(idx.tobytes()).hexdigest()
            if (digest != case["passes"][stage]["layout_sha256"] or
                    idx.dtype.kind not in "iu" or np.any((idx < 0) | (idx >= len(sid)))):
                raise ValueError(f"Invalid geometry indices or layout hash: {tag}")
            grid = np.full(shell.shape, -1, dtype=int)
            grid[shell] = idx
            audit = _minimum(grid, pairs, polygon, micro)
            audit["gap_48_um"] = case["M25"]["min_clearance_um"]
            result[tag] = audit
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    print(json.dumps(check_all(parser.parse_args().workspace), indent=2, allow_nan=False))
