"""Measure the deformed dense outlines of all locked 40 mm arrays.

Run python -B -m verification.tol_clearance --workers 2 from the project root.
All distances in the CSV are micrometres. A failure uses the existing 0.05 um
numerical tolerance. The counts below the nominal limit do not use that allowance.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import os
from pathlib import Path
import tempfile
from time import perf_counter

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

from .neighbor_fields import geometry_id
from .study_lattice_mfdco import DATA, archived_workflow
from .tol_flow import GEOMETRY, SAMPLES, layout_ids
from .tol_layouts import load_layouts


PITCH = 800.
FLOOR = 80.
REPORT = DATA / "tol_clearance.csv"
# Conservative pruning only. No epsilon is subtracted from measured distances.
PRUNE_EPS = 1.e-8


def _pairs(shape):
    """Four forward offsets cover all unordered pairs in the Moore neighbourhood."""
    index = np.arange(np.prod(shape)).reshape(shape)
    blocks = []
    for i, j in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a = index[:shape[0]-i, max(-j, 0):shape[1]-max(j, 0)].ravel()
        b = index[i:, max(j, 0):shape[1]+min(j, 0)].ravel()
        blocks.append(np.column_stack((a, b, np.full_like(a, i), np.full_like(a, j))))
    return np.vstack(blocks).T


class _Catalogue:
    """Rotated profiles and exact polygon distances shared across all layouts."""
    def __init__(self, wall, keys):
        from .cad_readback import profile_thickness_um

        angles = np.arange(24)*np.pi/24
        self.axes = np.stack([np.cos(angles), np.sin(angles)])
        self.vertices = []
        self.widths = np.empty(len(keys))
        self.lo = np.empty((len(keys), len(angles)))
        self.hi = np.empty_like(self.lo)
        self.bbox = np.empty((len(keys), 2, 2))
        for k, (kind, raw) in enumerate(keys):
            p = np.frombuffer(raw, dtype=np.float64)
            local = wall.shape_local_polygon(kind, p)
            self.widths[k] = profile_thickness_um(kind, local*(PITCH/1000))
            c, s = np.cos(p[2]), np.sin(p[2])
            xy = (local @ np.array([[c, s], [-s, c]]))*PITCH
            self.vertices.append(xy)
            self.bbox[k] = xy.min(0), xy.max(0)
            projections = xy @ self.axes
            self.lo[k], self.hi[k] = projections.min(0), projections.max(0)
        if not np.isfinite(self.widths).all() or not (abs(self.bbox) < PITCH/2).all():
            raise ValueError("Nonfinite width or a deformed pillar outside its own open cell")

    def measure(self, grid, exact):
        from .cad_readback import FLOOR_TOLERANCE_UM

        threshold = FLOOR-FLOOR_TOLERANCE_UM
        positions = np.column_stack(np.unravel_index(np.arange(grid.size), grid.shape))
        centers = (positions+.5)*PITCH
        ids = grid.ravel()
        h = self.widths[ids]
        hi = int(h.argmin())
        left = self.bbox[ids, 0]+centers
        right = np.array(grid.shape)*PITCH-(self.bbox[ids, 1]+centers)
        walls = np.minimum(left, right).min(1)
        wi = int(walls.argmin())

        # Orthogonal projection onto any unit axis is nonexpansive. Hence
        # the largest interval gap across the axes is a lower bound, even for
        # nonconvex profiles. Only the final GEOS distance is a measurement.
        a, b, di, dj = _pairs(grid.shape)
        u, v = ids[a], ids[b]
        shift = (np.column_stack((di, dj))*PITCH) @ self.axes
        lower = np.maximum(self.lo[u]-self.hi[v]-shift, self.lo[v]+shift-self.hi[u]).max(1)
        best = np.inf
        below, failed, affected = 0, 0, set()
        for k in np.argsort(lower, kind="stable"):
            if lower[k] > max(best, FLOOR)+PRUNE_EPS:
                break
            gap = exact(u[k], v[k], di[k], dj[k])
            if gap < best:
                best, gi = gap, k
            if gap < FLOOR:
                below += 1
            if gap < threshold:
                failed += 1
                affected.update((a[k], b[k]))
        # All non-neighbours have an intervening cell strip and are farther
        # apart than one pitch. Verify the measured minimum is already closer.
        if not 0 < best < PITCH:
            raise ValueError("Unable to certify the nearest pair from neighbouring cells")
        return dict(
            h_min_um=h[hi], h_i=positions[hi, 0], h_j=positions[hi, 1],
            h_below_80=np.count_nonzero(h < FLOOR), h_fail=np.count_nonzero(h < threshold),
            g_min_um=best, g_i=positions[a[gi], 0], g_j=positions[a[gi], 1],
            g_other_i=positions[b[gi], 0], g_other_j=positions[b[gi], 1],
            g_below_80=below, g_fail=failed, g_fail_pillars=len(affected),
            wall_min_um=walls[wi], wall_i=positions[wi, 0], wall_j=positions[wi, 1],
            qa_ok=int(h[hi] >= threshold and best >= threshold))

def _measure_all(wall, keys, grids):
    from shapely import Polygon

    catalog = _Catalogue(wall, keys)

    @lru_cache(maxsize=None)
    def exact(u, v, i, j):
        first = Polygon(catalog.vertices[u])
        second = Polygon(catalog.vertices[v]+PITCH*np.array([i, j]))
        return first.distance(second)

    return {name: catalog.measure(grid, exact) for name, grid in grids.items()}


def _batch(names):
    from .tol_geometry import ProcessWall

    layouts = load_layouts()
    keys, ids = layout_ids(layouts)
    grids = {name: ids[name].reshape(sid.shape) for name, (sid, _) in layouts.items()}
    digests = {name: geometry_id(*value) for name, value in layouts.items()}
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        micro = archived_workflow(Path(temp))[0]
        for name in names:
            start = perf_counter()
            b, r, s = GEOMETRY[name]
            wall = ProcessWall(micro, b, r, s, pitch_um=PITCH, samples=SAMPLES)
            results = _measure_all(wall, keys, grids)
            for (device, variant), measurements in results.items():
                rows.append(dict(device=device, variant=variant, geometry=name, bias_um=b,
                                 radius_um=r, shrink=s, layout_sha256=digests[device, variant],
                                 **measurements))
            print(name, len(results), round(perf_counter()-start, 2), "s", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    names = list(GEOMETRY)
    if args.workers == 1:
        rows = _batch(names)
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            rows = [r for batch in pool.map(_batch, (names[::2], names[1::2])) for r in batch]
        rows.sort(key=lambda r: names.index(r["geometry"]))
    with args.output.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} clearance records to {args.output}")


if __name__ == "__main__":
    main()
