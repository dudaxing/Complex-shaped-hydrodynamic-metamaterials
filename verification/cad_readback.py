"""Independent per-cell checks of reloaded DXF entities and STL extrusion walls.

The geometry reference is the locked shape array, not the CAD fitting cache.
Distances are in mm internally. Reported profile errors are discrete symmetric
Hausdorff distances between boundaries, not certified continuous curve bounds.
"""

from __future__ import annotations

import numpy as np
import shapely as shp


_SHELL = "02_PILLARS_SHELL"
_BACKGROUND = "03_PILLARS_BG_AND_CORE"
FLOOR_TOLERANCE_UM = 0.05
_ARC_SAG_MM = 1e-5


def array_layer(scale_mm):
    """Keep the original layer for 40 mm tooling only."""
    return "00_ACTIVE_ARRAY_40MM_BOX" if scale_mm == 40. else "00_ACTIVE_ARRAY_BOX"


def profile_thickness_um(sid, local_mm):
    """Measure the repository's sampled feature rule on a local XY polygon.

    For Gielis, check each disjoint solid chord separately at nine x and five y
    stations. This samples the central 70% rather than the tips of the profile.
    """
    pts = np.asarray(local_mm)
    span = np.ptp(pts, axis=0)
    if sid in (0, 2):
        return float(1000 * min(span))
    best = min(span) if sid == 5 else np.inf
    cuts = ((0, 9), (1, 5)) if sid == 5 else ((0, 9),)
    for axis, count in cuts:
        x, y = pts[:, axis], pts[:, 1 - axis]
        u, v = np.roll(x, -1), np.roll(y, -1)
        stations = x.min() + np.linspace(.15, .85, count) * span[axis]
        # Half-open edges count a crossing through a polygon vertex only once.
        row, k = np.nonzero((x <= stations[:, None]) != (u <= stations[:, None]))
        counts = np.bincount(row, minlength=count)
        if np.any((counts < 2) | (counts % 2 != 0)):
            return 0.0
        z = y[k] + (stations[row] - x[k]) * (v[k] - y[k]) / (u[k] - x[k])
        z = z[np.lexsort((z, row))]
        if sid == 5:
            widths = z[1::2] - z[0::2]
        else:
            end = counts.cumsum()
            widths = z[end - 1] - z[end - counts]
        best = min(best, widths.min())
    return float(1000 * best)


def _profile_error_um(a, b):
    """Discrete, bidirectional vertex-to-segment distance for closed loops."""
    if len(a) * len(b) < 1_200_000:
        return 1000 * shp.hausdorff_distance(shp.LinearRing(a), shp.LinearRing(b))

    # The dense STEP wire can have thousands of samples. Indexing the edges
    # avoids a quadratic scan without simplifying either boundary.
    def directed(vertices, boundary):
        segments = np.stack([boundary, np.roll(boundary, -1, axis=0)], axis=1)
        tree = shp.STRtree(shp.linestrings(segments))
        _, distances = tree.query_nearest(
            shp.points(vertices), return_distance=True, all_matches=False
        )
        return distances.max()

    return 1000 * max(directed(a, b), directed(b, a))


def audit_profiles(profiles, des, micro, scale_mm, tolerance_um):
    """Check (world XY in mm, optional DXF layer) loops in arbitrary order.

    A structural failure raises ValueError. A finite profile outside the
    permitted deviation is reported with its location and fails the check.
    Manufacturing floors are applied separately by the caller.
    """
    n = len(des["unit_shape_id"])
    pitch = scale_mm / n
    polygons = np.full((n, n), None, dtype=object)
    worst, thinnest = -1., np.inf
    worst_cell = thin_cell = None
    failures = []
    gielis_short = []
    gielis_min = None
    for xy, layer in profiles:
        if not np.isfinite(xy).all() or len(xy) < 3:
            raise ValueError("Invalid profile coordinates")
        lo = (xy.min(axis=0) + scale_mm / 2) / pitch
        hi = (xy.max(axis=0) + scale_mm / 2) / pitch
        i, j = map(int, np.floor(lo))
        if (np.any(lo <= 0) or np.any(hi >= n) or
                np.any(lo <= (i, j)) or np.any(hi >= (i + 1, j + 1))):
            raise ValueError(f"Profile outside cell ({i}, {j})")
        if polygons[i, j] is not None:
            raise ValueError(f"Duplicate profile at ({i}, {j})")
        shell = des["shell_mask"][i, j]
        if layer is not None and layer != (_SHELL if shell else _BACKGROUND):
            raise ValueError(f"Incorrect machining layer at ({i}, {j})")
        poly = shp.Polygon(xy)
        if not poly.is_valid or poly.area <= 0:
            raise ValueError(f"Invalid polygon at ({i}, {j})")
        polygons[i, j] = poly

        # Undo translation and rotation in the original, unreflected XY frame.
        sid = int(des["unit_shape_id"][i, j])
        p = des["unit_params"][i, j]
        c, s = np.cos(p[2]), np.sin(p[2])
        center = (np.array([i, j]) + .5) * pitch - scale_mm / 2
        local = (xy - center) @ np.array([[c, -s], [s, c]])
        ref = micro.shape_local_polygon(sid, p, n_pts=2880) * pitch
        err = _profile_error_um(local, ref)
        if not np.isfinite(err):
            raise ValueError(f"Invalid profile distance at ({i}, {j})")
        if err > worst:
            worst, worst_cell = float(err), [i, j]
        if err > tolerance_um:
            failures.append(dict(cell=[i, j], error_um=float(err)))
        if shell:
            thickness = profile_thickness_um(sid, local)
            if thickness < thinnest:
                thinnest, thin_cell = thickness, [i, j]
            if sid == 5:
                from .cad_manufacturing import gielis_chord_um
                chord = gielis_chord_um(local)
                gielis_min = chord if gielis_min is None else min(chord, gielis_min)
                if chord < 100*pitch - FLOOR_TOLERANCE_UM:
                    gielis_short.append(dict(cell=[i, j], chord_um=chord))

    if shp.is_missing(polygons).any() or thin_cell is None:
        raise ValueError("Missing pillar or empty shell")
    # Strict containment and one polygon per cell exclude identical duplicates.
    # Check all cells, including background and diagonal neighbours.
    ids, distance = shp.STRtree(polygons.ravel()).query_nearest(
        polygons.ravel(), return_distance=True, exclusive=True, all_matches=False
    )
    idx = distance.argmin()
    gap = float(distance[idx] * 1000)
    return dict(
        ok=bool(worst <= tolerance_um and gap > 0 and thinnest > 0),
        checked_cells=n * n, max_profile_error_um=worst, max_profile_error_cell=worst_cell,
        gielis_min_chord_um=gielis_min, gielis_short_cells=sorted(gielis_short, key=lambda x: x["cell"]),
        profile_failures=len(failures), profile_failure_examples=failures[:10],
        profile_tolerance_um=tolerance_um, h_eff_min_um=thinnest, h_eff_min_cell=thin_cell,
        g_min_um=gap, g_min_pair=[list(divmod(int(k), n)) for k in ids[:, idx]],
        overlaps=int(np.count_nonzero(distance == 0)),
    )


def _dxf_xy(e):
    """Read untransformed planar loops, with bulge arcs interpreted by ezdxf."""
    kind = e.dxftype()
    if kind not in ("ELLIPSE", "CIRCLE", "LWPOLYLINE"):
        raise ValueError(f"Unexpected machining entity {kind}")
    if tuple(e.dxf.extrusion) != (0., 0., 1.) or getattr(e.dxf, "thickness", 0.) != 0.:
        raise ValueError("Non-planar machining geometry")
    if kind in ("ELLIPSE", "CIRCLE"):
        coords = np.asarray([tuple(p) for p in e.flattening(_ARC_SAG_MM)])
        if np.any(coords[:, 2]) or np.linalg.norm(coords[0] - coords[-1]) > 1e-9:
            raise ValueError("Open or non-planar ellipse")
        return coords[:-1, :2]
    if not e.closed or e.dxf.elevation or e.has_width:
        raise ValueError("Expected closed zero-width machining polyline")
    if not e.has_arc:
        return np.asarray(e.get_points("xy"))
    if any(b < 0 for b, in e.get_points("b")):
        raise ValueError("Unsupported clockwise bulge")
    parts = []
    for edge in e.virtual_entities():
        if edge.dxftype() == "ARC":
            parts.extend(tuple(v)[:2] for v in list(edge.flattening(_ARC_SAG_MM))[:-1])
        else:
            parts.append(tuple(edge.dxf.start)[:2])
    return np.asarray(parts)


def audit_dxf(doc, des, micro, scale_mm, base_poly):
    """Audit the modelspace of a reloaded DXF, including the asymmetric base."""
    try:
        if doc.header.get("$INSUNITS") != 4:
            raise ValueError("DXF must use millimetres")
        outlines, profiles = [], []
        for e in doc.modelspace():
            layer = e.dxf.layer
            if layer in (_SHELL, _BACKGROUND):
                profiles.append((_dxf_xy(e), layer))
            elif layer == array_layer(scale_mm) and e.dxftype() == "LWPOLYLINE":
                outlines.append(shp.Polygon(_dxf_xy(e)))
        half = scale_mm / 2
        if len(outlines) != 2 or not all(
            any(o.equals(poly) for o in outlines)
            for poly in (shp.Polygon(base_poly), shp.box(-half, -half, half, half))
        ):
            raise ValueError("DXF array or base outline mismatch")
        return audit_profiles(profiles, des, micro, scale_mm, .5)
    except ValueError as exc:
        return dict(ok=False, error=str(exc))


def _stl_walls(triangles, bottom, top):
    """Reconstruct closed wall cycles from paired vertical extrusion triangles."""
    z = triangles[:, :, 2]
    walls = triangles[(z.min(axis=1) == bottom) & (z.max(axis=1) == top)]
    if not len(walls):
        raise ValueError("Missing vertical walls")
    # Each triangle must have a vertical edge and a projected horizontal edge.
    # The lower and upper projected edges must match with opposite directions.
    xy = walls[:, :, :2]
    next_xy = np.roll(xy, -1, axis=1)
    same_xy = (xy == next_xy).all(axis=2)
    same_z = walls[:, :, 2] == np.roll(walls[:, :, 2], -1, axis=1)
    if (np.any(same_xy.sum(axis=1) != 1) or np.any(same_z.sum(axis=1) != 1)
            or np.any(same_z & same_xy)):
        raise ValueError("STL wall is not a vertical extrusion")
    lower = walls[:, :, 2][same_z] == bottom
    starts, ends = xy[same_z], next_xy[same_z]

    def edges(a, b):
        return {(tuple(x), tuple(y)) for x, y in zip(a, b)}

    segments = edges(starts[lower], ends[lower])
    nxt = dict(segments)
    if len(nxt) * 2 != len(walls) or segments != edges(ends[~lower], starts[~lower]):
        raise ValueError("STL top and bottom edge sets differ")
    while nxt:
        first = point = next(iter(nxt))
        loop = []
        while True:
            loop.append(point)
            if point not in nxt:
                raise ValueError("Unclosed STL extrusion wall")
            point = nxt.pop(point)
            if point == first:
                break
        yield np.asarray(loop)


def audit_stl(mesh, des, micro, scale_mm, base_poly, pillar_height_mm, base_thickness_mm):
    """Check both wall ends of the reloaded binary STL, independently of cap order."""
    try:
        triangles = np.asarray(mesh.triangles)
        # Binary STL stores coordinates as float32.
        bottom, top = map(float, np.float32([-base_thickness_mm, pillar_height_mm]))
        z = triangles[:, :, 2]
        if (not np.isfinite(triangles).all() or not np.isin(z, [bottom, 0., top]).all()
                or np.any((z.min(axis=1) == bottom) & (z.max(axis=1) == top))):
            raise ValueError("Unexpected STL extrusion levels")
        bases = list(_stl_walls(triangles, bottom, 0.))
        if len(bases) != 1 or not shp.Polygon(bases[0]).equals(shp.Polygon(np.float32(base_poly))):
            raise ValueError("STL base outline mismatch")
        profiles = ((xy, None) for xy in _stl_walls(triangles, 0., top))
        return audit_profiles(profiles, des, micro, scale_mm, 1.)
    except ValueError as exc:
        return dict(ok=False, error=str(exc))
