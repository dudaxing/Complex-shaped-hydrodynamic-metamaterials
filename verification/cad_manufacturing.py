"""Planar disk-probe screens on the locked dense CAD source, separate from process qualification.

The two probes describe a geometric sensitivity analysis. No printer accuracy,
shrinkage law, mechanical neck strength or minimum tool radius is assumed.
"""
from __future__ import annotations

import math

import numpy as np
import shapely as shp

from .cad_readback import FLOOR_TOLERANCE_UM, _profile_error_um, profile_thickness_um


PROBE_FRACTIONS = (.025, .05)
QUAD_SEGS = 48


def _chord(local_mm):
    """Pair all half-open crossings, retaining the shortest individual solid chord."""
    points = np.asarray(local_mm, dtype=float)
    best = None
    for axis, count in ((0, 65), (1, 33)):
        x, y = points[:, axis], points[:, 1-axis]
        u, v = np.roll(x, -1), np.roll(y, -1)
        fractions = np.linspace(.15, .85, count)
        stations = x.min() + fractions * np.ptp(x)
        row, k = np.nonzero((x <= stations[:, None]) != (u <= stations[:, None]))
        sizes = np.bincount(row, minlength=count)
        if np.any((sizes < 2) | (sizes % 2 != 0)):
            raise ValueError("Invalid crossing count in the dense Gielis screen")
        along = y[k] + (stations[row] - x[k]) * (v[k] - y[k]) / (u[k] - x[k])
        order = np.lexsort((along, row))
        chords = along[order].reshape(-1, 2)
        widths = chords[:, 1] - chords[:, 0]
        i = int(widths.argmin())
        s = row[order[2*i]]
        if best is None or widths[i]*1000 < best["chord_um"]:
            best = dict(chord_um=float(widths[i]*1000), station_axis="xy"[axis],
                        station_fraction=float(fractions[s]), station_um=float(stations[s]*1000),
                        interval_um=(chords[i]*1000).tolist(), crossings=int(sizes[s]))
    return best


def gielis_chord_um(local_mm):
    """Shortest sampled segment on 65 vertical and 33 horizontal central stations."""
    return _chord(local_mm)["chord_um"]


def _opening(points, poly, radius_mm, shape):
    """Return components, collapsed core flag, cavity count, area loss (%) and displacement (um)."""
    if shape in (0, 2):
        # A closed disk exactly inscribed in a rectangle or capsule leaves a
        # segment (or a point). GEOS polygonal erosion loses this entire set.
        w, h = np.ptp(points, axis=0)
        clearance = float(min(w, h) - 2*radius_mm)
        collapsed = abs(clearance) <= 32 * math.ulp(2*radius_mm)
        if clearance < 0 and not collapsed:
            return 0, False, 0, 100., None
        if shape == 2:
            return 1, collapsed, 0, 0., 0.
        loss = 100*(4-math.pi)*radius_mm**2 / (w*h)
        return 1, collapsed, 0, float(loss), 1000*(math.sqrt(2)-1)*radius_mm

    inner = poly.buffer(-radius_mm, quad_segs=QUAD_SEGS)
    expanded = poly.buffer(radius_mm, quad_segs=QUAD_SEGS)
    if not inner.is_valid or not expanded.is_valid or expanded.geom_type != "Polygon":
        raise ValueError("Invalid probe offset")
    holes = len(expanded.interiors)
    if inner.is_empty:
        return 0, False, holes, 100., None
    opened = inner.buffer(radius_mm, quad_segs=QUAD_SEGS)
    if opened.is_empty or not opened.is_valid:
        raise ValueError("Invalid disk opening")
    # The exact opening is contained in the input. Finite round joins can
    # introduce small overshoots, so measure D minus the opening explicitly.
    loss = 100. * poly.difference(opened).area / poly.area
    if opened.geom_type == "Polygon" and not opened.interiors:
        deviation = _profile_error_um(points, np.asarray(opened.exterior.coords)[:-1])
    else:
        deviation = 1000. * shp.hausdorff_distance(poly.boundary, opened.boundary)
    if not math.isfinite(loss) or not math.isfinite(deviation):
        raise ValueError("Nonfinite opening measurements")
    return int(shp.get_num_geometries(inner)), False, holes, float(loss), float(deviation)


def _probe_summary(profiles, index, radius_um, gap_um, wall_um):
    empty, split, degenerate, cavities = [], [], [], []
    loss_max, deviation_max = -1., None
    loss_at = deviation_at = None
    for cells, measures in profiles:
        count, collapsed, holes, loss, deviation = measures[index]
        if not count:
            empty.extend(cells)
        if count > 1:
            split.extend(cells)
        if collapsed:
            degenerate.extend(cells)
        if holes:
            cavities.extend(cells)
        if loss > loss_max:
            loss_max, loss_at = loss, cells[0]
        if deviation is not None and (deviation_max is None or deviation > deviation_max):
            deviation_max, deviation_at = deviation, cells[0]
    # Sufficient test for probe-center connectivity in the rectangular array.
    # A closed wall excludes an additional r of the domain, even at the ports.
    # If the inflated obstacles are disjoint and internal, their Jordan
    # boundaries leave one outer component plus any trapped cavities.
    pair_gap, wall_gap = gap_um - 2*radius_um, wall_um - 2*radius_um
    connected = not cavities if min(pair_gap, wall_gap) > 0 else None
    return dict(
        radius_um=radius_um, eroded_empty_count=len(empty), eroded_empty_cells=empty,
        eroded_split_count=len(split), eroded_split_cells=split,
        eroded_degenerate_count=len(degenerate), eroded_degenerate_cells=degenerate,
        positive_area_core_ok=not empty and not degenerate,
        max_opening_loss_pct=loss_max, max_opening_loss_cell=loss_at,
        max_opening_deviation_um=deviation_max, max_opening_deviation_cell=deviation_at,
        pair_gap_remaining_um=pair_gap, wall_gap_remaining_um=wall_gap,
        dilated_cavity_cells=cavities, fluid_connected=connected,
        topology_ok=not empty and not split and connected is True,
    )


def audit_manufacturing(des, micro, pitch_mm, min_gap_um):
    """Evaluate every pillar. min_gap_um must include the dense source pair distances.

    Rotation preserves all local disk operations. The distances to the four
    external walls are evaluated after rotating and translating each copy.
    """
    sid, params = des["unit_shape_id"], des["unit_params"]
    if (sid.ndim != 2 or min(sid.shape) == 0 or params.shape[:2] != sid.shape
            or not np.isfinite(params).all() or not math.isfinite(min_gap_um)
            or not math.isfinite(pitch_mm) or pitch_mm <= 0):
        raise ValueError("Invalid manufacturing geometry or dimensions")
    floor_um = float(pitch_mm*100)
    radii = [float(pitch_mm*1000*f) for f in PROBE_FRACTIONS]
    groups = {}
    for i, j in np.ndindex(sid.shape):
        p = params[i, j]
        key = (int(sid[i, j]), *p[:2], *p[3:])
        groups.setdefault(key, []).append([i, j])

    profiles, short = [], []
    wall_um, extent, shortest = math.inf, np.asarray(sid.shape)*pitch_mm, None
    for key, cells in groups.items():
        shape = key[0]
        p = params[tuple(cells[0])]
        points = micro.shape_local_polygon(shape, p, n_pts=2880) * pitch_mm
        poly = shp.Polygon(points)
        if not poly.is_valid or poly.area <= 0:
            raise ValueError(f"Invalid dense profile at {cells[0]}")
        for i, j in cells:
            theta = params[i, j, 2]
            c, s = math.cos(theta), math.sin(theta)
            xy = points @ np.array([[c, s], [-s, c]]) + np.array([i+.5, j+.5])*pitch_mm
            wall_um = min(wall_um, float(min(xy.min(), (extent-xy).min())*1000))
        measures = [_opening(points, poly, r/1000., shape) for r in radii]
        if shape == 5:
            chord = _chord(points)
            if shortest is None or chord["chord_um"] < shortest:
                shortest = chord["chord_um"]
            if chord["chord_um"] < floor_um - FLOOR_TOLERANCE_UM:
                prescribed = profile_thickness_um(shape, points)
                short.extend(dict(cell=cell, prescribed_um=prescribed, **chord,
                                  opening_loss_pct=measures[-1][3], opening_deviation_um=measures[-1][4])
                             for cell in cells)
        profiles.append((cells, measures))

    probes = [_probe_summary(profiles, k, r, float(min_gap_um), wall_um) for k, r in enumerate(radii)]
    return dict(
        checked_cells=int(sid.size), unique_profiles=len(groups), floor_um=floor_um,
        bilateral_gap_margin_um=(float(min_gap_um)-floor_um)/2, wall_clearance_um=wall_um,
        gielis_stations=[65, 33], gielis_min_chord_um=shortest, gielis_short_count=len(short),
        gielis_short_cells=short, quad_segs=QUAD_SEGS, probes=probes,
        probe_topology_ok=all(p["topology_ok"] for p in probes),
    )
