"""Closed, straight-extrusion checks for the narrow OCCT STEP writer dialect.

Topology and support types are gates in their own right. Matching a finite
number of sections would not exclude a bore, an internal void or a spline
bulge between samples. All lengths are in mm unless otherwise indicated.
"""
from collections import Counter
import re

import numpy as np


_Z = np.linspace(0., 1., 5)
_TOL = 1.e-7
_METRIC_TOL = 1.e-6
_REFINE_TOL = 5.e-4


def check_surfaces(raw):
    """Gmsh calls linear extrusions 'Unknown'. Verify their STEP supports first."""
    if b"BREP_WITH_VOIDS" in raw:
        raise ValueError("STEP internal voids are not allowed")
    supports = set(re.findall(
        rb"#(\d+)\s*=\s*(?:PLANE|CYLINDRICAL_SURFACE|SURFACE_OF_LINEAR_EXTRUSION)\s*\(", raw))
    faces = re.findall(
        rb"ADVANCED_FACE\s*\(\s*''\s*,\s*\(\s*#\d+\s*\)\s*,\s*#(\d+)\s*,", raw)
    if not faces or len(faces) != raw.count(b"ADVANCED_FACE(") or not set(faces) <= supports:
        raise ValueError("STEP requires single-wire planar, cylindrical or linear extrusion faces")
    return len(faces)


def _sections(model, face, n, z0, height, vertical=1):
    """Evaluate the trimmed side rectangle, independent of its upper and lower wires."""
    lo, hi = model.getParametrizationBounds(*face)
    uv = np.empty((len(_Z), n+1, 2))
    uv[:, :, 1-vertical] = np.linspace(lo[1-vertical], hi[1-vertical], n+1)
    uv[:, :, vertical] = (lo[vertical] + (hi[vertical]-lo[vertical])*_Z)[:, None]
    xyz = model.getValue(*face, uv.ravel()).reshape(len(_Z), n+1, 3)
    if abs(xyz[-1, 0, 2] - xyz[0, 0, 2]) < _TOL and vertical:
        # OCC boxes may have a vertical u rather than v.
        return _sections(model, face, n, z0, height, 0)
    if xyz[0, 0, 2] > xyz[-1, 0, 2]:
        xyz = xyz[::-1]
    dz = np.max(np.abs(xyz[:, :, 2] - (z0 + height*_Z[:, None])))
    if not dz <= _TOL:
        raise ValueError(f"STEP side {face} does not span the specified height")
    return xyz[:, :, :2]


def _metrics(xy, center):
    """Signed area by Green's theorem and length of a closed polygon, per slice."""
    x, y = (xy - center).transpose(2, 0, 1)
    dx = np.roll(x, -1, axis=1) - x
    dy = np.roll(y, -1, axis=1) - y
    return np.column_stack([.5 * np.abs((x*dy - y*dx).sum(axis=1)),
                            np.hypot(dx, dy).sum(axis=1)])


class PrismAudit:
    """Verify each imported solid before allowing the 2D profile checks."""
    def __init__(self):
        self.data = dict(solids_checked=0, side_faces=0, section_levels=_Z[1:-1].tolist(),
                         max_section_error_um=0., max_volume_rel_error=0., max_side_area_rel_error=0.,
                         max_refinement_rel_error=0., max_occ_raw_volume_rel_error=0.,
                         max_occ_cap_vs_refined_rel_error=0., max_occ_volume_vs_refined_rel_error=0.,
                         occ_raw_over_1pct=0, volume_mm3=0., side_area_mm2=0.,
                         section_tolerance_um=1000*_TOL, metric_tolerance=_METRIC_TOL,
                         refinement_tolerance=_REFINE_TOL)

    def check(self, model, solid, sides, top_face, top, bottom, xy, z0, height):
        if len(sides) != len(top) or len(sides) != len(bottom):
            raise ValueError(f"STEP solid {solid} has extra or missing side faces")
        strips, feet = {}, set()
        rails = Counter()
        worst = 0.
        for face in sides:
            edges = model.getBoundary([face], combined=False, oriented=False)
            high, low = top.keys() & edges, bottom.keys() & edges
            if len(edges) != 4 or len(high) != 1 or len(low) != 1:
                raise ValueError(f"STEP face {face} must join one edge of each end cap")
            a, b = high.pop(), low.pop()
            if a in strips or b in feet:
                raise ValueError(f"Repeated STEP cap edge on {solid}")
            feet.add(b)
            rails.update(e for e in edges if e != a and e != b)
            ref = top[a][:, :2]
            stride = 1 if len(ref) == 2 else 2
            samples = _sections(model, face, stride*(len(ref)-1), z0, height)
            if np.linalg.norm(samples[-1, stride] - ref[1]) > _TOL and (
                    np.linalg.norm(samples[-1, -1] - ref[0]) <= _TOL):
                samples = samples[:, ::-1]
            err = np.max(np.linalg.norm(samples[:, ::stride] - ref, axis=2))
            drift = np.max(np.linalg.norm(samples - samples[-1], axis=2))
            if not (err <= _TOL and drift <= _TOL):
                raise ValueError(f"STEP side {face} deviates from its cap by {max(err, drift):.6g} mm")
            worst = max(worst, err, drift)
            strips[a] = samples
        # A periodic ellipse has one seam counted twice on the same face.
        if len(rails) != len(sides):
            raise ValueError(f"STEP solid {solid} has invalid side seams")
        for edge, count in rails.items():
            if count != 2 or model.getType(*edge) != "Line":
                raise ValueError(f"STEP solid {solid} has invalid side seams")
            ends = model.getValue(*edge, np.ravel(model.getParametrizationBounds(*edge))).reshape(2, 3)
            delta = ends[1] - ends[0]
            if not (np.linalg.norm(delta[:2]) <= _TOL and
                    abs(abs(delta[2]) - height) <= _TOL):
                raise ValueError(f"STEP solid {solid} has a nonvertical seam")
        center = xy.mean(axis=0)
        cap = _metrics(xy[None, :, :], center)[0]
        if not np.all(cap > 0.):
            raise ValueError("Degenerate STEP cap")
        coarse = _metrics(np.concatenate([strips[k][:, :-1] if len(top[k]) == 2
                                          else strips[k][:, :-1:2] for k in top], axis=1), center)
        fine = _metrics(np.concatenate([strips[k][:, :-1] for k in top], axis=1), center)
        # Trapezoid in z is exact on constant sections. Compare metrics at the
        # same edge resolution first, then monitor the n -> 2n correction.
        ratio = np.array([1, 2, 2, 2, 1]) / 8
        discrepancy = np.abs(ratio @ coarse / cap - 1)
        refinement = np.max(np.abs((fine - coarse)/(3*cap)))
        if not (np.max(discrepancy) <= _METRIC_TOL and refinement <= _REFINE_TOL):
            raise ValueError(f"STEP solid {solid} inconsistent section metrics or under-resolved edges")
        volume, side_area = height * (ratio @ ((4*fine - coarse)/3))
        # getMass uses OCCT's default numerical integration. Spline faces can
        # give percent-level discrepancies even on exact linear extrusions.
        native = model.occ.getMass(*solid)
        native_cap = model.occ.getMass(*top_face)
        if not (np.isfinite(native) and np.isfinite(native_cap) and min(native, native_cap) > 0):
            raise ValueError("Invalid OCC mass for STEP prism")
        raw = abs(native/(height*native_cap) - 1.)
        d = self.data
        d["solids_checked"] += 1
        d["side_faces"] += len(sides)
        d["volume_mm3"] += float(volume)
        d["side_area_mm2"] += float(side_area)
        d["occ_raw_over_1pct"] += int(raw > .01)
        if raw > d["max_occ_raw_volume_rel_error"]:
            d["worst_occ_raw"] = dict(imported_tag=solid[1], center_mm=model.occ.getCenterOfMass(*solid),
                                      native_volume_mm3=native, native_area_times_height_mm3=native_cap*height,
                                      refined_volume_mm3=float(volume))
        for key, value in (("max_section_error_um", 1000*worst),
                           ("max_volume_rel_error", discrepancy[0]),
                           ("max_side_area_rel_error", discrepancy[1]),
                           ("max_refinement_rel_error", refinement),
                           ("max_occ_cap_vs_refined_rel_error", abs(native_cap*height/volume - 1)),
                           ("max_occ_volume_vs_refined_rel_error", abs(native/volume - 1)),
                           ("max_occ_raw_volume_rel_error", raw)):
            d[key] = max(d[key], float(value))
