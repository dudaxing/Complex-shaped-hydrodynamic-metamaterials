"""Check the OCCT STEP dialect used by the partner exporter and reimport solids."""

from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile

import numpy as np

from .cad_prism import PrismAudit, check_surfaces


_EMPTY = b"FILE_SCHEMA((''));"
_AP214 = b"FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));"


def _step_data(raw: bytes) -> tuple[bytes, int, bool]:
    """Recognize the writer's single, unambiguous AP214 protocol and units."""
    head, sep, data = raw.partition(b"DATA;")
    if not (sep and head.startswith(b"ISO-10303-21;") and head.rstrip().endswith(b"ENDSEC;")
            and data.rstrip().endswith(b"END-ISO-10303-21;") and head.count(b"FILE_SCHEMA") == 1):
        raise ValueError("Malformed STEP envelope")
    protocol = re.findall(rb"APPLICATION_PROTOCOL_DEFINITION\s*\(([^;]+)\);", data)
    if not (len(protocol) == 1 and re.fullmatch(
            rb"'international standard',\s*'automotive_design',\s*2000,\s*#\d+", protocol[0])
            and b"core data for automotive mechanical design processes" in data):
        raise ValueError("Expected a unique AP214 automotive_design protocol")
    n = data.count(b"MANIFOLD_SOLID_BREP(")
    units = data.count(b"LENGTH_UNIT()")
    mm = units > 0 and units == data.count(b"LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.)")
    return head, n, mm


def normalize_step_schema(path: Path) -> str:
    """Restore OCCT 8's missing declaration only for identified AP214 exports.

    Never override an explicit schema. The data section is preserved byte for
    byte. Subsequent QA imports the resulting file through the CAD kernel.
    """
    path = Path(path)
    raw = path.read_bytes()
    head, n, mm = _step_data(raw)
    if not n or not mm:
        raise ValueError("Expected mm STEP solid geometry")
    if _AP214 in head:
        return "native-ap214"
    if _EMPTY not in head or b"Open CASCADE STEP processor 8." not in head:
        raise ValueError("Unexpected STEP schema or writer")
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(raw.replace(_EMPTY, _AP214, 1))
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return "recovered-occt8-ap214"


def _cap(model, face: tuple[int, int], z: float):
    """Sample a single ordered, planar outer wire in the serialized CAD model."""
    if model.getType(*face) != "Plane":
        raise ValueError(f"STEP cap {face} is not planar")
    pieces = []
    for _, tag in model.getBoundary([face], combined=False, oriented=True):
        edge = (1, abs(tag))
        lo, hi = model.getParametrizationBounds(*edge)
        if model.getType(*edge) == "Line":
            n = 1
        else:
            # Keep the arc sampling step near 2 um for the nominal 40 mm array.
            n = max(96, int(round(model.occ.getMass(*edge) / .002)))
        t = np.linspace(lo[0], hi[0], n + 1)
        points = model.getValue(*edge, t).reshape(-1, 3)
        pieces.append((edge, points if tag > 0 else points[::-1]))
    if not pieces:
        raise ValueError("Empty STEP cap")
    # OCCT 8 may enumerate a reversed bottom wire in unsorted edge order.
    ordered = [pieces.pop()]
    while pieces:
        point = ordered[-1][1][-1]
        for k, (edge, part) in enumerate(pieces):
            if np.linalg.norm(part[0] - point) <= 1e-7:
                ordered.append(pieces.pop(k))
                break
            if np.linalg.norm(part[-1] - point) <= 1e-7:
                pieces.pop(k)
                ordered.append((edge, part[::-1]))
                break
        else:
            raise ValueError(f"Disconnected STEP wire at {point.tolist()}")
    if len(dict(ordered)) != len(ordered) or np.linalg.norm(ordered[0][1][0] - ordered[-1][1][-1]) > 1e-7:
        raise ValueError("Expected a single closed STEP cap wire")
    xyz = np.concatenate([p[:-1] for _, p in ordered])
    if np.max(np.abs(xyz[:, 2] - z)) > 1e-7:
        raise ValueError(f"Unexpected STEP cap height (expected {z} mm)")
    return xyz[:, :2], dict(ordered)


def _read_profiles(path, pillar_height_mm, base_polygon, base_thickness_mm, expected_faces):
    import gmsh
    from shapely.geometry import Polygon

    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.option.setNumber("Geometry.OCCImportLabels", 0)
        model = gmsh.model
        model.add("step_readback")
        solids = model.occ.importShapes(str(path))
        model.occ.synchronize()
        if not solids or any(d != 3 for d, _ in solids):
            raise ValueError("Expected 3D STEP solids")
        profiles = []
        audit = PrismAudit()
        base_found = False
        for solid in solids:
            faces = model.getBoundary([solid], combined=False, oriented=False)
            planes = [(model.occ.getCenterOfMass(*f)[2], f) for f in faces]
            z0, bottom = min(planes)
            z1, top = max(planes)
            base = z0 < -1e-7
            if base and (base_found or base_polygon is None):
                raise ValueError("Unexpected STEP base")
            if abs(z0 - (-base_thickness_mm if base else 0.)) > 1e-7 or abs(
                    z1 - (0. if base else pillar_height_mm)) > 1e-7:
                raise ValueError("STEP solid height or vertical placement mismatch")
            xy, upper = _cap(model, top, z1)
            foot, lower = _cap(model, bottom, z0)
            # Top and bottom can have different start vertices and orientations.
            start = np.argmin(np.linalg.norm(foot - xy[0], axis=1))
            if len(foot) != len(xy) or not any(
                np.max(np.abs(foot[(start + s * np.arange(len(foot))) % len(foot)] - xy)) <= 1e-7
                for s in (1, -1)
            ):
                raise ValueError(f"STEP cap projections differ at {xy[0].tolist()}")
            audit.check(model, solid, [f for f in faces if f not in (top, bottom)], top,
                        upper, lower, xy, z0, z1-z0)
            if base:
                if Polygon(xy).exterior.hausdorff_distance(base_polygon.exterior) > 1e-7:
                    raise ValueError("Incorrect STEP base or chamfer")
                base_found = True
            else:
                profiles.append((xy, None))
        if base_found != (base_polygon is not None):
            raise ValueError("Missing STEP base")
        if audit.data["side_faces"] + 2*len(solids) != expected_faces:
            raise ValueError("OCC face count does not match the STEP source")
        return profiles, audit.data
    finally:
        gmsh.finalize()


def audit_step(path: Path | None, pillar_height_mm: float, base_polygon=None, base_thickness_mm=0.,
               *, des, micro, scale_mm: float) -> dict:
    """Read a generated STEP file from disk and compare all pillars in world coordinates."""
    if path is None:
        return {"skipped": True}
    import gmsh
    from .cad_readback import audit_profiles

    path = Path(path)
    expected = int(des["unit_shape_id"].size) + int(base_polygon is not None)
    report = dict(ok=False, prism_ok=False, exists_nonempty=False, ap214_ok=False, unit_mm_ok=False,
                  solid_count_ok=False, manifold_solid_brep_count=0)
    try:
        size = path.stat().st_size
        report.update(exists_nonempty=size > 0, size_mb=round(size / 1e6, 3))
        raw = path.read_bytes()
        head, count, mm = _step_data(raw)
        report.update(ap214_ok=_AP214 in head, unit_mm_ok=mm, solid_count_ok=count == expected,
                      manifold_solid_brep_count=count)
        if not (report["ap214_ok"] and mm and count == expected):
            raise ValueError("STEP AP214 schema, mm units or solid count mismatch")
        expected_faces = check_surfaces(raw)
        del raw
        profiles, prism = _read_profiles(path, pillar_height_mm, base_polygon, base_thickness_mm,
                                         expected_faces)
        report.update(solid_count_ok=len(profiles) == des["unit_shape_id"].size,
                      cap_extrusion_ok=True, prism_ok=True, prism_qa=prism,
                      base_present=base_polygon is not None,
                      z_range_mm=[-base_thickness_mm if base_polygon is not None else 0., pillar_height_mm],
                      gmsh_version=gmsh.__version__)
        if not report["solid_count_ok"]:
            raise ValueError("Imported STEP solid count mismatch")
        report.update(audit_profiles(profiles, des, micro, scale_mm, .5))
    except (OSError, ValueError) as exc:
        report.update(ok=False, error=str(exc))
    return report
