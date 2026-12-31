"""Reproduce offline disk-probe convergence or flagged STEP quadrature.

Run python -B -m verification.cad_regression from the repository root.
The locked shapes are read with inspect_arm and the vendored V6 micro model.
For STEP use --occ-run <delivery> [--robust <delivery>] --jobs 5 --output <csv>
with the same Gmsh. Paired runs emit a .files.csv inventory including both rectangles.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from .paper_design import inspect_arm
from .study_lattice_mfdco import DATA, archived_workflow


LEVELS = ((1440, 24), (2880, 48), (5760, 96), (11520, 192))
CASES = (("comp_cloak_matched", 32, 18), ("comp_cloak_matched", 38, 20),
         ("comp_rot_free", 12, 37))
PITCH_MM = .8
PROBE_MM = .04


def _intersection_chord_um(poly, counts):
    """Independent GEOS cuts at fixed fractions of the local x and y spans."""
    import shapely as shp

    lo, hi = np.asarray(poly.bounds).reshape(2, 2)
    shortest = math.inf
    for axis, count in enumerate(counts):
        # The lines extend past both ends of the local bounding box.
        ends = np.tile(np.stack([lo - (hi-lo), hi + (hi-lo)]), (count, 1, 1))
        cuts = lo[axis] + (hi[axis]-lo[axis])*np.linspace(.15, .85, count)
        ends[:, :, axis] = cuts[:, None]
        intervals = shp.get_parts(shp.intersection(poly, shp.linestrings(ends)))
        lengths = shp.length(intervals)
        shortest = min(shortest, float(lengths[lengths > 0].min()))
    return 1000*shortest


def _rows(micro):
    import shapely as shp
    from . import cad_manufacturing as cm
    from .cad_readback import profile_thickness_um

    def row(arm, sid, p, level, i="", j="", key=""):
        n, q = level
        points = micro.shape_local_polygon(sid, p, n_pts=n)*PITCH_MM
        poly = shp.Polygon(points)
        # The production default is restored even on an exception.
        with patch.object(cm, "QUAD_SEGS", q):
            count, collapsed, holes, loss, deviation = cm._opening(points, poly, PROBE_MM, sid)
        if count != 1 or holes or collapsed != (sid in (0, 2)):
            raise ValueError(f"Unexpected probe topology for {arm}, {level}")
        coarse = fine = ""
        if sid == 5:
            coarse = _intersection_chord_um(poly, (65, 33))
            fine = _intersection_chord_um(poly, (257, 129))
            if abs(coarse - cm.gielis_chord_um(points)) > 1e-7:
                raise ValueError(f"Independent Gielis cuts disagree at {arm} ({i}, {j})")
        elif sid == 1:
            # A disk of radius 200 um opened by a disk of radius 40 um is unchanged.
            # The polygonal approximation is allowed a small, measured discrepancy.
            if loss > .001 or deviation > .01:
                raise ValueError("Excessive error in the analytic disk case")
        else:
            # At exact contact the center set is a segment. The new silhouette
            # is a capsule for both inputs. Compute the target from its area.
            capsule_area = (320 - 80)*80 + math.pi*40**2
            expected_loss = 100*(1 - capsule_area/(320*80)) if sid == 0 else 0.
            expected_deviation = math.hypot(40, 40)-40 if sid == 0 else 0.
            np.testing.assert_allclose([loss, deviation], [expected_loss, expected_deviation], atol=1e-10)
        return dict(case=arm, i=i, j=j, layout_sha256=key, shape_id=sid,
                    pitch_um=PITCH_MM*1000, radius_um=PROBE_MM*1000, n_pts=n, quad_segs=q,
                    components=count, degenerate=int(collapsed), cavities=holes,
                    opening_loss_pct=loss, opening_deviation_um=deviation,
                    prescribed_um=profile_thickness_um(sid, points),
                    chord_65_33_um=coarse, chord_257_129_um=fine)

    for arm, i, j in CASES:
        arrays, _, meta = inspect_arm(arm, policy="common")
        if arrays["unit_shape_id"][i, j] != 5:
            raise ValueError(f"Expected Gielis at {arm} ({i}, {j})")
        for level in LEVELS:
            yield row(arm, 5, arrays["unit_params"][i, j], level, i, j, meta["key"])
    for level in LEVELS:
        yield row("disk", 1, [.5, .5, 0.], level)
    for sid, name in ((0, "rectangle_limit"), (2, "capsule_limit")):
        yield row(name, sid, [.4, .1, 0.], (2880, 48))


def _green(model, top, center, height, panels):
    """Composite 10-point Gauss rule on the imported, oriented cap edges."""
    nodes, weights = np.polynomial.legendre.leggauss(10)
    area = length = 0.
    for _, tag in model.getBoundary([top], combined=False, oriented=True):
        edge = (1, abs(tag))
        lo, hi = model.getParametrizationBounds(*edge)
        step = (hi - lo)/panels
        t = (lo + step*(np.arange(panels)[:, None] + .5*(1+nodes))).ravel()
        w = .5*step*weights
        x, y, _ = model.getValue(*edge, t).reshape(panels, -1, 3).transpose(2, 0, 1)
        dx, dy, _ = model.getDerivative(*edge, t).reshape(panels, -1, 3).transpose(2, 0, 1)
        area += .5*np.sign(tag)*np.sum(((x-center[0])*dy - (y-center[1])*dx)*w)
        length += np.sum(np.hypot(dx, dy)*w)
    result = np.array([abs(area), length])*height
    if not np.isfinite(result).all() or min(result) <= 0:
        raise ValueError(f"Invalid Green quadrature for {top}")
    return result


def _occ_file(task):
    """Validate one STEP and re-integrate every raw mass discrepancy > 1%."""
    import gmsh
    from .cad_prism import PrismAudit
    from .cad_step import _cap

    path, sha, device, variant, role, report = task
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != sha:
        raise ValueError(f"STEP SHA-256 mismatch for {path}")
    if gmsh.__version__ != report["gmsh_version"] or not (report["ok"] and report["prism_ok"]):
        raise ValueError(f"Incompatible Gmsh or failed STEP report for {path}")
    qa = report["prism_qa"]
    count = qa["occ_raw_over_1pct"]
    if (count > 0) != (qa["max_occ_raw_volume_rel_error"] > .01):
        raise ValueError(f"Inconsistent raw discrepancy count for {path}")
    # Re-read even the files with no reported outliers to check for omissions.
    worst = 0.
    rows = []
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.option.setNumber("Geometry.OCCImportLabels", 0)
        m = gmsh.model
        m.add("occ_regression")
        solids = m.occ.importShapes(str(path))
        m.occ.synchronize()
        if len(solids) != qa["solids_checked"] or any(d != 3 for d, _ in solids):
            raise ValueError(f"STEP solid count mismatch for {path}")
        for solid in solids:
            faces = m.getBoundary([solid], combined=False, oriented=False)
            planes = [(m.occ.getCenterOfMass(*f)[2], f) for f in faces]
            z0, bottom = min(planes)
            z1, top = max(planes)
            height = z1-z0
            native = m.occ.getMass(*solid)
            cap = m.occ.getMass(*top)*height
            if not (0 < native < math.inf and 0 < cap < math.inf):
                raise ValueError(f"Invalid mass or cap on {path}, {solid}")
            raw = abs(native/cap - 1.)
            worst = max(worst, raw)
            if raw <= .01:
                continue
            if abs(z0) > 1e-7:
                raise ValueError(f"Unexpected base mass flag for {path}, {solid}")
            xy, upper = _cap(m, top, z1)
            _, lower = _cap(m, bottom, z0)
            i, j = map(int, np.floor((xy.min(axis=0) + 20.)/PITCH_MM))
            sides = [f for f in faces if f not in (top, bottom)]
            native_side = sum(m.occ.getMass(*f) for f in sides)
            audit = PrismAudit()
            audit.check(m, solid, sides, top, upper, lower, xy, z0, height)
            v, s = audit.data["volume_mm3"], audit.data["side_area_mm2"]
            center = xy.mean(axis=0)
            v1, s1 = _green(m, top, center, height, 256)
            v2, s2 = _green(m, top, center, height, 1024)
            rows.append(dict(
                gmsh=gmsh.__version__, device=device, variant=variant, role=role,
                i=i, j=j, tag=solid[1], raw_rel=raw, native_volume_mm3=native,
                native_area_times_height_mm3=cap, native_side_area_mm2=native_side,
                refined_volume_mm3=v, refined_side_area_mm2=s,
                gauss256_volume_mm3=v1, gauss256_side_area_mm2=s1,
                gauss1024_volume_mm3=v2, gauss1024_side_area_mm2=s2,
                refined_vs_gauss_volume_rel=abs(v/v2-1), refined_vs_gauss_side_area_rel=abs(s/s2-1),
                gauss_delta_volume_rel=abs(v1/v2-1), gauss_delta_side_area_rel=abs(s1/s2-1),
                native_vs_gauss_volume_rel=abs(native/v2-1),
                native_vs_gauss_side_area_rel=abs(native_side/s2-1), step_sha256=sha))
    finally:
        gmsh.finalize()
    if (len(rows) != count or len({(r["i"], r["j"]) for r in rows}) != count
            or not math.isclose(worst, qa["max_occ_raw_volume_rel_error"], rel_tol=0., abs_tol=1e-12)):
        raise ValueError(f"Raw mass outliers do not reproduce for {path}")
    return rows


def _occ_tasks(root, source=None):
    from .cad_delivery import REPORT
    from .cad_matrix import expected_cases, verified_layout

    report = json.loads((root / REPORT).read_bytes())
    source = source or report["source"]
    if (source not in ("both", "robust") or source != report["source"]
            or not (report["complete"] and report["all_devices_pass"])):
        raise ValueError(f"Unexpected source or incomplete CAD export at {root}")
    controls = json.loads((DATA / "cad_controls.json").read_bytes())
    required = expected_cases(source)
    checks = {item["stem"]: item for item in report["devices"]}
    if len(checks) != len(report["devices"]):
        raise ValueError(f"Duplicate design in {root}")
    tasks = []
    for check in sorted((root / "checks").glob("*.json")):
        q = json.loads(check.read_bytes())
        if "stem" not in q:
            continue
        if (q != checks.pop(check.stem, None) or q["run_sha256"] != report["run_provenance"]["run_sha256"]
                or not q["complete"] or not q["overall_qa_pass"]
                or q["core_array_domain_mm"] != [-20, 20, -20, 20] or q["n_pillars_total"] != 2500):
            raise ValueError(f"Expected a complete 40 mm array at {check}")
        (device, variant), _ = verified_layout(root, q, controls)
        if (device, variant) not in required:
            raise ValueError(f"Unexpected or duplicate check {check}")
        required.remove((device, variant))
        for role, suffix in (("pillars", "pillars_only_compound"), ("insert", "plugin_insert_with_base")):
            name = f"STEP/{check.stem}_{suffix}.step"
            tasks.append((root / name, q["sha256"][name], device, variant, role, q[f"step_{role}_qa"]))
    if required or checks:
        raise ValueError(f"Expected one complete {source} run, missing {sorted(required)}")
    return tasks


def _occ_inventory(tasks, batches, primary_count):
    """Account for every successfully re-read file, even when it had no outlier."""
    rows = []
    for i, (task, batch) in enumerate(zip(tasks, batches, strict=True)):
        _, sha, device, variant, role, step = task
        rows.append(dict(gmsh=step["gmsh_version"], source="both" if i < primary_count else "robust",
                         device=device, variant=variant, role=role, step_sha256=sha,
                         solids_checked=step["prism_qa"]["solids_checked"], outliers=len(batch)))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--occ-run", type=Path, help="Root directory of a complete 19-design delivery")
    parser.add_argument("--robust", type=Path, help="Also re-read the paired 7-design robust delivery")
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent STEP workers")
    args = parser.parse_args(argv)
    if args.robust and not args.occ_run:
        parser.error("--robust requires --occ-run")
    if args.occ_run is not None:
        if args.output is None or args.jobs < 1:
            parser.error("--occ-run requires --output and a positive --jobs")
        tasks = _occ_tasks(args.occ_run, "both")
        primary_count = len(tasks)
        if args.robust:
            tasks.extend(_occ_tasks(args.robust, "robust"))
        if args.jobs == 1:
            batches = list(map(_occ_file, tasks))
        else:
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                batches = list(pool.map(_occ_file, tasks))
        rows = [r for batch in batches for r in batch]
        if not rows:
            raise ValueError("No OCC mass discrepancies above 1% to integrate")
        if args.robust:
            from .cad_matrix import _save_csv
            _save_csv(args.output.with_suffix(".files.csv"), _occ_inventory(tasks, batches, primary_count))
        study = f"OCC records across {len(tasks)} STEP files"
    else:
        args.output = args.output or DATA / "cad_probe_convergence.csv"
        with tempfile.TemporaryDirectory() as temp:
            micro, _, _ = archived_workflow(Path(temp))
            rows = list(_rows(micro))
        study = "probe and chord records"
    with args.output.open("w", encoding="utf8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} {study}, {args.output}")


if __name__ == "__main__":
    main()
