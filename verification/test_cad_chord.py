"""Refine the nearly tangent Gielis chord in two real, single-pillar STEP files.

Run with python -B -m unittest verification.test_cad_chord for one CAD environment.
To rebuild the comparison CSV, pass --peer-python to python -B -m verification.test_cad_chord.
"""
import argparse
import csv
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq

from .paper_design import inspect_arm
from .study_lattice_mfdco import DATA, archived_workflow


ARM = "comp_rot_free"
CASES = ((19, 31, .19375), (12, 37, .2375))
LEVELS = (1, 2, 4, 8, 16)
REPORT = DATA / "cad_chord_refinement.csv"


def _zeros(fun, grid):
    """Return endpoints plus sampled or sign-bracketed zeros on this partition."""
    values = fun(grid)
    zeros = list(grid[values == 0])
    for k in np.flatnonzero(values[:-1] * values[1:] < 0):
        zeros.append(brentq(lambda t: fun(np.array([t]))[0], grid[k], grid[k+1], xtol=1e-14))
    return np.unique(np.r_[grid[0], zeros, grid[-1]])


def _source_curve(p):
    """Independent continuous Gielis formula, normalized by smooth extrema in um."""
    a, b, m, n1, n2, n3 = p[3:]

    def polar(t, derivative=False):
        u, v = np.cos(t*m/4)/a, np.sin(t*m/4)/b
        z = abs(u)**n2 + abs(v)**n3
        radial = z**(-1/n1)
        e = np.array([np.cos(t), np.sin(t)])
        if derivative:
            dz = (n2*np.sign(u)*abs(u)**(n2-1)*(-m*b/(4*a))*v
                  + n3*np.sign(v)*abs(v)**(n3-1)*(m*a/(4*b))*u)
            e = np.array([-e[1], e[0]]) - e*(dz/(n1*z))
        return (radial*e).T

    grid = np.linspace(0., 2*np.pi, 2881)
    extrema = np.vstack([polar(_zeros(lambda t: polar(t, True)[:, k], grid)) for k in (0, 1)])
    origin = .5*(extrema.min(0) + extrema.max(0))
    scale = 800*p[:2]/np.ptp(extrema, axis=0)
    return [(lambda t: (polar(t)-origin)*scale, lambda t: polar(t, True)[:, 1]*scale[1], grid)]


def _step_curves(model, edges, center, rotation):
    """Keep the serialized top wire, edge order and production sampling intervals."""
    arcs = []
    for edge, xyz in edges.items():
        lo, hi = np.ravel(model.getParametrizationBounds(*edge))

        def value(t, e=edge):
            world = model.getValue(*e, t).reshape(-1, 3)[:, :2]
            return 1000*((world - center) @ rotation)

        def dy(t, e=edge):
            tangent = model.getDerivative(*e, t).reshape(-1, 3)[:, :2]
            return 1000*(tangent @ rotation[:, 1])

        if np.linalg.norm(xyz[0] - model.getValue(*edge, [lo])) > 1e-7:
            lo, hi = hi, lo
        arcs.append((value, dy, np.linspace(lo, hi, len(xyz))))
    return arcs


def _parametric(arcs, factor):
    """Split at dy/dt roots before solving y=s, including both sides of a grazing cut."""
    parts = []
    for value, dy, grid in arcs:
        params = np.linspace(min(grid), max(grid), factor*(len(grid)-1)+1)
        parts.append((value, _zeros(dy, params)))
    extrema = np.vstack([value(t) for value, t in parts])
    # Both target lobes have one lower tip in this local-coordinate window.
    lobe = extrema[(extrema[:, 0] < -180) & (extrema[:, 1] < 0)]

    def cut(y):
        roots = []
        for value, t in parts:
            z = value(t)[:, 1] - y
            if np.min(abs(z)) < 1e-9:
                raise ValueError("Station at an extremum or joint needs a separate endpoint rule")
            for k in np.flatnonzero(z[1:]*z[:-1] < 0):
                root = brentq(lambda s: value(np.array([s]))[0, 1]-y, t[k], t[k+1], xtol=1e-14)
                x, y0 = value(np.array([root]))[0]
                if abs(y0-y) > 1e-8:
                    raise ValueError("Large residual at a parametric intersection")
                roots.append(x)
        return np.sort(roots)

    return extrema[:, 1], lobe[lobe[:, 1].argmin()], cut


def _polygon(points):
    x, y = points.T
    a, b = np.roll(points, -1, axis=0).T
    lobe = points[(x < -180) & (y < 0) & (y < b) & (y < np.roll(y, 1))]

    def cut(station):
        k = (y <= station) != (b <= station)
        return np.sort(x[k] + (a[k]-x[k])*(station-y[k])/(b[k]-y[k]))

    return y, lobe[lobe[:, 1].argmin()], cut


def _measure(profile, fixed_y, fraction):
    y, tip, cut = profile
    row = dict(tip_x_um=tip[0], tip_y_um=tip[1])
    for prefix, station in (("fixed", fixed_y), ("floating", y.min()+fraction*np.ptp(y))):
        roots = cut(station)
        if len(roots) not in (2, 4) or (len(roots) == 4) != (station > tip[1]):
            raise ValueError("Unexpected branch or intersection count")
        # With two crossings the first material interval is the main body.
        for field, v in dict(y_um=station, delta_um=station-tip[1], crossings=len(roots),
                             x0_um=roots[0], x1_um=roots[1], chord_um=roots[1]-roots[0]).items():
            row[prefix+"_"+field] = v
    return row


def _experiment(root, micro, case):
    import gmsh
    from scripts import export_partner_cad_package as cad
    from .cad_manufacturing import gielis_chord_um
    from .cad_step import _cap

    i, j, fraction = case
    data, _, meta = inspect_arm(ARM, policy="common")
    p = data["unit_params"][i, j]
    if data["unit_shape_id"][i, j] != 5:
        raise ValueError("Expected a locked Gielis cell")
    single = dict(unit_shape_id=np.array([[5]]), unit_params=p[None, None, :])
    path = root / f"cell_{i}_{j}.step"
    xy = [v[i:i+1, j:j+1] for v in cad.unit_centroids_mm(50, 40.)]
    c, s = np.cos(p[2]), np.sin(p[2])
    with patch.object(cad, "N_UNITS", 1), patch.object(cad, "unit_centroids_mm", return_value=xy):
        cad.export_device_step(path, cad.DEFAULT_CORE_DEVICES[0], single, micro,
                               .8, 1.6, 2., 2., 2., False, {}, {})
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.option.setNumber("Geometry.OCCImportLabels", 0)
        model = gmsh.model
        model.add("readback")
        solid, = model.occ.importShapes(str(path))
        model.occ.synchronize()
        faces = model.getBoundary([solid], combined=False, oriented=False)
        top = max(faces, key=lambda f: model.occ.getCenterOfMass(*f)[2])
        _, edges = _cap(model, top, 1.6)
        step = _step_curves(model, edges, np.ravel(xy), np.array([[c, -s], [s, c]]))
        fixed = 800*p[1]*(fraction-.5)
        for name, arcs in (("source", _source_curve(p)), ("step", step)):
            base = dict(gmsh_version=gmsh.__version__, case=ARM, layout_sha256=meta["key"],
                        i=i, j=j, profile=name, fraction=fraction)
            for factor in LEVELS:
                if name == "source":
                    points = 800*micro.shape_local_polygon(5, p, n_pts=2880*factor)
                else:
                    points = np.vstack([v(np.linspace(t[0], t[-1], factor*(len(t)-1)+1))[:-1]
                                        for v, _, t in arcs])
                yield dict(base, factor=factor, vertices=len(points),
                           min_65_33_um=gielis_chord_um(points/1000),
                           **_measure(_polygon(points), fixed, fraction))
            first, refined = [_measure(_parametric(arcs, k), fixed, fraction) for k in (1, 16)]
            np.testing.assert_allclose(list(first.values()), list(refined.values()), rtol=0, atol=1e-7)
            yield dict(base, factor="parametric", vertices="", min_65_33_um="", **refined)
    finally:
        gmsh.finalize()


def _run():
    import verification
    with tempfile.TemporaryDirectory() as td:
        previous = set(sys.modules)
        original = list(verification.__path__)
        try:
            root = Path(td)
            micro = archived_workflow(root)[0]
            return [row for case in CASES for row in _experiment(root, micro, case)]
        finally:
            verification.__path__[:] = original
            for name in set(sys.modules)-previous:
                if name.startswith("verification.") and td in str(getattr(sys.modules[name], "__file__", "")):
                    sys.modules.pop(name)


class TestChordRefinement(unittest.TestCase):
    def test_committed_refinements(self):
        with REPORT.open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 48)
        self.assertEqual({r["gmsh_version"] for r in rows}, {"4.15.2", "5.0.0"})
        digest = inspect_arm(ARM, policy="common")[2]["key"]
        for a, b in zip(rows, rows[24:]):
            self.assertEqual(a["layout_sha256"], digest)
            self.assertNotEqual(a["gmsh_version"], b["gmsh_version"])
            for field, value in a.items():
                if field != "gmsh_version":
                    self.assertEqual(value, b[field])
        for i, j, fraction in CASES:
            for profile in ("source", "step"):
                block = [r for r in rows[:24] if (int(r["i"]), int(r["j"]), r["profile"]) == (i, j, profile)]
                self.assertEqual([r["factor"] for r in block], [*map(str, LEVELS), "parametric"])
                for row in block:
                    self.assertEqual(float(row["fraction"]), fraction)
                    for mode in ("fixed", "floating"):
                        delta = float(row[mode+"_y_um"]) - float(row["tip_y_um"])
                        self.assertAlmostEqual(float(row[mode+"_delta_um"]), delta, places=10)
                        self.assertEqual(int(row[mode+"_crossings"]), 4 if delta > 0 else 2)
                        width = float(row[mode+"_x1_um"]) - float(row[mode+"_x0_um"])
                        self.assertAlmostEqual(float(row[mode+"_chord_um"]), width, places=10)

    @unittest.skipUnless(all(find_spec(p) for p in ("gmsh", "shapely", "ezdxf", "mapbox_earcut",
                                                    "trimesh", "PIL")), "install full CAD dependencies")
    def test_step_and_continuous_intersections(self):
        rows = _run()
        self.assertEqual(len(rows), 24)
        with REPORT.open(encoding="utf8") as stream:
            reference = list(csv.DictReader(stream))[:24]
        for actual, expected in zip(rows, reference):
            for field in ("tip_y_um", "fixed_chord_um", "floating_chord_um"):
                self.assertAlmostEqual(actual[field], float(expected[field]), delta=.001)
        for row in rows:
            grazing = row["i"] == 19
            source = row["profile"] == "source"
            for mode in ("fixed", "floating"):
                n = row[mode+"_crossings"]
                self.assertEqual(n, 2 if grazing and source else 4)
                chord = row[mode+"_chord_um"]
                if grazing:
                    self.assertTrue(157 < chord < 158 if source else 2 < chord < 4)
                else:
                    self.assertTrue(66 < chord < 68)
            if grazing and not source and row["factor"] == 1:
                self.assertAlmostEqual(row["min_65_33_um"], 3.070002, delta=.001)
            if row["factor"] == 16:
                last = row
            if row["factor"] == "parametric":
                for mode in ("fixed", "floating"):
                    field = mode+"_chord_um"
                    self.assertAlmostEqual(last[field], row[field], delta=.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--peer-python", type=Path)
    args = parser.parse_args()
    if not args.peer_python and not args.output:
        parser.error("Specify --peer-python for both versions or --output for a single-version CSV")
    rows = _run()
    if args.peer_python:
        with tempfile.TemporaryDirectory() as td:
            other = Path(td) / "peer.csv"
            subprocess.run([str(args.peer_python), "-B", "-m", "verification.test_cad_chord",
                            "--output", str(other)], check=True)
            with other.open(encoding="utf8") as stream:
                rows.extend(csv.DictReader(stream))
        if len({r["gmsh_version"] for r in rows}) != 2:
            raise ValueError("Expected two distinct Gmsh versions")
        rows.sort(key=lambda r: r["gmsh_version"])
    path = args.output or REPORT
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Computed {len(rows)} chord records in {path}")


if __name__ == "__main__":
    main()
