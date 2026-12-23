"""Real OCC regression cases for geometries a cap-only check cannot distinguish."""
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .cad_step import audit_step, normalize_step_schema


class _Shapes:
    @staticmethod
    def shape_local_polygon(sid, p, n_pts):
        if sid == 1:
            t = np.arange(n_pts) * (2*np.pi/n_pts)
            return np.column_stack((np.cos(t), np.sin(t))) * (p[0]/2)
        return np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]]) * p[:2] / 2


@unittest.skipUnless(find_spec("gmsh") and find_spec("shapely"), "install optional CAD dependencies")
class TestPrisms(unittest.TestCase):
    def fixture(self, kind):
        import gmsh

        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        path = Path(td.name) / f"{kind}.step"
        gmsh.initialize(readConfigFiles=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add(kind)
            occ = gmsh.model.occ
            for i, j in np.ndindex((2, 2)):
                x, y = (i-.5)*.8, (j-.5)*.8
                if kind == "cylinders":
                    occ.addCylinder(x, y, 0., 0., 0., 1.6, .224)
                elif i == j == 0 and kind == "tilt":
                    rectangle = occ.addRectangle(x-.224, y-.224, 0., .448, .448)
                    occ.extrude([(2, rectangle)], .025, 0., 1.6)
                else:
                    box = occ.addBox(x-.224, y-.224, 0., .448, .448, 1.6)
                    if i == j == 0:
                        if kind == "bore":
                            tool = occ.addCylinder(x-.4, y, .8, .8, 0., 0., .1)
                            occ.cut([(3, box)], [(3, tool)])
                        elif kind == "void":
                            occ.cut([(3, box)], [(3, occ.addSphere(x, y, .8, .1))])
                        elif kind == "bulge":
                            # Entire disturbance lies between z/H=1/4 and 1/2.
                            tool = occ.addBox(x+.2, y-.1, .56, .08, .2, .07)
                            occ.fuse([(3, box)], [(3, tool)])
            occ.synchronize()
            self.assertEqual(len(gmsh.model.getEntities(3)), 4)
            gmsh.write(str(path))
        finally:
            gmsh.finalize()

        normalize_step_schema(path)
        des = dict(unit_shape_id=np.full((2, 2), int(kind == "cylinders"), dtype=int),
                   unit_params=np.tile([.56, .56, 0.], (2, 2, 1)), shell_mask=np.ones((2, 2), bool))
        return audit_step(path, 1.6, des=des, micro=_Shapes, scale_mm=1.6)

    def test_extrusion_measures_against_analytic_solutions(self):
        for kind, area, perimeter, sides in (
            ("boxes", .448**2, 4*.448, 16),
            ("cylinders", np.pi*.224**2, 2*np.pi*.224, 4),
        ):
            with self.subTest(kind=kind):
                q = self.fixture(kind)
                self.assertTrue(q["ok"], q)
                self.assertTrue(q["prism_ok"])
                p = q["prism_qa"]
                self.assertEqual(p["solids_checked"], 4)
                self.assertEqual(p["side_faces"], sides)
                self.assertEqual(p["section_levels"], [.25, .5, .75])
                self.assertAlmostEqual(p["volume_mm3"], 4*1.6*area, delta=1.e-9)
                self.assertAlmostEqual(p["side_area_mm2"], 4*1.6*perimeter, delta=1.e-9)
                self.assertLessEqual(p["max_section_error_um"], p["section_tolerance_um"])
                self.assertLessEqual(p["max_refinement_rel_error"], p["refinement_tolerance"])
                for field in ("max_volume_rel_error", "max_side_area_rel_error"):
                    self.assertLessEqual(p[field], p["metric_tolerance"])

    def test_reject_hidden_defects_and_shifted_caps(self):
        for kind in ("bore", "void", "bulge", "tilt"):
            with self.subTest(kind=kind):
                q = self.fixture(kind)
                self.assertFalse(q["ok"], q)
                self.assertFalse(q["prism_ok"])
                self.assertIn("error", q)
                if kind == "bore":
                    self.assertEqual(q["manifold_solid_brep_count"], 4)
                    self.assertIn("single-wire", q["error"])

    @unittest.skipUnless(all(find_spec(p) for p in ("ezdxf", "mapbox_earcut", "trimesh", "PIL")),
                         "install full CAD exporter dependencies")
    def test_gielis_reference_by_composite_gauss_quadrature(self):
        """The largest native mass discrepancy in the 40 mm delivery, cell (27, 15)."""
        import gmsh
        import verification
        from scripts import export_partner_cad_package as cad
        from .cad_step import _read_profiles
        from .cad_prism import check_surfaces
        from .paper_design import inspect_arm
        from .study_lattice_mfdco import archived_workflow

        data = inspect_arm("comp_conc_matched")[0]
        self.assertEqual(data["unit_shape_id"][27, 15], 5)
        params = data["unit_params"][27, 15]
        single = dict(unit_shape_id=np.full((1, 1), 5, dtype=int),
                      unit_params=params[None, None, :], shell_mask=np.ones((1, 1), bool))
        with tempfile.TemporaryDirectory() as td:
            original_path = list(verification.__path__)
            previous = set(sys.modules)
            path = Path(td) / "gielis.step"
            try:
                micro = archived_workflow(Path(td) / "archive")[0]
                with patch.object(cad, "N_UNITS", 1):
                    cad.export_device_step(path, cad.DEFAULT_CORE_DEVICES[0], single, micro,
                                           .8, 1.6, 2., 2., 2., False, {}, {})
            finally:
                verification.__path__[:] = original_path
                for name in set(sys.modules) - previous:
                    if name.startswith("verification.") and td in str(getattr(sys.modules[name], "__file__", "")):
                        sys.modules.pop(name)
            _, prism = _read_profiles(path, 1.6, None, 0., check_surfaces(path.read_bytes()))
            gmsh.initialize(readConfigFiles=False)
            try:
                gmsh.option.setNumber("General.Terminal", 0)
                m = gmsh.model
                m.add("independent_mass")
                solids = m.occ.importShapes(str(path))
                m.occ.synchronize()
                faces = m.getBoundary(solids, combined=False, oriented=False)
                top = max(faces, key=lambda f: m.occ.getCenterOfMass(*f)[2])
                a = self._gauss(m, top, 1024)
                b = self._gauss(m, top, 4096)
            finally:
                gmsh.finalize()
        np.testing.assert_allclose(a, b, rtol=1.e-8)
        np.testing.assert_allclose([prism["volume_mm3"], prism["side_area_mm2"]], b, rtol=1.e-6)
        np.testing.assert_allclose(b, [.169555731378, 2.95758918021], rtol=1.e-6)

    @staticmethod
    def _gauss(model, top, panels):
        """Integrate the exact edge derivatives, independent of the sampled polygon."""
        nodes, weights = np.polynomial.legendre.leggauss(10)
        area = length = 0.
        for _, tag in model.getBoundary([top], combined=False, oriented=True):
            edge = (1, abs(tag))
            lo, hi = model.getParametrizationBounds(*edge)
            step = (hi - lo)/panels
            t = lo + step*(np.arange(panels)[:, None] + .5*(1+nodes))
            w = .5*step*weights
            x, y, _ = model.getValue(*edge, t.ravel()).reshape(panels, -1, 3).transpose(2, 0, 1)
            dx, dy, _ = model.getDerivative(*edge, t.ravel()).reshape(panels, -1, 3).transpose(2, 0, 1)
            area += .5*np.sign(tag)*np.sum((x*dy - y*dx)*w)
            length += np.sum(np.hypot(dx, dy)*w)
        return np.array([abs(area), length])*1.6


if __name__ == "__main__":
    unittest.main()
