"""Lightweight unit tests for the 40 mm (10x) industrial CAD export pipeline."""

import importlib.util
import math
import unittest
from pathlib import Path

import numpy as np

CAD_DEPS = ("ezdxf", "shapely", "trimesh", "mapbox_earcut", "gmsh", "PIL")
HAS_CAD_DEPS = all(importlib.util.find_spec(pkg) is not None for pkg in CAD_DEPS)


@unittest.skipUnless(HAS_CAD_DEPS, "Optional [cad] dependencies not installed")
class TestExportPartnerCadPackage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sys
        root = Path(__file__).resolve().parent.parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from scripts import export_partner_cad_package as mod
        cls.mod = mod

    def test_chamfered_base_polygon_exact_specs(self):
        pts = self.mod.chamfered_base_polygon_mm(scale_mm=40.0, base_margin_mm=2.0, chamfer_mm=2.0)
        self.assertEqual(pts.shape, (5, 2))
        self.assertAlmostEqual(float(pts[:, 0].min()), -22.0, places=9)
        self.assertAlmostEqual(float(pts[:, 0].max()), 22.0, places=9)
        self.assertAlmostEqual(float(pts[:, 1].min()), -22.0, places=9)
        self.assertAlmostEqual(float(pts[:, 1].max()), 22.0, places=9)
        # Verify 2.0 mm x 45 deg top-left chamfer at (-22, +22): vertices (-20, +22) and (-22, +20)
        np.testing.assert_allclose(pts[3], [-20.0, 22.0], atol=1e-9)
        np.testing.assert_allclose(pts[4], [-22.0, 20.0], atol=1e-9)
        area = 0.5 * float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
        # 44*44 - 0.5*2*2 = 1936 - 2 = 1934 mm^2
        self.assertAlmostEqual(area, 1934.0, places=9)

    def test_rdp_chord_error_bound_on_sharp_gielis_m3(self):
        # Construct an m=3 symmetric Gielis polygon directly using exact equation
        ang = np.linspace(0.0, 2.0 * np.pi, self.mod.DENSE_CURVE_PTS, endpoint=False)
        t = 0.25 * 3.0 * ang
        val = np.abs(np.cos(t)) ** 2.2 + np.abs(np.sin(t)) ** 2.2
        r = np.power(np.maximum(val, 1e-15), -1.0 / 0.8)
        x = r * np.cos(ang)
        y = r * np.sin(ang)
        x = (x - 0.5 * (x.max() + x.min())) * (0.50 / (x.max() - x.min()))
        y = (y - 0.5 * (y.max() + y.min())) * (0.40 / (y.max() - y.min()))
        dense_mm = np.column_stack([x, y]) * 0.800

        simp = self.mod.simplify_closed_rdp(dense_mm, tol=0.00035)
        err_um = self.mod.max_polyline_chord_error(dense_mm, simp) * 1000.0
        self.assertLessEqual(err_um, 0.35 + 1e-6)
        self.assertLess(len(simp), 250)

    def test_hydraulic_table_consistency(self):
        fake_track_a = {
            "a1_micro_brinkman_depth": {
                "by_depth": {
                    "160um": {
                        "K0_raw": 0.008379239799298372,
                        "K0_over_K0_2d": 0.9382073560259093,
                    }
                }
            }
        }
        hyd = self.mod.compute_hydraulic_table(40.0, 1.6, fake_track_a)
        self.assertAlmostEqual(hyd["a_mm"], 0.8, places=9)
        self.assertAlmostEqual(hyd["H_over_a"], 2.0, places=9)
        self.assertAlmostEqual(hyd["K0_2d_mm2"], self.mod.K0_DB_REF_N40_DIMLESS * 0.64, places=10)
        self.assertAlmostEqual(hyd["K0_eff_mm2"], 0.008379239799298372 * 0.64, places=10)
        self.assertEqual(len(hyd["rows"]), 6)
        # Water Re_p=0.1 -> U ~ 0.125 mm/s, Q ~ 0.48 mL/min
        r0 = hyd["rows"][0]
        self.assertAlmostEqual(r0["U_mm_s"], 0.1 * 1.002e-3 / (998.2 * 0.8e-3) * 1e3, places=6)
        self.assertAlmostEqual(r0["Q_mL_min"], r0["U_mm_s"] * 40.0 * 1.6 * 0.06, places=6)

    def test_cli_arg_defaults(self):
        args = self.mod.parse_args([])
        self.assertAlmostEqual(args.scale_mm, 40.0)
        self.assertAlmostEqual(args.pillar_height_mm, 1.6)
        self.assertAlmostEqual(args.base_thickness_mm, 2.0)
        self.assertAlmostEqual(args.base_margin_mm, 2.0)
        self.assertAlmostEqual(args.chamfer_mm, 2.0)
        self.assertFalse(args.all_devices)


if __name__ == "__main__":
    unittest.main()
