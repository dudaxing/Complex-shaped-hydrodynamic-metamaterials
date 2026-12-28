"""Lightweight unit tests for the 40 mm (10x) industrial CAD export pipeline."""

import importlib.util
import json
from unittest.mock import patch
import tempfile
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
        self.assertEqual(args.source, "paper")
        self.assertEqual((args.source, args.policy, args.boundary), ("paper", "common", "free"))

    def test_rdp_sub_floor_curved_shape_does_not_bloat_to_dense(self):
        class ThinEllipse:
            @staticmethod
            def shape_local_polygon(sid, p, n_pts):
                ang = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
                return np.column_stack([0.5 * p[0] * np.cos(ang), 0.5 * p[1] * np.sin(ang)])

        # Thin ellipse with width 0.06*0.8 mm = 48 um (< 80 um): must stay simplified, not dump 2,880 pts
        pv = np.array([0.40, 0.06, 0.0, 0, 0, 0, 0, 0, 0], dtype=float)
        poly = self.mod._get_rdp_local_mm(ThinEllipse(), 1, pv, 0.8, 0.00075, {}, {})
        self.assertLess(len(poly), 200)

        # The dense and library profiles pass with the 0.05 um allowance.
        # An unguarded RDP would give only 79.855 um at the outer station.
        pv[1] = 79.99 / (800 * np.sqrt(.51))
        for tol in (.00075, .001):
            poly = self.mod._get_rdp_local_mm(ThinEllipse(), 1, pv, .8, tol, {}, {})
            self.assertGreaterEqual(self.mod.profile_thickness_um(1, poly), 79.95)

    def test_control_identity_and_unique_stems(self):
        m = self.mod
        specs = m.selected_specs(m.parse_args(["--source", "both", "--boundary", "both", "--all-devices"]))
        self.assertEqual(len(specs), 19)
        self.assertEqual(len({s.stem for s in specs}), 19)
        for device in {s.device_key for s in specs}:
            group = [s for s in specs if s.device_key == device]
            self.assertEqual([s.boundary for s in group if s.mode == "paper_locked"], ["free", "matched"])
            self.assertEqual(sum(s.mode == "ours_codesign" for s in group), 1)
        self.assertEqual(sum(s.mode == "paper_baseline_rect" for s in specs), 1)

    def test_robust_source_cli_loader_and_provenance(self):
        from ._v6_fixture import micro_fixture
        from .cad_layout import load_robust_layout
        from .cad_provenance import capture_provenance, validate_provenance
        from .cad_replay import SCHEMA, validate_recipe
        from .neighbor_fields import DEVICES
        m = self.mod
        specs = m.selected_specs(m.parse_args(["--source", "robust"]))
        self.assertEqual(len(specs), 4)
        self.assertEqual([s.mode for s in specs],
                         ["robust_locked", "paper_baseline_rect", "robust_locked", "robust_locked"])
        all_specs = m.selected_specs(m.parse_args(["--source", "robust", "--all-devices"]))
        self.assertEqual(len(all_specs), 7)
        self.assertEqual(len({s.stem for s in all_specs}), 7)
        micro = micro_fixture()
        for dev in DEVICES:
            des, ref = load_robust_layout(dev, micro)
            self.assertEqual(ref["provenance"]["source"], "robust_40mm")
            self.assertEqual(len(des["key"]), 64)
            self.assertIn("finite_height_1p6mm", ref["provenance"])
            self.assertGreaterEqual(ref["provenance"]["finite_height_1p6mm"]["worst_30case_h_min_um"], 80.0)
            self.assertGreaterEqual(ref["provenance"]["finite_height_1p6mm"]["worst_30case_g_min_um"], 80.0)
        recipe = dict(
            schema=SCHEMA,
            settings=dict(device=None, all_devices=False, source="robust", boundary="free", policy="common",
                          layout_npz=False, scale_mm=40.0, pillar_height_mm=1.6, base_thickness_mm=2.0,
                          base_margin_mm=2.0, chamfer_mm=2.0, jobs=1, skip_step=False, skip_stl=False),
            designs=[dict(stem=s.stem) for s in specs],
        )
        validate_recipe(recipe)
        snap = capture_provenance(m.REV, include_robust=True)
        validate_provenance(snap, expected_v6=m.REV, expected_gmsh=snap["runtime"]["dependencies"]["gmsh"])
        self.assertIn("verification/data/robust_40mm_layouts.npz", snap["inputs"])
        self.assertIn("verification/data/robust_40mm_metrics.json", snap["inputs"])

    def test_no_zip_for_skips_or_failure(self):
        m = self.mod
        with patch.object(m, "write_qa_report"), patch.object(m, "package_delivery") as pack:
            for passed, complete in ((True, False), (False, False), (False, True)):
                records = [dict(overall_qa_pass=passed, complete=complete)]
                self.assertEqual(m.finish_package(None, (), None, records, {}, 0), int(not passed))
            pack.assert_not_called()

    def test_partial_report_uses_actual_dimensions_and_available_readback_only(self):
        m = self.mod
        args = m.parse_args(["--scale-mm", "20.5", "--pillar-height-mm", ".82",
                             "--base-margin-mm", "1.5", "--chamfer-mm", "1", "--skip-step", "--skip-stl"])
        skipped = dict(skipped=True)
        args.run_provenance = dict(sources={m.EXPORTER: "1"*64}, source_sha256="2"*64,
                                   run_sha256="3"*64, inputs_sha256="4"*64)
        dxf = dict(size_mb=1., insunits=4, layers_complete=True, pillar_entities=2500,
                   shell_entities=618, bg_core_entities=1882,
                   readback=dict(ok=True, max_profile_error_um=.123, checked_cells=2500,
                                 h_eff_min_um=41.02, g_min_um=42.5,
                                 gielis_short_cells=[dict(cell=[19, 31], chord_um=3.07)]))
        record = dict(overall_qa_pass=True, complete=False, stem="case", n_pillars_total=2500,
                      manufacturing=dict(checked_cells=2500, unique_profiles=1, bilateral_gap_margin_um=0.,
                                         gielis_short_count=0, gielis_short_cells=[], all_short_cells=[[19, 31]], probes=[]),
                      layout_match=True, min_width_all_checks_um=40.9999, min_gap_all_checks_um=42.4544,
                      strict_floor_required_um=41., n_overlaps_shapely=0, n_self_intersections=0,
                      chirality_ok=True, chirality_note="OK", core_bbox_inside_domain_ok=True,
                      provenance=dict(source="paper_design"), layout_sha256="f"*64, files_match=True,
                      pillar_envelope_mm=[-10, 10, -10, 10], gielis_m3_pillar_count=0,
                      gielis_m3_y_symmetry_max_err_mm=0., step_pillars_qa=skipped,
                      step_insert_qa=skipped, stl_qa=skipped, dxf_qa=dxf)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            m.write_qa_report(out, [record], args, {})
            report = json.loads((out / "QA_Verification_Report.json").read_bytes())
            text = (out / "QA_Verification_Report.md").read_text(encoding="utf8")
        self.assertFalse(report["all_devices_pass"])
        self.assertEqual(report["status"], "PARTIAL")
        for item in ("20.5 mm × 20.5 mm", "23.5 × 23.5", "40.9999 (名义 41)", "42.4544",
                     "0.123 / SKIP / SKIP / SKIP", "**PARTIAL**", "合并文件读回后共 1 根",
                     "DXF 零基单元 [19, 31] 加密截面短弦 3.07000 μm"):
            self.assertIn(item, text)

    def test_mixed_shape_roundtrip_and_critical_width(self):
        """Regression for reversed half-circles and overshooting periodic splines."""
        from verification.cad_step import audit_step
        from verification.cad_readback import profile_thickness_um
        from verification.paper_design import inspect_arm
        from shapely.geometry import Polygon
        m = self.mod
        # Import the same geometry code in isolation, without registering a new
        # archived_workflow path in the process running all other test suites.
        with tempfile.TemporaryDirectory() as tmp:
            from verification.study_lattice_mfdco import archived_workflow
            import sys
            old_modules = set(sys.modules)
            import verification
            previous = list(verification.__path__)
            try:
                micro = archived_workflow(Path(tmp) / "src")[0]
                a = inspect_arm("circ_rot_free")[0]
                ids, p = a["unit_shape_id"], a["unit_params"]
                ij = [tuple(np.argwhere(ids == k)[0]) for k in range(6)] + [(25, 40), (14, 10), (35, 11)]
                des = dict(unit_shape_id=np.array([ids[k] for k in ij]).reshape(3, 3),
                           unit_params=np.array([p[k] for k in ij]).reshape(3, 3, 9),
                           shell_mask=np.ones((3, 3), bool))
                path = Path(tmp) / "all.step"
                with patch.object(m, "N_UNITS", 3):
                    m.export_device_step(path, m.DEFAULT_CORE_DEVICES[0], des, micro,
                                         2.4, 1.6, 2., 2., 2., True, {}, {})
                base = Polygon(m.chamfered_base_polygon_mm(2.4, 2., 2.))
                qa = audit_step(path, 1.6, base, 2., des=des, micro=micro, scale_mm=2.4)
                self.assertTrue(qa["ok"], qa)
                self.assertEqual(qa["checked_cells"], 9)
                for k in set(map(tuple, np.argwhere(ids == 5))):
                    if min(p[k][:2]) > .2:
                        continue
                    poly = m._get_rdp_local_mm(micro, 5, p[k], .8, .00075, {}, {})
                    self.assertGreaterEqual(profile_thickness_um(5, poly), 79.95)
            finally:
                verification.__path__[:] = previous
                for name in set(sys.modules) - old_modules:
                    if name.startswith("verification.") and str(tmp) in str(getattr(sys.modules[name], "__file__", "")):
                        sys.modules.pop(name)


if __name__ == "__main__":
    unittest.main()
