"""Check partner numbers and text without loading the optional CAD stack."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from .cad_partner import (
    blueprint_performance, compute_hydraulic_table, readback_text, readback_value,
    write_partner_readme,
)
from .paper_design import inspect_arm


class TestPartnerGuide(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        controls = json.loads(Path(__file__).with_name("data").joinpath("cad_controls.json").read_bytes())
        cls.controls = controls
        cls.track = {"a1_micro_brinkman_depth": {"by_depth": {"160um": controls["track_a_160um"]}}}
        _, metrics, _ = inspect_arm("comp_cloak_matched", policy="common")
        cls.paper = {"provenance": {"source": "paper_design", "metrics": metrics}}
        v6 = controls["v6"]["comp_cloak"]
        cls.v6 = {"provenance": {"source": "Current_Full_CoDesign",
                                 "metrics": [dict(mesh=20, C=v6["C_matrix"], **v6)]}}

    def test_control_matrices_reproduce_archived_polar_and_core_metrics(self):
        # Independent 2D identities for the orientation-preserving polar factor.
        targets = {
            "circ_rot": (1., 60.), "comp_rot": (1., 22.5),
            "circ_cloak": (np.exp(-1.), 0.), "comp_cloak": (np.exp(-1.), 0.),
            "circ_conc": (1.5, 0.), "comp_conc": (np.exp(.5), 0.),
        }
        self.assertEqual(set(self.controls["v6"]), set(targets))
        controls = {**self.controls["v6"], "rect": self.controls["baseline"]}
        targets["rect"] = targets["circ_rot"]
        for name, row in controls.items():
            with self.subTest(control=name):
                matrix = np.asarray(row["C_matrix"])
                self.assertEqual(matrix.shape, (2, 2))
                det = np.linalg.det(matrix)
                self.assertGreater(det, 0.)
                angle = np.arctan2(matrix[1, 0] - matrix[0, 1], np.trace(matrix))
                self.assertAlmostEqual(np.sqrt(det), row["polar_iso_gain"], delta=1e-12)
                self.assertAlmostEqual(np.degrees(angle), row["polar_rot_deg"], delta=1e-11)
                gain, degrees = targets[name]
                rad = np.radians(degrees)
                c, s = np.cos(rad), np.sin(rad)
                target = gain * np.array([[c, -s], [s, c]])
                self.assertAlmostEqual(np.linalg.norm(matrix - target, 2),
                                       row["J_core_spectral"], delta=1e-12)

    def guide(self, scale, height):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "custom export"
            out.mkdir()
            args = SimpleNamespace(scale_mm=scale, pillar_height_mm=height,
                                   base_thickness_mm=2., base_margin_mm=1.5, chamfer_mm=1.)
            specs = [SimpleNamespace(stem="paper", role_zh="双边匹配", mode="paper_locked"),
                     SimpleNamespace(stem="v6", role_zh="V6 对照", mode="ours_codesign")]
            qa = {s.stem: dict(record, layout_sha256=str(i)*64, min_width_all_checks_um=100.,
                               min_gap_all_checks_um=105., floor_tolerance_um=.05)
                  for i, (s, record) in enumerate(zip(specs, [self.paper, self.v6]))}
            hyd = compute_hydraulic_table(scale, height, self.track)
            write_partner_readme(out, specs, qa, args, hyd, ["v6.step"])
            return (out / f"README_{scale:g}mm实验样件CAD与水力参数说明.md").read_text(encoding="utf-8")

    def test_six_rows_si_and_operating_window(self):
        for scale, height in [(40., 1.6), (20.5, .82), (40., .8)]:
            hyd = compute_hydraulic_table(scale, height, self.track)
            self.assertEqual(len(hyd["rows"]), 6)
            pitch = scale / 50 * 1e-3
            k2 = .008931117141088556 * pitch**2
            k = (.007074625479049752 if height == .8 else .008379239799298372) * pitch**2
            for row in hyd["rows"] + hyd["glycerol_window"]:
                mu = row["mu_mPa_s"] / 1000
                u = row["Re_p"] * mu / (row["rho_kg_m3"] * pitch)
                self.assertAlmostEqual(row["U_mm_s"], u * 1000)
                self.assertAlmostEqual(row["Q_mL_min"], u * scale * height * 60)
                self.assertAlmostEqual(row["dP_eff_Pa"], mu * u * scale * .001 / k)
                self.assertAlmostEqual(row["dP_2d_Pa"], mu * u * scale * .001 / k2)
            self.assertEqual([r["Re_p"] for r in hyd["glycerol_window"]], [.1, .3])

    def test_depth_reference_and_no_pressure_jump(self):
        # 38a13bf, track_a_brinkman_reynolds_results, 80 um pitch, N=40.
        for h, target in [(30, .0031666913117722128), (50, .005358191818389415),
                          (80, .007074625479049752), (160, .008379239799298372)]:
            result = compute_hydraulic_table(40., h / 100., self.track)
            self.assertAlmostEqual(result["k0_norm_eff"], target, delta=1e-12)
            self.assertLess(result["cell_relative_residual"], 1e-8)
        p = [compute_hydraulic_table(40., .8*r, self.track)["rows"][-1]["dP_eff_Pa"]
             for r in (1.99999, 2., 2.00001)]
        self.assertTrue(p[0] > p[1] > p[2])
        self.assertLess((p[0] - p[2]) / p[1], 2e-6)
        # Uniform pressure-driven flow between plates, with no in-plane pillar.
        from .study_microscale import solve_periodic_stokes_full_tensor
        free = solve_periodic_stokes_full_tensor(
            0., 0., 0., N=16, periodic_sdf=lambda x, *args: np.ones_like(x), brinkman_drag=3.)
        for axis in ("Kxx", "Kyy"):
            self.assertAlmostEqual(free[axis], 1/3, delta=1e-10)
        with self.assertRaises(ValueError):
            solve_periodic_stokes_full_tensor(.56, .56, 0., brinkman_drag=-1.)
        for bad in [0., -1., float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                compute_hydraulic_table(40., bad, self.track)

    def test_dimensions_flow_and_replay(self):
        guide = self.guide(20.5, .82)
        for phrase in ["20.5 × 20.5 mm", "0.41 mm", "229.6 μm", "41 μm", "23.5 × 23.5 × 2 mm",
                       "23.7 × 23.7 × 2 mm", "00_ACTIVE_ARRAY_BOX", "0.832–2.497 mL/min",
                       "44.69–134.06 Pa", '--replay "custom export/replay.json"',
                       "--scale-mm 20.5 --pillar-height-mm 0.82", "v6.step"]:
            self.assertIn(phrase, guide)
        for stale in ["40MM_BOX", "448 μm", "80 μm", "40 × 40", "1.624–4.873 mL/min"]:
            self.assertNotIn(stale, guide)
        shallow = self.guide(40., .8)
        self.assertIn("12(a/H)² = 12", shallow)
        self.assertIn("特征宽度之比为 10", shallow)
        self.assertNotIn("Track A 的 H/a = 2 标定点", shallow)

    def test_grids_walls_and_projection(self):
        guide = self.guide(40., 1.6)
        for phrase in ["1.624–4.873 mL/min", "11.74–35.21 Pa", "00_ACTIVE_ARRAY_40MM_BOX",
                       "统一壁面 | 0.0415", "0.0241 | 0.3637 / +0.52° | 0.3591 / +1.21°"]:
            self.assertIn(phrase, guide)
        historic = next(line for line in guide.splitlines() if "| 历史壁面 |" in line)
        self.assertIn("0.3687 / +0.10° | 0.3653 / +0.92° | N/A | N/A | N/A |", historic)
        self.assertEqual(historic.count("N/A"), 3)
        self.assertIn("M20 L=0.0415", blueprint_performance(self.paper))
        self.assertIn("M35 L=0.0241", blueprint_performance(self.paper))
        self.assertIn("M35 N/A", blueprint_performance(self.v6))
        incomplete = {"provenance": {"source": "paper_design", "metrics": [{"mesh": 20, "E": 0.}]}}
        self.assertIn("M20 L=N/A, N/A", blueprint_performance(incomplete))

    def test_readback_status_does_not_use_fitting_estimates(self):
        qa = dict(stl_qa={"skipped": True}, max_stl_chord_error_um=.1,
                  dxf_qa={"readback": {"ok": True, "max_profile_error_um": .2158}},
                  step_pillars_qa={"ok": False, "max_profile_error_um": .123})
        self.assertEqual(readback_value(qa, "stl"), "SKIP")
        self.assertEqual(readback_value(qa, "dxf"), "0.216")
        self.assertEqual(readback_value(qa, "insert"), "N/A")
        self.assertEqual(readback_value(qa, "pillars"), "FAIL")
        self.assertNotIn("0.100", readback_text(qa))
