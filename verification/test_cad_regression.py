"""Check the committed probe study even in the core-only CI environment."""
import csv
import math
import unittest

from .cad_regression import CASES, DATA, LEVELS
from .paper_design import inspect_arm


class ProbeRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (DATA / "cad_probe_convergence.csv").open(encoding="utf8") as f:
            cls.rows = list(csv.DictReader(f))

    def test_archived_shapes_and_resolution(self):
        self.assertEqual(len(self.rows), 18)
        for arm, i, j in CASES:
            key = inspect_arm(arm, policy="common")[2]["key"]
            rows = [r for r in self.rows if (r["case"], r["i"], r["j"]) == (arm, str(i), str(j))]
            self.assertEqual([(int(r["n_pts"]), int(r["quad_segs"])) for r in rows], list(LEVELS))
            for r in rows:
                self.assertEqual(r["layout_sha256"], key)
                self.assertEqual((r["shape_id"], r["components"], r["cavities"], r["degenerate"]),
                                 ("5", "1", "0", "0"))
                self.assertLessEqual(float(r["chord_257_129_um"]), float(r["chord_65_33_um"]) + 1e-8)
            for field, threshold in (("opening_loss_pct", .002), ("opening_deviation_um", .003)):
                self.assertAlmostEqual(float(rows[1][field]), float(rows[-1][field]), delta=threshold)
            if arm == "comp_rot_free":
                for field, expected in (("prescribed_um", 120.024935),
                                        ("chord_65_33_um", 66.892278), ("chord_257_129_um", 36.568374)):
                    self.assertAlmostEqual(float(rows[1][field]), expected, delta=1e-5)

    def test_analytic_probes(self):
        disks = [r for r in self.rows if r["case"] == "disk"]
        self.assertEqual(len(disks), len(LEVELS))
        for r in disks:
            self.assertLess(float(r["opening_loss_pct"]), .001)
            self.assertLess(float(r["opening_deviation_um"]), .01)
        for name, factor in (("rectangle_limit", 1.), ("capsule_limit", 0.)):
            row, = [r for r in self.rows if r["case"] == name]
            self.assertEqual((row["components"], row["degenerate"]), ("1", "1"))
            self.assertAlmostEqual(float(row["opening_loss_pct"]), factor*100*(4-math.pi)/16)
            self.assertAlmostEqual(float(row["opening_deviation_um"]), factor*40*(math.sqrt(2)-1))
