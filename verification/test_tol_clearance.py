"""Check the clearance panel offline and exercise the nearest-pair pruning."""
import csv
from importlib.util import find_spec
import unittest

import numpy as np

from . import tol_clearance as tc


class TestClearancePanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tc.REPORT.open(encoding="utf8") as stream:
            cls.rows = list(csv.DictReader(stream))

    def test_full_panel_and_thresholds(self):
        digest = {case: tc.geometry_id(*layout) for case, layout in tc.load_layouts().items()}
        self.assertEqual(len(digest), 18)
        self.assertEqual(tc.SAMPLES, 2880)
        self.assertEqual([(r["geometry"], r["device"], r["variant"]) for r in self.rows],
                         [(name, *case) for name in tc.GEOMETRY for case in digest])
        for row in self.rows:
            self.assertEqual(row["layout_sha256"], digest[row["device"], row["variant"]])
            self.assertEqual(tuple(float(row[k]) for k in ("bias_um", "radius_um", "shrink")),
                             tc.GEOMETRY[row["geometry"]])
            for k in ("h", "g"):
                d = float(row[k+"_min_um"])
                self.assertGreater(d, 0)
                self.assertEqual(int(row[k+"_below_80"]) > 0, d < 80.)
                self.assertEqual(int(row[k+"_fail"]) > 0, d < 79.95)
                self.assertLessEqual(int(row[k+"_fail"]), int(row[k+"_below_80"]))
            self.assertEqual(int(row["qa_ok"]), int(row["h_fail"]) == int(row["g_fail"]) == 0)
            self.assertLessEqual(int(row["g_fail_pillars"]), 2*int(row["g_fail"]))
            self.assertGreater(float(row["wall_min_um"]), 0.)
            for k in ("h", "g", "g_other", "wall"):
                self.assertTrue(0 <= int(row[k+"_i"]) < 50 and 0 <= int(row[k+"_j"]) < 50)

    def test_nominal_against_dual_version_cad(self):
        nominal = {r["layout_sha256"]: r for r in self.rows if r["geometry"] == "nominal"}
        for name, fields in (("cad_matrix.csv", [("h_dense_um", "h_min_um"), ("gap_dense_um", "g_min_um")]),
                             ("cad_prism_matrix.csv", [("wall_clearance_um", "wall_min_um")])):
            with (tc.DATA/name).open(encoding="utf8") as stream:
                records = [r for r in csv.DictReader(stream) if r["key"] in nominal]
            self.assertEqual(len(records), 36)
            for r in records:
                for source, column in fields:
                    self.assertAlmostEqual(float(r[source]), float(nominal[r["key"]][column]),
                                           delta=5.01e-5, msg=f"{r['device']} {r['variant']} {column}")

    def test_pairs_cover_both_diagonals_once(self):
        a, b, _, _ = tc._pairs((50, 50))
        self.assertEqual(len(a), 9702)
        self.assertTrue(np.all(a < b))
        self.assertEqual(len(set(zip(a, b))), 9702)


@unittest.skipUnless(find_spec("shapely"), "install CAD geometry dependencies")
class TestClearanceGeometry(unittest.TestCase):
    class Rectangles:
        @staticmethod
        def shape_local_polygon(kind, p):
            return np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])*p[:2]/2

    def measure(self, params, indices):
        keys = [(0, np.array(p, dtype=np.float64).tobytes()) for p in params]
        return tc._measure_all(self.Rectangles(), keys, {"test": np.array(indices)})["test"]

    def test_count_pairs_once_and_distinguish_tolerance(self):
        q = self.measure([[.90005, .901, 0.]], [[0, 0], [0, 0]])
        self.assertAlmostEqual(q["g_min_um"], 79.2)
        self.assertAlmostEqual(q["wall_min_um"], 39.6)
        self.assertEqual((q["g_below_80"], q["g_fail"], q["g_fail_pillars"]), (4, 2, 4))
        self.assertEqual(q["h_fail"], 0)
        self.assertEqual(q["qa_ok"], 0)

    def test_diagonal_only_failures_and_cell_containment(self):
        for sign, indices in ((1, [[0, 1], [1, 0]]), (-1, [[1, 0], [0, 1]])):
            q = self.measure([[1.32, .05, sign*np.pi/4], [.2, .2, 0.]], indices)
            self.assertAlmostEqual(q["g_min_um"], 800*(np.sqrt(2)-1.32))
            self.assertEqual((q["g_fail"], q["g_fail_pillars"], q["h_fail"]), (1, 2, 2))
            self.assertEqual(q["g_other_j"]-q["g_j"], sign)
        with self.assertRaisesRegex(ValueError, "open cell"):
            self.measure([[1., .1, 0.]], [[0, 0], [0, 0]])
