"""Check the spatial tolerance panel and the mixed-offset distance calculation."""
import csv
from importlib.util import find_spec
import unittest

import numpy as np

from . import tol_clearance as tc
from . import tol_spatialqa as qa
from .tol_extra import MODES


class SpatialTests(unittest.TestCase):
    def test_offline_panel(self):
        layouts = qa.load_layouts()
        with qa.REPORT.open(encoding="utf8") as f:
            data = list(csv.DictReader(f))
        with tc.REPORT.open(encoding="utf8") as f:
            flat = {(r["geometry"], r["device"], r["variant"]): r for r in csv.DictReader(f)}
        records = {(r["geometry"], r["device"], r["variant"]): r for r in data}
        self.assertEqual(len(data), 288)
        self.assertEqual(list(records), [(s, *case) for s in qa.SPATIAL for case in layouts])
        for case, layout in layouts.items():
            digest = qa.geometry_id(*layout)
            for s in qa.SPATIAL:
                r = records[(s, *case)]
                self.assertEqual(r["layout_sha256"], digest)
                self.assertEqual(r["bias_um"], "")
                self.assertEqual((float(r["radius_um"]), float(r["shrink"])), (0., 0.))
                self.assertEqual(int(r["qa_ok"]), int(r["h_fail"]) == int(r["g_fail"]) == 0)
                for k in ("h", "g"):
                    minimum = float(r[k+"_min_um"])
                    self.assertGreater(minimum, 0.)
                    self.assertEqual(minimum < 79.95, int(r[k+"_fail"]) > 0)
                    self.assertEqual(minimum < 80., int(r[k+"_below_80"]) > 0)
                    self.assertLessEqual(int(r[k+"_fail"]), int(r[k+"_below_80"]))
                self.assertLessEqual(int(r["g_fail_pillars"]), 2*int(r["g_fail"]))
                self.assertGreater(float(r["wall_min_um"]), 0.)
                for k in ("h", "g", "g_other", "wall"):
                    self.assertTrue(0 <= int(r[k+"_i"]) < 50 and 0 <= int(r[k+"_j"]) < 50)
            # For balanced and half-plane maps, each site sees both offsets
            # exactly once across the two signs. The same identity holds over
            # the two complementary shell/background supports at fixed sign.
            for mode in set(MODES)-{"shell", "background"}:
                self.assertEqual(sum(int(records[(f"{sign}_{mode}", *case)]["h_fail"])
                                     for sign in ("minus2", "plus2")),
                                 sum(int(flat[(sign, *case)]["h_fail"]) for sign in ("minus2", "plus2")))
            for sign in ("minus2", "plus2"):
                self.assertEqual(sum(int(records[(f"{sign}_{mode}", *case)]["h_fail"])
                                     for mode in ("shell", "background")),
                                 sum(int(flat[(b, *case)]["h_fail"]) for b in (sign, "nominal")))

    def test_offset_indices(self):
        layouts = qa.load_layouts()
        keys, ids = qa.layout_ids(layouts)
        grids = dict(qa._grids(layouts, ids, len(keys)))
        for case in layouts:
            for mode in MODES:
                minus, plus = [grids[(f"{s}_{mode}", *case)] for s in ("minus2", "plus2")]
                np.testing.assert_array_equal(plus % len(keys), ids[case].reshape(50, 50))
                np.testing.assert_array_equal(plus // len(keys), qa.pattern(mode, case[0])+1)
                np.testing.assert_array_equal(minus+plus, 2*(ids[case].reshape(50, 50)+len(keys)))

    @unittest.skipUnless(find_spec("shapely"), "install CAD geometry dependencies")
    def test_mixed_distances(self):
        class Rectangles:
            @staticmethod
            def shape_local_polygon(kind, p, n_pts):
                return np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])*p[:2]/2

        keys = [(0, np.array([.9, .9, 0.]).tobytes())]
        grids = {(i, j): np.array([[i, j]]) for i in range(3) for j in range(3)}
        data = qa._measure(Rectangles(), keys, grids)
        for (i, j), row in data.items():
            self.assertAlmostEqual(row["g_min_um"], 80-2*(i+j-2))
            self.assertAlmostEqual(row["h_min_um"], 720+4*(min(i, j)-1))
            self.assertEqual(row["g_fail"], int(i+j > 2))
