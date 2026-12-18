"""Independent periodic MAC wall, channel and FE regression checks."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from . import limit_cell as lc


class LimitCellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(lc.OUTPUT.read_text(encoding="utf-8"))

    def test_wall_policy(self):
        tol = lc.WALL
        phi = np.array([-2., -1., -.1, 0., .7, 1., 1.5])*tol
        assert_array_equal(lc.snap(phi), np.array([-2., 0., 0., 0., 0., 0., 1.5])*tol)
        with self.assertRaises(ValueError):
            lc.snap(np.nan)
        for m, expected in ((20, 144), (25, 225), (30, 256)):
            p, u, v = lc.cell_distances(None, "square", m)
            self.assertEqual(int((p <= 0).sum()), expected)
            assert_array_equal(u, v.T)

    def test_exact_channel_and_clip(self):
        for m in (16, 20, 25, 30, 57, 66):
            exact = lc.channel(m)
            got = lc.periodic(None, "channel", m)
            assert_allclose(got["K"], [[exact["Kxx"], 0.], [0., 0.]], atol=1.e-11)
            self.assertEqual(exact["floor_error"] > 0, got["clamped"] > 0)
        self.assertEqual(lc.channel(25)["n"], 10)
        for m in (16, 66, 116):
            assert_allclose(lc.channel(m)["a"], .02, atol=1.e-12)

    def test_square_reference_and_macro(self):
        square = self.report["cells"]["square"]
        self.assertEqual(self.report["revision"], lc.REV)
        self.assertEqual(square["locked_background"], lc.LOCKED_BACKGROUND)
        assert_allclose(square["locked_background"], square["fem"][-1]["mean"], rtol=1.e-8)
        check = lc.fitted(None, "square", 1)
        assert_allclose(check["K"], square["fem"][0]["K"], atol=1.e-12)
        assert_allclose(check["area"], 1.-lc.WIDTH**2, atol=1.e-14)
        self.assertEqual(len(self.report["samples_check"]), 3)
        for case in self.report["samples_check"]:
            self.assertLess(case["normalized_distance_error"], lc.WALL)
        for m in (20, 25, 30):
            x = lc.periodic(None, "square", m)
            y = next(t for t in square["mac"] if t["m"] == m)
            assert_allclose(x["K"], y["K"], atol=1.e-12)

    def test_reference_and_doubling(self):
        for name, q in self.report["cells"].items():
            self.assertGreaterEqual(max(z["m"] for z in q["mac"]), 320)
            self.assertEqual(len(q["fem"]), 5)
            ref = q["graded"]["2.5"] if name == "square" else q["fem"]
            assert_allclose([t["area"] for t in ref], ref[0]["area"], atol=1.e-12)
            assert_allclose(q["reference"], ref[-1]["K"])
            for row in (*ref, *q["mac"]):
                self.assertLess(row["residual"], 1.e-8)
                self.assertLess(row["reciprocity"], 1.e-8)
                self.assertGreater(np.linalg.eigvalsh(row["K"]).min(), 0.)
            pairs = lc.diagnose(q, np.asarray(q["reference"]))["pairs"]
            self.assertEqual(len(q["pairs"]), len(pairs))
            for old, new in zip(q["pairs"], pairs, strict=True):
                assert_allclose(list(old.values()), list(new.values()), atol=1.e-12)

    def test_synthetic_first_order(self):
        ref = np.eye(2)
        q = dict(mac=[dict(m=m, K=ref*(1+1./m)) for m in (19, 20, 21, 39, 40, 41, 80)])
        z = next(p for p in lc.diagnose(q, ref)["pairs"] if p["coarse"] == 20)
        assert_allclose([z["alignment"], z["apparent_order"]], 1.)
        assert_allclose([z["h_error"], z["average_h_error"]], 0., atol=1.e-14)


if __name__ == "__main__":
    unittest.main()
