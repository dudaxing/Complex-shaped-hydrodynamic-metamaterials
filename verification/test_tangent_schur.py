"""Small open patch tests for the six-mode Fréchet and bridge derivatives."""
import json
import unittest

import numpy as np

from . import tangent_schur as ts


class TestTangentSchur(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(ts.RESULTS.read_text(encoding="utf8"))
        cls.panel, ids, k, p = ts.samples()
        cls.tiles = {m: ts.load_blocks(m, ids, k, p) for m in ts.MESHES}

    def test_uniform_force_is_boundary_work(self):
        self.assertEqual(self.panel, self.data["examples"])
        for m, blocks in self.tiles.items():
            d = ts.boundary_load(m)
            for block in blocks.values():
                np.testing.assert_allclose(block[1], d, atol=1.e-12, rtol=0.)
                np.testing.assert_allclose(block[2], 0., atol=1.e-13)
            self.assertLess(self.data["identities"][str(m)]["max_load"], 1.e-12)

    def test_joint_direction(self):
        # Excite A, F, C and H independently. The physical open tiles have
        # geometry-independent forcing, so the archive alone cannot test this.
        g = np.random.default_rng(14)
        a = g.normal(size=(8, 8))
        shape = lambda i, j: g.normal(size=(i, j))
        base = ts.System(a.T @ a+np.eye(8), shape(8, 2), shape(20, 16), shape(10, 2))
        d = ts.System(shape(8, 8), shape(8, 2), shape(20, 16), shape(10, 2))
        target = np.eye(2)
        _, _, z, dz, d2, dl, split, _ = ts.derivative(base, d, target)
        h = 1.e-4
        a, b = base.plus(d, h).evaluate(), base.plus(d, -h).evaluate()
        np.testing.assert_allclose((a-b)/(2*h), dz, atol=1.e-6)
        np.testing.assert_allclose((a+b-2*z)/(2*h*h), d2, atol=1.e-6)
        self.assertAlmostEqual((ts.loss(a, target)-ts.loss(b, target))/(2*h), dl, places=5)
        self.assertGreater(min(abs(v) for v in split.values()), 1.e-4)
        self.assertAlmostEqual(sum(split.values()), dl, places=10)

    def test_real_patch(self):
        case = self.panel["comp_cloak_free"]
        goal = np.array(case["goal"])
        data = {}
        for m in (20, 25):
            tile = self.tiles[m]
            bg = ts.op._global([tile[-1]]*9, 3, 6)[0]
            a, b = (ts.prepare(tile, case[k], bg, m)[0] for k in ("anchor", "window"))
            data[m] = ts.replacement(a, b, goal)
            direct = ts.assess(data[m], goal)
            self.assertLess(direct["dL"], 0)
            self.assertGreater(direct["fractions"][-1]["change_L"], 0)
            self.assertLess(direct["fd"][2]["Z"], 1.e-6)
        mix = ts.assess(data[25], goal, data[20])
        self.assertLess(mix["bridge"][1]["Z"], 1.e-5)
        self.assertLess(mix["fd"][2]["calibrated"], 1.e-6)
        self.assertAlmostEqual(mix["dL"], self.data["mixed"]["comp_cloak_free_window_25"]["dL"])

    def test_nonsmooth(self):
        with self.assertRaises(ValueError):
            ts.loss_gradient(np.zeros((10, 2)), np.zeros((2, 2)))
        w = np.zeros((10, 2))
        w[:2] = np.eye(2)
        with self.assertRaises(ValueError):
            ts.loss_gradient(w, np.zeros((2, 2)))
        w[1, 1] = 0.
        g, _ = ts.loss_gradient(w, np.zeros((2, 2)))
        np.testing.assert_allclose(g, w)

    def test_stability_and_archive(self):
        for key, count in (("direct", 72), ("mixed", 48)):
            self.assertEqual(len(self.data[key]), count)
            for row in self.data[key].values():
                self.assertLess(row["fd"][2]["L"], 2.e-7)
                self.assertLess(row["fd"][2]["Z"], 2.e-7)
                if key == "direct":
                    self.assertGreater(row["stability"]["min_eig"], -1.)
                    self.assertLess(row["remainder_check"], 1.e-10)
                    self.assertLess(row["adjoint_error"], 1.e-10)
                else:
                    self.assertLess(row["bridge"][1]["Z"], 2.e-5)
                    self.assertLess(row["bridge"][1]["L"], 2.e-5)
                for step in row["fractions"]:
                    for k in ("Z", "L", "cal"):
                        self.assertLessEqual(step["err_"+k], step["bound_"+k]+1.e-10)


if __name__ == "__main__":
    unittest.main()
