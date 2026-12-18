"""Independent checks for the grid-pair attribution and archived example."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from . import grid_reversal as study


class GridAlgebraTests(unittest.TestCase):
    def test_split_and_svd(self):
        rng = np.random.default_rng(1709)
        for n in (2, 7, 87):
            old, new = rng.standard_normal((2, 2, n, 2))*.1
            z, maps = study.split(old, new)
            expected = []
            for u, v in zip(old, new):
                _, singular, vt = np.linalg.svd(u, full_matrices=False)
                _, fine, wt = np.linalg.svd(v, full_matrices=False)
                expected.append([fine[0]**2-singular[0]**2,
                                 np.linalg.norm(v@wt[0])**2-np.linalg.norm(v@vt[0])**2])
            change, release = np.subtract(expected[1], expected[0])
            assert_allclose(z["frozen"][2], release, atol=1.e-14)
            assert_allclose([maps.sum(), sum(z["adaptive"]), z["change"]], change, atol=1.e-14)
            rev, rmap = study.split(old[::-1], new[::-1])
            assert_allclose(rmap, -maps, atol=1.e-14)
            assert_allclose(rev["adaptive"], -np.array(z["adaptive"]), atol=1.e-14)
            self.assertLessEqual(abs(z["anchor"]-z["final"]), z["bound"]+1.e-14)

    def test_repeated_singular_values_and_constant_drifts(self):
        u = np.stack([np.eye(2), -2.*np.eye(2)])
        h = np.array([[.3, -.4], [.2, .1]])
        z, _ = study.split(u, u+h)
        assert_allclose([z["frozen"][1], z["adaptive"][1], z["bound"]], 0., atol=1.e-13)
        assert_allclose(z["anchor"], z["final"], atol=1.e-14)
        z, _ = study.split(u, u+np.stack([h, -h]))
        assert_allclose([z["frozen"][0], z["adaptive"][0]], 0., atol=1.e-14)
        z, _ = study.split(u, 2*u)
        assert_allclose(z["frozen"][2], 0., atol=1.e-14)
        with self.assertRaises(ValueError):
            study.split(u, np.full_like(u, np.nan))
        with self.assertRaises(ValueError):
            study.split(u, np.zeros((2, 3, 2)))

    def test_core_identity_and_threshold(self):
        rng = np.random.default_rng(42)
        for c in rng.normal(size=(15, 2, 2)):
            assert_allclose(sum(study.core_terms(c)["squared"]), np.linalg.norm(c, 2)**2)
        # Pure signed bias gives an affine contrast (t+3)^2 - (t-1)^2 + 2.
        core = [study.core_terms(k*np.eye(2)) for k in (-1., 3.)]
        self.assertAlmostEqual(study.threshold(dict(core=core, gap=[2., 8., 10.]))["root"], -1.25)
        self.assertIsNone(study.threshold(dict(core=core[::-1])))


class GridArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.spatial = study.analyze()

    def test_archives_and_telescoping(self):
        saved = json.loads(study.RESULT.read_text(encoding="utf-8"))
        self.assertEqual(self.data["layouts"], saved["layouts"])
        self.assertEqual(len(self.data["pairs"]), 35)
        self.assertLess(self.data["max_closure"], 1.e-14)
        for name, rec in self.data["pairs"].items():
            a, b, c = rec["steps"].values()
            for k in ("E2", "J2", "L2"):
                assert_allclose(a[k]["change"]+c[k]["change"], b[k]["change"], atol=1.e-14)
            for step, r in rec["steps"].items():
                for k in ("E2", "J2", "L2"):
                    expected = saved["pairs"][name]["steps"][step][k]
                    for column in ("frozen", "adaptive", "initial", "final", "anchor", "bound"):
                        assert_allclose(r[k][column], expected[column], atol=1.e-13, rtol=0.)
                assert_allclose(np.add(r["E2"]["near"], r["E2"]["far"]), r["E2"]["frozen"],
                                atol=1.e-14)
                assert_allclose(sum(r["L2"]["frozen"]), r["L2"]["change"], atol=1.e-14)
        with np.load(study.MAPS) as z:
            for k, field in self.spatial.items():
                assert_allclose(field, z[k], atol=1.e-14, rtol=0.)

    def test_fixed_free_counterexample(self):
        r = self.data["pairs"]["F_A__F_B"]
        gaps = np.array([z["gap"] for z in r["grids"].values()])
        assert_array_equal(np.sign(gaps), [[1, 1, 1], [1, 1, 1], [1, -1, -1]])
        assert_allclose(gaps[:, 2]*1.e6, [492.619415, 180.550391, -232.049628], atol=1.e-6)
        step = r["steps"]["M20_M30"]["L2"]
        self.assertGreater(step["fixed_axes"], 0.)
        self.assertGreater(step["mismatch_only"], 0.)
        self.assertLess(step["common_only"], 0.)
        self.assertLess(step["anchor"]+step["bound"], 0.)
        root = r["M20_bias_threshold"]["root"]
        self.assertLess(step["bias_step"], root)
        self.assertGreater(r["steps"]["M20_M25"]["L2"]["bias_step"], root)
        data = study.archives()[0]
        def actual(k):
            y = data[k][0]
            return study.squared(y[:-2])+study.squared(y[-2:]-study.TARGET+root*np.eye(2))
        self.assertAlmostEqual(actual("F_A"), actual("F_B"), places=14)

    def test_shared_anchor_limits(self):
        layouts = study.archives()[0]
        for i in (1, 2):
            key = "M20_"+study.MESHES[i]
            shared = self.data["transfer_from_F_A"][key]
            misses = []
            for arm in "FM":
                for r in study.RULES:
                    a, b = arm+"_A", arm+"_"+r
                    step = self.data["pairs"][a+"__"+b]["steps"][key]["L2"]
                    self.assertGreater(step["anchor"]*step["final"], 0.)
                    self.assertGreater(step["bias_only"]*step["final"], 0.)
                    if (shared["all"][b]-shared["all"][a])*step["final"] < 0:
                        misses.append(b)
            self.assertEqual(misses, ["M_B", "M_C"] if i == 1 else [])
            names = ["S"+str(j) for j in range(8)]
            y = [layouts[n][i] for n in names]
            actual = [study.squared(f[:-2])+study.squared(f[-2:]-study.TARGET) for f in y]
            for scores in shared.values():
                assert_array_equal(np.argsort([scores[n] for n in names]), np.argsort(actual))


if __name__ == "__main__":
    unittest.main()
