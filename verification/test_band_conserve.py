"""KKT, feasibility, coordinate and frozen-parameter checks for band_conserve."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from .band_conserve import balance
from .check_band_conserve import (DATA, DEVICES, I, floor_example, geometry, objective,
                                  reference, target)


class ConservationTests(unittest.TestCase):
    def test_dense_saddle_system_and_ray(self):
        rng = np.random.default_rng(317)
        g = rng.permutation(np.repeat(np.arange(100), rng.integers(2, 6, 100)))
        t = np.column_stack([np.exp(rng.uniform(-4., 1., len(g))), rng.normal(size=len(g)),
                             np.exp(rng.uniform(-4., 1., len(g)))])
        rho = rng.integers(0, 4, size=len(g))/4.
        z, alpha = balance(t, g, rho)
        raw, step, expected = reference(t, g, rho)
        assert_allclose(step, alpha, atol=1.e-12)
        assert_allclose(z, expected, atol=1.e-12)
        self.assertTrue(np.any(step < 1.))
        self.assertTrue(np.any(step == 1.))
        for j, a in enumerate(alpha):
            ids = g == j
            assert_allclose(z[ids].sum(axis=0), t[ids].sum(axis=0), atol=1.e-12)
            assert_allclose(raw[ids].sum(axis=0), t[ids].sum(axis=0), atol=1.e-12)
            ratio = np.min(z[ids][:, [0, 2]]/t[ids][:, [0, 2]])
            self.assertGreaterEqual(ratio, .5-1.e-12)
            if a < 1.:
                self.assertAlmostEqual(ratio, .5)
            self.assertLessEqual(objective(z[ids], t[ids], rho[ids]),
                                 objective(t[ids], t[ids], rho[ids])+1.e-12)

    def test_guard_is_not_full_lower_bound_optimum(self):
        result = floor_example()
        self.assertAlmostEqual(result["alpha"], 9/16)
        self.assertGreater(result["costs"]["guarded"], result["costs"]["bounded"])
        points = result["points"]
        assert_allclose(points["guarded"], [[.25, 15/16, .25], [.05, 1/16, .05]])
        self.assertLess(points["equality"][1][0], .05)
        for name in ("guarded", "bounded"):
            assert_allclose(np.sum(points[name], axis=0), np.sum(points["initial"], axis=0))

    def test_pairs_and_shared_partner(self):
        rho = np.array([.25, .25, 0.])
        # First cell already equals I. A shared partner generally moves it anyway.
        t = np.array([I, [2., -.6, 2.], [.4, .2, .4]])
        z, alpha = balance(t, np.zeros(3, int), rho)
        self.assertEqual(alpha[0], 1.)
        self.assertGreater(np.linalg.norm(z[0]-I), .01)
        assert_allclose(z.sum(axis=0), t.sum(axis=0))
        assert_allclose(z[:, 0], z[:, 2])
        pair, _ = balance(t[1:], np.zeros(2, int), rho[1:])
        assert_allclose(pair[0]-t[1], (I-t[1])/9)
        assert_allclose(pair[1]-t[2], -(I-t[1])/9)
        # Unequal modeled normal widths require a weighted conservation law.
        self.assertGreater(np.linalg.norm(np.array([2., 1.]) @ (pair-t[1:])), .01)

    def test_limits_and_permutation(self):
        t = np.array([[.4, -2., .4], [.1, 1., .1], [2., 0., 2.], [.9, 0., .9]])
        g = np.array([0, 1, 1, 0])
        rho = np.array([.5, .25, 0., 0.])
        same, _ = balance(t, g, np.zeros(4))
        assert_allclose(same, t)
        z, alpha = balance(t, g, rho)
        order = [3, 0, 2, 1]
        p, a = balance(t[order], g[order], rho[order])
        assert_allclose(z[order], p)
        assert_allclose(alpha, a)
        assert_allclose(z[:, 0], z[:, 2])

    def test_geometry_by_independent_face_walk(self):
        rows = [v for d in DEVICES for v in geometry(d).values()]
        self.assertEqual(sum(v["first"] for v in rows), 875)
        self.assertEqual(sum(v["partners"] for v in rows), 842)
        self.assertEqual(sum(v["sizes"].get("3", 0) for v in rows), 33)
        self.assertEqual(sum(v["beyond_one"] for v in rows), 0)
        self.assertGreater(min(v["min_cos_common"] for v in rows), .56)
        self.assertLess(max(v["max_normal_shift_deg"] for v in rows), 12.)

    def test_corrected_with_frozen_map(self):
        data = json.loads((DATA/"port_mfdco_results.json").read_text(encoding="utf8"))
        case = data["cases"]["comp_cloak_matched"]
        j = case["validation"]["selected"]["port6"]
        audited = target("comp_cloak", case["search"]["rows"][j]["x"])
        for item in audited.values():
            self.assertLess(item["max_group_error"], 1.e-10)
            self.assertGreaterEqual(item["min_diag_ratio"], .5-1.e-12)
            self.assertLess(item["final_cost"], item["initial_cost"])
            self.assertLess(item["kkt_ray_error"], 1.e-12)


if __name__ == "__main__":
    unittest.main()
