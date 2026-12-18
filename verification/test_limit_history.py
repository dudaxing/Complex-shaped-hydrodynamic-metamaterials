"""Algebra, leakage guards and replay of the six-device archival check."""
from copy import deepcopy
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from . import limit_history as study


class DifferenceBounds(unittest.TestCase):
    def test_closure_and_negative_cycles(self):
        x = np.array([[0., 1., 9.], [4., 0., 2.], [5., 3., 0.]])
        u = study.closure(x[None])
        self.assertEqual(u[0, 0, 2], 3.)
        x[2, 0] = -4.
        with self.assertRaises(study.Infeasible):
            study.closure(x[None])
        f = np.array([[.02, .01], [.01, .02]])
        with self.assertRaises(study.Infeasible):
            study.constraints([f], .001, (1, .02, .019))

    def test_sharp_bounds_are_attainable(self):
        rng = np.random.default_rng(490)
        for _ in range(10):
            x = rng.random((3, 5))
            noise = rng.uniform(-.15, .15, (2, 3, 5))
            u = study.constraints(list(x+noise), .30, (1, *x[0, :2]))
            lo, hi, bounds = study.sharp(u)
            r = study.regret(x)
            self.assertTrue(np.all(study.gaps(x) <= u+1.e-12))
            self.assertTrue(np.all((lo <= r+1.e-12) & (r <= hi+1.e-12)))
            self.assertTrue(np.all(study.gaps(r) <= bounds+1.e-12))
            for i in range(5):
                assert_allclose(study.regret(u[:, :, i])[i], lo[i], atol=1.e-12)
                assert_allclose(study.regret(-u[:, i, :])[i], hi[i], atol=1.e-12)
                for j in range(5):
                    witnesses = []
                    for m in range(3):
                        # Maximise i on one grid and minimise j on all others.
                        y = u[:, :, j].copy()
                        y[m] = -u[m, i, :]
                        y -= y.min(axis=1, keepdims=True)
                        y[0] += x[0, 0]-y[0, 0]
                        assert_allclose(y[0, :2], x[0, :2], atol=1.e-12)
                        self.assertTrue(y.min() >= -1.e-12)
                        self.assertTrue(np.all(study.gaps(y) <= u+1.e-12))
                        s = study.regret(y)
                        witnesses.append(s[i]-s[j])
                    assert_allclose(max(witnesses), bounds[i, j], atol=1.e-12)

    def test_rank_and_common_shift(self):
        scores = {"target": 1.e6, **{str(i): i for i in range(1, 6)}}
        self.assertEqual(study.held_out(scores, "target", 5/6), 5)
        self.assertEqual(study.held_out(scores, "target", .5), 3)
        self.assertTrue(np.isinf(study.held_out(scores, "target", .9)))
        x = np.arange(21.).reshape(3, 7)
        y = x+np.array([[2.], [1.], [-6.]])
        assert_array_equal(study.constraints([x], .3), study.constraints([y], .3))
        assert_array_equal(study.regret(x), study.regret(y))

    def test_affine_extrapolation_and_error_amplification(self):
        w = study.weights()
        h = 1./np.array(study.MESHES)
        assert_allclose([w.sum(), w@h], [1., 1./35], atol=1.e-15)
        self.assertGreater(abs(w).sum(), 1.)
        goal = np.eye(2)
        fields = np.zeros((3, 2, 4, 2))
        fields[:, :, -2:] = goal
        fields[:, :, 0, 0] = (2.-3.*h)[:, None]
        p = study.extrapolate(fields, goal)
        assert_allclose(p["field"], 2.-3./35)
        assert_allclose(p["loss"], p["field"])
        assert_allclose(p["carry"], 2.-3./30)


class DeviceHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = study.archive()
        cls.data, cls.bounds = study.analyze(cls.cases)

    def test_held_out_labels_cannot_change_radius_or_forecast(self):
        dev = "comp_cloak"
        cases = deepcopy(self.cases)
        for arm in study.ARMS:
            c = cases[dev+"_"+arm]
            c["truth"][:, 3] += 4.
            c["actual35"][0] += 2.
        output = {}
        study.assess(cases, "post", True, 5, output)
        k = "post_relative_5"
        base = self.data["extrapolation"]["post_carry"]["arms"]
        experiment = study.finite_grid(cases, "post", "carry")["arms"]
        for arm in study.ARMS:
            n = dev+"_"+arm
            i = self.data["arms"].index(n)
            assert_array_equal(output[k][i], self.bounds[k][i])
            for name in ("abs_radius", "gap_radius", "predicted"):
                self.assertEqual(experiment[n][name], base[n][name])

    def test_conditional_validity_and_failure(self):
        runs = self.data["intervals"]
        s = runs["post_relative_5"]["summary"]
        self.assertEqual((s["group_coverage"], s["coverage"], s["strict"]), (5, 11, 0))
        self.assertEqual((s["declared"], s["wrong"]), (307, 1))
        self.assertEqual((s["last_declared"], s["last_wrong"]), (300, 0))
        self.assertEqual(runs["post_relative_5"]["arms"]["comp_cloak_free"]["errors"], [[2, 3, 2]])
        for key, case in runs.items():
            for i, row in enumerate(case["arms"].values()):
                if not row["feasible"]:
                    self.assertTrue(np.isnan(self.bounds[key][i]).all())
                    continue
                self.assertLessEqual(row["limit"], row["separate"]+1.e-12)
                if row["coverage"]:
                    self.assertEqual(row["wrong"], 0)
                    self.assertTrue(row["risk_coverage"])
                    self.assertLessEqual(row["excess"], row["limit"]+1.e-12)
        self.assertEqual(runs["post_relative_3"]["summary"]["feasible"], 10)

    def test_replay_files(self):
        saved = json.loads(study.RESULT.read_text(encoding="utf8"))
        self.assertEqual(saved["arms"], list(self.cases))
        with np.load(study.FIELDS) as a:
            self.assertEqual(set(a.files), set(self.bounds))
            for key, v in self.bounds.items():
                assert_allclose(v, a[key], atol=1.e-12, rtol=0.)
        for section in ("intervals", "extrapolation"):
            for key, value in self.data[section].items():
                for name, num in value["summary"].items():
                    assert_allclose(saved[section][key]["summary"][name], num, atol=1.e-12, rtol=0.)
        for model in self.data["extrapolation"].values():
            self.assertEqual((model["summary"]["layouts"], model["summary"]["comparisons"]), (19, 7))
            self.assertEqual(len(model["gap_scores"]), 5)


if __name__ == "__main__":
    unittest.main()
