"""Small deterministic checks independent of the device runs."""
from itertools import product
import unittest

import numpy as np

from .grid_policy import losses, risk
from .limit_guard import guard
from .limit_policy import enclosure, pair_interval, propose
from .limit_search import extend, factory, K, REF, weights
from .limit_statistics import mag


class Limits(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(123456)
        self.goal = np.eye(2)
        self.h = np.vstack((np.zeros((4, 2)), self.goal))

    def test_moments_and_error_propagation(self):
        w = weights()
        np.testing.assert_allclose([w.sum(), w@K], [1., REF], atol=2.e-16)
        self.assertTrue(np.all(w > 0.))
        with self.assertRaises(ValueError):
            weights(ref=.5)
        x = self.rng.normal(size=(2, 6, 2))
        a = self.rng.normal(size=x.shape)
        z = x+(K-REF)[:, None, None, None]*a
        np.testing.assert_allclose(extend(z)[-1], x, atol=2.e-15)
        r = self.rng.normal(size=z.shape)
        self.assertTrue(np.all(mag(extend(r)[-1]) <= w@mag(r)+1.e-13))

    def test_frozen_reference(self):
        first = self.rng.normal(size=(3, 6, 2))
        anchor = first[0].copy()
        z = self.rng.normal(size=first.shape)
        score, b = factory(self.h, self.goal, anchor, first, z)
        v = self.h+(first-anchor)
        exact = losses(v[None]+extend(z-z[0])[:, None], self.goal)
        np.testing.assert_allclose(b, exact.min(1))
        for i, f in enumerate(v):
            self.assertAlmostEqual(score(f), (exact[:, i]-b).max())
        z.fill(0.)
        self.assertAlmostEqual(score(v[0]), (exact[:, 0]-b).max())

    def test_boxes_include_self(self):
        lo = self.rng.random((2, 4))
        hi = lo+self.rng.random(lo.shape)
        a, b = enclosure(lo, hi)
        scores = []
        for bits in product((False, True), repeat=lo.size):
            x = np.where(np.array(bits).reshape(lo.shape), hi, lo)
            scores.append(risk(x, "robust"))
        np.testing.assert_allclose(a, np.min(scores, axis=0))
        np.testing.assert_allclose(b, np.max(scores, axis=0))
        for z in enclosure(lo[:, :1], hi[:, :1]):
            self.assertEqual(z[0], 0.)

    def test_pair_amid_perturbations(self):
        for _ in range(50):
            h = self.rng.normal(size=(3, 2, 6, 2))
            noise = self.rng.normal(size=h.shape)*.02
            state = pair_interval(h, mag(noise), self.goal)
            gap = np.diff(losses(extend(h+noise), self.goal), axis=1).ravel()
            d = gap.min()+gap.max()
            self.assertLessEqual(state["limits"][0], d+1.e-13)
            self.assertGreaterEqual(state["limits"][1], d-1.e-13)
            if state["resolved"]:
                self.assertEqual(int(np.argmin(state["upper"])), int(d <= 0))

    def test_no_hidden_fine_inputs(self):
        z = self.rng.normal(size=(3, 7, 6, 2))
        for mode, allowed in (("legacy", 7), ("shared", 9), ("screen", 13), ("all", 21)):
            seen = set()

            def get(g, i):
                seen.add((g, i))
                return z[g, i]

            j, _, log = propose(self.h, self.goal, get, mode)
            self.assertTrue(0 < j < 7 and len(seen) <= allowed)
            self.assertEqual(log["proposal"], j)
            if mode == "screen":
                self.assertEqual(len(seen)-9, sum("request" in t for t in log["screen"]))

    def test_guard_abstention_and_refinement(self):
        h0, h1 = self.h, self.h*1.03

        def query(g, n):
            return [h0, h1], [.1 if n == 4 else 1.e-6]*2

        result, hist = guard(h0, h1, self.goal, query)
        self.assertEqual(result, 0)
        self.assertEqual(hist[0]["request"], 2)
        self.assertEqual(len(hist), 3)
        self.assertTrue(hist[-1]["resolved"])
        _, tie = guard(h0, h0, self.goal, lambda g, n: ([h0, h0], [0., 0.]))
        self.assertFalse(tie[-1]["resolved"])
        with self.assertRaises(ValueError):
            guard(h0, h1, self.goal, lambda g, n: ([h0, h1], [-1., 0.]))


if __name__ == "__main__":
    unittest.main()
