"""Exhaustive endpoint checks and counterexamples for finite layout selection."""
import csv
from itertools import product
import unittest

import numpy as np
from . import joint_front as jf


def brute(points):
    """Pairwise comparison independent of the sweep used for the front."""
    return np.array([[all(a <= b) and any(a < b) for b in points] for a in points])


def best(points, cap):
    items = [(w, n, i) for i, (n, w) in enumerate(points) if n <= cap]
    return min(items, default=(np.inf, np.inf, None))


class ExactFront(unittest.TestCase):
    def test_ties_neighbours_empty(self):
        x = np.array([[2, 4], [2, 4], [2, 5], [3, 4], [1, 7], [1, 7]])
        np.testing.assert_array_equal(jf.pareto(x), [True, True, False, False, True, True])
        np.testing.assert_array_equal(jf.staircase(x), [4, 0])
        self.assertEqual(jf.select(x, np.nextafter(2., 0.)), 4)
        self.assertEqual(jf.select(x, 2.), 0)
        self.assertEqual(jf.select(x), 0)
        self.assertIsNone(jf.select(x, .99))
        self.assertTrue(jf.pareto(np.ones((7, 2))).all())
        self.assertEqual(jf.staircase(np.ones((7, 2))).tolist(), [0])
        self.assertEqual(jf.pareto([]).tolist(), [])
        self.assertEqual(jf.staircase([]).tolist(), [])
        self.assertEqual(jf.safe_select([], []), (None, np.inf, np.inf, np.inf))
        for data in ([[1, np.inf]], [[np.nan, 1]], [1, 2], [[0]]):
            with self.assertRaises(ValueError):
                jf.pareto(data)
        with self.assertRaises(ValueError):
            jf.select(x, np.nan)
        with self.assertRaises(ValueError):
            jf.dominance(x, x-1)
        with self.assertRaises(ValueError):
            jf.safe_select(x, x[:3])

    def test_weighted_sum_misses_a_step_and_cap_is_discontinuous(self):
        a = np.array([[1., 7.], [2., 6.5], [3., 5.]])
        self.assertTrue(jf.pareto(a).all())
        self.assertEqual(jf.select(a, 2.), 1)
        w = np.linspace(0, 1, 1001)
        scores = a @ np.stack([w, 1.-w])
        self.assertTrue((scores[1] > scores.min(axis=0)).all())
        truth = np.array([[1., 1.1], [.9, 9.]])
        pred = truth.copy()
        pred[0, 0] = np.nextafter(1., 2.)
        self.assertEqual(jf.select(truth, 1.), 0)
        self.assertEqual(jf.select(pred, 1.), 1)
        self.assertAlmostEqual(jf.safe_select(truth, pred, 1.).regret_bound, 7.9)

    def test_exhaustive_three_points(self):
        choices = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
        for xs in product(choices, repeat=3):
            x = np.array(xs)
            self.assertTrue(np.array_equal(jf.pareto(x), ~brute(x).any(axis=0)))
            steps = []
            for t in (-1, 0, 1, 2):
                i = best(x, t)[2]
                if i is not None and (not steps or i != steps[-1]):
                    steps.append(i)
                self.assertEqual(jf.select(x, t), i)
            self.assertEqual(jf.staircase(x).tolist(), steps)


class IntervalFront(unittest.TestCase):
    def test_possible_pairwise_domination_need_not_be_transitive(self):
        lo = [[2, 6], [0, 4], [1, 5]]
        hi = [[2, 6], [3, 7], [1, 5]]
        certain, possible = jf.dominance(lo, hi)
        self.assertTrue(possible[0, 1] and possible[1, 2] and not possible[0, 2])
        self.assertTrue(certain[2, 0])
        self.assertFalse(possible.diagonal().any())
        self.assertEqual(jf.safe_select([[0., 1.]], [[1., 3.]], .5), (None, 1., np.inf, np.inf))

    def test_cartesian_box_corners(self):
        rng = np.random.default_rng(1858)
        # Choose worst losses above every possible nominal loss.
        for _ in range(20):
            lo = rng.integers(0, 3, (3, 2))+[0, 4]
            hi = lo+rng.integers(0, 3, (3, 2))
            corners = np.where(np.array(list(product([0, 1], repeat=6))).reshape(-1, 3, 2), hi, lo)
            rel = np.stack([brute(c) for c in corners])
            front = ~rel.any(axis=1)
            np.testing.assert_array_equal(jf.dominance(lo, hi), [rel.all(axis=0), rel.any(axis=0)])
            np.testing.assert_array_equal(jf.front_bounds(lo, hi), [front.all(axis=0), front.any(axis=0)])
            for cap in (-1, 0, 1, 2, 3, 4):
                decision = jf.safe_select(lo, hi, cap)
                vals = np.array([best(c, cap)[0] for c in corners])
                self.assertEqual((decision.lower_value, decision.upper_value), (vals.min(), vals.max()))
                if decision.index is not None:
                    self.assertTrue((corners[:, decision.index, 0] <= cap).all())
                    self.assertEqual(decision.regret_bound, (corners[:, decision.index, 1]-vals).max())
                else:
                    self.assertTrue(np.isinf(vals.max()))

    def test_history_archive(self):
        with jf.HISTORY.open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 24)
        for expected, actual in zip(jf.history(), rows, strict=True):
            self.assertEqual({k: str(v) for k, v in expected.items()}, actual)
            self.assertLessEqual(expected["lower_optimal"], expected["optimal"]+1.e-14)
            self.assertGreaterEqual(expected["upper_optimal"], expected["optimal"]-1.e-14)
            self.assertLessEqual(expected["safe_regret"], expected["safe_regret_bound"]+1.e-14)
            self.assertEqual(expected["front"], expected["estimate_front"])
            self.assertEqual(expected["strict9"], int(expected["variant"] == "robust"))
        for k, goal in (("front", 8), ("certain_front", 8), ("possible_front", 10),
                        ("dominates", 33), ("pair_flips", 1)):
            self.assertEqual(sum(int(q[k]) for q in rows), goal)


if __name__ == "__main__":
    unittest.main()
