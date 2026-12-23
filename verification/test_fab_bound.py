"""Verify the archived tolerance-screening stress test without flow solves."""
import csv
import unittest

import numpy as np

from .fab_bound import (MODES, STATES, TABLE, WALL, audit, observation_limits,
                        shortlist, validate)


class FieldBounds(unittest.TestCase):
    def test_asymmetric_observations_and_reference_motion(self):
        rng = np.random.default_rng(3571)
        core = np.arange(8).reshape(2, 4) < 3
        for _ in range(64):
            b = np.eye(2)+rng.normal(0, .06, (2, 4, 2, 2))
            u = b+rng.normal(0, .16, b.shape)
            bh = b+rng.normal(0, .02, b.shape)
            uh = u+rng.normal(0, .04, b.shape)
            q = observation_limits(u, b, uh, bh, core, ~core, np.eye(2))
            # Compute the generalized outer norm independently by a thin QR.
            _, r = np.linalg.qr(b[~core].reshape(-1, 2))
            outer = np.linalg.norm((u-b)[~core].reshape(-1, 2) @ np.linalg.inv(r), 2)
            self.assertAlmostEqual(outer, q["E"], places=12)
            for k in "EJL":
                self.assertLessEqual(abs(q[k]-q["predicted_"+k]), q["radius_"+k]+1.e-12)

    def test_margin_and_exact_limit(self):
        core = np.array([[False, True]])
        b = np.broadcast_to(np.eye(2), (1, 2, 2, 2))
        # Perturbations attaining the norm bound in both observation blocks.
        result = observation_limits(.5*b, b, .6*b, b, core, ~core, np.eye(2))
        self.assertAlmostEqual(result["L"]-result["predicted_L"], result["radius_L"])
        with self.assertRaises(ValueError):
            observation_limits(.5*b, 2.1*b, .6*b, b, core, ~core, np.eye(2))


class BudgetBounds(unittest.TestCase):
    def test_tie_sharpness_and_full_verification(self):
        pred = np.ones((2, 2))
        rad = np.full_like(pred, .25)
        true = np.array([[1., 1.25], [.75, .75]])
        first = shortlist(pred, rad, true, 1)
        self.assertEqual((first["regret"], first["bound_after"], first["bound_before"]), (.5, .5, .5))
        last = shortlist(pred, rad, true, 2)
        self.assertEqual((last["chosen"], last["bound_after"]), (1, 0.))
        for b in (0, 3, 1.5):
            with self.assertRaises(ValueError):
                shortlist(pred, rad, true, b)
        with self.assertRaises(ValueError):
            shortlist(pred, rad/2, true, 1)

    def test_nested_minimax_shortlists(self):
        rng = np.random.default_rng(3880)
        for _ in range(100):
            pred = rng.uniform(.1, 1., (5, 7))
            rad = rng.uniform(.0, .25, pred.shape)
            truth = np.maximum(0., pred+rad*rng.uniform(-1, 1, pred.shape))
            previous = np.inf
            for b in range(1, len(pred)+1):
                q = shortlist(pred, rad, truth, b)
                self.assertLessEqual(q["regret"], q["bound_after"]+1.e-12)
                self.assertLessEqual(q["bound_after"], q["bound_before"]+1.e-12)
                self.assertLessEqual(q["bound_before"], previous+1.e-12)
                previous = q["bound_before"]
            self.assertEqual(previous, 0.)

    def test_earlier_device_panel(self):
        with TABLE.open(encoding="utf8") as f:
            records = list(csv.DictReader(f))
        self.assertEqual(len(records), 720)
        validate(records)
        for s, hits in ((WALL, (4, 6, 5, 5)), (STATES, (6, 6, 6, 6))):
            summary = list(audit(records, s))
            counts = tuple(sum(q["regret"] == 0 for q in summary
                               if q["mode"] == mode and q["budget"] == 1) for mode in MODES)
            self.assertEqual(counts, hits)
            for q in summary:
                self.assertLessEqual(q["regret"], q["bound_after"]+1.e-11)
                self.assertLessEqual(q["bound_after"], q["bound_before"]+1.e-11)
                if q["mode"] == "self" and q["budget"] >= 2:
                    self.assertEqual(q["bound_after"], 0.)


if __name__ == "__main__":
    unittest.main()
