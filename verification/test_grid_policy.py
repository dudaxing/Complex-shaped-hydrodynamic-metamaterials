"""Independent checks of the selection and error bounds on small, exact examples."""
from itertools import product
import unittest

import numpy as np

from .grid_drift import shared
from .grid_policy import METHODS, box_regret, decide, losses, propose, regret, risk, transport
from .collect_band import read
from .neighbor_fields import DATA


class PolicyTests(unittest.TestCase):
    def test_historical_reversal(self):
        fixed = read("band_fixed_results")["cases"]
        report = read("grid_controls")
        with (np.load(DATA/"grid_controls.npz") as data,
              np.load(DATA/"port_mfdco_fields.npz") as baseline):
            for name, r in report["cases"].items():
                old = fixed[name]
                self.assertEqual(r["keys"], [old[k]["key"] for k in report["rules"]])
                goal = baseline[name+"_goal"]
                h0 = baseline[name+"_H"][old["index"]]
                values = [[old[k]["M"+str(m)]["L"] for k in report["rules"]] for m in (20, 25, 30)]
                np.testing.assert_allclose(r["truth"], values, atol=1.e-13)
                for mode in ("local", "world"):
                    z = data[name+"_"+mode]
                    field = h0+(z-z[0, 0])
                    err = np.linalg.norm(field[..., :-2, :], ord=2, axis=(-2, -1))
                    core = np.linalg.norm(field[..., -2:, :]-goal, ord=2, axis=(-2, -1))
                    np.testing.assert_allclose(np.hypot(err, core), r[mode], atol=1.e-12)
                for table in (r["world"], r["truth"]):
                    self.assertGreater(table[0][2], table[0][0])
                    self.assertLess(table[2][2], table[2][0])

    def test_additive_reversal(self):
        # The same tensor shift reverses a squared error ranking.
        z = np.zeros((3, 2, 5, 2))
        z[0, 1, -2:] = np.eye(2)
        z[1:] = z[0]
        z[1:, :, -2:] -= 1.1*np.eye(2)
        h = z[0, 0].copy()
        h[-2:] += 2*np.eye(2)
        f = transport(z, h)
        score = losses(f, 2*np.eye(2))
        np.testing.assert_allclose(score, [[0., 1.], [1.1, .1], [1.1, .1]], atol=1.e-13)
        for mode in ("trace", "common"):
            np.testing.assert_allclose(shared(z[0], z[:, 0], mode), z)

    def test_box_against_vertices(self):
        rng = np.random.default_rng(813)
        for _ in range(12):
            lo = rng.random((2, 3))
            hi = lo+rng.random((2, 3))
            vertices = [np.where(np.array(p).reshape(lo.shape), hi, lo)
                        for p in product((False, True), repeat=lo.size)]
            attained = np.max([v-v.min(axis=1, keepdims=True) for v in vertices], axis=(0, 1))
            np.testing.assert_allclose(box_regret(lo, hi), attained)
        self.assertEqual(box_regret(np.zeros((3, 1)), np.ones((3, 1)))[0], 0.)

    def test_bound(self):
        rng = np.random.default_rng(727)
        for _ in range(300):
            truth = rng.uniform(0., 1., (3, 7))
            pre = truth+rng.uniform(-.2, .2, truth.shape)
            j = propose(pre, "robust")
            post = pre.copy()
            post[:, j] = rng.uniform(0., 1., 3)
            post[0, j] = truth[0, j]
            actual = risk(truth, "robust")
            q = risk(post, "robust")
            i = j if q[j] <= q[0] else 0
            bound = 0.
            for model in (pre, post):
                spread = np.ptp(model-truth, axis=1).max()
                bound += 2.*spread
                self.assertLessEqual(abs(risk(model, "robust")-actual).max(), spread+1.e-13)
            self.assertLessEqual(actual[i]-actual.min(), bound+1.e-13)
            offset = rng.uniform(-3., 3., (3, 1))
            np.testing.assert_allclose(regret(truth+offset), regret(truth), atol=1.e-13)

    def test_budget(self):
        rng = np.random.default_rng(503)
        h = rng.normal(size=(3, 7, 6, 2))
        z = h+rng.normal(size=(1, 1, 6, 2))
        goal = np.eye(2)
        x = transport(z, h[0, 0])
        np.testing.assert_allclose(x, h, atol=1.e-13)
        for method in METHODS:
            calls = []

            def trial(i):
                calls.append(i)
                return h[0, i]

            choice = decide(z, h[0, 0], goal, method, trial)
            self.assertEqual(calls, [choice["proposal"]])
            self.assertGreater(calls[0], 0)
            self.assertEqual(choice["selected"], np.argmin(risk(losses(h, goal), method)))
            np.testing.assert_allclose(choice["predicted"], losses(h, goal)[:, choice["selected"]])

    def test_grid_scale_and_ties(self):
        values = np.array([[.12, .13, .15], [.05, .03, .04], [.06, .02, .01]])
        self.assertEqual(propose(values, "robust"), 1)
        self.assertEqual(propose(values, "fine"), 2)
        self.assertEqual(np.argmin(risk(values, "worst")), 0)
        z = np.zeros((3, 7, 4, 2))
        choice = decide(z, z[0, 0], np.eye(2), "robust", lambda i: z[0, i])
        self.assertEqual((choice["proposal"], choice["selected"]), (1, 1))

    def test_loss_lipschitz(self):
        rng = np.random.default_rng(911)
        a = rng.normal(size=(3, 7, 12, 2))
        b = rng.normal(size=a.shape)
        diff = a-b
        u = np.linalg.norm(diff[:, :, :-2], ord=2, axis=(-2, -1))
        v = np.linalg.norm(diff[:, :, -2:], ord=2, axis=(-2, -1))
        delta = abs(losses(a, np.eye(2))-losses(b, np.eye(2)))
        self.assertTrue(np.all(delta <= np.hypot(u, v)+1.e-13))


if __name__ == "__main__":
    unittest.main()
