"""Independent checks of the projected substitution and archived Green reference."""
import unittest
import numpy as np
from .fab_adjoint import evaluate
from .reserve_block import predict
from .reserve_block_study import ARMS, DATA, GOAL, GROUP, METHODS, STARTS, SYSTEMS, green, history
from .bridge_model import read


def records(name):
    return read(DATA/("reserve_block_"+name+".csv"))


def loss(z):
    G = z[..., [0, 1, 1, 2]].reshape(z.shape[:-1]+(2, 2))
    C = z[..., 3:].reshape(z.shape[:-1]+(2, 2))
    return np.sqrt(np.maximum(0., np.linalg.eigvalsh(G)[..., -1])+np.linalg.norm(C, 2, axis=(-2, -1))**2)


class TestSubstitution(unittest.TestCase):
    @staticmethod
    def small():
        # A singular rank-2 matrix change in the same local range as the
        # perturbed RHS. This also changes the readout and direct term.
        rng = np.random.default_rng(109)
        normal = rng.standard_normal((13, 2))
        normal[4:] = 0.
        base = np.eye(13)*2
        op = np.stack([base, base+.4*normal@normal.T, base, base])
        f = .02*rng.standard_normal((13, 2))
        rhs = np.stack([f, f+.01*normal, f+.015*normal, f])
        direct = np.array([.05, .04, .055, .05])[:, None, None]*np.eye(2)
        bg = np.tile(.065*np.eye(2), (2, 2, 1, 1))
        anchor = np.zeros(4, dtype=int)
        edits = np.array([(0, 1), (1, 2), (2, 3), (3, 1)])
        scenarios = [(2., 0., bg), (2., .2, bg)]
        obs = np.arange(4) < 2, np.arange(4) >= 2, GOAL
        return (op, rhs, direct), anchor, scenarios, obs, edits

    def test_exact_singular_change_and_unchanged_block(self):
        lib, cur, ref, obs, edits = self.small()
        g = [(0,), (1,), (2,), (0, 1), (0, 1, 2, 3)]
        offset = np.full((4, 2, 2), .0003)
        pred, info = predict(lib, cur, ref, obs, edits, g, offset, depth=2, n=2, r=1)
        self.assertEqual(info["columns"], 18)
        self.assertLess(info["projected"], 1.e-11)
        self.assertLess(info["residual"], 1.e-11)
        for x, rows in zip(pred, g, strict=True):
            y = cur.copy()
            for j in rows:
                p, dst = edits[j]
                y[p] = dst
            expected = evaluate(lib, y, ref, obs, offset=offset, n=2, r=1)[1]
            np.testing.assert_allclose(x, expected, rtol=0., atol=1.e-12)

    def test_invalid_edits(self):
        lib, cur, ref, obs, edits = self.small()
        for bad, groups in [(edits, [(0, 0)]), (edits, []), (edits, [(4,)]),
                            (edits, [(1.5,)]), (edits[[0, 0]], [(0,)]), (edits*0, [(0,)])]:
            with self.assertRaises(ValueError):
                predict(lib, cur, ref, obs, bad, groups, None, n=2, r=1)

    def test_green_interaction_readout(self):
        # With d changing at two adjacent cells but S fixed, x=x0. The
        # independent field sum still omits the off-diagonal readout term J.
        lib, cur, ref, obs, edits = self.small()
        lib = (np.repeat(lib[0][:1], 4, axis=0), *lib[1:])
        root, exact, err, cols = green(lib, cur, edits[:2], n=2, r=1)
        self.assertEqual(cols, 28)
        self.assertLess(err, 1.e-12)
        a, b = exact((0,))[0], exact((1,))[0]
        together, separate, info = exact((0, 1))
        updated = cur.copy()
        updated[edits[:2, 0]] = edits[:2, 1]
        direct = evaluate(lib, updated, ref, obs, n=2, r=1)[0]
        np.testing.assert_allclose(together, direct, atol=1.e-14, rtol=0.)
        np.testing.assert_allclose(separate, a+b-root, atol=1.e-14, rtol=0.)
        self.assertAlmostEqual(info["uncoupled_residual"], 0., places=14)
        self.assertGreater(info["raw_difference"], 1.e-8)
        self.assertAlmostEqual(info["raw_bound"], info["raw_difference"], places=14)

    def test_green_cost_and_envelope(self):
        costs = records("cost")
        expected = {(v, m, wall, k) for v in STARTS for m, wall in SYSTEMS for k in ("green", "krylov", "six")}
        for q in costs:
            expected.remove((q["start"], int(q["mesh"]), q["wall"], q["kind"]))
            self.assertEqual(int(q["columns"]), {"green": 320, "krylov": 38, "six": 2}[q["kind"]])
            self.assertLess(float(q["residual"]), 1.e-7)
            self.assertGreater(float(q["seconds"]), 0.)
        self.assertFalse(expected)
        rows = records("residual")
        self.assertEqual(len(rows), len(GROUP)*len(STARTS)*len(SYSTEMS))
        for q in rows:
            self.assertGreater(float(q["sigma_min"]), 0.)
            self.assertLessEqual(float(q["raw_difference"]), float(q["raw_bound"])+1.e-10)
            self.assertLess(float(q["joint_residual"]), 1.e-7)
            for k in (1, 2, 3):
                self.assertTrue(0 <= float(q["residual"+str(k)]) < np.inf)
            if q["reassembled_max"]:
                self.assertLess(float(q["reassembled_max"]), 1.e-9)

    def test_direct_and_projected_observations(self):
        with np.load(DATA/"reserve_block.npz") as f, np.load(DATA/"bridge_local_gram.npz") as archive:
            rows = {(r["start"], int(r["group"]), r["method"]): r for r in records("metrics")}
            self.assertEqual(len(rows), len(STARTS)*len(GROUP)*len(METHODS))
            for v in STARTS:
                z = f[v]
                self.assertEqual(z.shape, (25, 5, 18, 7))
                self.assertEqual(len(set(f["edits_"+v][:, 0])), 6)
                self.assertTrue(np.isfinite(z).all())
                np.testing.assert_allclose(z[-1, 0], f["direct_"+v], rtol=0., atol=1.e-10)
                for a, g in history(v).items():
                    p = archive[f"{a}_{v}"]
                    ids = [g[0], g[1], GROUP.index(g)]
                    np.testing.assert_allclose(z[ids, 0], p[1:4], rtol=0., atol=1.e-10)
                L = loss(z)
                for i, group in enumerate(GROUP):
                    if len(group) == 1:
                        np.testing.assert_allclose(z[i, -1], z[i, 0], rtol=0., atol=1.e-13)
                    for k, method in enumerate(METHODS):
                        q = rows[v, i, method]
                        self.assertEqual(int(q["count"]), len(group))
                        self.assertAlmostEqual(float(q["mae_L"]), np.mean(abs(L[i, 0]-L[i, k])), places=12)
                        self.assertAlmostEqual(float(q["max_z"]), np.max(abs(z[i, 0]-z[i, k])), places=12)

    def test_first_pair_frozen_comparison(self):
        rows = records("history")
        self.assertEqual(len(rows), len(ARMS)*len(STARTS)*(3*len(METHODS)+1))
        for q in rows:
            if q["method"] == "green":
                self.assertLess(float(q["max_z"]), 1.e-10)
        pair = [q for q in rows if q["part"] == "ab"]

        def errors(method):
            return np.array([float(q["mae_L"]) for q in pair if q["method"] == method])

        self.assertEqual(len(errors("green")), 9)
        self.assertLess(np.mean(errors("three")), np.mean(errors("tangent")))
