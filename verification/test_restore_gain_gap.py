"""Offline algebra, numerical passivity allowance and two-grid witnesses."""
import unittest
from math import exp, sqrt

import numpy as np

from . import restore_gain_gap as rg
from .tol_response import couple

Q = rg.Q


class GainGap(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rows = rg.read(rg.CORE)
        cls.pts, cls.boxes = rg.replay(cls.rows)
        cls.bank = {r["variant"]: r for r in cls.rows if int(r["mesh"]) == 60}
        cls.problem = rg.Problem.from_rows(cls.bank)

    def test_archived(self):
        rg.compare(rg.POINTS, self.pts)
        rg.compare(rg.BOUNDS, self.boxes)
        self.assertEqual(len(self.pts), 16)
        self.assertLess(max(p[f"error{h}"] for p in self.pts for h in (0, 160)), 2.e-14)
        for r, counts in zip(self.boxes, ((7, 8, 7), (7, 1, 0)), strict=True):
            self.assertEqual(tuple(r[k] for k in ("pass_D", "pass_F", "pass_both")), counts)
        with self.assertRaises(ValueError):
            rg.replay(self.rows[1:])
        corrupted = [dict(r) for r in self.rows]
        corrupted[-1]["corexy"] = ".01"
        with self.assertRaises(ArithmeticError):
            rg.replay(corrupted)

    def test_direct_coupling(self):
        # Compare compact core algebra to the actual field correction, including
        # off-diagonal and noncommuting matrices and an asymmetric local core.
        rng = np.random.default_rng(17)
        for gap in (0., .025, .2, .8):
            u = rng.normal(size=(5, 5, 2, 2))*.002
            u += np.array([[.02, .001], [.001, .008]])-u.mean(axis=(0, 1))
            core, k = u[2:].mean(axis=(0, 1)), u.mean(axis=(0, 1))
            computed = rg.close(core, k, (gap/2)**3)
            ref = couple(u, 2., gap)[2:].mean(axis=(0, 1))/2
            np.testing.assert_allclose(computed, ref, atol=2.e-17, rtol=0.)

    def test_certificate(self):
        a, b = self.boxes
        self.assertEqual((a["excluded_forward"], a["excluded_reverse"]), (0, 0))
        self.assertEqual((b["excluded_forward"], b["excluded_reverse"]), (1, 1))
        self.assertLess(b["gain160_hi"], 1.628039668)
        self.assertGreater(b["gain160_lo_needed"], 1.629279940)
        self.assertGreater(b["DF160_lo"], .624532)
        self.assertLess(b["Fcap_excluded"], b["Fcap_witness"])
        self.assertLess(b["eps_excluded"], b["eps_witness"])
        # Removing one of the L tests leaves the other certificate in force.
        self.assertEqual(self.problem.certificate(r0=Q(".5"))[:2], (False, True))
        self.assertEqual(self.problem.certificate(rs=Q(".5"))[:2], (True, False))
        with self.assertRaises(ArithmeticError):
            self.problem.certificate(rs=Q("1.6"))

    def test_exclusion_brackets(self):
        b = self.boxes[1]
        for key, name, which in (("Fcap_excluded", "cap", slice(0, 2)),
                                 ("eps_excluded", "eps", slice(0, 2)),
                                 ("radius_J0_excluded", "r0", slice(0, 1)),
                                 ("radius_J160_excluded", "rs", slice(1, 2))):
            threshold = Q(str(b[key]))
            for step, expected in ((0, True), (1, False)):
                check = self.problem.certificate(**{name: threshold+Q(step, 10**9)})
                self.assertEqual(any(check[which]), expected)

    def test_two_determinant_bounds(self):
        rng = np.random.default_rng(27)
        b = rg.core(self.bank[rg.BG], 0).astype(float)
        g = exp(.5)
        for _ in range(64):
            x = rng.normal(size=(2, 2))
            a = (g*np.eye(2)+.4*x/np.linalg.norm(x, 2)) @ b
            rot, _ = np.linalg.qr(rng.normal(size=(2, 2)))
            for vals in ((0., 0.), (0., 1/3), (1/3, 1/3), rng.uniform(0., 1/3, size=2)):
                k = (rot*vals) @ rot.T
                k[0, 1] += 9.9e-10
                s = rg.close(a, k, .001)
                self.assertLessEqual(rg.det(s)-rg.det(.999*a+np.eye(2)/3000), float(rg.DELTA))
                self.assertLessEqual(rg.det(s-np.eye(2)/3000)-.999**2*rg.det(a), float(rg.DELTA))

    def test_gain_only_is_not_excluded(self):
        # Algebraic counterexample to extending the theorem to two gain tests
        # without any spectral or combined-error restriction.
        g = exp(.5)
        z = sqrt((g+.00348)**2+.6**2)
        c = np.diag([z+.6, z-.6])
        b = rg.core(self.bank[rg.BG], 0).astype(float)
        bs = rg.core(self.bank[rg.BG], 160).astype(float)
        cs = rg.close(c @ b, .00814*np.eye(2), .001) @ np.linalg.inv(bs)
        self.assertLess(abs(sqrt(rg.det(c))-g), float(self.problem.fab))
        self.assertAlmostEqual(sqrt(rg.det(cs)), 1.62950832636, places=10)
        for t, v in ((0, c), (160, cs)):
            df = float(rg.SPEED)*(abs(sqrt(rg.det(v))-g)-float(self.bank[rg.H][f"F{t}"]))
            self.assertLess(df, .10)
            self.assertGreater(np.linalg.norm(v-g*np.eye(2), 2), .65)


if __name__ == "__main__":
    unittest.main()
