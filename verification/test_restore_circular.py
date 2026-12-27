"""Replay circular concentration and check the protected-strip energy proof."""
import unittest
from fractions import Fraction as Q

import numpy as np

from . import restore_circular as rc
from . import restore_gain_gap as gap
from .limit_wall import uniform
from .neighbor_schur import distances, mac


class Circular(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = rc.read(rc.CORE)
        cls.pts, cls.boxes = rc.replay(cls.rows)
        cls.bank = {r["variant"]: r for r in cls.rows if int(r["mesh"]) == 60}
        cls.p = gap.Problem.from_rows(cls.bank)

    def test_nominal_replay(self):
        gap.compare(rc.POINTS, self.pts)
        gap.compare(rc.BOUNDS, self.boxes)
        self.assertEqual(len(self.pts), 32)
        self.assertLess(max(z[f"error{h}"] for z in self.pts for h in (0, 160)), 1.e-14)
        for box, n in zip(self.boxes, (16, 1), strict=True):
            self.assertEqual((box["pass_D"], box["pass_F"], box["pass_both"]), (15, n, n-1))
        screened = {r["tag"]: r for r in rc.read(rc.DATA/"restore_screen.csv")
                    if r["device"] == rc.DEVICE}
        for q in self.pts:
            if q["mesh"] == 60 and q["variant"] in rc.NOMS:
                self.assertEqual((q["pass_D"], q["pass_F"]), (1, 0))
                self.assertAlmostEqual(q["ratio"],
                                       float(screened[q["variant"]]["coupled_checked_gate"]), places=10)

    def test_domain(self):
        self.assertEqual(int(rc.perimeter().sum()), 1056)
        pair = uniform()
        self.assertTrue(rc.protected(pair))
        pair[1][6, 20, 0] = .57
        self.assertTrue(rc.protected(pair))
        pair[1][5, 20, 0] = .57
        self.assertFalse(rc.protected(pair))
        with self.assertRaises(ValueError):
            rc.trial(40)
        with self.assertRaises(ValueError):
            rc.validate(self.rows[:-1])

    def test_one_pitch_mac(self):
        # One pitch contains two half-strips. Assemble and apply the real MAC
        # stencil, including its open-edge weights. No linear system is solved.
        for m in gap.MESHES:
            z, energy, lower = rc.trial(m)
            self.assertGreater(lower, rc.KAPPA)
            grids = distances((0, .56, .56, 0.), m)
            a = mac(tuple(np.where(abs(x) < 1.e-12, 0., x) for x in grids), 1/m, False)
            test = np.zeros_like(a.F)
            y = np.zeros(m)
            y[:len(z)], y[-len(z):] = z, z[::-1]
            for axis, face in enumerate(a.faces):
                u = np.broadcast_to(y[None, :] if axis == 0 else y[:, None], face.shape)
                self.assertTrue(np.all(u[face < 0] == 0))
                test[face[face >= 0], axis] = u[face >= 0]
            action = a.A@test + 3*a.F.sum(axis=1)[:, None]*test
            np.testing.assert_allclose(action[a.pressure[a.pressure >= 0]], 0., atol=1.e-12)
            np.testing.assert_allclose(test.T@a.F, float(2*sum(z)/m)*np.eye(2), rtol=1.e-12)
            energy_measured = test.T@action
            self.assertLess(np.linalg.eigvalsh(energy_measured)[1], float(2*m*energy))
            actual = (11/50)*float(2*sum(z)/m)**2/energy_measured[0, 0]
            self.assertGreater(actual, float(lower))

    def test_reparameterization(self):
        k0 = rc.KAPPA
        for row in self.rows:
            a, k = (gap.matrix(row, name) for name in ("core", "K"))
            reduced = (k-k0*np.eye(2, dtype=int))/(1-3*k0)
            np.testing.assert_array_equal(gap.close(a, k), gap.close(a, reduced, rc.adjusted_alpha(k0)))

    def test_bound_and_thresholds(self):
        x, y = self.boxes
        self.assertEqual((x["excluded_forward"], x["excluded_reverse"]), (0, 0))
        self.assertEqual((y["excluded_forward"], y["excluded_reverse"]), (1, 1))
        self.assertGreater(y["DF160_lo"], .103910)
        self.assertLess(y["gain160_hi"], y["gain160_lo_needed"])
        self.assertEqual(rc.certificate(self.p, Q(0))[:2], (False, False))
        for field, parameter in (("eps_excluded", "eps"), ("Fcap_excluded", "cap")):
            radius = Q(str(y[field]))
            self.assertTrue(any(rc.certificate(self.p, **{parameter: radius})[:2]))
            self.assertFalse(any(rc.certificate(self.p, **{parameter: radius+Q(1, 10**9)})[:2]))

    def test_relaxed_counterexample(self):
        # Without the strip lower bound, an abstract passive matrix satisfies
        # all four paired tests and fab. Set both exterior errors to zero.
        c = np.eye(2)*1.50569
        self.assertLess(abs(np.sqrt(gap.det(c))-1.5), float(self.p.fab))
        a = c @ gap.core(self.bank[gap.BG], 0).astype(float)
        bs = gap.core(self.bank[gap.BG], 160).astype(float)
        cs = gap.close(a, np.eye(2)*.0005, .001) @ np.linalg.inv(bs)
        for h, response in ((0, c), (160, cs)):
            for name, y in (("F", abs(np.sqrt(gap.det(response))-1.5)),
                            ("L", np.linalg.norm(response-1.5*np.eye(2), 2))):
                d = float(gap.SPEED)*(y-float(self.bank[gap.H][f"{name}{h}"]))
                self.assertLess(d, .1)


if __name__ == "__main__":
    unittest.main()
