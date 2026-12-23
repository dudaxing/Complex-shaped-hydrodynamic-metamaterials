"""Independent checks of geometry, adjoint signs, local JVP and branch changes."""
import csv
import unittest

import numpy as np

from . import tol_derivative as td


class DerivativeTests(unittest.TestCase):
    def test_exact_disk_and_capsule_offsets(self):
        b, h, s, u = params = (-2., 1560., .0025, 1.4)
        # Disk (0,0), displaced along +x from the center.
        r = 187*(1-s)+b
        phi, jac = td._distance([400+r], [400], params)
        self.assertAlmostEqual(phi.item(), 0., places=13)
        np.testing.assert_allclose(jac[0, 0]*td.PITCH, [-1., 0., 187., 0.])
        # Tilted capsule (0,1). At its axial tip the length also contracts.
        length, radius, angle = td.SHAPES[0][1]
        t = np.deg2rad(angle)
        for axial in (True, False):
            d = radius+axial*length
            x = t if axial else t+np.pi/2
            r = (1-s)*d+b+u
            phi, jac = td._distance([400+r*np.cos(x)], [1200+r*np.sin(x)], params)
            self.assertAlmostEqual(phi.item(), 0., places=13)
            np.testing.assert_allclose(jac[0, 0]*td.PITCH, [-1., 0., d, -1.])

    def test_fixed_support_and_nonlocal_sensitivity(self):
        params = td.STATES[0]
        base = td.state(params)
        for j, step in enumerate(td.STEPS):
            dk, dl, res = analytic = td.tangent(base, j)
            self.assertLess(res, 1e-10)
            np.testing.assert_allclose(dk, dk.T, atol=1e-13)
            sign = 1 if j in (1, 2) else -1
            self.assertGreater(np.linalg.eigvalsh(sign*dk).min(), 0.)
            if j == 3:
                self.assertGreater(abs(dl[1, 0]), 1e-7)
                self.assertGreater(abs(dl[0, 0]-dk[0, 0]), 1e-6)
            check = td.compare(params, base, j, analytic, step/8)
            self.assertTrue(check["same_branch"])
            self.assertLess(max(check[k] for k in ("K_rel", "center_rel", "matrix_rel")), 1e-4)

    def test_transition_is_not_treated_as_a_derivative(self):
        params = td.STATES[0]
        base = td.state(params)
        result = td.compare(params, base, 0, td.tangent(base, 0), 2.)
        self.assertFalse(result["same_dofs"])
        self.assertEqual(result["matrix_rel"], "")
        self.assertGreater(min(result["K_rel"], result["center_rel"]), .2)

    def test_committed_ladders(self):
        with td.DATA.open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        fixed = [r for r in rows if r["same_branch"] == "1"]
        self.assertEqual(len(rows)-len(fixed), 2)
        self.assertEqual(len(fixed), len(td.STATES)*len(td.DIRECTIONS)*4)
        for params in td.STATES:
            for var, step in zip(td.DIRECTIONS, td.STEPS):
                group = [r for r in fixed if r["variable"] == var and
                         tuple(float(r[k]) for k in td.DIRECTIONS[:3]) == params[:3]]
                self.assertEqual([float(r["step"]) for r in group], [step/2**j for j in range(4)])
                for key in ("matrix_rel", "K_rel", "center_rel"):
                    err = np.array([float(r[key]) for r in group])
                    np.testing.assert_allclose(np.log2(err[:-1]/err[1:]), 2., atol=.01)


if __name__ == "__main__":
    unittest.main()
