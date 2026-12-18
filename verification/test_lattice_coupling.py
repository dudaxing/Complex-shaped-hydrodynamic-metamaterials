"""Analytic, discrete symmetry and saved-data regression checks."""
import json
from pathlib import Path
import unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import eigvalsh

from .lattice_coupling import angular_interpolant, coordinates, distance, permeability, predict
from .lattice_fem import solve


class LatticeTests(unittest.TestCase):
    def test_metric_and_rotation(self):
        rng = np.random.default_rng(2398)
        z = rng.normal(size=(25, 3))
        z[0] = 0
        theta = rng.random(25)
        k = permeability(z, theta)
        assert_allclose(coordinates(k, theta), z, atol=2e-13)
        other = np.roll(k, 1, axis=0)
        ref = [np.linalg.norm(np.log(eigvalsh(a, b))) for a, b in zip(k, other)]
        assert_allclose(distance(k, other), ref, atol=1e-10)
        with self.assertRaises(ValueError):
            coordinates(np.diag([-1., 1.]))

    def test_allowed_harmonics(self):
        for n in (4, 6):
            angles = np.linspace(-.9, 2., 73)
            def wave(t, order):
                phase = t*n
                u = .3+.2*np.cos(phase)
                v = -.2*np.sin(phase)
                m = -.4+.07*np.cos(phase)
                if order >= 3:
                    u += .1*np.cos(2*phase)
                    v *= .5
                if order == 5:
                    m += .15*np.cos(4*phase)
                    v += .09*np.sin(3*phase)
                return permeability(np.stack([m, u, v], axis=-1), t)
            for count in (2, 3, 5):
                nodes = np.linspace(0, np.pi/n, max(count, 3))
                nodes[1] *= .89
                data = wave(nodes, count)
                if count <= 3:
                    est = predict(data, angles, n, nodes[1])["two" if count == 2 else "three"]
                    assert_allclose(est, wave(angles, count), atol=1e-13)
                est = angular_interpolant(data, nodes, angles, n)
                assert_allclose(est, wave(angles, count), atol=1e-13)

    def test_fem_periodic_mesh(self):
        for n in (4, 6):
            k, diag = solve(n, .3, 0., .1, 6, 4)
            assert_allclose(k, np.eye(2)*k[0, 0], atol=1e-13)
            self.assertLess(diag["residual"], 1e-9)
            self.assertGreater(diag["fluid_area"], .70)
            k1, _ = solve(n, .3, .20, .13, 6, 4)
            k2, _ = solve(n, .3, .20, .13+2*np.pi/n, 6, 4)
            assert_allclose(k2, permeability(coordinates(k1), 2*np.pi/n), atol=2e-13)
            self.assertGreater(np.linalg.det(k2), 0)
            with self.assertRaises(ValueError):
                solve(n, .9, .3, 0., 6, 4)

    def test_archived_checks(self):
        data = Path(__file__).parent/"data"
        out = json.loads((data/"lattice_coupling_results.json").read_text(encoding="utf-8"))
        d = out["direct"]
        self.assertEqual(d["diagnostics"]["n_fem"], 360)
        self.assertEqual(d["diagnostics"]["n_cutcell"], 165)
        for case, row in d["scaling"].items():
            p = int(case[0])//2
            for key, exponent in dict(rigid=p-1, trace=p, two=p+1, three=2*p-1).items():
                self.assertAlmostEqual(row["slopes"][key], exponent, delta=.08)
        self.assertEqual(out["archives"]["D4_pooled"]["tests"], 9023)
        self.assertLess(d["ellipses"]["4_0.3_24"]["vs_cutcell"]["worst"], .05)


if __name__ == "__main__":
    unittest.main()
