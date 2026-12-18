"""Interface checks use the shell limit, never the exterior identity branch."""
import json
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from reproduction.geometry import unit_centroids_mm
from .check_port_interfaces import boundary, layers, matched_slope
from .check_port_maps import interfaces, interior
from .lattice_coupling import distance
from .port_maps import GATE, bounds, certificate, free, initial, kfunc, profile, project
from .study_lattice_mfdco import DATA, DEVICES


class PortMaps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((DATA/"port_maps_results.json").read_text())["devices"]
        cls.cap = SimpleNamespace(_initial_codesign_vec=lambda dev: cls.data[dev]["v6_initial"])

    def test_normalization_and_endpoints(self):
        z, w = np.polynomial.legendre.leggauss(5)
        for a, b, c, d in ((1.2, .8, 2.5, 1.5), (0., -1., -1.7, -.5), (0., -1., 0., 1.)):
            p = profile(.5*(z+1.), a, b, c, d)
            self.assertAlmostEqual(.5*(p @ w), 1., places=13)
            assert_allclose(profile(np.array([0., 1.]), a, b, c, d), [1-a+b, 1+a+b])

    def test_paired_initialization(self):
        for dev in DEVICES:
            self.assertEqual(free(dev, False), list(range(len(bounds(dev)))))
            for seed in range(3):
                x = initial(self.cap, dev, seed)
                y = project(dev, x)
                idx = free(dev, True)
                assert_array_equal(x[idx], y[idx])
                assert_array_equal(y, project(dev, y))
                for arm, v in (("matched", y), ("unrestricted", x)):
                    record = self.data[dev]["seeds"][seed][arm]
                    assert_array_equal(v, record["x"])
                    self.assertGreater(record["certificate"]["lower_bound"], GATE)
                    kfunc(self.cap, dev, v)

    def test_shell_side_and_cartesian_derivative(self):
        for dev in DEVICES:
            x = initial(self.cap, dev)
            y = project(dev, x)
            for row in interfaces(dev, y).values():
                self.assertLess(row["shell_K_jump_max"], 1e-13)
                self.assertLess(row["fd_gradient_max"], 1e-7)
            self.assertGreater(interfaces(dev, x)["inner"]["shell_K_jump_max"], 1e-3)
            self.assertLess(interior(dev, y, kfunc(self.cap, dev, y)), 1e-7)

    def test_complex_concentrator_needs_lower_gain_or_new_mode(self):
        dev = "comp_conc"
        y = project(dev, initial(self.cap, dev))
        self.assertGreater(certificate(dev, y)["lower_bound"], GATE)
        y[-1] = 0.
        with self.assertRaisesRegex(ValueError, "bounds"):
            kfunc(self.cap, dev, y)
        self.assertLess(certificate(dev, y)["sample_min"], GATE)

    def test_helical_harmonic_must_be_flat_at_the_edges(self):
        dev = "circ_rot"
        y = project(dev, initial(self.cap, dev))
        self.assertEqual(y[-1], -.41)
        y[6] = -.05
        for row in interfaces(dev, y).values():
            self.assertGreater(row["shell_K_jump_max"], .01)
        y[6] = -.58
        with self.assertRaisesRegex(ValueError, "bounds"):
            kfunc(self.cap, dev, y)

    def test_first_layer_counts_and_slope(self):
        for dev in DEVICES:
            shell, regions = layers(dev, *unit_centroids_mm())
            self.assertFalse(np.any(regions["inner"][0] & regions["outer"][0]))
            y = project(dev, initial(self.cap, dev))
            for i, side in enumerate(("inner", "outer")):
                use, theta, bins, weights, depth, info = regions[side]
                self.assertEqual(len(use), shell.sum())
                self.assertEqual(use.sum(), sum(info["sector_cells"]))
                self.assertTrue(np.all((weights >= 1) & (weights <= 4)))
                self.assertTrue(np.all((depth > 0) & (depth < 1)))
                slope = matched_slope(dev, y, i, theta)
                h = 1.e-6
                d1, d2 = [distance(np.eye(2), boundary(dev, y, i+(1-2*i)*t, theta))
                          for t in (h, 2.*h)]
                assert_allclose((2.*d1-.5*d2)/h, slope, atol=1e-5, rtol=0.)


if __name__ == "__main__":
    unittest.main()
