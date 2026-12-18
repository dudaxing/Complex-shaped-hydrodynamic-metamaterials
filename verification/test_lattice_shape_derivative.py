"""Independent checks of the reference-domain Taylor coefficients."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse.linalg import norm, splu

from . import lattice_shape_derivative as sd
from .lattice_fem import assemble_mixed, mesh, solve, system


class ShapeDerivativeTests(unittest.TestCase):
    def test_element_pullback(self):
        # Compare whole matrix and load coefficients to both signs of a physical
        # mesh displacement. This tests divergence blocks and edge loads too.
        for n in (4, 6):
            def direct(s):
                return system(*mesh(n, .30, s, .173, 6, 4))

            xyz, v, p, topo = mesh(n, .30, 0., 0., 6, 4, with_topology=True)
            moving = sd._motion(topo, 4, .173, "linear")
            one, two = (assemble_mixed(v, p, *terms)
                        for terms in sd._element_series(xyz, moving, 2))
            h = 3.e-4
            for minus, zero, plus, first, second, size in zip(
                    direct(-h), direct(0.), direct(h), one, two, (norm, np.linalg.norm)):
                self.assertLess(size((plus-minus)/(2*h)-first)/size(first), 2.e-6)
                self.assertLess(size((plus+minus-2*zero)/(2*h*h)-second)/size(second), 2.e-6)

    def test_circle_only_and_stationary_identity(self):
        for n in (4, 6):
            with (patch.object(sd, "splu", wraps=splu) as factor,
                  patch.object(sd, "mesh", wraps=mesh) as geometry,
                  patch.object(sd, "solve", side_effect=AssertionError("finite deformation used"))):
                rows = sd._study((n, .30, 8))
                self.assertEqual(factor.call_count, 1)
                self.assertEqual(geometry.call_count, 1)
                self.assertEqual(geometry.call_args.args[2], 0.)
            for row in rows:
                self.assertLess(row["max_energy_error"], 1.e-9)
                self.assertLess(row["angular_check"], 1.e-9)
            with patch.object(sd.Circle, "_solve", autospec=True,
                              side_effect=sd.Circle._solve) as states:
                self.assertAlmostEqual(sd.beta(n, .30, 8), rows[0]["beta"], places=10)
                # D4 needs the circular state only. D6 adds one first-order
                # state for each of the two independent parameter directions.
                self.assertEqual(states.call_count, 1 if n == 4 else 3)

    def test_off_axis_remainder(self):
        for n in (4, 6):
            row = sd._study((n, .15, 8))[0]
            t = np.pi*.217/n
            remainders = []
            for s in (.02, .01):
                truth, _ = solve(n, .15, s, t, 8, 5)
                pred = sd.predict_tensor(row, s, [t, -t])
                self.assertGreater(np.linalg.eigvalsh(pred).min(), 0.)
                reflection = np.diag([1., -1.])
                assert_allclose(pred[0], reflection@pred[1]@reflection, atol=1.e-13)
                remainders.append(np.linalg.norm(truth-pred[0]))
            self.assertGreater(remainders[0]/remainders[1], 7.)
            self.assertLess(remainders[0]/remainders[1], 9.)

    def test_archive(self):
        saved = json.loads((sd.DATA/"lattice_shape_derivative_results.json").read_text(encoding="utf-8"))
        rows = saved["rows"]
        self.assertEqual(len(rows), 36)
        self.assertLess(max(r["max_residual"] for r in rows), 1.e-8)
        self.assertLess(max(r["max_energy_error"] for r in rows), 1.e-8)
        for n in (4, 6):
            for phi in (.05, .15, .30):
                def match(r):
                    return r["n"] == n and r["fraction"] == phi

                checks = [r for r in saved["mesh_checks"] if match(r)]
                self.assertEqual([r["level"] for r in checks], [8, 16, 24])
                self.assertLess(checks[-1]["beta_mesh_rel"], checks[1]["beta_mesh_rel"])
                self.assertLess(checks[-1]["beta_extension_rel"], checks[0]["beta_extension_rel"])
                fd = [r for r in saved["finite_difference_checks"] if match(r)]
                self.assertEqual([r["h"] for r in fd], [.04, .02, .01])
                for key in ("K1_rel", "K2_rel"):
                    self.assertGreater(fd[1][key]/fd[2][key], 3.8)
                new = [r for r in saved["predictions"] if match(r) and np.isclose(r["aspect"], 1.25)]
                self.assertEqual(len(new), 1)
                self.assertEqual(new[0]["phases"], [0., .23, .71, 1.])
                self.assertLess(new[0]["tensor_max_d_AI"], .014)
                self.assertLess(new[0]["mismatch_rel_L2"], .041)
                if phi != .05:
                    anchor = next(r for r in saved["predictions"] if match(r)
                                  and r["s"] == .01 and r["level"] == 24)
                    self.assertLess(anchor["beta_rel_error"], 2.3e-4)

    def test_dilute_refinement(self):
        data = json.loads((sd.DATA/"lattice_beta_refinement_results.json").read_text(encoding="utf-8"))
        rows = data["rows"]
        self.assertEqual((data["n"], data["fraction"]), (6, .05))
        self.assertEqual([r["level"] for r in rows[:4]], [8, 16, 24, 32])
        self.assertLess(rows[-1]["mesh_rel"], rows[2]["mesh_rel"])
        for r in rows:
            for ext in ("linear", "quadratic"):
                est = r[ext]
                self.assertLess(est["max_residual"], 1.e-8)
                self.assertAlmostEqual(sum(est["terms"].values()), est["beta"], places=8)
                self.assertAlmostEqual(est["u2"][0], -est["u2"][1], places=8)


if __name__ == "__main__":
    unittest.main()
