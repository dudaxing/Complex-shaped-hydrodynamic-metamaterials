"""Continuity, flux, symmetry, and independent-model checks for neighboring cells."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from .neighbor_schur import direct, distances, relative, schur
from .neighbor_schur_fem import OUTPUT as FEM, solve as conforming
from .neighbor_schur_gap import OUTPUT as GAP, equal_squares
from .neighbor_schur_study import OUTPUT, cases, darcy


class NeighborSchurTests(unittest.TestCase):
    def test_full_recovery(self):
        # This nonsymmetric mixture has off-axis response and both sorts of
        # corner traces, unlike the highly symmetric same-K construction.
        shapes = (((0, .56, .56, .0), (1, .69, .21, .4)),
                  ((1, .70, .33, -.82), (0, .62, .32, .29)))
        for periodic in (True, False):
            ref, field, diag = direct(shapes, 14, periodic)
            joined, cert = schur(shapes, 14, periodic, ref)
            self.assertLess(relative(joined, field), 1.e-10)
            self.assertLess(abs(diag["energy_error"]), 1.e-10)
            self.assertLess(diag["reciprocity"], 1.e-10)
            self.assertLess(cert["velocity_rel"], 1.e-10)
            self.assertLess(cert["pressure_rel"], 1.e-9)
            self.assertLess(cert["traction_residual"], 1.e-10)
            self.assertLess(cert["flux_residual"], 1.e-10)
            self.assertLess(cert["trace_dofs"], diag["ndof"])

    def test_darcy_laminate(self):
        # For layers normal to x, qx is constant and Ey is the prescribed drive.
        materials = np.array([[[3., .6], [.6, 1.]], [[1., -.3], [-.3, 2.]]])
        k = np.repeat(materials[:, None], 2, axis=1)
        a, b, c = materials[:, 0, 0], materials[:, 0, 1], materials[:, 1, 1]
        qx = np.array([1., np.mean(b/a)])/np.mean(1/a)
        qy = (b/a)[:, None]*qx+(c-b*b/a)[:, None]*np.array([0., 1.])
        v = darcy(k, periodic=True, refinement=3)
        assert_allclose(v[:, :, 0], np.broadcast_to(qx, (2, 2, 2)), atol=1.e-12)
        assert_allclose(v[:, :, 1], np.repeat(qy[:, None, :], 2, axis=1), atol=1.e-12)
        assert_allclose(darcy(k[:1, :1], False, 4), k[:1, :1], atol=1.e-12)

    def test_same_tensor_different_response(self):
        t = equal_squares()
        a, b = t["checker"][0]
        with self.assertRaises(ValueError):
            distances(a, 12)
        ka, kb = (direct(((s,),), 20, True)[1][0, 0] for s in (a, b))
        assert_allclose(ka, kb, atol=1.e-13)
        assert_allclose(ka, np.eye(2)*ka[0, 0], atol=1.e-13)
        same = direct(t["uniform"], 20, True)[1]
        mixed = direct(t["checker"], 20, True)[1]
        assert_allclose(same, np.broadcast_to(ka, same.shape), atol=1.e-13)
        self.assertGreater(relative(same, mixed), .5)

    def test_archive(self):
        data = json.loads(OUTPUT.read_text(encoding="utf-8"))
        tiles, info = cases()
        self.assertEqual(data["source"], info)
        for name, t in tiles.items():
            assert_allclose(data["tiles"][name], np.array(t))
        self.assertEqual(len(data["rows"]), 50)
        for r in data["rows"]:
            diag = r["diagnostics"]
            for key in ("pressure_rel", "velocity_rel", "traction_residual", "flux_residual",
                        "means_rel", "energy_error", "schur_asymmetry", "work_error"):
                self.assertLess(diag[key], 1.e-8)
            if r["m"] in (20, 25) and r["boundary"] == "open":
                self.assertLess(diag["v2_field_rel"], 1.e-7)
            if r["case"] == "uniform" and r["boundary"] == "periodic":
                self.assertLess(diag["microscale_rel"], 1.e-7)
                self.assertLess(r["darcy"]["field_rel"], 1.e-9)
        for r in data["lower_bounds"]:
            self.assertLess(r["input_rel"], 1.e-10)
            self.assertGreater(r["minimax_mean_rel_lower"], .04)
        gap = json.loads(GAP.read_text(encoding="utf-8"))["rows"]
        for m in (80, 120, 160):
            rows = [r for r in gap if r["m"] == m]
            self.assertGreaterEqual(len(rows), 7)
            self.assertGreater(rows[0]["ratio"], .7)
            self.assertLess(rows[-1]["ratio"], .12)

    def test_body_fitted_squares(self):
        fem = json.loads(FEM.read_text(encoding="utf-8"))["rows"]
        self.assertEqual(len(fem), 24)
        for name in ("uniform", "checker"):
            actual = conforming(name, .68, 1)
            saved = next(r[name] for r in fem if r["q"] == 1 and r["width"] == .68)
            assert_allclose(actual["K"], saved["K"], atol=1.e-12)
            self.assertAlmostEqual(actual["fluid_area_fraction"], 1-.68**2, places=12)
        for r in fem:
            for name in ("uniform", "checker"):
                self.assertLess(r[name]["residual"], 1.e-8)
                self.assertLess(r[name]["isotropy_error"], 1.e-8)
            if r["q"] == 3 and r["gap"] < .1:
                self.assertGreater(r["checker_over_gap2"], .07)
                self.assertLess(r["checker_over_gap2"], .08)


if __name__ == "__main__":
    unittest.main()
