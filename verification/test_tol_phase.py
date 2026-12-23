"""Analytic pressure masks and an independent small-cell flux comparison."""
import csv
from importlib.util import find_spec
import unittest

import numpy as np

from . import tol_phase as phase


class BackgroundPhase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with phase.REPORT.open(encoding="utf8") as stream:
            cls.rows = [dict((k, float(v)) for k, v in r.items()) for r in csv.DictReader(stream)]
        cls.index = {(int(r["mesh"]), r["bias_um"]): r for r in cls.rows}

    def test_panel_and_analytic_pressure_masks(self):
        self.assertEqual(len(self.rows), 55)
        self.assertEqual(list(self.index), [(m, b) for m in phase.MESHES for b in phase.BIASES])
        for (m, b), r in self.index.items():
            axis = abs((np.arange(m)+.5)/m-.5)-.28
            # True signed distance to a square. Its b-level set includes
            # circular exterior corners for b>0, and sharp corners for b<=0.
            x, y = np.meshgrid(axis, axis, indexing="ij")
            sdf = np.hypot(np.maximum(x, 0.), np.maximum(y, 0.))+np.minimum(np.maximum(x, y), 0.)
            self.assertEqual(r["pressure_active"], int((sdf > b/800+1e-12).sum()))
            self.assertAlmostEqual(r["pressure_fraction"], r["pressure_active"]/m**2)
            self.assertEqual(r["u_active"], r["v_active"])
            self.assertEqual(r["ndof"], r["pressure_active"]+r["u_active"]+r["v_active"]-1)
            for axis in ("u", "v"):
                self.assertAlmostEqual(r[axis+"_weight"], r[axis+"_active"]/m**2)
            self.assertTrue(1. <= r["wall_weight_max"] <= 20.)
            self.assertEqual(r["samples"], 2880)
            self.assertEqual(r["drag"], 3.)

    def test_power_symmetry_and_sign_of_response(self):
        for m in phase.MESHES:
            k = np.array([self.index[m, b]["Kxx"] for b in phase.BIASES])
            self.assertTrue(np.all(np.diff(k) < 0))
        for (m, b), r in self.index.items():
            self.assertLess(max(r["anisotropy"], r["residual_max"], r["energy_defect"]), 1e-7)
            self.assertAlmostEqual(r["Kxx"], r["Kyy"], delta=1e-10)
            self.assertLess(max(abs(r["Kxy"]), abs(r["Kyx"])), 1e-10)
            ref = int(r["reference_mesh"])
            self.assertEqual(ref, 160)
            for k in ("Kxx", "Kyy"):
                delta = 100*(r[k]/self.index[m, 0][k]-1)
                fine = 100*(self.index[ref, b][k]/self.index[ref, 0][k]-1)
                self.assertAlmostEqual(r[k+"_rel_change_pct"], delta)
                self.assertAlmostEqual(r[k+"_change_error_pp"], delta-fine)
                self.assertAlmostEqual(r[k+"_bias_vs_fine_pct"], 100*(r[k]/self.index[ref, b][k]-1))
        self.assertEqual([self.index[30, b]["pressure_active"] for b in (0, 5)], [644, 576])
        self.assertEqual([self.index[40, b]["pressure_active"] for b in (0, 5)], [1116, 1116])
        self.assertAlmostEqual(self.index[30, 5]["Kxx_change_error_pp"], -5.52894, delta=1e-5)
        self.assertAlmostEqual(self.index[40, 5]["Kxx_change_error_pp"], -1.43575, delta=1e-5)

    @unittest.skipUnless(find_spec("shapely"), "install CAD geometry dependencies")
    def test_live_pressure_pin_and_velocity_average(self):
        from scipy import sparse
        from .neighbor_schur import distances, mac, _solve, _means

        class Square:
            @staticmethod
            def shape_local_polygon(kind, p, n_pts):
                return .5*np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])*p[:2]

        # Use an analytic square, first pressure pin and direct velocity
        # average for a check independent of the polygon and work readout.
        m = 30
        sys = mac(distances((0, .56, .56, 0.), m), 1./m, periodic=True)
        matrix = sys.A + sparse.diags((sys.F.sum(1) > 0)*(3./m**2))
        sol = _solve(matrix, sys.F, pin=sys.pressure[0, 0])
        check = _means(sys.fields(sol), m)[0, 0]
        nominal = phase.solve(Square, m, 0.)
        np.testing.assert_allclose(check, [[nominal["Kxx"], nominal["Kxy"]],
                                           [nominal["Kyx"], nominal["Kyy"]]], atol=1e-12, rtol=0)
        for b in (-5., 5.):
            live = phase.solve(Square, m, b)
            self.assertAlmostEqual(live["Kxx"], self.index[m, b]["Kxx"], delta=1e-12)
