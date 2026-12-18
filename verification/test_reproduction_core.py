"""Lightweight regression unit tests for the `reproduction/` baseline package.

Runs fast (< 2 s) in pure NumPy/SciPy without Intel MKL (`pypardiso`).
"""
from pathlib import Path
import unittest

import numpy as np

from reproduction import continuum_solver as cs
from reproduction import em_solver as em
from reproduction import geometry as geom
from reproduction import homogenization as hom
from reproduction import transforms as tf

DEVICES = ("circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot")
DB_PATH = Path(__file__).resolve().parents[1] / "reproduction" / "data" / "stokes_database_50x50.npz"


class TestReproductionGeometry(unittest.TestCase):
    def test_complex_curve_derivatives_match_finite_difference(self):
        th = np.linspace(-np.pi, np.pi, 97, endpoint=False)
        eps = 1e-6
        pairs = [
            (geom.r1_complex_cloak, geom.dr1_complex_cloak),
            (geom.r2_complex, geom.dr2_complex),
            (geom.r1_complex_conc, geom.dr1_complex_conc),
            (geom.r3_complex_conc, geom.dr3_complex_conc),
        ]
        for fn, dfn in pairs:
            fd = (fn(th + eps) - fn(th - eps)) / (2.0 * eps)
            np.testing.assert_allclose(dfn(th), fd, atol=1e-8, rtol=1e-7)

    def test_boundaries_and_region_partition(self):
        th = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
        X, Y = geom.unit_centroids_mm()
        self.assertEqual(X.shape, (50, 50))
        for dev in DEVICES:
            r1_fn, r2_fn, _, _ = geom.get_device_boundaries(dev)
            r1, r2 = r1_fn(th), r2_fn(th)
            self.assertTrue(np.all(r1 > 0.2))
            self.assertTrue(np.all(r2 > r1 + 0.1))
            self.assertTrue(np.all(r2 < 0.5 * geom.DOMAIN_SIZE_MM))
            core, shell, bg = geom.device_region_masks(X, Y, dev)
            # Exact disjoint partition of the 50x50 domain
            counts = core.astype(int) + shell.astype(int) + bg.astype(int)
            np.testing.assert_array_equal(counts, np.ones((50, 50), dtype=int))
            self.assertGreater(int(core.sum()), 50)
            self.assertGreater(int(shell.sum()), 200)
            self.assertGreater(int(bg.sum()), 500)


class TestReproductionTransforms(unittest.TestCase):
    def test_unimodular_spd_all_devices_and_modes(self):
        X, Y = geom.unit_centroids_mm()
        for mode in ("inferred_exponential", "paper_equations_corrected"):
            for dev in DEVICES:
                core, shell, bg = geom.device_region_masks(X, Y, dev)
                Kxx, Kxy, Kyy = tf.permeability_tensor_field(X, Y, dev, mode=mode)
                det = Kxx * Kyy - Kxy * Kxy
                tr = Kxx + Kyy
                np.testing.assert_allclose(det, 1.0, atol=1e-11)
                self.assertTrue(np.all(tr > 0.0))
                self.assertTrue(np.all(Kxx > 0.0))
                self.assertTrue(np.all(Kyy > 0.0))
                # Identity outside shell
                outside = core | bg
                np.testing.assert_allclose(Kxx[outside], 1.0, atol=1e-14)
                np.testing.assert_allclose(Kxy[outside], 0.0, atol=1e-14)
                np.testing.assert_allclose(Kyy[outside], 1.0, atol=1e-14)

    def test_exact_inverse_rotator_unimodular_spd(self):
        X, Y = geom.unit_centroids_mm()
        Kxx, Kxy, Kyy = tf.permeability_tensor_field(
            X, Y, "comp_rot", mode="inferred_exponential", rotator_exact_inverse=True
        )
        np.testing.assert_allclose(Kxx * Kyy - Kxy * Kxy, 1.0, atol=1e-11)
        self.assertTrue(np.all(Kxx + Kyy > 0.0))

    def test_fig4_target_tensors_reproduced_by_exponential_cloak(self):
        X, Y = geom.unit_centroids_mm()
        _, shell, _ = geom.device_region_masks(X, Y, "circ_cloak")
        Kxx, Kxy, Kyy = tf.permeability_tensor_field(X, Y, "circ_cloak", mode="inferred_exponential")
        shell_tensors = np.stack([Kxx[shell], Kxy[shell], Kyy[shell]], axis=-1)
        for name, target in tf.FIG4_TARGET_TENSORS.items():
            vec = np.array([target[0, 0], target[0, 1], target[1, 1]])
            err = np.max(np.abs(shell_tensors - vec[None, :]), axis=1).min()
            self.assertLess(err, 1e-4, msg=f"{name} mismatch: {err}")


class TestReproductionHomogenization(unittest.TestCase):
    def test_cached_stokes_database_invariants_and_matching(self):
        self.assertTrue(DB_PATH.is_file(), msg="reproduction/data/stokes_database_50x50.npz missing")
        db = hom.build_or_load_database(str(DB_PATH), N=50)
        kx, ky = db["kx_dimless"], db["ky_dimless"]
        self.assertEqual(kx.shape, (50, 50))
        np.testing.assert_allclose(ky, kx.T, atol=1e-15)
        self.assertAlmostEqual(db["kx_norm"][geom.BG_PILLAR_N - 1, geom.BG_PILLAR_N - 1], 1.0, places=12)
        self.assertTrue(np.all(kx[:, -1] == 0.0))
        self.assertTrue(np.all(kx[:-1, :-1] > 0.0))
        # Wider blocking height ny monotonically lowers kx for fixed nx
        self.assertTrue(np.all(np.diff(kx[20, :]) <= 1e-14))

        for metric in ("euclidean", "relative", "log"):
            m = hom.match_single_tensor(tf.FIG4_TARGET_TENSORS["k1"], db, match_metric=metric)
            self.assertLess(m["sigma"], 0.05)
            self.assertTrue(1 <= m["nx"] <= 50 and 1 <= m["ny"] <= 50)

        des = hom.design_device_units("circ_cloak", db, mode="inferred_exponential")
        self.assertLess(des["avg_sigma"], 0.05)
        self.assertEqual(des["unit_w"].shape, (50, 50))

    def test_small_periodic_stokes_cell_and_slit_solve(self):
        nx, ny, k_open = hom.solve_unit_cell_stokes_kx((10, 4, 4))
        self.assertEqual((nx, ny), (4, 4))
        self.assertGreater(k_open, 0.0)
        # Smaller obstacle has larger permeability
        _, _, k_small = hom.solve_unit_cell_stokes_kx((10, 2, 2))
        self.assertGreater(k_small, k_open)
        # Exact 1D Poiseuille slit branch (nx == N, ny < N)
        _, _, k_slit = hom.solve_unit_cell_stokes_kx((10, 10, 4))
        self.assertGreater(k_slit, 0.0)
        self.assertLess(k_slit, k_open)
        # Fully blocked channel (ny == N) -> zero permeability
        _, _, k_zero = hom.solve_unit_cell_stokes_kx((10, 4, 10))
        self.assertEqual(k_zero, 0.0)


class TestReproductionSolvers(unittest.TestCase):
    def test_darcy_uniform_plate_exact_linear_profile(self):
        K_id = lambda X, Y: (np.ones_like(X), np.zeros_like(X), np.ones_like(X))
        for direction in ("LR", "TB"):
            res = cs.solve_darcy_fem(K_id, N=20, direction=direction)
            np.testing.assert_allclose(res["vmag_n"], 1.0, atol=1e-11)
            if direction == "LR":
                np.testing.assert_allclose(res["ux_n"], 1.0, atol=1e-11)
                np.testing.assert_allclose(res["uy_n"], 0.0, atol=1e-11)
            else:
                np.testing.assert_allclose(res["ux_n"], 0.0, atol=1e-11)
                np.testing.assert_allclose(res["uy_n"], -1.0, atol=1e-11)

    def test_darcy_circular_devices_physical_behavior(self):
        cloak = cs.solve_device_continuum("circ_cloak", direction="LR", N=36)
        conc = cs.solve_device_continuum("circ_conc", direction="LR", N=36)
        rot = cs.solve_device_continuum("circ_rot", direction="LR", N=36)

        self.assertAlmostEqual(cloak["metrics"]["core_grad_ratio"], np.exp(-1.0), delta=0.03)
        self.assertAlmostEqual(conc["metrics"]["core_grad_ratio"], 1.5, delta=0.05)
        self.assertAlmostEqual(rot["metrics"]["core_rot_deg"], 60.0, delta=3.0)
        for res in (cloak, conc, rot):
            self.assertLess(res["metrics"]["ext_p_rms"], 0.02)

    def test_em_sdf_cutcell_and_small_stokes_mac(self):
        # Analytical SDF checks
        self.assertAlmostEqual(float(em.rect_sdf(0.0, 0.0, 0.0, 0.0, 0.4, 0.2, 0.0)), -0.1, places=12)
        self.assertAlmostEqual(float(em.rect_sdf(0.2, 0.0, 0.0, 0.0, 0.4, 0.2, 0.0)), 0.0, places=12)
        self.assertAlmostEqual(
            float(em.rect_sdf(0.3, 0.0, 0.0, 0.0, 0.4, 0.4, np.pi / 4.0)),
            0.3 - 0.2 * np.sqrt(2.0),
            places=12,
        )
        # Cut-cell alpha guard
        alpha = em._cutcell_alpha(np.array([0.2, 0.2, 0.001]), np.array([-0.2, 0.1, -0.999]), alpha_min=0.05)
        np.testing.assert_allclose(alpha, [0.5, 1.0, 0.05], atol=1e-12)

        # Small 4x4 array of uniform square pillars (N=24 -> ndof ~ 1500, works without MKL)
        unit_w = np.full((4, 4), 0.4)
        unit_h = np.full((4, 4), 0.4)
        unit_th = np.zeros((4, 4))
        dx, sp_, su_, sv_ = em.build_assembled_device_sdf(unit_w, unit_h, unit_th, M_cell=6, L_dom=1.0)
        res_lr = em.solve_stokes_mac(dx, sp_, su_, sv_, direction="LR", L_dom=1.0)
        res_tb = em.solve_stokes_mac(dx, sp_, su_, sv_, direction="TB", L_dom=1.0)
        self.assertLessEqual(res_lr["rel_res"], 1e-8)
        self.assertLessEqual(res_tb["rel_res"], 1e-8)
        self.assertGreater(float(np.mean(res_lr["uc"])), 0.0)
        self.assertLess(float(np.mean(res_tb["vc"])), 0.0)
        # Symmetry between LR and TB on isotropic square array
        np.testing.assert_allclose(
            float(np.mean(res_lr["uc"])), -float(np.mean(res_tb["vc"])), rtol=1e-10, atol=1e-12
        )


if __name__ == "__main__":
    unittest.main()
