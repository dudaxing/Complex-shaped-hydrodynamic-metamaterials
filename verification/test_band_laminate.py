"""Independent algebraic and PDE regressions for the planar band model."""
import unittest

import numpy as np

from .band_laminate import (I, J, checker, effective, flat_fem, harmonic_exact, harmonic_fem,
                            jump_elements, local, mixed, pair_examples, response_bound,
                            rms, smooth_elements, strip_check, transfer, unmixed)


class MixedResponseTests(unittest.TestCase):
    def test_background_isotropic_and_signs(self):
        k = 2.5
        T = mixed(k*I, [-1., 3.])
        np.testing.assert_allclose(T, np.diag([1./k, k]), atol=1.e-14)
        result, checks = flat_fem(jump_elements((k*I)[None], [1], 9), 7, H=.8, L=.4)
        np.testing.assert_allclose(result, T, atol=1.e-13)
        self.assertLess(max(checks.values()), 1.e-12)

    def test_rotated_constitutive_relation(self):
        rng = np.random.default_rng(273)
        A = rng.normal(size=(30, 2, 2))
        K = A @ A.swapaxes(-2, -1)+.2*I
        n = rng.normal(size=(30, 2))
        T = mixed(K, n)
        np.testing.assert_allclose(unmixed(T, n), K, atol=1.e-13)
        np.testing.assert_array_equal(mixed(K, -n), T)
        R = np.diag([-1., 1.])
        np.testing.assert_allclose(mixed(R @ local(K, n) @ R), R @ T @ R)
        g = rng.normal(size=(30, 2, 1))
        u = local(K, n) @ g
        result = T @ np.stack([u[:, 0], g[:, 1]], axis=1)
        np.testing.assert_allclose(result, np.stack([g[:, 0], u[:, 1]], axis=1), atol=1.e-13)

    def test_batched_nonuniform_thickness(self):
        pairs = np.stack(list(pair_examples().values()))
        n = np.array([[1., 0.], [0., 1.], [1., -1.]])
        weights = np.array([[1, 2], [2, 1], [1, 1]])
        eff = effective(pairs, weights, n)
        for K, normal, h, k in zip(pairs, n, weights, eff):
            elements = jump_elements(local(K, normal), h, 12)
            y, _ = flat_fem(elements, 8, H=1.7)
            np.testing.assert_allclose(mixed(k, normal), y, atol=1.e-12)
            np.testing.assert_allclose(effective(K[::-1], h[::-1], -normal), k, atol=1.e-12)

    def test_invalid_inputs(self):
        for k in (np.diag([0., 1.]), np.diag([-1., -1.]), np.array([[1., 1.], [0., 1.]])):
            with self.assertRaises(ValueError):
                mixed(k)
        with self.assertRaises(ValueError):
            mixed(I, [0., 0.])
        with self.assertRaises(ValueError):
            effective(I[None], [0])
        with self.assertRaises(ValueError):
            unmixed(2*I-mixed(np.diag([.5, 1.])))

    def test_average_cancellation(self):
        pairs = pair_examples()
        arithmetic = pairs["arithmetic"]
        np.testing.assert_allclose(arithmetic.mean(axis=0), I)
        np.testing.assert_allclose(effective(arithmetic), np.diag([1., .51]))
        for name in ("shear", "unequal"):
            K = pairs[name]
            np.testing.assert_allclose(unmixed(2*I-mixed(K[0])), K[1], atol=1.e-13)
            np.testing.assert_allclose(effective(K), I, atol=1.e-13)

    def test_fourier_commutator_and_order_effect(self):
        pairs = pair_examples()
        h = [.5, .5]
        for K in pairs.values():
            A, B = J @ mixed(K)
            det = np.linalg.det(K)
            expected = (det[1]-det[0])/np.prod(K[:, 0, 0])
            np.testing.assert_allclose(A @ B-B @ A, np.diag([expected, -expected]), atol=1.e-13)
        for z in (-1., .001, .1, 1.75):
            np.testing.assert_allclose(transfer(pairs["shear"], h, z), transfer(I[None], [1], z),
                                       atol=1.e-13)
        K = pairs["unequal"]
        err = [np.linalg.norm(transfer(K, h, z)-transfer(I[None], [1], z)) for z in (.1, .05)]
        self.assertAlmostEqual(err[0]/err[1], 4., delta=.02)

    def test_skew_phase_and_grid_convergence(self):
        pairs = pair_examples()
        K = np.stack([pairs["shear"][0], pairs["unequal"][1]])
        exact = harmonic_exact(K, [.5, .5])
        self.assertGreater(abs(exact[1].imag), .1)
        flux, smooth, cut = [], [], []
        for n in (12, 24, 48):
            approx = harmonic_fem(jump_elements(K, [1, 1], n), n)
            flux.append(np.linalg.norm(approx-exact))
            field, target = smooth_elements(n)
            smooth.append(rms(flat_fem(field, 8)[0]-target))
            raw = jump_elements(K, [1, 2], n+1)
            target = np.average(mixed(K), weights=[1, 2], axis=0)
            cut.append(rms(flat_fem(raw, 8)[0]-target))
        for error in (flux, smooth):
            self.assertAlmostEqual(error[-2]/error[-1], 4., delta=.15)
        self.assertAlmostEqual(cut[-2]/cut[-1], 2., delta=.15)

    def test_tangential_counterexample(self):
        for n in (16, 32):
            K = checker(n)
            np.testing.assert_allclose(mixed(K).mean(axis=0), np.tile(I, (n, 1, 1, 1)), atol=1.e-13)
            T, checks = flat_fem(K, n)
            self.assertLess(max(checks.values()), 1.e-11)
            self.assertGreater(rms(T-I), .01)

    def test_strip_covariance_and_bound(self):
        rng = np.random.default_rng(273)
        A = rng.normal(size=(3, 4, 2, 2))
        K = A @ A.swapaxes(-1, -2)+.4*I
        test = strip_check(K, 24)
        self.assertLess(test["observed"], test["bound"])
        self.assertLess(max(test["checks"].values()), 1.e-11)
        laminate = K[:, :1]
        self.assertEqual(response_bound(laminate), 0.)
        self.assertLess(strip_check(laminate, 12)["observed"], 1.e-12)
        errs = []
        for b in (.1, .05):
            check = strip_check(checker(2, b)[:, :, 0], 32)
            self.assertAlmostEqual(check["bound"], b*b)
            errs.append(check["observed"])
        self.assertAlmostEqual(errs[0]/errs[1], 4., delta=.1)


if __name__ == "__main__":
    unittest.main()
