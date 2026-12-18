"""Mathematical identities behind finite-depth selection and the R6 adjoint."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from reproduction.geometry import unit_centroids_mm
from .band_adjoint import pullback, regions, secant
from .band_control import metric2
from .band_rule import adjust, contacts, corrected, inverse, mixed
from .lattice_coupling import matrices
from .neighbor_fields import DATA, DEVICES, observation
from .port_maps import kfunc


class TestBandRule(unittest.TestCase):
    def test_physical_mixed_data_and_inverse(self):
        g = np.random.default_rng(1218)
        a = g.normal(size=(100, 2, 2))
        k = np.eye(2)*.1 + a@a.transpose(0, 2, 1)
        n = g.normal(size=(100, 2))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        t = np.stack((-n[:, 1], n[:, 0]), 1)
        A, B, C = mixed(k, n).T
        assert_allclose(C/A, np.linalg.det(k), rtol=1.e-12)
        assert_allclose(inverse(mixed(k, n), n), k, atol=1.e-13)
        assert_allclose(mixed(k, -n), mixed(k, n))
        grad = g.normal(size=(100, 2))
        flux = (k@grad[..., None])[..., 0]
        qn, gt = (flux*n).sum(1), (grad*t).sum(1)
        assert_allclose(A*qn-B*gt, (grad*n).sum(1), atol=1.e-13)
        assert_allclose(B*qn+C*gt, (flux*t).sum(1), atol=1.e-13)

    def test_finite_penalty_and_unimodularity(self):
        g = np.random.default_rng(8412)
        a = g.uniform(.1, 3., 400)
        mean = np.stack([a, g.normal(size=len(a)), a], 1)
        I = np.array([1., 0., 1.])
        faces = g.integers(1, 5, len(a))
        x = g.normal(size=mean.shape)
        for lam in (0., .25, .5, 2.):
            p = adjust(mean, faces, lam)
            h = lam*faces
            assert_allclose(p-mean+h[:, None]*(p-I), 0., atol=1.e-13)
            assert_allclose(metric2(x-mean)+h*metric2(x-I),
                            (1+h)*metric2(x-p)+h/(1+h)*metric2(mean-I))
            assert_allclose(np.linalg.det(inverse(p, np.array([.8, .6]))), 1., atol=1.e-12)
        with self.assertRaises(ValueError):
            adjust(mean, faces, -.1)
        with self.assertRaises(ValueError):
            inverse(np.array([-1., 2., 1.]), np.array([1., 0.]))

    def test_only_first_layer_is_modified(self):
        X, Y = unit_centroids_mm()
        records = json.loads((DATA/"port_mfdco_results.json").read_text())["cases"]
        for dev in DEVICES:
            for arm in ("free", "matched"):
                x = records[f"{dev}_{arm}"]["search"]["rows"][0]["x"]
                old = matrices(*kfunc(None, dev, x)(X, Y))
                new = matrices(*corrected(None, dev, x)(X, Y))
                inner, outer = contacts(dev)
                use = inner[0] | outer[0]
                np.testing.assert_array_equal(old[~use], new[~use])
                assert_allclose(np.linalg.det(new), 1., atol=1.e-10)
                self.assertTrue(np.all(np.linalg.eigvalsh(new) > 0))
                self.assertTrue(np.linalg.norm(new[use]-old[use]) > .01)

    def test_squared_norm_secant(self):
        g = np.random.default_rng(85)
        for a, b in [(np.eye(2), .7*np.eye(2)), (np.zeros((3, 2)), np.zeros((3, 2))),
                     (g.normal(size=(800, 2)), g.normal(size=(800, 2)))]:
            diff = np.linalg.norm(b, 2)**2-np.linalg.norm(a, 2)**2
            assert_allclose(np.sum(secant(a, b)*(b-a)), diff, atol=2.e-12)
            assert_allclose(secant(a, b), secant(b, a))

    def test_pullback_and_anchoring(self):
        g = np.random.default_rng(318)
        x, _ = unit_centroids_mm()
        core, outer = x < -.8, x > 1.
        u, v = g.normal(size=(2, 50, 50, 2, 2))
        bg = np.eye(2)+.1*g.normal(size=u.shape)
        a = observation(u, bg, core, outer)
        b = observation(v, bg, core, outer)
        offset = g.normal(size=a.shape)*.03
        goal = .6*np.eye(2)
        grad = pullback(a+offset, b+offset, bg, (core, None, outer), goal)
        def f(err):
            y = err+offset
            return np.array([np.linalg.norm(y[:-2], 2)**2, np.linalg.norm(y[-2:]-goal, 2)**2])
        vals = [(grad[:, :, p:p+2]*(v-u).reshape(-1, 2, 2)).sum() for p in (0, 2)]
        assert_allclose(vals, f(b)-f(a), atol=1.e-13)

    def test_finite_adjoint_closure(self):
        records = json.loads((DATA/"band_adjoint.json").read_text())
        with np.load(DATA/"band_adjoint.npz") as ar:
            for key in ("forward", "reverse"):
                field = ar[key]
                assert_allclose(field.sum((0, 1)), records["delta"], atol=1.e-10)
                assert_allclose(field[..., 2], field[..., 0]+field[..., 1], atol=1.e-15)
            mid = .5*(ar["forward"]+ar["reverse"])
            for name, mask in regions("comp_cloak").items():
                assert_allclose(mid[mask].sum(0), records["symmetric"]["groups"][name]["net"])


if __name__ == "__main__":
    unittest.main()
