"""Small conforming two-slab checks. No whole-array computation required."""
import importlib.util
import json
import unittest

import numpy as np
from scipy.sparse.linalg import splu

from . import gap_tipfit as gt
from .test_gap_fitted import _has_archive


def _moments(grid, xy, w):
    """Independent cubic Hammer rule for weak div(u) + w moments."""
    x, v, p = grid
    u = np.concatenate((xy, np.zeros((2, 1, 2))), axis=1)[:, v]
    z = np.vstack((w, np.zeros((1, 2))))[v]
    diff = x[:, 1:]-x[:, :1]
    area = np.linalg.det(diff)/2
    grad = np.array([[-1.,-1.], [1.,0.], [0.,1.]])@np.linalg.inv(diff).transpose(0,2,1)
    total = np.zeros((p.max()+1, 2))
    for weight, l in [(-27/48, [1/3]*3), (25/48, [.6,.2,.2]),
                      (25/48, [.2,.6,.2]), (25/48, [.2,.2,.6])]:
        a = np.asarray(l)
        shape = np.r_[a*(2*a-1), 4*a*np.roll(a,-1)]
        g = np.concatenate(((4*a[:,None]-1)*grad,
                            4*(a[:,None]*np.roll(grad, -1, axis=1)
                               + np.roll(a, -1)[:,None]*grad)), axis=1)
        div = np.einsum("tni,itnb->tb", g, u) + np.einsum("n,tnb->tb", shape, z)
        for j in range(3):
            np.add.at(total, p[:,j], (area*weight*a[j])[:,None]*div)
    return total


class TestTipModes(unittest.TestCase):
    def test_plate_and_interface_conditions(self):
        for level in (-1, 1):
            for t, gap in ((2., .2), (2., .1), (2.2, .2)):
                info = gt.modes(t, gap, level)
                f, _, prim = gt._vertical(np.array([0., t-gap, t]), t, gap, level)
                V, beta = info["rotation"], info["beta"]
                np.testing.assert_allclose(f[:, [0, 2]], 0., atol=1.e-14)
                np.testing.assert_allclose(f[-1, 1], 0., atol=1.e-14)
                psi = beta.T@V.T@prim
                np.testing.assert_allclose(psi[:, [0, 2]], 0., atol=1.e-12)
                np.testing.assert_allclose(psi[:, 1], info["tip"])
                self.assertGreater(np.linalg.norm(info["tip"]), 0.)
                np.testing.assert_allclose(beta.T@info["H"]@beta, np.diag(info["lam"]), atol=1.e-10)
                np.testing.assert_allclose(info["c"]@beta, 0., atol=1.e-12)

    def test_inadmissible_modes(self):
        for gap, z in ((0., 1), (2., 1), (.2, 0)):
            with self.assertRaises(ValueError):
                gt.modes(2., gap, z)


@unittest.skipUnless(_has_archive(), "Requires the archived FEM modules")
class TestTipMesh(unittest.TestCase):
    def test_no_post_exact_solution_with_internal_split(self):
        xy = np.array([[0.,0.], [1.,0.], [1.,1.], [0.,1.]])
        p = np.array([[0,1,2], [0,2,3]])
        v = np.array([[0,1,2,4,5,8], [0,2,3,8,6,7]])
        grid = xy[p], v, p
        for z in (-1, 1):
            info = gt.modes(2., .2, z)
            A, f, perm, sizes = gt._mixed(grid, grid, np.arange(9), 1, info)
            sol = splu(A).solve(f)
            np.testing.assert_allclose(f.T@sol, 2*np.eye(2)/3, atol=1.e-12)
            np.testing.assert_allclose(A@sol, f, atol=1.e-12)
            # The analytic through mode supplies the entire solution.
            u = np.split(sol[np.argsort(perm)], np.cumsum(sizes)[:-1])
            np.testing.assert_allclose(np.vstack(u[len(info["lam"])*2:]), 0., atol=2.e-11)

    @unittest.skipUnless(importlib.util.find_spec("shapely"), "Install shapely>=2.1")
    def test_moment_equations_and_nonzero_exchange(self):
        q = 3
        th = gt.gf._backend()[0]
        p = np.array([.56, .35, .38, 0., 0., 0., 0., 0., 0.])
        c, s = np.cos(p[2]), np.sin(p[2])
        xy = gt.gf._geometry().shape_local_polygon(0, p)@np.array([[c,s], [-s,c]])
        wall, _, _ = th.profile(xy, q)
        x, v, pr, stats = th.triangulate(wall, q)
        low = x, v, pr
        sheet, inject, extra = gt._sheet(*low, stats["wall_nodes"], q)
        np.testing.assert_array_equal(sheet[0][:len(x)], x)
        self.assertGreater(extra["sheet_triangles"], len(x))
        self.assertFalse(np.intersect1d(inject, sheet[1][len(x):]).size)
        info = gt.modes(2., .2, 1)
        A, f, perm, sizes = gt._mixed(low, sheet, inject, q, info)
        sol = splu(A).solve(f)
        u = np.split(sol[np.argsort(perm)], np.cumsum(sizes)[:-1])
        w = np.stack(u[6:8])
        for j in range(3):
            grid = low if j < 2 else sheet
            h = np.stack(u[2*j:2*j+2])
            dz = np.einsum("k,kib->ib", info["beta"][j], w)
            if j == 2:
                occupied = sheet[1][len(x):]
                self.assertGreater(np.linalg.norm(h[:, occupied]), 1.e-8)
                ext = np.zeros_like(h[0])
                ext[inject] = dz
                dz = ext
            np.testing.assert_allclose(_moments(grid, h, dz), 0., atol=1.e-11)
        tip = np.einsum("k,kib->ib", info["tip"], w)
        self.assertGreater(np.linalg.norm(tip), 1.e-7)
        pred, log = gt.solve("test", np.zeros((1, 1), int), p[None,None], q)
        np.testing.assert_allclose(pred[0,0], f.T@sol, atol=1.e-11)
        np.testing.assert_allclose(log["tip_trace_max"], abs(tip[:8*q]).max(axis=0), atol=1.e-11)
        self.assertEqual(log["dof"], len(sol))

    @unittest.skipUnless(importlib.util.find_spec("shapely"), "Install shapely>=2.1")
    def test_mobility_inclusion_and_spill(self):
        sid = np.zeros((2, 2), int)
        p = np.zeros((2, 2, 9))
        p[..., :2] = .56
        p[0,1,:3] = [.55, .42, .21]
        cache = {}
        ref = {}
        for level in (-1, 1):
            x, log = gt.solve("probe", sid, p, 3, level=level, cache=cache, budget=0.)
            closed, closed_info = gt.gf.solve("probe", sid, p, 3, level=level, cache=cache)
            self.assertLess(max(log["residuals"]), 1.e-10)
            self.assertGreater(min(log["tip_trace_rms"]), 0.)
            self.assertGreater(np.linalg.eigvalsh((x-closed).mean(axis=(0, 1)))[0], 0.)
            self.assertEqual(log["fresh"], 2)
            self.assertEqual(log["triangles"], closed_info["triangles"])
            json.dumps(log, allow_nan=False)
            ref[level] = x
        self.assertGreater(np.linalg.eigvalsh((ref[1]-ref[-1]).mean(axis=(0, 1)))[0], 0.)
        x, log = gt.solve("probe", sid, p, 3, cache=cache)
        self.assertEqual(log["fresh"], 0)
        np.testing.assert_allclose(x, ref[1], atol=1.e-12)
