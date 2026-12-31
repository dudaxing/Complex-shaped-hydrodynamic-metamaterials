"""Small algebra and geometry checks. No production arrays are solved here."""
import importlib.util
import json
from pathlib import Path
import subprocess
import unittest

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu

from . import gap_fitted as gf


def _has_archive():
    root = Path(__file__).resolve().parent
    if (root / "lid_limit_fem.py").exists():
        return True
    try:
        r = subprocess.run(["git", "cat-file", "-e", gf.ARCHIVE + ":verification/lid_limit_fem.py"],
                           cwd=root.parent, stderr=subprocess.DEVNULL)
        return not r.returncode
    except OSError:
        return False


class TestFittedModes(unittest.TestCase):
    def test_plates_and_odd_primitive(self):
        for depth in (1.6, 2., 2.2):
            for level in (-1, 0, 1):
                lam, c, beta = gf.modes(depth, level)
                self.assertAlmostEqual(sum(c**2/lam), depth**3/12)
                if beta is not None:
                    self.assertAlmostEqual(c@beta, 0.)
                    self.assertGreater(lam[1], lam[0])
                    self.assertGreater(beta@beta, 0.)
        with self.assertRaises(ValueError):
            gf.modes(2., 3)

    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):
            gf.solve("bad", np.zeros((2, 1), int), np.zeros((2, 1, 9)), 6)
        with self.assertRaises(ValueError):
            gf.solve("bad", np.zeros((1, 1), int), np.ones((1, 1, 9)), 6, level=3)


@unittest.skipUnless(_has_archive(), "Requires the pinned research branch or copied source bundle")
class TestFittedAssembly(unittest.TestCase):
    def test_open_square_exact_parabola(self):
        # All four sides open. Both triangles share the diagonal midpoint.
        xy = np.array([[0.,0.], [1.,0.], [1.,1.], [0.,1.]])
        p = np.array([[0,1,2], [0,2,3]])
        v = np.array([[0,1,2,4,5,8], [0,2,3,8,6,7]])
        for z in (-1, 0, 1):
            A, f = gf._mixed(xy[p], v, p, 1, 2.2, z)
            sol = splu(A).solve(f)
            np.testing.assert_allclose(f.T@sol, np.eye(2)*2.2**3/12, atol=1.e-12)
            np.testing.assert_allclose(A@sol, f, atol=1.e-12)

    @unittest.skipUnless(importlib.util.find_spec("shapely"), "Install .[cad] for fitted triangles")
    def test_three_component_divergence_and_condensation(self):
        # One rotated, unequal rectangle. Enforce weak continuity separately
        # with an independent cubic Hammer rule for pressure/vertical mass.
        th, _ = gf._backend()
        q, t = 3, 2.
        p = np.array([.56, .32, .37, 0., 0., 0., 0., 0., 0.])
        c, s = np.cos(p[2]), np.sin(p[2])
        poly = gf._geometry().shape_local_polygon(0, p)@np.array([[c,s], [-s,c]])
        wall, _, _ = th.profile(poly, q)
        x, v, pr, _ = th.triangulate(wall, q)
        A, f = gf._mixed(x, v, pr, q, t, 1)
        y = splu(A).solve(f)
        nv, npres = v.max()+1, pr.max()+1
        sol = y[np.argsort(gf._trace_order(q, nv, npres, 5, 2))]
        vel = sol[:5*nv].reshape(5, nv, 2)
        self.assertGreater(np.linalg.norm(vel[4]), 1.e-7)
        val = np.concatenate((vel, np.zeros((5, 1, 2))), axis=1)[:, v]
        beta = gf.modes(t, 1)[2]
        D = x[:, 1:]-x[:, :1]
        area = np.linalg.det(D)/2
        grad = np.array([[-1.,-1.], [1.,0.], [0.,1.]])@np.linalg.inv(D).transpose(0,2,1)
        total = np.zeros((2, npres, 2))
        for w, l in [(-27/48, [1/3]*3), (25/48, [.6,.2,.2]),
                     (25/48, [.2,.6,.2]), (25/48, [.2,.2,.6])]:
            a = np.asarray(l)
            shape = np.r_[a*(2*a-1), 4*a*np.roll(a,-1)]
            g = np.concatenate(((4*a[:,None]-1)*grad,
                                4*(a[:,None]*np.roll(grad, -1, axis=1)
                                   + np.roll(a, -1)[:,None]*grad)), axis=1)
            for k in range(2):
                div = np.einsum("tni,itnb->tb", g, val[2*k:2*k+2])
                div += beta[k]*np.einsum("n,tnb->tb", shape, val[4])
                for j in range(3):
                    np.add.at(total[k], pr[:,j], (area*w*a[j])[:,None]*div)
        np.testing.assert_allclose(total, 0., atol=1.e-11)
        predicted, stats = gf.solve("probe", np.zeros((1, 1), int), p[None,None], q, level=1)
        np.testing.assert_allclose(predicted[0,0], f.T@y, atol=1.e-11)
        self.assertEqual(stats["dof"], A.shape[0])

    @unittest.skipUnless(importlib.util.find_spec("shapely"), "Install .[cad] for fitted triangles")
    def test_global_mixed_vs_trace_recovery(self):
        # Assemble four physical tiles at once with explicit velocity and pressure
        # IDs. The full mixed solve has no Schur complements or recursive tree.
        th, _ = gf._backend()
        n, q = 2, 3
        sid = np.zeros((n, n), int)
        param = np.zeros((n, n, 9))
        param[..., :2] = [.55, .45]
        param[0,1,:3] = [.4, .5, .19]
        cache, fields = {}, {}
        for level in (0, -1, 1):
            nv, npres = (5, 2) if level == 1 else (2, 1)
            entries, nodes = {}, {}
            for i, j in np.ndindex(n, n):
                p = param[i,j]
                c, s = np.cos(p[2]), np.sin(p[2])
                poly = gf._geometry().shape_local_polygon(0, p)@np.array([[c,s], [-s,c]])
                wall, _, _ = th.profile(poly, q)
                x, v, pr, _ = th.triangulate(wall, q)
                A, f = gf._mixed(x, v, pr, q, 2., level)
                trace = []
                for k in range(nv+npres):
                    size = 2*q if k < nv else q
                    ring = th.ring(size)
                    if k < nv:
                        ring = np.r_[ring[::2], ring[1::2]]
                    for a, b in ring:
                        token = (k, int(i*size+a), int(j*size+b))
                        trace.append(nodes.setdefault(token, len(nodes)))
                inner = [nodes.setdefault((i,j,"interior",k), len(nodes))
                         for k in range(A.shape[0]-len(trace))]
                entries[i,j] = (A.tocoo(), f, np.array(trace+inner))
            rhs = np.zeros((len(nodes), 2))
            mat = sp.csc_matrix((len(nodes), len(nodes)))
            for block, f, ids in entries.values():
                rhs[ids] += f
                mat += sp.coo_matrix((block.data, (ids[block.row], ids[block.col])), shape=mat.shape)
            y = splu(mat.tocsc()).solve(rhs)
            expected = np.zeros((n, n, 2, 2))
            for ij, (_, f, ids) in entries.items():
                expected[ij] = f.T@y[ids]
            x, stats = gf.solve("probe", sid, param, q, level=level, cache=cache, budget=0)
            self.assertEqual(stats["dof"], len(nodes))
            self.assertEqual(stats["fresh"], 2)
            self.assertLess(max(stats["residuals"]), 1.e-11)
            json.dumps(stats, allow_nan=False)
            np.testing.assert_allclose(x, expected, atol=1.e-11, rtol=0.)
            fields[level] = x.mean(axis=(0, 1))
        self.assertGreater(np.linalg.eigvalsh(fields[1]-fields[-1])[0], 0.)
        _, stats = gf.solve("probe", sid, param, q, level=1, cache=cache)
        self.assertEqual(stats["fresh"], 0)
