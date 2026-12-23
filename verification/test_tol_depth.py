"""Analytic, independent vertical FEM and nested-space tests for tol_depth."""
import csv
import unittest

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve

from . import tol_depth as td


def _linear_z(modes, h, g, n):
    """Independent P1 solve in z on a tiny grid, with a common interface trace."""
    lam, f, mu, t, _ = modes
    lo, up = len(lam), len(mu)+1
    # Each slab starts at a no-slip wall, ends on its own interface copy.
    def slab(values, source, length, count):
        dz = length/count
        diag = np.full(count, 2.)
        diag[-1] = 1.
        off = np.ones(count-1)
        k = sp.diags([-off, diag, -off], [-1, 0, 1])/dz
        m = sp.diags([off, 2*diag, off], [-1, 0, 1])*(dz/6)
        return (sp.kron(k, sp.eye(len(values)))+sp.kron(m, sp.diags(values)),
                np.kron(.5*dz*diag, source))

    a, b = slab(lam, f, h, n)
    c, d = slab(np.r_[mu, 0.], np.r_[np.zeros(len(mu)), 1.], g, n//4)
    trace = sp.csr_matrix(np.vstack([t, f]))
    size = lo*n + up*(n//4-1)
    last = sp.hstack([sp.csr_matrix((up, lo*(n-1))), trace, sp.csr_matrix((up, size-lo*n))])
    e = sp.vstack([sp.eye(size), last]).tocsr()
    lhs = e.T @ sp.block_diag([a, c]) @ e
    rhs = e.T @ np.r_[b, d]
    return rhs @ spsolve(lhs.tocsc(), rhs)


class DepthTests(unittest.TestCase):
    def test_hermite_gram_integrates_cubic_exactly(self):
        x = np.array([0., .013, .19, .5])
        c = np.column_stack([x**3, 3*x**2]).ravel()
        norms = [c @ a @ c for a in td._line(x)]
        np.testing.assert_allclose(norms, [.5**7/7, 9*.5**5/5, 36*.5**3/3],
                                   atol=2e-13, rtol=2e-13)

    def test_parallel_plates_with_and_without_fictitious_interface(self):
        modes = np.zeros(1), np.ones(1), np.empty(0), np.zeros((0, 1)), 0.
        for h_um, g_um in td.CASES:
            h, g = h_um/td.PITCH_UM, g_um/td.PITCH_UM
            q, split, _ = td.conductance(modes, h, g)
            self.assertAlmostEqual(q, (h+g)**3/12, places=13)
            self.assertAlmostEqual(split, (h**3+g**3)/12, places=13)
            self.assertAlmostEqual(td.common((h+g)**2/12, h+g, g), q, places=13)

    def test_independent_vertical_finite_elements(self):
        modes = td.horizontal(1)
        q = td.conductance(modes, 2., .2)[0]
        vals = [_linear_z(modes, 2., .2, n) for n in (8, 16, 32, 64)]
        self.assertTrue(all(a < b for a, b in zip(vals, vals[1:]+[q])))
        self.assertLess(1-vals[-1]/q, .002)

    def test_nested_bound_and_small_gap_limits(self):
        previous = np.zeros(len(td.CASES))
        for m in (1, 2, 4):
            modes = td.horizontal(m)
            lam, f, mu, t, defect = modes
            self.assertLess(defect, 1e-9)
            np.testing.assert_allclose(t.T @ (mu[:, None]*t), np.diag(lam), atol=2e-7, rtol=1e-10)
            for i, (h_um, g_um) in enumerate(td.CASES):
                h, g = h_um/td.PITCH_UM, g_um/td.PITCH_UM
                val, sealed, _ = td.conductance(modes, h, g)
                self.assertGreater(val, previous[i])
                self.assertGreaterEqual(val, sealed)
                self.assertLess(val, td.upper_bound(h, g))
                self.assertGreaterEqual(val+1e-14, td.conductance(modes, h+g, 0.)[0])
                previous[i] = val
            tiny = 1e-5
            slope = (td.conductance(modes, 2., tiny)[0]-previous[0])/tiny
            b = np.tanh(np.sqrt(lam))/np.sqrt(lam)
            self.assertAlmostEqual(slope, (b*f) @ (b*f), delta=1e-9)
            self.assertLess(abs(td.conductance(modes, 2.-tiny, tiny)[0]-previous[0]), 1e-14)

    def test_committed_grid_and_brinkman_reference(self):
        with td.DATA.open(encoding="utf8") as stream:
            data = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        self.assertEqual(len(data), 4*len(td.CASES))
        for i, row in enumerate(data):
            self.assertEqual((row["h_um"], row["g_um"]), td.CASES[i % 6])
            self.assertEqual(row["half_intervals"], 4*2**(i//6))
            self.assertGreater(row["ritz"], row["parabolic_hermite"])
            self.assertLess(row["ritz"], row["upper_bound"])
            self.assertLess(row["trace_relative_residual"], 1e-8)
            if i >= 6:
                self.assertGreater(row["ritz"], data[i-6]["ritz"])
        for old, new in zip(data[-12:-6], data[-6:]):
            self.assertLess(abs(old["ritz_change_pct"]-new["ritz_change_pct"]), .005)
        for saved, live in zip(data[:6], td.rows(2)):
            np.testing.assert_allclose([saved[k] for k in live], list(live.values()),
                                       rtol=1e-8, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
