"""Small-patch residual and two-grid transfer tests. No V6 import or device solve."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse.linalg import splu

from . import grid_residual as gr
from . import port_operator as op
from .grid_alignment import _World
from .neighbor_fields import observation
from .neighbor_schur import _means, mac


def _direct(phase, m):
    """Direct MAC check on the same world samples, with neither trace basis."""
    kind, p = gr.fixture(phase)
    n = len(p)
    s = n*m
    grids = [np.full(dims, np.inf) for dims in ((s, s), (s+1, s), (s, s+1))]
    for i, j in np.ndindex(n, n):
        world = _World(gr._Geometry, n, m, 4., i, j)
        local, flags = op.distances(world, int(kind[i, j]), p[i, j], m)
        if any(flags):
            raise ValueError("unexpected clipping in direct reference")
        for dest, part in zip(grids, local):
            view = dest[i*m:i*m+part.shape[0], j*m:j*m+part.shape[1]]
            np.minimum(view, part, out=view)
    system = mac(grids, 1./m, False)
    sol = splu(system.A, diag_pivot_thresh=.01).solve(system.F)
    return _means(system.fields(sol), m).reshape(-1, 2)


class ResidualTests(unittest.TestCase):
    def test_nested_indices_and_basis(self):
        for m in gr.MESHES:
            r = gr.ORD
            select = gr.embedding(gr.N, m, r)
            ids, _, _, size = op._indices(gr.N, m)
            coarse = op._indices(gr.N, r)[0]
            local = np.r_[np.arange(4*m).reshape(4, m)[:, :r].ravel(),
                          (4*m+np.arange(4*(m-1)).reshape(4, m-1)[:, :r-1]).ravel(),
                          np.arange(8*m-4, 8*m+5)]
            assert_array_equal(select[coarse], ids[:, local])
            assert_array_equal(select[-gr.N**2:], np.arange(size-gr.N**2, size))
            for full, small in zip(op._basis(m, m)[:2], op._basis(m, r)[:2]):
                assert_allclose(full[:, local], small, rtol=0., atol=1.e-14)

    def test_uncondensed_reference(self):
        trial = gr.patch("trial", 12, {})
        assert_allclose(trial.full, _direct("trial", 12), rtol=1.e-9, atol=1.e-12)
        assert_allclose(trial.full-trial.reduced, trial.left @ trial.right,
                        rtol=1.e-8, atol=1.e-12)
        self.assertLess(trial.checks["checks"]["reduced_linear"], 1.e-10)
        self.assertGreater(trial.checks["residual_omitted_over_full_load"], 1.e-4)

    def test_increment_with_distinct_backgrounds(self):
        cache = {}
        bg, a, b = (gr.patch(k, 10, cache) for k in gr.PHASES)
        out = gr.response_error(b, bg, a)
        outer = np.isin(np.arange(9), gr.OUTER).reshape(3, 3)
        core = (np.arange(9) == gr.CORE).reshape(3, 3)

        def obs(x, ref):
            return observation(x.reshape(3, 3, 2, 2), ref.reshape(3, 3, 2, 2), core, outer)

        direct = obs(b.full, bg.full)-obs(a.full, bg.full)
        low = obs(b.reduced, bg.reduced)-obs(a.reduced, bg.reduced)
        assert_allclose(out.full, direct, atol=1.e-13)
        assert_allclose(out.reduced, low, atol=1.e-13)
        assert_allclose(direct-low, out.identity, atol=1.e-11)
        self.assertTrue(np.all(gr._block_norm(direct-low) <= out.bounds+1.e-12))
        self.assertGreater(out.checks["outer"]["normalization"], 1.e-10)

    def test_archived_checks(self):
        report = json.loads((gr.DATA/"grid_residual.json").read_text(encoding="utf8"))
        self.assertEqual(set(report["meshes"]), {str(k) for k in gr.MESHES})
        for m in gr.MESHES:
            row = report["meshes"][str(m)]
            self.assertEqual(set(row["patches"]), set(gr.PHASES))
            for p in row["patches"].values():
                self.assertEqual(p["reduced"], 305)
                self.assertEqual(p["omitted"], 48*(m-gr.ORD))
                self.assertAlmostEqual(p["full"], p["omitted"]+p["reduced"])
                self.assertGreater(p["complement_lambda_min"], 0.)
                self.assertLess(max(p["checks"].values()), 1.e-8)
                self.assertLessEqual(p["raw_error"], p["raw_bound"]+1.e-12)
            self.assertEqual(set(row["forecasts"]),
                             {"same_mesh", "fixed_anchor", "proposal", "trial_update"})
            for v in row["forecasts"].values():
                self.assertLess(v["identity_max"], 1.e-10)
                self.assertLessEqual(v["abs_loss_error"], v["exact_field_bound"]+1.e-12)
                self.assertAlmostEqual(v["signed_bound"], v["exact_field_bound"], places=10)
                self.assertLessEqual(v["exact_field_bound"], v["residual_bound"]+1.e-12)
                self.assertAlmostEqual(abs(v["loss"]-v["predicted_loss"]), v["abs_loss_error"])


if __name__ == "__main__":
    unittest.main()
