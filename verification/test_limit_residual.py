"""Regression tests for patch envelopes and matrix-free correction."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import solve

from . import limit_residual as lr


class LimitResidual(unittest.TestCase):
    def test_inverse_sandwich(self):
        m, r = 12, 6
        tiles = lr.blocks("oblique", m, {})
        S = lr.gr._assemble([s[0] for s in tiles], m)[0]
        p = lr.gr.embedding(3, m, r)
        q = np.setdiff1d(np.arange(len(S)), p)
        A, B = S[np.ix_(p, p)], S[np.ix_(p, q)]
        D = S[np.ix_(q, q)]
        K = D-B.T @ solve(A, B, assume_a="sym")
        truth = solve(K, np.eye(len(q)), assume_a="pos")
        U, alpha = lr._upper(tiles, m, q)
        W = np.diag(1./np.diag(D))
        lower = 2*W-W @ D @ W
        for matrix in (K-alpha*np.eye(len(q)), U-truth, truth-lower, D-K):
            self.assertGreaterEqual(np.linalg.eigvalsh(matrix)[0], -1.e-9)

    def test_forecast_has_no_fine_solve(self):
        with patch.object(lr.op, "_global", side_effect=AssertionError), \
                patch.object(lr, "check_stability", side_effect=AssertionError):
            panel = lr.forecast(12, {}, orders=(6,), cases=("background", "opposite"))[6]
        bg, trial = panel["background"], panel["opposite"]
        bg["report"]["zone"]["core"]["local"] = 1.e5
        abstain = lr.certify(trial, bg, "local")
        self.assertIsNone(abstain["bound_J"])
        self.assertIsNone(abstain["bound_L"])

    def test_matrix_free(self):
        cap = SimpleNamespace(DOMAIN_SIZE_MM=4.)
        args = lr.shape("trial")
        m, r = 20, 6
        dense = lr.estimate(lr.blocks("trial", m, {}), m, r)
        cache = {}
        # Exercise both sparse solvers on a small patch only.
        for limit in (4000, 0):
            with patch.object(lr, "SMALL_SYSTEM", limit):
                u, d = lr.solve_bounded(lr.gr._Geometry, cap, *args, m, r, cache, steps=4)
            np.testing.assert_allclose(d["coarse"].reshape(-1, 2), dense["coarse"], atol=1.e-13)
            np.testing.assert_allclose(u.reshape(-1, 2), dense["lift4"], atol=1.e-13)
            self.assertAlmostEqual(d["alpha"], dense["report"]["alpha"], places=9)
            self.assertLess(d["energy_upper"], d["coarse_energy_upper"])
            for name, idx in lr.SECTORS.items():
                mask = np.zeros((3, 3), dtype=bool)
                mask.ravel()[idx[::2]//2] = True
                for coarse, method in [(True, "local"), (False, "local4")]:
                    ref = dense["report"]["zone"][name][method]
                    self.assertAlmostEqual(lr.radius(d, mask, name == "core", coarse), ref, places=11)
            with self.assertRaises(ValueError):
                lr.radius(d, np.zeros((3, 3), dtype=bool))

    def test_unaligned_mean(self):
        args = lr.shape("opposite")
        m, r = 12, 6
        field = lr.op.solve(lr.gr._Geometry, *args, m, r, {})[0]
        truth = lr.op.solve(lr.gr._Geometry, *args, m, m, {})[0]
        cache = {}
        mask = np.eye(3, dtype=bool)
        for steps in (0, 4):
            u, d = lr.solve_bounded(lr.gr._Geometry, None, *args, m, r, cache, steps=steps)
            np.testing.assert_allclose(d["coarse"], field, atol=1.e-13)
            for mean in (False, True):
                e = (u-truth)[mask]
                error = lr.opnorm(e.mean(axis=0) if mean else e.reshape(-1, 2))
                self.assertLessEqual(error, lr.radius(d, mask, mean)+1.e-12)

    def test_archive(self):
        archive = json.loads((lr.DATA/"limit_residual.json").read_text(encoding="utf8"))
        self.assertEqual(lr.summary(archive["meshes"]), archive["summary"])
        self.assertEqual(set(archive["meshes"]), {"20", "25", "30"})
        for mesh in archive["meshes"].values():
            self.assertEqual(len(mesh["rows"]), len(lr.CASES)*len(lr.ORDERS))
            for tag, row in mesh["rows"].items():
                obs, estimate = row["observed"], row["estimate"]
                self.assertLess(estimate["retained_res"], 1.e-8)
                self.assertGreater(estimate["omitted_res"], 1.e-6)
                self.assertLessEqual(obs["energy"], estimate["energy_upper"]+1.e-12)
                if tag.endswith("_r6"):
                    self.assertGreaterEqual(obs["lambda_min"], estimate["alpha"])
                for method, cert in row["certificates"].items():
                    if cert["bound_L"] is not None:
                        self.assertLessEqual(obs["loss"][method], cert["bound_L"]+1.e-10)
                    for zone in lr.SECTORS:
                        self.assertLessEqual(obs["output"][method][zone],
                                             estimate["zone"][zone][method]+1.e-11)
        six = archive["summary"]["6"]
        self.assertEqual(archive["summary"]["2"]["local"]["finite"], 0)
        self.assertEqual(six["local"]["certified"], 0)
        self.assertGreater(six["lift4"]["certified"], six["dual"]["certified"])
        self.assertLess(six["lift4"]["certified"], six["lift4"]["pairs"])


if __name__ == "__main__":
    unittest.main()
