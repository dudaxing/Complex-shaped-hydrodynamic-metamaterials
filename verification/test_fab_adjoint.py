"""Offline and live checks of the seven-output R6 swap differential."""
import csv
import unittest

import numpy as np

from . import fab_adjoint as adj
from . import fab_adjoint_check as check


class SwapAdjoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with check.REPORT.open(encoding="utf8") as stream:
            cls.archive = list(csv.DictReader(stream))

    def test_reproduce_panel_and_equations(self):
        live = check.study()
        self.assertEqual(len(live), 100)
        self.assertEqual(len(live), len(self.archive))
        text_keys = {"direction", "correction"}
        for entry, saved in zip(live, self.archive, strict=True):
            self.assertEqual(set(entry), set(saved))
            for k in text_keys:
                self.assertEqual(entry[k], saved[k])
            keys = sorted(set(entry)-text_keys)
            np.testing.assert_allclose([entry[k] for k in keys], [float(saved[k]) for k in keys],
                                       atol=5.e-10, rtol=5.e-9)
            for k in ("raw_max", "obs_max", "loss2_err", "residual", "tangent_max"):
                self.assertLess(entry[k], 1.e-10)
            self.assertEqual(entry["offset_norm"] > 0, entry["correction"] == "fixed")

    def test_fd_sequence_and_full_replacement_limit(self):
        reversals = set()
        for j in range(0, len(self.archive), len(check.STEPS)):
            group = self.archive[j:j+len(check.STEPS)]
            self.assertEqual(tuple(float(x["step"]) for x in group), check.STEPS)
            errors = []
            for entry in group:
                def vector(suffix):
                    return np.array([float(entry[c+"_"+suffix]) for c in check.COMPONENTS])

                slope, fd = vector("adjoint"), vector("fd")
                np.testing.assert_allclose(slope, vector("tangent"), atol=1.e-10, rtol=0.)
                errors.append(np.linalg.norm(fd-slope)/np.linalg.norm(slope))
                self.assertAlmostEqual(errors[-1], float(entry["fd_rel"]))
            orders = -np.diff(np.log2(errors))
            self.assertTrue(np.all((1.99 < orders) & (orders < 2.07)))
            self.assertLess(errors[-1], 2.1e-4)
            base = float(entry["loss2_base"])
            predicted = float(entry["loss2_prediction"])-base
            actual = float(entry["loss2_full"])-base
            if predicted*actual < 0:
                reversals.add((entry["direction"], entry["correction"], entry["gap_um"]))
        self.assertEqual(reversals, {(k, c, g) for k in ("cell5", "joint")
                                     for c in ("raw", "fixed") for g in ("0", "80")})

    def test_separate_S_d_B_and_chunk_boundary(self):
        # Appending one entry for each isolated block change makes the
        # test independent of the ratios of simultaneous physical changes.
        lib, ctrl = check.setup()
        src, dst = check.CUR[5], 4
        # For the physical affine loading the d and B changes almost vanish
        # by telescoping. Deliberately probe those two algebraic paths.
        self.assertLess(np.linalg.norm(lib[1][dst]-lib[1][src]), 1.e-11)
        self.assertLess(np.linalg.norm(lib[2][dst]-lib[2][src]), 1.e-11)
        artificial = (lib[0][dst], lib[1][src]@np.array([[1.02, -.01], [.01, .98]]),
                      lib[2][src]+1.e-4*np.array([[2., 1.], [1., 3.]]))
        extended = []
        for j, column in enumerate(lib):
            alternatives = np.stack([artificial[j] if i == j or i == 3 else column[src]
                                     for i in range(4)])
            extended.append(np.concatenate([column, alternatives]))
        isolated = [[5, len(lib[0])+i] for i in range(3)]
        moves = np.array([[5, len(lib[0])+3]]*160+isolated)
        bg = check.mac_field(np.zeros_like(check.CUR))
        gap = check.GAPS[1]
        _, _, jac, _ = adj.evaluate(extended, check.CUR, [(check.D, gap, bg)], ctrl,
                                    moves, n=check.N, r=check.R)
        np.testing.assert_allclose(jac[0, :160], np.repeat(jac[0, :1], 160, axis=0), atol=1.e-12)
        np.testing.assert_allclose(jac[0, 0], jac[0, -3:].sum(axis=0), atol=1.e-12)
        blocks = tuple(a[check.CUR] for a in lib)
        u = check.original(blocks)
        for j in range(3):
            deltas = check.perturbation(extended, moves[160+j:161+j])
            du = check.tangent(blocks, deltas)
            expected = check.reference(u, du, bg, gap, ctrl)[1]
            self.assertGreater(np.linalg.norm(expected), 1.e-6)
            np.testing.assert_allclose(jac[0, 160+j], expected, atol=1.e-10, rtol=0.)
            step = 1.e-5
            sides = []
            for t in (step, -step):
                trial = tuple(x+t*v for x, v in zip(blocks, deltas, strict=True))
                sides.append(check.reference(check.original(trial), du, bg, gap, ctrl)[0])
            approx = (sides[0]-sides[1])/(2*step)
            self.assertLess(np.linalg.norm(approx-expected)/np.linalg.norm(expected), 2.e-6)
