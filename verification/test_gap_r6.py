"""Tests for shell edits, generation-time objective callbacks and R6 differentiation."""
import unittest

import numpy as np

from . import gap_r6 as r6


class TestGapGenerator(unittest.TestCase):
    def test_locked_catalogue(self):
        for device, count in zip(r6.DEVICES, (376, 173), strict=True):
            layouts, shell = r6.controls(device)
            a, p = layouts["cad"]
            b, q = layouts["fab"]
            changed = (a != b) | (p != q).any(axis=-1)
            self.assertFalse(changed[~shell].any())
            self.assertEqual(changed.sum(), count)
            opts = list(r6.options(layouts["cad"], shell))
            self.assertEqual(len(opts), 256)
            for pos, kind, x, mode in opts:
                self.assertTrue(shell.flat[pos])
                self.assertEqual(kind, a.flat[pos])
                before = p.reshape(-1, 9)[pos]
                if mode == "angle":
                    self.assertAlmostEqual(abs(x[2]-before[2]), np.deg2rad(2.5))
                    self.assertTrue(np.array_equal(x[:2], before[:2]))
                else:
                    self.assertAlmostEqual(abs(x[0]/before[0]-1), .0125)
                    self.assertAlmostEqual(x[0]/x[1], before[0]/before[1])
                    self.assertEqual(x[2], before[2])
                self.assertTrue(np.array_equal(x[3:], before[3:]))

    def test_preselection_uses_cost_and_permitted_edits(self):
        # The forbidden best move is excluded before building the next expansion.
        cur = np.zeros(32, int)
        changes = np.array([(i, j) for i in range(len(cur)) for j in (1, 2)])
        center = np.arange(7)*.01
        delta = np.zeros((len(changes), 7))
        delta[:, 3] = (32-changes[:, 0])*np.where(changes[:, 1] == 1, 1., -1.)*.001
        seen = []

        def score(d, x, trial, arm):
            self.assertTrue(np.array_equal(x, center))
            self.assertEqual(trial.shape[1], 7)
            seen.append(len(trial))
            return trial[:, 3] if arm % 2 else -trial[:, 3]

        def safe(ids, pos, dst):
            self.assertEqual(ids[pos], 0)
            return pos > 0

        found = r6.propose("circ_conc", cur, changes, center, delta, safe, score, 12)
        self.assertEqual(len({x.tobytes() for x, *_ in found}), 12)
        self.assertEqual(sum(seen), sum(q[-1] for q in found))
        self.assertTrue((cur == 0).all())
        for ids, path, arm, predicted, cost, _ in found:
            self.assertEqual(ids[0], 0)
            self.assertEqual(np.count_nonzero(ids), len(path))
            self.assertTrue(np.all(ids[ids != 0] == (2 if arm % 2 else 1)))
            self.assertAlmostEqual(cost, predicted[3] * (1 if arm % 2 else -1))
            np.testing.assert_allclose(predicted, center + delta[list(path)].sum(0), atol=1.e-12)
        self.assertEqual([len(q[1]) for q in found], [1, 4, 12]*4)

    def test_invalid_scores_and_empty_beam_fail(self):
        args = ("comp_conc", np.array([0]), np.array([[0, 1]]), np.ones(7), np.zeros((1, 7)))
        for invalid in (lambda *a: [np.nan], lambda *a: np.zeros((1, 1)), lambda *a: [np.inf]):
            with self.assertRaises(ValueError):
                r6.propose(*args, lambda *a: True, invalid, 1)
        with self.assertRaises(ValueError):
            r6.propose(*args, lambda *a: False, r6.default_score, 1)
        with self.assertRaises(ValueError):
            r6.propose(*args, lambda *a: True, r6.default_score, 17)


def archive_check():
    """Small 3x3 fixture exercising the actual archived Schur and adjoint routines."""
    from . import fab_adjoint as adj
    from .neighbor_schur import distances
    from .port_operator import condense_tile

    mesh, n, order = 12, 3, 6
    blocks = [condense_tile(distances(shape, mesh), (0, 0, 0), mesh, order, drag=3.)[:3]
              for shape in ((0, .56, .56, 0.), (0, .62, .33, .3), (0, .6, .35, -.24))]
    lib = tuple(np.stack(parts) for parts in zip(*blocks, strict=True))
    held = np.arange(n*n) == 4
    obs = held, ~held, np.zeros((2, 2))
    cur = np.array([0, 1, 0, 2, 0, 1, 0, 1, 2])
    moves = np.array([[1, 2], [3, 0], [7, 0]])
    base = np.broadcast_to(np.eye(2), (n*n, 2, 2))
    bg = adj.evaluate(lib, cur*0, [(2., 0., base)], obs, n=n, r=order)[0]
    refs = [(2., 0., bg)]
    _, _, derivative, residual = adj.evaluate(lib, cur, refs, obs, moves=moves, n=n, r=order)

    def value(step):
        trial = [z[cur].copy() for z in lib]
        for j, (i, tag) in enumerate(moves):
            for x, y in zip(trial, lib, strict=True):
                x[i] += step[j]*(y[tag]-x[i])
        return adj.evaluate(trial, np.arange(n*n), refs, obs, n=n, r=order)[1][0]

    errors = {}
    for h in (.01, .001, .0001):
        maximum = 0.
        for direction in (*np.eye(3), np.array([1., -.5, .6])):
            exact = direction @ derivative[0]
            fd = (value(h*direction)-value(-h*direction))/(2*h)
            maximum = max(maximum, np.linalg.norm(exact-fd)/np.linalg.norm(exact))
        errors[h] = float(maximum)
    if errors[.0001] > 1e-5 or errors[.001] > .03*errors[.01]:
        raise AssertionError(errors)
    return dict(max_relative=errors, r6_residual=float(residual))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--archive-check"]:
        print(archive_check())
    else:
        unittest.main()
