"""Finite-step and mixed-derivative probes on a small, nonperiodic R6 system."""
import unittest
import numpy as np

from .fab_adjoint_check import CUR, MOVES, perturbation, setup
from .joint_update import GroupResponse, experiment
from .fab_panel import DATA, read


class GroupResponseCheck(unittest.TestCase):
    def test_repeated_coordinates_and_unsupported_move(self):
        lib, _ = setup()
        blocks = tuple(a[CUR] for a in lib)
        with self.assertRaises(ValueError):
            GroupResponse(blocks, [5, 5])
        op = GroupResponse(blocks, [5, 6])
        zero = tuple(np.zeros_like(x) for x in blocks)
        u, res = op.value(zero)
        self.assertEqual(res, 0.)
        self.assertLess(op.prior_width, len(op.k))
        np.testing.assert_array_equal(u, op.base)
        outside = perturbation(lib, MOVES[:1])
        with self.assertRaises(ValueError):
            op.value(outside)
        a, b = [perturbation(lib, MOVES[[j]]) for j in (1, 2)]
        np.testing.assert_allclose(op.mixed(a, b), op.mixed(b, a), atol=1e-14)

    def test_whole_array_interactions(self):
        rows, probes = experiment()
        self.assertEqual((len(rows), len(probes)), (30, 24))
        archived = read(DATA/"joint_updates.csv")
        for x, y in zip(rows, archived, strict=True):
            self.assertEqual((x["sites"], x["gap_um"]), (y["sites"], int(y["gap_um"])))
            self.assertLess(x["residual"], 1.e-11)
            self.assertLess(x["field_max"], 1.e-11)
            self.assertAlmostEqual(x["exact"], x["reduced"], places=10)
            self.assertAlmostEqual(x["exact"], float(y["exact"]), places=9)
            self.assertAlmostEqual(x["additive_field_relative"], float(y["additive_field_relative"]), places=9)
            if x["count"] == 1:
                self.assertLess(x["additive_field_relative"], 1.e-10)
            if x["count"] == 4:
                self.assertGreater(x["additive_field_relative"], .18)
        for i in range(0, 24, 4):
            errors = [q["error"] for q in probes[i:i+4]]
            self.assertLess(errors[-1], 8.e-5)
            orders = -np.diff(np.log2(errors))
            self.assertTrue(np.all((1.9 < orders) & (orders < 2.1)))
        for x, y in zip(probes, read(DATA/"joint_mixed.csv"), strict=True):
            self.assertEqual(x["sites"], y["sites"])
            self.assertAlmostEqual(x["magnitude"], float(y["magnitude"]), places=9)


if __name__ == "__main__":
    unittest.main()
