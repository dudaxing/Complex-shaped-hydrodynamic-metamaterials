"""Replay the fixed older two-layout study without any new optimization arrays."""
import csv
import unittest

import numpy as np

from . import gap_holdout as h


class TestHoldout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = h.source()

    def test_no_target_fab_data(self):
        for d in h.DEVICES:
            for state, meshes in h.GRIDS.items():
                for m, target in zip(meshes[:-1], meshes[1:], strict=True):
                    # Remove all current and future 3D fab responses, even for N.
                    kept = {k: v for k, v in self.bank.items() if not (
                        k[1] >= target and k[3] == 1 and k[4] == "fab")}
                    for mode in h.LAYOUT:
                        z = h.predict(kept, d, m, target, state, mode)
                        np.testing.assert_array_equal(z, h.predict(self.bank, d, m, target, state, mode))
            with self.assertRaises(ValueError):
                h.predict(self.bank, d, 16, 16, "S", "secantM")
            with self.assertRaises(ValueError):
                h.predict(self.bank, d, 16, 10, "N", "secant30")

    def test_secant30_transports_coarse_difference(self):
        for d in h.DEVICES:
            for state in h.GRIDS:
                z = h.predict(self.bank, d, 12, 16, state, "secant30")
                expected = (self.bank[d, 16, state, 1, "cad"] + self.bank[d, 12, state, 1, "fab"]
                            - self.bank[d, 12, state, 1, "cad"])
                np.testing.assert_allclose(z, expected, atol=1.e-14, rtol=0.)

    def test_mid_gap_unseen(self):
        kept = {k: v for k, v in self.bank.items() if not (k[2] in ("s", "r") and k[3] == 1)}
        for d in h.DEVICES:
            for v in ("cad", "fab"):
                for s in ("s", "r"):
                    for method in h.MID:
                        trial = h.interpolate(kept, d, v, s, method)
                        np.testing.assert_array_equal(trial, h.interpolate(self.bank, d, v, s, method))
                        if method.startswith("power"):
                            t = 2**(-int(method[-1]))
                            expected = (1-t)*kept[d, 10, "N", 1, v]+t*kept[d, 10, s.upper(), 1, v]
                            np.testing.assert_allclose(trial, expected, atol=1.e-14, rtol=0.)

    def test_saved_tables(self):
        rows = list(h.layout_rows(self.bank))
        used = [r for r in rows if r["nearest"]]
        mid = list(h.midpoint_rows(self.bank))
        projection = list(h.projection_rows(self.bank))
        summary = [*h.summarize("nearest", used, h.LAYOUT), *h.summarize("all", rows, h.LAYOUT),
                   *h.summarize("mid", mid, h.MID)]
        self.assertEqual(len(used), 22*len(h.LAYOUT))
        self.assertEqual(len(rows), 54*len(h.LAYOUT))
        self.assertEqual(len(mid), 8*len(h.MID))
        for table, records in (("layout", rows), ("mid", mid), ("projection", projection), ("summary", summary)):
            with (h.DATA / "gap2" / f"holdout_{table}.csv").open(encoding="utf8") as stream:
                for actual, saved in zip(records, csv.DictReader(stream), strict=True):
                    self.assertEqual(list(actual), list(saved))
                    for k, value in actual.items():
                        if isinstance(value, str):
                            self.assertEqual(value, saved[k])
                        else:
                            self.assertAlmostEqual(float(saved[k]), value, delta=1e-10)
        near = {q["method"]: q for q in summary if q["scope"] == "nearest"}
        self.assertEqual(near["secant30"]["wrong_b"], 7)
        self.assertEqual(near["closure"]["wrong_F"], 2)
        self.assertGreater(near["secantM"]["max_D"], near["scaleM"]["max_D"])
        self.assertLess(near["secantM"]["mae_D"], near["scaleM"]["mae_D"])
