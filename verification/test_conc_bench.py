"""Offline replay and tamper tests for the independent 3D miniature cases."""
import json
import unittest

import numpy as np

from . import conc_bench as bench


class Miniatures(unittest.TestCase):
    def setUp(self):
        self.bank = json.loads(bench.FILE.read_bytes())

    def test_replay(self):
        stats = bench.check(self.bank)
        self.assertEqual(len(self.bank["rows"]), 30)
        self.assertLess(max(stats.values()), 1.e-9)
        self.assertLess(stats["total"], 1.e-11)
        self.assertLess(stats["enrichment"], 1.e-11)

    def test_independent_differentiation(self):
        x, weights, d = bench.legendre(bench.N)
        for n in (1, 2, 7, 18):
            np.testing.assert_allclose(d @ (x**n), n*x**(n-1), atol=2.e-10, rtol=1.e-10)
        self.assertAlmostEqual(weights @ x**6, 2/7, places=12)

    def test_source_and_coverage(self):
        with self.assertRaises(ValueError):
            bench.check(dict(self.bank, signature="bad"))
        with self.assertRaises(ValueError):
            bench.check(dict(self.bank, rows=self.bank["rows"][:-1]))

    def test_wrong_velocity(self):
        self.bank["rows"][0]["velocity_error"] = .01
        with self.assertRaisesRegex(ValueError, "velocity"):
            bench.check(self.bank)

    def test_wrong_dissipation(self):
        self.bank["rows"][-1]["diss"][0][1] += 1.e-5
        with self.assertRaisesRegex(ValueError, "dissipation"):
            bench.check(self.bank)

    def test_wrong_enrichment(self):
        self.bank["rows"][-1]["delta_energy"][0][0] *= .5
        with self.assertRaisesRegex(ValueError, "enrichment"):
            bench.check(self.bank)

    def test_divergence_and_invalid_records(self):
        with self.assertRaisesRegex(ValueError, "continuity"):
            self.bank["rows"][-1]["continuity"] = 1.e-5
            bench.check(self.bank)
        self.bank["rows"][-1]["upper"] = [[0., 0.], [0., np.nan]]
        with self.assertRaisesRegex(ValueError, "upper"):
            bench.check(self.bank)
