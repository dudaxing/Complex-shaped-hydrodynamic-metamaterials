"""Shallow-checkout checks for the paired 2.5D concentrator study."""
import csv
import json
import unittest
from fractions import Fraction

import numpy as np
from numpy.polynomial.polynomial import polyval

from . import conc_reversal as rev


def data(name):
    with (rev.OUT / f"reversal_{name}.csv").open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


class TestReversal(unittest.TestCase):
    def test_cad_fab_and_decisions(self):
        records = data("panel")
        keys = rev.identities()
        audit = json.loads((rev.DATA / "cad_reconfirm.json").read_bytes())
        for r in records:
            d, tag, m = r["device"], r["variant"], int(r["mesh"])
            self.assertEqual(keys[d, tag][1], r["key"])
            self.assertEqual(int(r["gap_um"])+int(r["height_um"]), 1600)
            self.assertAlmostEqual(abs(float(r["gain"])-rev.GOALS[d]), float(r["F"]))
            self.assertAlmostEqual(float(r["L"]), np.hypot(float(r["E"]), float(r["J"])))
            if m in rev.FINE:
                root = float(r["core_root"])/float(r["background_root"])
                self.assertAlmostEqual(root, float(r["gain"]))
                c = np.array([float(r[k]) for k in ("Cxx", "Cxy", "Cyx", "Cyy")]).reshape(2, 2)
                self.assertAlmostEqual(np.linalg.det(c), root**2)
                self.assertAlmostEqual(np.linalg.norm(c-rev.GOALS[d]*np.eye(2), 2), float(r["J"]))
                if r["scenario"] == "nominal":
                    field = "F" if tag == "cad" else "fab_F"
                    self.assertAlmostEqual(float(r["F"]), audit["devices"][d][f"M{m}"][field])
        ranks = list(rev.ranks(records))
        self.assertEqual(40, len(ranks))
        for q, saved in zip(ranks, data("rank"), strict=True):
            for k, v in q.items():
                if isinstance(v, float):
                    self.assertAlmostEqual(v, float(saved[k]))
                else:
                    self.assertEqual(str(v), saved[k])
            self.assertGreater(q["separation"], 0)
            self.assertLess(q["delta_L"], 0)
            self.assertEqual(q["delta_F"] > 0, q["mesh"] == 60 and q["gap_um"] < 80)
        with self.assertRaises(ValueError):
            list(rev.ranks(records[1:]+[records[-1]]))

    def test_drift_two_partitions(self):
        changes = data("drift")
        self.assertEqual(len(changes), 20)
        for r in changes:
            for i, j in (("core_term", "bg_term"), ("rim_term", "bulk_term")):
                self.assertAlmostEqual(float(r["gain_drift"]), float(r[i])+float(r[j]))
        x0, x1, y0, y1 = .02*np.eye(2)+np.random.default_rng(21).normal(
            scale=.001, size=(4, 8, 8, 2, 2))
        core = np.ones((8, 8), dtype=bool)
        q = rev.drift(x0, x1, y0, y1, core)
        self.assertEqual(q["rim_count"], 28)
        self.assertAlmostEqual(q["gain_drift"], q["rim_term"]+q["bulk_term"])

    def test_finite_gap_closure_and_rationals(self):
        x = .01*np.eye(2)+np.random.default_rng(19).normal(scale=.001, size=(5, 5, 2, 2))
        core = np.indices((5, 5))[0] < 3
        k = x.mean(axis=(0, 1))
        p, q = rev.channel_polynomials(x, core)
        for gap in (0, 80, 160):
            t = Fraction(gap, 1600)**3
            z = gap/800
            B = np.linalg.solve(np.eye(2)-3*float(t)*k, (1-float(t))*np.eye(2))
            y = 2*x@B + z**3/12 * (np.eye(2)-3*k@B)
            np.testing.assert_allclose(y, rev.fixed_lid(x, gap), rtol=1e-12)
            self.assertAlmostEqual(float(polyval(t, p)/polyval(t, q)), np.linalg.det(y[core].mean(axis=0)/2))
        for gap in (-1, 1600):
            with self.assertRaises(ValueError):
                rev.fixed_lid(x, gap)

    def test_equal_error_crossing(self):
        for r in data("crossing"):
            self.assertGreater(min(float(r[k]) for k in r if k.endswith("_lb")), 0)
            if r["mesh"] == "60":
                self.assertEqual(int(r["root_hi_nm"]) - int(r["root_lo_nm"]), 1)
                self.assertEqual(int(r["root_lo_nm"]), 49860 if r["device"] == "circ_conc" else 59003)
            else:
                self.assertFalse(r["root_lo_nm"] or r["root_hi_nm"])
        funcs = {v: rev.channel_polynomials(np.broadcast_to(t*np.eye(2), (3, 3, 2, 2)),
                                             np.ones((3, 3), bool))
                 for v, t in (("background", .01), ("cad", .01504), ("fab", .01497))}
        proof = rev.gap_certificate("circ_conc", 60, funcs)
        self.assertEqual(proof["root_hi_nm"]-proof["root_lo_nm"], 1)
        funcs["fab"] = funcs["cad"]
        with self.assertRaises(ValueError):
            rev.gap_certificate("circ_conc", 60, funcs)

    def test_periodic_stencil_jump(self):
        probes = data("phase")
        for m in rev.FINE:
            a, b = [rev.one(probes, mesh=m, phase=p) for p in (.299999, .300001)]
            self.assertEqual(int(a["blocked_p"])-int(b["blocked_p"]), int(m == 60))
            self.assertEqual(float(b["Kxx"])/float(a["Kxx"]) > 1.01, m == 60)
        test = rev.phase_probe(30, 0.)
        self.assertAlmostEqual(test["Kxx"], float(rev.one(probes, mesh=30, phase=0.)["Kxx"]), places=11)
