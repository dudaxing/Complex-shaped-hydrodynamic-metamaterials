"""Numerical regression from complete, archived two-load fields. No PARDISO required."""
import unittest

import numpy as np

from . import conc_study as study
from .conc_batch import extended, archived, independent_blank, label
from .conc_ledger import admit


class ModelTests(unittest.TestCase):
    def test_tensors(self):
        # Non-diagonal, spatially varying mobility. Compare the original expression.
        u = np.tile(np.array([[.01, .002], [.002, .007]]), (5, 5, 1, 1))
        u[:3, :, 1, 0] += .001
        u[3:, :, 1, 0] -= .0015
        for d, g in [(1600, 0), (1600, 160), (1760, 160), (1680, 80)]:
            t, b = d/800, g/800
            a, q, k, eye = (b/t)**3, 12/t**2, u.mean((0, 1)), np.eye(2)
            P = np.linalg.solve(eye-a*q*k, (1-a)*eye)
            expected = t*(u@P)+b**3/12*(eye-q*k@P)
            np.testing.assert_allclose(study.closure(u, t, b), expected, atol=5e-16, rtol=1e-13)
        with self.assertRaises(ValueError):
            study.closure(u, 2, 2)

    def test_protocol(self):
        jobs = list(extended())
        self.assertEqual(len(set(jobs)), 160)
        self.assertEqual(sum(bool(j[-1]) for j in jobs), 105)
        self.assertEqual(sum(not archived(j) or independent_blank(j) for j in jobs), 117)
        self.assertFalse(any(archived(j) for j in jobs if j[1] == "cad"))
        self.assertTrue(all(j[3] == 1600 or j[3]-j[4] == 1600 for j in jobs if j[-1]))
        self.assertNotEqual(study.scenario(1600, 80), study.scenario(1680, 80))
        with self.assertRaises(ValueError):
            study.scenario(1680, 160)
        study.verify_sources()

    def test_fingerprints(self):
        import json
        from .conc_evidence import FILE, evidence
        self.assertEqual(json.loads(FILE.read_bytes()), evidence())


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = list(extended())
        cls.ledger = study.read_csv("ledger")
        with np.load(study.DEST/"fields.npz", allow_pickle=False) as f:
            cls.bank = dict(f)
        cls.derived = study.derive(cls.bank, cls.jobs, cls.ledger)

    def test_identity_and_arrays(self):
        study.check_bank(self.bank, self.jobs, self.ledger)
        repeats = study.read_csv("repeats")
        study.check_publication(self.jobs, self.ledger, repeats)
        extra = [dict(q, origin="fresh") for q in self.ledger]
        with self.assertRaises(ValueError):
            study.check_publication(self.jobs, extra, repeats)
        with self.assertRaises(ValueError):
            study.check_publication(self.jobs, self.ledger, repeats+repeats)
        with self.assertRaises(ValueError):
            study.check_publication(self.jobs, self.ledger,
                                    [dict(q, fresh_sha256="") for q in repeats])
        self.assertEqual(len(self.bank), 265)
        self.assertEqual(sum(row["origin"] == "fresh" for row in self.ledger), 117)
        j = self.jobs[0]
        r = self.ledger[0]
        u = self.bank[label(*j)]
        with self.assertRaises(ValueError):
            admit(j, dict(r, key=study.KEYS[j[0], "fab"]), u)
        with self.assertRaises(ValueError):
            admit(j, r, u.swapaxes(0, 1))

    def test_archived_tables(self):
        for name, rows in self.derived.items():
            with self.subTest(table=name):
                study.compare(study.read_csv(name), rows, name)
        self.assertEqual(len(self.derived["points"]), 148)
        self.assertEqual(len(self.derived["pairs"]), 74)
        self.assertEqual(len(self.derived["effects"]), 84)
        self.assertEqual(len(self.derived["transfer_test"]), 22)

    def test_same_layout_high_grid_overlap(self):
        old = {(q["device"], q["variant"]): q for q in study.read_csv("reversal_panel")
               if q["mesh"] == "30" and q["scenario"] == "nominal"}
        current = [q for q in self.derived["points"]
                   if q["mesh"] == 30 and q["level"] == 0 and q["scenario"] == "nominal"]
        self.assertEqual(len(current), 4)
        for q in current:
            prior = old[q["device"], q["variant"]]
            self.assertEqual(prior["key"], q["key"])
            for name in ("gain", "E", "J", "L", "dP_Pa"):
                self.assertAlmostEqual(q[name], float(prior[name]), delta=2.e-8)

    def test_nested_energy_and_pressure(self):
        for q in self.derived["mobility_checks"]:
            if q["check"] == "vertical" or q["scenario"].startswith("short"):
                self.assertGreaterEqual(q["eig_lo"], -1.e-10)
        for q in self.derived["points"]:
            self.assertAlmostEqual(q["core_root"]/q["background_root"], q["gain"], places=12)
            self.assertAlmostEqual(q["dP_Pa"]*q["Kxx"]*(800.e-6)**3, .00372*1.624e-6/60, places=19)
        by_key = {q["label"]: q for q in self.ledger}
        for j in self.jobs:
            if independent_blank(j):
                self.assertEqual(by_key[label(*j)]["origin"], "fresh")
        repeats = study.read_csv("repeats")
        self.assertEqual({q["label"] for q in repeats},
                         {label(*j) for j in self.jobs if independent_blank(j)})
        for q in repeats:
            self.assertLess(float(q["field_relative"]), 1e-8)

    def test_model_decomposition(self):
        for r in self.derived["effects"]:
            self.assertAlmostEqual(r["log_gain"], r["log_core"]-r["log_bg"], places=12)
            if r["scenario"].startswith("raised"):
                self.assertEqual(r["anchor_gain"], "")
            else:
                self.assertAlmostEqual(r["anchor_residual"]+r["base_effect"], r["gain_bias"], places=12)
        for r in self.derived["paths"]:
            self.assertAlmostEqual(r["gain_plate"]+r["gain_short"], r["gain_raised"], places=12)
        for r in self.derived["transfer_test"]:
            self.assertLess(r["coarse"], r["fine"])
            if r["rank_slack"] > 0:
                self.assertEqual(r["rank_agreement"], 1)

    def test_transfer_and_gap_protection(self):
        rows = self.derived["decision"]
        self.assertEqual(len(rows), 22)
        for r in rows:
            if r["level"]:
                self.assertLessEqual(r["protect_min"], 0.)
                self.assertGreaterEqual(r["protect_max"], 0.)
                self.assertEqual(r["uniform_feasible"], int(r["min_differential"] == 0.))
                self.assertAlmostEqual(r["min_differential"],
                                       .0012096724 if r["device"] == "circ_conc" else .0026010346,
                                       delta=1.e-9)

    def test_gain_and_flux_budgets(self):
        lookup = {(r["device"], r["variant"], r["mesh"], r["level"], r["scenario"]): r["gain"]
                  for r in self.derived["points"]}
        attr = self.derived["attribution"]
        self.assertEqual(sum(q["source"] == "model" for q in attr), 84)
        for q in attr:
            def gain(suffix):
                return lookup[q["device"], q["variant"], q["mesh"+suffix],
                              q["level"+suffix], q["scenario"+suffix]]
            diff = gain("")-gain("0")
            self.assertAlmostEqual(diff, q["core_term"]+q["bg_term"], places=12)
            self.assertAlmostEqual(diff, q["rim_term"]+q["bulk_term"], places=12)
        self.assertEqual(len(self.derived["layers"]), 120)
        for r in self.derived["layers"]:
            self.assertAlmostEqual(r["K1"]/r["K0"]-1,
                                   r["lower_change"]+r["tip_term"]+r["channel_term"], places=13)
            self.assertTrue(0 < r["upper_share"] < 1)
            self.assertTrue(0 < r["tip_in_upper"] < 1)

    def test_absolute_gap_result_and_sensitivity(self):
        rows = [q for q in self.derived["gap_margins"] if q["level"]]
        self.assertEqual(len(rows), 24)
        for r in rows:
            self.assertEqual(r["below_target"], 1)
            self.assertGreater(r["drop_cad"], r["drop_fab"])
            self.assertGreater(r["margin_gap"], 0.)
            self.assertLess(r["margin_gap"], r["margin_nominal"])
            self.assertAlmostEqual(r["fraction_spent"],
                                   1-r["margin_gap"]/r["margin_nominal"], places=12)


if __name__ == "__main__":
    unittest.main()
