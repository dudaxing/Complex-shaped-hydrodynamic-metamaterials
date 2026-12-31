"""Offline tests only. Stand-in candidate fields exercise the interface, not the physics."""
import unittest
from unittest.mock import patch

import numpy as np
from . import gap_gate as gate


class TestGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(gate.STORE, allow_pickle=False) as src:
            cls.controls = {name: src[name] for name in src.files}
        cls.history = gate.tables({})

    def fake(self, d, m, tag="trial"):
        # A deliberately synthetic, slightly rescaled field for the loader tests.
        return tag, ("a" if d == "circ_conc" else "b")*64, self.controls[f"{d}_cad_M{m}"]*.999

    def test_archive(self):
        self.assertEqual(len(self.controls), 11)
        self.assertEqual(len(self.history["gate_points"]), 40)
        self.assertEqual(len(self.history["gate_pairs"]), 20)
        for q in self.history["gate_summary"]:
            self.assertTrue(q["M50_nominal_pass"])
            self.assertFalse(q["M60_nominal_pass"])
            self.assertFalse(q["pass_both"])
            f = .0012096723866748 if q["device"] == "circ_conc" else .00260103457902838
            self.assertAlmostEqual(q["M60_delta_F"], f, delta=1e-14)
            self.assertAlmostEqual(q["M60_common_shift_tie"], -.5*f, delta=1e-14)
            self.assertAlmostEqual(q["M60_single_shift_tie"], -f, delta=1e-14)
        for r in self.history["gate_pairs"]:
            self.assertEqual(r["nominal_pass"] == "", bool(r["gap_um"]))
            self.assertEqual(r["delta_F"] > 0, r["mesh"] == 60 and r["gap_um"] <= 40)

    def test_contrasts(self):
        fields = {(d, m): self.fake(d, m) for d in gate.DEVICES for m in gate.rev.FINE}
        with patch.object(gate.rev, "blob", side_effect=AssertionError("offline only")):
            tab = gate.tables(fields)
        self.assertEqual(len(tab["gate_points"]), 60)
        self.assertEqual(len(tab["gate_pairs"]), 60)
        self.assertEqual(len(tab["gate_summary"]), 4)
        pts = {(x["device"], x["mesh"], x["gap_um"], x["variant"]): x for x in tab["gate_points"]}
        for r in tab["gate_pairs"]:
            k = r["device"], r["mesh"], r["gap_um"]
            a, b = [pts[k+(r[v],)]["signed"] for v in ("variant", "reference")]
            common, single = r["common_shift_tie"], r["single_shift_tie"]
            self.assertAlmostEqual(abs(a+common), abs(b+common), delta=1e-14)
            self.assertAlmostEqual(abs(a+single), abs(b), delta=1e-14)
            self.assertAlmostEqual(r["radius_tie"], min(abs(a+b), abs(a-b))/2, delta=1e-14)
            self.assertEqual(r["nominal_pass"] == "", k[-1] != 0 or r["reference"] != "fab")
            self.assertLess(r["binary_delta_F_hi"]-r["binary_delta_F_lo"], 1e-13)

    def test_partial_and_inconsistent(self):
        d = "circ_conc"
        half = {(d, 50): self.fake(d, 50)}
        q, = [r for r in gate.tables(half)["gate_summary"] if r["variant"] == "new"]
        self.assertFalse(q["complete"])
        self.assertEqual(q["pass_both"], "")
        for bad in ({**half, (d, 60): self.fake(d, 60, tag="other")},
                    {(d, 40): self.fake(d, 50)}, {(d, 50): ("t", "a"*64, np.zeros((50, 50)))},
                    {(d, 50): ("t", gate.KEYS[d, "fab"], self.fake(d, 50)[-1])}):
            with self.assertRaises(ValueError):
                gate.tables(bad)

    def test_tamper_rejected(self):
        bad = self.controls["bg_M60"].copy()
        bad[0, 0, 0, 1] += 1e-10
        for item in (dict(bg_M60=bad), dict(ledger="[]"),
                     dict(comp_conc_cad_M60=self.controls["comp_conc_cad_M50"])):
            with self.assertRaises(ValueError):
                gate._sources({**self.controls, **item})
