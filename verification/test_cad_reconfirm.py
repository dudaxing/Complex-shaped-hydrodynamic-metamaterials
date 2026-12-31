"""Checks on the compact research-screen record, also usable in shallow checkouts."""
import hashlib
import json
import math
import unittest

from .cad_reconfirm import ARCHIVE, DATA, function


class TestReconfirmation(unittest.TestCase):
    def setUp(self):
        self.record = json.loads((DATA / "cad_reconfirm.json").read_bytes())

    def test_specimen_binding_and_scope(self):
        archive = json.loads((DATA / "robust_40mm_metrics.json").read_bytes())
        self.assertEqual(ARCHIVE, self.record["archive_commit"])
        self.assertEqual(ARCHIVE, archive["archive_commit"])
        devices = self.record["devices"]
        self.assertEqual(devices.keys(), archive["devices"].keys())
        for name, row in devices.items():
            source = archive["devices"][name]
            for field in ("key", "source_variant"):
                self.assertEqual(source[field], row[field])
            raw = json.dumps(source, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), row["entry_sha256"])
            fine = all(row[m]["F"] <= row[m]["fab_F"] for m in ("M50", "M60"))
            self.assertIs(fine, row["strict_pass"])
            self.assertEqual("screen_pass" if fine else "hold", row["status"])
        self.assertEqual({n for n, d in devices.items() if d["status"] == "hold"},
                         {"comp_rot", "comp_conc", "circ_conc"})

    def test_held_out_observations(self):
        study = self.record["evidence"]
        self.assertEqual({"circ_conc": 0, "comp_conc": 0}, study["concentrator_3d_ledger_matches"])
        for name in ("comp_rot", "comp_conc", "circ_conc"):
            self.assertEqual({"passed": 0, "n": 21}, study["adaptive_joint"][name])
        rotor = study["comp_rot"]
        self.assertEqual(self.record["devices"]["comp_rot"]["key"], rotor["keys"]["guard"])
        self.assertNotEqual(rotor["keys"]["guard"], rotor["keys"]["coupled0"])
        gates = rotor["nominal_pass"]
        self.assertEqual({m for m, p in gates.items() if p["guard"]}, {"M30", "M40"})
        self.assertEqual({m for m, p in gates.items() if p["coupled0"]},
                         {"M30", "M40", "M50", "M60", "M80"})
        self.assertEqual(sum(m.startswith("P") for m in gates), 8)

    def test_function_is_reconstructed(self):
        self.assertEqual(function("comp_rot", dict(angle_deg=382.5, F=0)), 0)
        self.assertEqual(function("circ_conc", dict(gain=1.49, F=.01)), .01)
        self.assertEqual(function("comp_conc", dict(gain=math.exp(.5), F=0)), 0)
        with self.assertRaises(ValueError):
            function("comp_rot", dict(angle_deg=22.6, F=0))
        with self.assertRaises(ValueError):
            function("comp_conc", dict(gain=1.5, F=0))
