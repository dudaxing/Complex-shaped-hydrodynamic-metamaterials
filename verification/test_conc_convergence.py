"""Analytic grid sequences and counterexamples for paired convergence diagnostics."""
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import unittest

from .conc_convergence import TARGET, OBS, richardson, tables


def observations(m, z, x, y, scenario="nominal", d="circ_conc"):
    return [dict(device=d, scenario=scenario, mesh=m, level=z, variant=v, gain=TARGET[d]+e,
                 F=abs(e), E=.1, J=abs(e), L=math.hypot(.1, e), b=0., dP_Pa=12.)
            for v, e in (("cad", x), ("fab", y))]


class TestUnequalOrder(unittest.TestCase):
    def test_power_coefficients_and_nonuniform_refinement(self):
        for mesh in ((8, 10, 12), (10, 12, 16), (17, 23, 89), (9, 18, 36)):
            for p in (.25, 1., 2.35, 4.):
                for sign in (-1, 1):
                    with self.subTest(mesh=mesh, p=p, sign=sign):
                        f = [.37 + sign*75*m**(-p) for m in mesh]
                        r = richardson(mesh, f)
                        self.assertEqual(r["status"], "candidate")
                        self.assertAlmostEqual(p, r["p"], places=8)
                        self.assertAlmostEqual(.37, r["extrapolated"], places=10)
                        self.assertAlmostEqual(.37-f[-1], r["correction"], places=10)

    def test_no_spurious_order(self):
        mesh = (8, 10, 12)
        for v, reason in [([0, 2, 1], "oscillatory"), ([.2, .2, .5], "unresolved"),
                          ([.3, .2, .2], "unresolved"), ([.3, .2, .2+1e-16], "unresolved"),
                          ([0, 1.1, 2.1], "nonpositive_order"),
                          ([math.log(m) for m in mesh], "nonpositive_order")]:
            r = richardson(mesh, v)
            self.assertEqual(r["status"], reason)
            for k in ("p", "extrapolated", "correction"):
                self.assertEqual(r[k], "")
        with self.assertRaises(ValueError):
            richardson((10, 8, 16), (3, 2, 1))
        with self.assertRaises(ValueError):
            richardson(mesh, (1., 2., math.inf))


class TestPairedConvergence(unittest.TestCase):
    def test_archived_2p5d_hold_from_raw_gains(self):
        data = Path(__file__).resolve().parent / "data"
        audit = json.loads((data / "cad_reconfirm.json").read_bytes())["devices"]
        with (data / "conc3d/reversal_panel.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = [dict(q, level=0) for q in csv.DictReader(f)
                    if q["scenario"] == "nominal" and q["mesh"] in ("50", "60")]
        self.assertEqual(len(rows), 8)
        for r in tables(rows)["refinement"]:
            d = r["device"]
            old = audit[d]["M50"]
            new = audit[d]["M60"]
            self.assertAlmostEqual(r["delta_F0"], old["F"]-old["fab_F"])
            self.assertAlmostEqual(r["delta_F"], new["F"]-new["fab_F"])
            self.assertAlmostEqual(r["rank_radius"], (new["F"]-new["fab_F"])/2)
            self.assertEqual((r["rank0"], r["rank"], r["flip_factor"]), ("cad", "fab", "m_G"))
            self.assertEqual(r["drift_within_radius"], 0)

    def test_ranking_switches_and_tolerance(self):
        obs = observations(8, 1, -.125, -.25)
        obs += observations(10, 1, .25, .125)
        obs += observations(12, 1, .125, .25)
        obs += observations(16, 1, .1875, -.1875)
        r, s, t = tables(obs)["refinement"]
        self.assertEqual((r["rank0"], r["rank"], r["rank_flip"], r["flip_factor"]),
                         ("cad", "fab", 1, "m_G"))
        self.assertEqual((s["rank0"], s["rank"], s["rank_flip"], s["flip_factor"]),
                         ("fab", "cad", 1, "d_G"))
        self.assertEqual((t["rank"], t["rank_flip"], t["rank_radius"]), ("tie", 0, 0.))
        self.assertEqual([q["last"] for q in (r, s, t)], [0, 0, 1])
        self.assertEqual(s["drift_gain_cad"], -.125)
        self.assertEqual(s["drift_gain_fab"], .125)
        self.assertEqual(s["drift_delta_F"], -.25)
        self.assertEqual(s["rank_radius"], .0625)
        self.assertEqual(s["drift_within_radius"], 0)
        self.assertEqual(s["paired_drift_within_margin"], 0)
        for q in (r, s, t):
            self.assertAlmostEqual(q["rank_radius"], min(abs(q["d_G"])/2, abs(q["m_G"])))
            self.assertLessEqual(abs(q["drift_delta_F"]), q["sum_gain_drift"])
        # Equality to the radius is excluded, but unilateral drift can still
        # satisfy the sharper sum test.
        a, = tables(observations(8, 1, .125, .1875) +
                    observations(16, 1, .125, .25))["refinement"]
        self.assertEqual((a["drift_within_radius"], a["paired_drift_within_margin"]), (0, 1))

    def test_mixed_increment_and_separate_models(self):
        points = []
        for m, z in ((8, 0), (8, 1), (8, 2), (10, 1), (12, 0), (12, 1), (12, 2), (12, 3)):
            points += observations(m, z, m*z/1000, .04, "raised80", "comp_conc")
        results = tables(points)
        self.assertEqual(results, tables(reversed(points)))
        row = results["refinement"]
        vertical = [r for r in row if r["axis"] == "vertical"]
        self.assertEqual([(r["mesh"], r["level0"], r["level"], r["last"]) for r in vertical],
                         [(8, 1, 2, 1), (12, 1, 2, 0), (12, 2, 3, 1)])
        self.assertEqual(vertical[1]["interaction_mesh"], 8)
        self.assertAlmostEqual(vertical[1]["interaction_gain_cad"], .004)
        self.assertAlmostEqual(vertical[1]["interaction_gain_fab"], 0.)
        self.assertAlmostEqual(vertical[1]["interaction_delta_F"], .004)
        self.assertEqual(vertical[2]["interaction_gain_cad"], "")
        for r in results["convergence"]:
            self.assertEqual(r["status"] == "insufficient", r["level"] != 1)
        for rows in results.values():
            self.assertTrue(all(list(r) == list(rows[0]) for r in rows))

    def test_kink_singletons_and_adjacent_triples(self):
        points = observations(8, 2, .05, .1, "short160")
        for m in (8, 10, 12, 16):
            points += observations(m, 1, 1/m**2 - .009, .1+2/m**2)
        r = tables(points)["convergence"]
        self.assertEqual(len(r), 3*len(OBS))
        for row in r:
            k = row["quantity"]
            if row["scenario"] == "short160":
                self.assertEqual(row["status"], "insufficient")
                self.assertEqual(row["mesh3"], 8)
            elif k in ("F_cad", "delta_F"):
                self.assertEqual(row["status"], "target_kink")
            elif k in ("gain_cad", "gain_fab", "F_fab"):
                self.assertAlmostEqual(row["p"], 2.)
                if row["last"]:
                    self.assertEqual([row["mesh1"], row["mesh2"], row["mesh3"]], [10, 12, 16])
                    self.assertAlmostEqual(row["change_p"], 0.)
                    self.assertAlmostEqual(row["change_extrapolated"], 0.)

    def test_reject_unpaired_or_invalid_input(self):
        obs = observations(8, 1, .12, .23)
        with self.assertRaises(ValueError):
            tables(obs[:1])
        with self.assertRaises(ValueError):
            tables(obs + obs)
        for field, value in [("gain", math.nan), ("level", 1.5), ("F", .4), ("mesh", 0),
                             ("dP_Pa", math.inf), ("device", "comp_rot")]:
            bad = deepcopy(obs)
            bad[0][field] = value
            with self.assertRaises(ValueError):
                tables(bad)
