"""End-to-end checks of conditional refinement, pairing, and abstention."""
import csv
from fractions import Fraction
from pathlib import Path
import unittest

import numpy as np

from .gap_limit import _points, tables


def rec(g, m=8, z=1, v="cad", s="N", method="mac", blank=1.):
    b = blank*np.eye(2)
    return dict(device="circ_conc", variant=v, scenario=s, method=method,
                mesh=m, level=z, A=g*b, B=b)


def only(rows, **filters):
    x, = [r for r in rows if all(r[k] == v for k, v in filters.items())]
    return x


class TestGapLimit(unittest.TestCase):
    def test_printed_midpoint_radius(self):
        lo = Fraction(1)
        hi = Fraction(float(np.nextafter(1., np.inf)))
        row, = _points({}, {8: ((lo+hi)/2, (hi-lo)/2)}, (8,))
        x, e = Fraction(row["value"]), Fraction(row["rounding"])
        self.assertLessEqual(x-e, lo)
        self.assertGreaterEqual(x+e, hi)

    def test_directions_rank_and_common_support(self):
        rows = [rec(g, v=v) for v, g in zip(("cad", "fab", "new"), (1.625, 1.25, 1.5))]
        rows += [rec(g, v=v, s="S", blank=2.)
                 for v, g in zip(("cad", "fab", "new"), (1.25, 1.125, 1.4375))]
        rows += [rec(1.8, m=18), rec(1.45, m=16, s="S")]
        t = tables(rows)
        self.assertEqual(t, tables(reversed(rows)))
        points = t["limit_mesh"]
        def v(q, name, ref="", state="S"):
            return only(points, quantity=q, variant=name, reference=ref, scenario=state, last=1)["value"]
        self.assertEqual(v("D", "cad"), .375)
        self.assertEqual(v("D", "fab"), .125)
        self.assertEqual(v("delta_D", "cad", "fab"), .25)
        self.assertEqual(v("delta_D", "new", "cad"), -.3125)
        self.assertEqual(v("delta_D", "new", "fab"), -.0625)
        self.assertEqual(v("delta_F", "cad", "fab", "N"), -.125)
        self.assertEqual(v("delta_b", "cad", "fab"), 0.)
        self.assertEqual(only(points, quantity="D", variant="cad")["mesh"], 8)
        self.assertEqual(t["limit_cross"], [])
        for dataset in t.values():
            self.assertTrue(all(list(row) == list(dataset[0]) for row in dataset))

    def test_matrix_tail_and_insufficient_data(self):
        rows = [rec(1.+.5**j, m=m) for j, m in enumerate((8, 10, 16, 20), 1)]
        rows += [rec(1., s="r")]
        t = tables(rows)["limit_tail"]
        kw = dict(quantity="G", scenario="N")
        g = only(t, scope="all", rho=.5, **kw)
        self.assertEqual((g["lo"], g["status"]), (1., "conditional"))
        self.assertEqual(g["matrix_status"], "conditional")
        self.assertLessEqual(g["matrix_lo"], 1.)
        self.assertGreaterEqual(g["matrix_hi"], 1.)
        self.assertLessEqual(g["rho_last_sign"], 17/18)
        self.assertEqual(only(t, scope="all", rho=.25, **kw)["status"], "unresolved")
        self.assertEqual(only(t, scope="last2", rho=.25, **kw)["status"], "conditional")
        g = only(t, scope="all", rho=.5, scenario="r", quantity="G")
        self.assertEqual((g["status"], g["lo"], g["matrix_status"]), ("unresolved", "", "unresolved"))

    def test_overlap_disagreement_and_model_separation(self):
        mac = [rec(g, m=m) for g, m in ((1.25, 12), (1.375, 20))]
        fit = [rec(g, m=m, method="fit") for g, m in ((1.75, 4), (1.625, 6))]
        filt = dict(quantity="G", scope="last2")
        t = tables(mac+fit)["limit_cross"]
        q = only(t, rho=.5, **filt)
        self.assertEqual((q["status"], q["compatibility"], q["lo"], q["hi"]),
                         ("conditional", "overlap", 1.5, 1.5))
        self.assertEqual((q["mac_covers_fit"], q["fit_covers_mac"]), (0, 0))
        q = only(t, rho=.25, **filt)
        self.assertEqual((q["status"], q["compatibility"], q["lo"]), ("unresolved", "disjoint", ""))
        self.assertEqual(tables(mac+[dict(r, level=0) for r in fit])["limit_cross"], [])
        self.assertEqual(tables(mac+fit[:1])["limit_cross"][0]["compatibility"], "unresolved")
        tip = tables([dict(r, scenario="S") for r in mac+fit])["limit_cross"]
        q = only(tip, rho=.5, **filt)
        self.assertEqual((q["common_modes"], q["compatibility"], q["status"]),
                         (0, "different_modes", "unresolved"))

    def test_mixed_terms_and_missing_frontier(self):
        r = [rec(1+(1-.5**i)*(1-.5**j), m=8+i, z=j) for i in (1, 2) for j in (1, 2)]
        q = only(tables(r)["limit_joint"], quantity="G", rho=.5)
        self.assertEqual((q["corners"], q["interaction"], q["hi"]), (4, .0625, 2.))
        self.assertEqual((q["status"], q["full_status"]), ("conditional", "unresolved"))
        self.assertIn("geometry", q["missing"])
        t = tables(r+[rec(1.4, m=12, z=1)])["limit_joint"]
        q = only(t, quantity="G", rho=.5, scope="frontier")
        self.assertEqual((q["status"], q["interaction"], q["corners"]), ("unresolved", "", 3))
        self.assertEqual((q["observed_mesh"], q["observed_level0"], q["observed_level"]), (10, 1, 2))
        self.assertEqual(only(t, quantity="G", rho=.5, scope="lower")["hi"], 2.)
        self.assertEqual(tables([rec(1., z=0)])["limit_joint"], [])

    def test_reject_confounds(self):
        for bad in ([rec(1.), rec(2.)], [rec(1.), rec(1., v="fab", blank=.5)],
                    [rec(1., method="beam")], [rec(1., z=1.5)], [rec(0.)],
                    [dict(rec(1.), key="a"), dict(rec(2., m=12), key="b")]):
            with self.assertRaises(ValueError):
                tables(bad)
        r = rec(1.)
        r["A"] = np.diag([1.125, .875])
        self.assertEqual(only(tables([r])["limit_mesh"], quantity="b")["value"], .125)

    def test_prior_full_device_matrices(self):
        path = Path(__file__).resolve().parent/"data"/"conc3d"/"points.csv"
        records, gains = [], {}
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if (r["device"] != "comp_conc" or r["level"] != "1"
                        or r["scenario"] not in ("nominal", "short160") or int(r["mesh"]) > 16):
                    continue
                m, v = int(r["mesh"]), r["variant"]
                s = "N" if r["scenario"] == "nominal" else "S"
                gains[m,v,s] = float(r["gain"])
                mats = {k: np.array([float(r[k+l]) for l in ("xx", "xy", "yx", "yy")]).reshape(2, 2)
                        for k in "AB"}
                records.append(dict(device=r["device"], method="mac", mesh=m, level=1, scenario=s,
                                    variant=v, key=r["key"], **mats))
        t = tables(records)
        row = only(t["limit_mesh"], quantity="delta_D", last=1)
        self.assertEqual((row["prev_mesh"], row["mesh"]), (12, 16))
        delta = sum(sign*(gains[16,v,"N"]-gains[16,v,"S"]) for v, sign in (("cad", 1), ("fab", -1)))
        self.assertAlmostEqual(row["value"], delta)
        q = only(t["limit_tail"], quantity="delta_D", rho=.5, scope="last2")
        self.assertEqual((q["status"], q["sign"], q["matrix_sign"]),
                         ("conditional", "positive", "undecided"))
        self.assertEqual(only(t["limit_tail"], quantity="delta_D", rho=.5, scope="all")["status"],
                         "unresolved")
