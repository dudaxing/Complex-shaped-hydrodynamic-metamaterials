"""Independent archive checks for the post-lock four-arm diagnosis."""
import csv
import json
from math import comb
import unittest

import numpy as np

from . import tangent_diagnosis as td


def measured_loss(y, goal):
    def op(x):
        return np.linalg.svd(x, compute_uv=False)[..., 0]
    return np.hypot(op(y[..., :-2, :]), op(y[..., -2:, :]-goal))


class Diagnosis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def read(name):
            return json.loads((td.DATA/name).read_text(encoding="utf8"))
        cls.archive = read("limit_results.json")
        cls.statistics = read("limit_statistics.json")["cases"]
        cls.saved = read("tangent_diagnosis.json")["cases"]
        cls.calculated = td.analyze()["cases"]
        with (td.DATA/"tangent_diagnosis.csv").open(encoding="utf8", newline="") as f:
            cls.csv = {(r["arm"], r["stage"]): r for r in csv.DictReader(f)}

    def test_replay(self):
        def same(x, y):
            if isinstance(x, dict):
                self.assertEqual(set(map(str, x)), set(y))
                for key, value in x.items():
                    same(value, y[str(key)])
            elif isinstance(x, (list, tuple)) and x and isinstance(x[0], dict):
                for a, b in zip(x, y, strict=True):
                    same(a, b)
            elif isinstance(x, (int, str)):
                self.assertEqual(x, y)
            elif isinstance(x, list) and x and isinstance(x[0], str):
                self.assertEqual(x, y)
            else:
                np.testing.assert_allclose(x, y, rtol=1.e-10, atol=2.e-12, equal_nan=False)
        same(self.calculated, self.saved)
        self.assertEqual(len(self.csv), 8)

    def test_union_and_gate(self):
        for name, record in self.saved.items():
            case = self.archive["cases"][name]
            truth = np.array([[v["L"] for v in case["metrics"][str(m)]] for m in td.GRIDS])
            np.testing.assert_allclose(truth, record["truth"][:3], atol=1.e-12)
            risk = np.array([max(x[i]-min(x) for x in truth) for i in range(truth.shape[1])])
            np.testing.assert_allclose(risk, record["R"], atol=1.e-12)
            self.assertEqual(record["keys"], case["keys"])
            for s, report in record["stages"].items():
                stat = self.statistics[name]["stages"][s]["methods"]["screen"]
                row = self.csv[name, s]
                ix = report["menu"]
                for key in ("proposal", "selected"):
                    self.assertEqual(int(row[key]), stat[key])
                    self.assertEqual(report["screen"][key], stat[key])
                terms = report["decomposition"]["terms"]
                for key in td.STEPS:
                    self.assertAlmostEqual(terms[key], float(row[key]), places=12)
                self.assertAlmostEqual(sum(terms.values()), stat["excess"], places=12)
                self.assertAlmostEqual(terms["generation"], min(risk[ix])-min(risk), places=12)
                j = stat["proposal"]
                self.assertAlmostEqual(terms["acceptance"], stat["R"]-min(risk[j], risk[0]), places=12)
                self.assertAlmostEqual(report["gate"]["exact"]["margin"],
                                       self.statistics[name]["stages"][s]["pair"]["sign"], places=12)
                self.assertEqual(stat["selected"], report["screen"]["before_second"])
                requests = report["requests"]
                expected = comb(12, len(report["screen"]["history"])-1)
                self.assertEqual(expected, requests["count"])
                self.assertEqual(sum(requests["selections"].values()), expected)
                for key in map(str, ix):
                    marginal = sum(a[key] for a in requests["selected_when_queried"].values())
                    self.assertEqual(marginal, requests["selections"][key]*(len(report["screen"]["history"])-1))
            q = record["change"]
            self.assertAlmostEqual(sum(record["delta"].values()), q["delta_R"], places=12)
            diff = truth[:, q["after"]]-truth[:, q["before"]]
            np.testing.assert_allclose(np.sum(q["components"][:3], axis=1), diff, atol=2.e-13)
            self.assertAlmostEqual(diff[td.GRIDS.index(q["active"])]-q["slack"], q["delta_R"], places=12)

    def test_rescored_winner_outside_early_search(self):
        with (np.load(td.DATA/"limit_mac.npz") as mac, np.load(td.DATA/"limit_ports.npz") as ports,
              np.load(td.DATA/"limit_layouts.npz") as layouts):
            for name, seed, old, new in (("circ_rot_free", 0, 4, 9), ("circ_rot_matched", 1, 2, 5)):
                case = self.archive["cases"][name]
                s = case["stages"]["early"]["search"]
                self.assertNotIn(old, case["stages"]["early"]["index"])
                z = np.stack([ports[f"{name}_{m}"][0] for m in td.GRIDS])
                D = layouts[f"plain_{name}_D"]
                f = mac[name+"_20"][0]+(D[old]-D[0])+(z-z[0])
                full = np.concatenate([f, np.average(f, axis=0, weights=self.archive["weights"])[None]])
                score = max(measured_loss(full, np.array(case["goal"]))-s["generation"]["benchmarks"])
                self.assertAlmostEqual(score, self.saved[name]["generation"]["score"][old], places=12)
                self.assertLess(score, min(x for q in s["runs"][3:] for x in q["trace"] if x is not None))
                for tag, r in self.saved[name]["mixes"].items():
                    self.assertEqual(r["selected"], old if tag[seed] == "P" else new)

    def test_distinct_failure_modes(self):
        f, m, a, b = (self.saved[n]["stages"]["early"] for n in td.ARMS)
        self.assertEqual(f["requests"]["selections"]["9"], 495)
        self.assertEqual(m["decomposition"]["proposal_loss"], 0.)
        self.assertEqual(a["decomposition"]["challengers"], [12, 9, 9, 9, 8])
        self.assertEqual(a["requests"]["selections"]["12"], 128)
        self.assertEqual(a["requests"]["selected_when_queried"]["30_12"]["12"], 128)
        self.assertEqual((a["exact_menu_gate"], a["gate"]["exact"]["selected"]), (0, 8))
        for label, sign in (("post", -1), ("anchor_only", 1), ("interaction_only", -1), ("exact", 1)):
            self.assertGreater(sign*b["gate"][label]["margin"], 0.)

    def test_general_core_identity(self):
        rng = np.random.default_rng(621)
        x = rng.normal(size=(20, 8, 2))
        for target in (np.eye(2)*np.exp(-1.), np.array([[.5, -np.sqrt(.75)], [np.sqrt(.75), .5]])):
            terms = td.polar(x, target)
            total = sum(terms[k] for k in ("gain2", "angle2", "anisotropy2"))+terms["E"]**2
            np.testing.assert_allclose(total, measured_loss(x, target)**2, atol=1.e-12)


if __name__ == "__main__":
    unittest.main()
