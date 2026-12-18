"""Independent checks of the compensated fields, stopping decisions and post-check."""
import csv
import json
import unittest
import numpy as np

from .collect_guard import verify
from .grid_policy import losses
from .limit_certificates import verify as audit
from .limit_export import design
from .limit_policy import pair_interval
from .limit_search import extend
from .limit_statistics import mag
from .neighbor_fields import DATA


def data(tag):
    return json.loads((DATA/f"limit_{tag}.json").read_text(encoding="utf8"))


def rows(name):
    with (DATA/f"limit_{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class Verification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = data("results")
        cls.guarded = data("guard")
        with np.load(DATA/"limit_mac.npz") as z:
            cls.mac = dict(z)

    def test_full_residual_audit(self):
        with np.load(DATA/"limit_certificates.npz") as z:
            pairs, fields = audit(self.report, data("certificates"), self.mac, z)
        self.assertEqual((len(pairs), len(fields)), (24, 72))
        self.assertTrue(all(q["aligned"] and q["covered"] for q in fields))
        self.assertTrue(all(q["sign_cover"] and (not q["resolved"] or q["correct"]) for q in pairs))
        for saved, a in zip(rows("pair_checks"), pairs, strict=True):
            for k in ("lower", "upper", "margin", "selected", "correct", "resolved"):
                self.assertAlmostEqual(float(saved[k]), a[k], places=10)

    def test_guard(self):
        with np.load(DATA/"limit_guard.npz") as z:
            fields, pairs = verify(self.report, self.guarded, self.mac, z)
        self.assertTrue(all(x["covered"] and x["clipped"] == 0 for x in fields))
        self.assertEqual(len(pairs), 24)
        self.assertTrue(all(q["all_intervals_cover"] for q in pairs))
        self.assertTrue(all(q["correct"] for q in pairs if q["resolved"]))
        for saved, a in zip(rows("guard_decisions"), pairs, strict=True):
            for k in ("lo", "hi", "margin", "R", "mean", "selected", "L35", "resolved"):
                self.assertAlmostEqual(float(saved[k]), a[k], places=10)

    def test_extension(self):
        extension = data("extension")
        unresolved = {k for k, v in self.guarded.items() if not v["history"][-1]["resolved"]}
        self.assertEqual(set(extension), unresolved)
        with np.load(DATA/"limit_extension.npz") as z:
            for root, item in extension.items():
                s, name = root.split("_", 1)
                record = self.report["cases"][name]
                index = record["stages"][s]["index"]
                j = item["proposal"]
                self.assertEqual(j, self.guarded[root]["proposal"])
                h = np.stack([self.mac[f"{name}_{m}"][[0, index[j]]] for m in (20, 25, 30)])
                goal = np.array(record["goal"])
                gap = np.diff(losses(extend(h), goal), axis=1).ravel()
                margin = gap.max()+gap.min()
                for entry in item["history"]:
                    y, rad = h.copy(), np.zeros((3, 2))
                    for g, (level, m) in enumerate(zip(entry["levels"], [25, 30], strict=True), 1):
                        for a, i in enumerate((0, j)):
                            k = f"{level}_{m}_{i}"
                            y[g, a] = z[root+"_"+k]
                            rad[g, a] = np.linalg.norm(item["logs"][k]["bounds"])
                    self.assertTrue(np.all(mag(y-h) <= rad+1.e-11))
                    test = pair_interval(y, rad, goal)
                    np.testing.assert_allclose(test["limits"], entry["limits"], atol=1.e-11)
                    self.assertTrue(test["limits"][0] <= margin <= test["limits"][1])
                self.assertTrue(test["resolved"])
                self.assertEqual(item["selected"], j if margin <= 0 else 0)

    def test_export_and_background(self):
        layout, metrics = design("comp_cloak_free", "early", "guard")
        self.assertEqual(layout["unit_params"].shape, (50, 50, 9))
        self.assertEqual({r["mesh"] for r in metrics}, {20, 25, 30, 35})
        self.assertEqual(self.report["backgrounds"]["25"]["ties"], [140000, 70000, 70000])
        self.assertEqual(len(rows("panel")), 456)
        self.assertEqual(len(rows("decisions")), 576)
        self.assertEqual(len(rows("work")), 144)
        self.assertEqual(len(rows("generation")), 96)
        self.assertEqual(len(rows("anchors")), 432)
        self.assertEqual(data("projection")["closest"], 33)

    def test_continuum_budget_at_the_worst_corner(self):
        for record in rows("continuum_margin"):
            panel = [p for p in rows("panel") if p["arm"] == record["arm"] and p["mesh"] == "20"]
            r = np.array([float(p["R"]) for p in panel])
            p = np.array([float(q["proxy"]) for q in panel])
            i = int(record["optimal"])
            self.assertEqual(i, r.argmin())
            self.assertTrue(np.all(p-p.min() <= r+1.e-12))
            # Raise this winner and lower all its competitors at once.
            e = .99*float(record["radius"])
            p -= e
            p[i] += 2*e
            risk = np.maximum(r, p-p.min())
            self.assertLess(risk[i], np.delete(risk, i).min())


if __name__ == "__main__":
    unittest.main()
