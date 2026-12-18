"""Independent checks on locked geometry, budget, losses and finite-grid validation."""
import csv
import json
import unittest

import numpy as np

from .limit_search import weights
from .limit_work import DATA, blocks_for_arm
from .tangent_export import _resolve


def rows(stem):
    with (DATA/f"tangent_{stem}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def loss(h, goal):
    def largest(b):
        x = (b[..., 0]**2).sum(axis=-1)
        y = (b[..., 1]**2).sum(axis=-1)
        cross = (b[..., 0]*b[..., 1]).sum(axis=-1)
        return .5*(x+y+np.hypot(x-y, 2*cross))
    return np.sqrt(largest(h[..., :-2, :])+largest(h[..., -2:, :]-goal))


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = json.loads((DATA/"tangent_results.json").read_text())["cases"]
        cls.dec = {(r["arm"], r["stage"], r["policy"]): r for r in rows("decisions")}

    def test_same_starts_pilots_and_logical_calls(self):
        self.assertEqual((len(self.cases), len(self.dec)), (12, 180))
        with np.load(DATA/"tangent_layouts.npz") as layouts:
            for name, c in self.cases.items():
                bg, _ = blocks_for_arm(name, c["keys"], layouts)
                first = c["stages"]["plain"]["search"]
                for s, obj in c["stages"].items():
                    info = obj["search"]
                    self.assertEqual(info["generation"]["keys"], first["generation"]["keys"])
                    self.assertEqual([len(q["trace"]) for q in info["runs"]], [56]*3+[40]*3)
                    for q, ref in zip(info["runs"], first["runs"], strict=True):
                        self.assertEqual(q["start"], ref["start"])
                        if not q["stage"]:
                            self.assertEqual(q["trace"], ref["trace"])
                    for p, rec in obj["decisions"].items():
                        key = name, s, p
                        _, i, _ = _resolve(c, *key, "selected")
                        self.assertEqual(i, int(self.dec[key]["selected"]))
                        calls = {(a["mesh"], a["key"]) for a in rec["calls"]}
                        self.assertEqual(len(calls), 22)
                        self.assertEqual({g for g, k in calls if k == bg}, {20, 25, 30})
                        self.assertEqual(len(set(rec["queries"])), 2)
                        lifts = {(a["mesh"], a["key"]) for v in rec["corrections"].values()
                                 for a in v["info"] if a["steps"] == 6}
                        self.assertEqual(lifts, {(g, k) for g in (25, 30) for k in [bg, *rec["queries"]]})
                        counts = [t["count"] for t in rec["pre"]["trace"]]
                        self.assertEqual(counts, list(range(9+len(obj["index"]), 23)))

    def test_losses_holdouts_and_upper_bounds(self):
        with np.load(DATA/"tangent_mac.npz") as mac:
            for name, c in self.cases.items():
                goal = np.array(c["goal"])
                h = np.stack([mac[f"{name}_{m}"] for m in (20, 25, 30)])
                values = loss(np.concatenate((h, (h*weights()[:, None, None, None]).sum(axis=0)[None])), goal)
                r = (values[:3]-values[:3].min(axis=1)[:, None]).max(axis=0)
                expected = {0}
                for s, obj in c["stages"].items():
                    for p, rec in obj["decisions"].items():
                        d = self.dec[name, s, p]
                        j, i = int(d["proposal"]), int(d["selected"])
                        expected.add(j)
                        self.assertIn(i, (0, j))
                        self.assertAlmostEqual(float(d["R"]), r[i], places=10)
                        parts = sum(float(d[t]) for t in ("floor", "pair_floor", "pair_cost"))
                        self.assertAlmostEqual(parts, r[i]-r.min(), places=10)
                        diff = values[:, j]-values[:, 0]
                        margin = diff.min()+diff.max()
                        self.assertLessEqual(float(d["lo"]), margin+1.e-9)
                        self.assertGreaterEqual(float(d["hi"]), margin-1.e-9)
                        if rec["state"]["resolved"]:
                            self.assertEqual(i, j if margin <= 0 else 0)
                        for m in (35, 40):
                            measured = loss(mac[f"{name}_{m}"][c["external"].index(i)], goal)
                            self.assertAlmostEqual(measured, float(d[f"L{m}"]), places=10)
                self.assertEqual(sorted(expected), c["external"])

    def test_audit_and_finite_grid_coverage(self):
        audit = json.loads((DATA/"tangent_audit.json").read_text())
        expected = {c["keys"][i] for c in self.cases.values() for i in c["external"]}
        self.assertEqual(set(audit), expected)
        for row in audit.values():
            for m in ("25", "30"):
                self.assertEqual(row[m]["mask_mismatch"], [0]*3)
                self.assertLess(row[m]["alpha_max"], 1.e-10)
            self.assertGreaterEqual(row["thickness_um"], 8.-1.e-4)
            self.assertTrue(row["1280"]["pass_8um"])
        bounds = rows("bounds")
        self.assertEqual(len(bounds), 2*len(audit))
        for row in bounds:
            for k in ("W", "C"):
                self.assertLessEqual(float(row[k]), float(row["b"+k])+1.e-9)

    def test_controls_use_same_holdouts(self):
        gen = {(r["arm"], r["mesh"], r["model"]): r for r in rows("generation")}
        self.assertEqual(len(gen), 12*4*3)
        for r in rows("components"):
            k = r["arm"], r["mesh"], r["model"].replace("exact_R6", "all_R6")
            if k in gen:
                for metric in ("MAE", "field", "pairs"):
                    self.assertAlmostEqual(float(r[metric]), float(gen[k][metric]), places=10)
        alloc = rows("allocation")
        self.assertEqual(len(alloc), 60*7)
        for row in alloc:
            k = row["arm"], row["stage"], row["allocation"]
            n = len(self.cases[k[0]]["stages"][k[1]]["index"])
            if k[2] != "all":
                self.assertEqual(int(row["unseen"]), 3*n-19)
                if row["model"] == ("flat" if k[2] == "flat" else "secant"):
                    self.assertEqual(row["proposal"], self.dec[k]["proposal"])
                    self.assertAlmostEqual(float(row["pair_cost"]), float(self.dec[k]["pair_floor"]))


if __name__ == "__main__":
    unittest.main()
