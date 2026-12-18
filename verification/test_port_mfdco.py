"""Budget, boundary, reconstruction, rank and out-of-grid checks."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from . import port_maps as maps
from .collect_ports import assess
from .neighbor_fields import DATA, geometry_id, norms
from .port_search import ARMS, BUDGET, SEEDS, label
from .replay_neighbors import recover
from .study_ports import COMPARE, predict


class PortWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = json.loads((DATA/"port_mfdco_results.json").read_text())
        cls.cases = cls.archive["cases"]

    def test_anchor_difference_invariance(self):
        rng = np.random.default_rng(20261218)
        d, z, z6 = rng.normal(size=(3, 7, 100, 2))
        h = rng.normal(size=(100, 2))
        forecasts = predict(d, z, z6, h)
        shifted = predict(d+.2, z+3., z6-6., h)
        for k in COMPARE:
            assert_allclose(forecasts[k][0], h)
            assert_allclose(forecasts[k], shifted[k], atol=2.e-14)

    def test_paired_budgets(self):
        self.assertEqual(self.archive["budget"], list(BUDGET))
        self.assertEqual(self.archive["seeds"], list(SEEDS))
        self.assertEqual(len(self.cases), 12)
        for dev, matched in ARMS:
            search = self.cases[label(dev, matched)]["search"]
            active = maps.free(dev, matched)
            self.assertEqual(search["active"], active)
            self.assertEqual(len(search["runs"]), 6)
            self.assertEqual(sum(r["solves"] for r in search["runs"]), search["unique"])
            for j, run in enumerate(search["runs"]):
                stage, seed = divmod(j, len(SEEDS))
                self.assertEqual((run["stage"], run["seed"]), (stage, seed))
                self.assertEqual(len(run["trace"]), BUDGET[stage])
                self.assertGreater(run["unique"], 0)
                if matched:
                    x = run["start"]
                    assert_allclose(x, maps.project(dev, x))
                    if not stage:
                        free = self.cases[label(dev, False)]["search"]["runs"][j]["start"]
                        assert_allclose(x, maps.project(dev, free))

    def test_distinct_layouts(self):
        keys = set()
        with np.load(DATA/"port_mfdco_layouts.npz") as ar:
            for dev, matched in ARMS:
                n = label(dev, matched)
                rows = self.cases[n]["search"]["rows"]
                self.assertEqual([r["seed"] for r in rows[1:]], list(SEEDS)*2)
                for i, row in enumerate(rows):
                    key = geometry_id(*recover(ar, n, i))
                    self.assertEqual(key, row["key"])
                    self.assertTrue(row["clearance"]["pass_8um"])
                    self.assertGreaterEqual(row["thickness"], 8.-1.e-4)
                    self.assertGreater(row["certificate"]["lower_bound"], maps.GATE)
                    if matched:
                        assert_allclose(row["x"], maps.project(dev, row["x"]))
                    keys.add(key)
        self.assertEqual(len(keys), 84)

    def test_independent_refinement(self):
        refined = json.loads((DATA/"port_mfdco_refinement.json").read_text())
        self.assertEqual(set(refined), set(self.cases))
        with np.load(DATA/"port_mfdco_M30.npz") as ar, np.load(DATA/"port_mfdco_fields.npz") as ref:
            for n, c in self.cases.items():
                choice = c["validation"]["selected"]["port6"]
                self.assertEqual(refined[n]["selected"], choice)
                self.assertEqual(c["search"]["rows"][choice]["key"], refined[n]["key"])
                met = norms(ar[f"{n}_M30_{choice}"], ref[n+"_goal"])
                for k in ("E", "J", "L", "C"):
                    assert_allclose(met[k], refined[n]["M30"][k])

    def test_prediction_and_audit(self):
        with np.load(DATA/"port_mfdco_fields.npz") as ar:
            for n, case in self.cases.items():
                dec, val = case["decision"], case["validation"]
                d, z, z6, h, g = [ar[n+"_"+k] for k in ("D", "Z", "Z6", "H", "goal")]
                for order, suffix in ((4, ""), (6, "6")):
                    for row in dec["diagnostics"+suffix]:
                        self.assertEqual(row["ndof"], 5100*(2*order-1)+2*51**2+2500)
                        self.assertLess(row["rel_res"], 1.e-7)
                        self.assertLess(row["flux_res"], 1.e-7)
                labels = np.array([norms(f, g)["L"] for f in h])
                assert_allclose(labels, [row["L"] for row in val["M20"]])
                for method, pred in predict(d, z, z6, h[0]).items():
                    score = np.array([norms(f, g)["L"] for f in pred])
                    assert_allclose(score, [row["L"] for row in dec["predictions"][method]])
                    j = 1+int(np.argmin(score[1:]))
                    self.assertEqual(dec["proposal"][method], j)
                    ev = assess(pred, h, g, labels, j)
                    ref = case["evaluation"][method]
                    for k in ("pair_accuracy", "regret", "regret_proposal", "accepted"):
                        assert_allclose(ev[k], ref[k], atol=1.e-13)
                    for k, v in ev["mean"].items():
                        assert_allclose(v, ref["mean"][k], atol=1.e-13)
                    for err in ev["errors"]:
                        self.assertLessEqual(err["abs_L"], np.hypot(err["W"], err["C"])+1.e-12)
                    if method in COMPARE:
                        chosen = j if labels[j] <= labels[0] else 0
                        self.assertEqual(val["selected"][method], chosen)
                        fine = norms(ar[f"{n}_M25_{chosen}"], g)
                        for k in ("E", "J", "L", "C"):
                            assert_allclose(fine[k], val["M25"][str(chosen)][k])
                self.assertEqual(set(val["M25"]), set(map(str, val["selected"].values())))


if __name__ == "__main__":
    unittest.main()
