"""Recompute the paired study, including the legacy controls, without solver caches."""
import json
from collections import Counter
import unittest

import numpy as np

from . import fab_panel as panel
from .fab_compare import changes, evidence, stages
from .fab_generate import ORDER, VARIANTS, load
from .fab_search import adjacency, feasible_paths
from .neighbor_fields import DATA, geometry_id
from .tol_flow import GEOMETRY


def records(name):
    return panel.read(DATA/f"fab_{name}.csv")


class TestStudy(unittest.TestCase):
    def test_joint_conflict_and_stable_ties(self):
        class Gate:
            def safe(self, a, b, dx, dy):
                return {a, b} != {1, 2}

        safe = adjacency(Gate(), list(range(5)), n=2)
        moves = np.array([[0, 1], [3, 2], [0, 3], [3, 4]])
        empty = np.zeros(4, dtype=int)
        self.assertTrue(safe(empty, 3, 2))
        path = feasible_paths(empty, moves, np.zeros((2, 7)), np.zeros((2, 4, 7)),
                              safe, radii=(1, 2))
        np.testing.assert_array_equal(path[0][0], [1, 0, 0, 0])
        np.testing.assert_array_equal(path[1][0], [1, 0, 0, 4])
        self.assertEqual(path[1][2], 1)
        with self.assertRaisesRegex(ValueError, "Exhausted"):
            feasible_paths(empty, moves, np.zeros((2, 7)), np.zeros((2, 4, 7)),
                           safe, radii=(3,))

    def test_all_profiles(self):
        menu = load(DATA/"fab_candidates.npz")
        project = {(d, v): menu[d, v+"_s0r0"] for d in ORDER for v in VARIANTS}
        for group, layouts in (("project", project), ("candidates", menu),
                               ("winner", load(DATA/"fab_winners.npz"))):
            rows = records(group+"_qa")
            keys = {k: geometry_id(*pair) for k, pair in layouts.items()}
            expected = {(*k, g) for k in keys for g in (*GEOMETRY, *panel.SPATIAL)}
            self.assertEqual(len(rows), len(expected))
            for q in rows:
                k = q["device"], q["variant"]
                expected.remove((*k, q["geometry"]))
                self.assertEqual(keys[k], q["layout_sha256"])
                self.assertEqual((q["qa_ok"], q["strict_ok"]), ("1", "1"))
                self.assertGreaterEqual(min(float(q[t]) for t in ("h_min_um", "g_min_um")), 80.)
        kernels = records("kernel")
        self.assertEqual(sum(int(q["count"]) for q in kernels), 13659)
        for q in kernels:
            self.assertGreater(float(q["min_kernel_um"]), 0.)
            self.assertGreater(float(q["trace_margin_um"]), 0.)
            self.assertLessEqual(float(q["max_radius_um"]), 1000.)
            self.assertGreaterEqual(float(q["min_feature_um"]), 80.2)

    def verify_table(self, derived, archived):
        self.assertEqual(len(derived), len(archived))
        for a, b in zip(derived, archived, strict=True):
            for k, v in a.items():
                if isinstance(v, str):
                    self.assertEqual(v, b[k], k)
                else:
                    self.assertAlmostEqual(v, float(b[k]), places=11, msg=k)

    def test_whole_panel(self):
        rows = records("panel")
        self.assertEqual(len(rows), 2544)
        self.verify_table(list(panel.old_panel(ORDER)), [q for q in rows if q["variant"] != "robust"])
        self.assertEqual(Counter(q["method"] for q in rows),
                         {"MAC": 240, "gap_from_MAC": 192, "prediction": 2112})
        keys = {q["device"]: q["winner_key"] for q in records("cost")}
        for q in rows:
            self.assertEqual(panel.kind(q["scenario"]), q["method"])
            if q["variant"] == "robust":
                self.assertEqual(q["key"], keys[q["device"]])
            for k in ("mesh", "strict", "qa"):
                q[k] = int(q[k])
            for k in ("width_um", "clearance_um", *panel.MODEL_DATA, "estimate_L"):
                q[k] = float(q[k])
            self.assertAlmostEqual(q["L"], np.hypot(q["E"], q["J"]), places=11)
            self.assertGreater(q["dP_Pa"], 0.)
            if q["scenario"] not in panel.DIRECT[1:]:
                self.assertAlmostEqual(q["estimate_L"], q["L"], places=12)
        summary = panel.summarize(rows, ORDER)
        panel.compare_old(summary)
        self.verify_table(summary, records("summary"))
        self.verify_table(rows, records("panel"))
        replay = records("replay")
        self.assertEqual(len(replay), 528)
        self.assertEqual({(q["device"], int(q["mesh"]), q["source"]) for q in replay},
                         {(d, m, s) for d in ORDER for m in (30, 40) for s in (*panel.UNIFORM, *panel.SPATIAL)})
        for q in replay:
            self.assertEqual(q["key"], keys[q["device"]])
            self.assertLess(float(q["residual"]), 1.e-7)

    def test_decisions_timing_and_provenance(self):
        a, b, c = changes(DATA)
        self.assertEqual((len(a), len(b), len(c)), (6, 36, 48))
        for q in a:
            self.assertLessEqual(q["train_pct"], 0.)
            self.assertEqual(q["new_pass"], 53)
        for name, table in zip(("comparison", "policies", "timing"), (a, b, c), strict=True):
            self.verify_table(table, records(name))
        parts, groups = stages(DATA)
        self.assertEqual((len(parts), len(groups)), (18, 240))
        self.verify_table(parts, records("stages"))
        self.verify_table(groups, records("groups"))
        saved = json.loads((DATA/"fab_evidence.json").read_text(encoding="utf8"))
        self.assertEqual(saved, json.loads(json.dumps(evidence(DATA))))


if __name__ == "__main__":
    unittest.main()
