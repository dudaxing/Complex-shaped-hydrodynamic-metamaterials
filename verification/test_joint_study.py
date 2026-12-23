"""Offline checks of hydraulic comparisons, candidate QA, ledgers and fingerprints."""
import json
import unittest
import numpy as np

from .fab_generate import ORDER, load
from .fab_panel import DATA, read, STRESS, MESHES, kind
from .joint_analysis import analyze, bydev, evidence, extended
from .joint_panel import report
from .joint_secondary import pick_secondary
from .joint_pipeline import plan
from .neighbor_fields import geometry_id
from .tol_flow import GEOMETRY
from .tol_extra import SPATIAL


def records(name):
    return read(DATA/f"joint_{name}.csv")


class JointStudy(unittest.TestCase):
    def match(self, expected, saved):
        self.assertEqual(len(expected), len(saved))
        for x, y in zip(expected, saved, strict=True):
            self.assertEqual(set(x), set(y))
            for k, a in x.items():
                if isinstance(a, str):
                    self.assertEqual(a, y[k], k)
                else:
                    self.assertAlmostEqual(float(a), float(y[k]), places=10, msg=k)

    def test_multiscenario_reconstruction(self):
        direct = records("direct")
        for prefix in ("", "secondary_"):
            original = records(prefix+"panel")
            rows, summary, families = report(original, direct, ORDER)
            self.assertEqual(len(rows), 636)
            if prefix:
                summary = [r for r in summary if r["variant"] == "joint"]
                for r in rows+summary:
                    r["variant"] = "secondary"
            else:
                self.match(families, records("groups"))
            self.match(summary, records(prefix+"summary"))
            self.match(rows, original)
            for q in rows:
                self.assertEqual(q["method"], kind(q["scenario"]))
                self.assertAlmostEqual(q["L"], np.hypot(q["E"], q["J"]), places=11)
                self.assertGreater(q["dP_Pa"], 0.)
                self.assertEqual(q["strict"], 1)
        prior = {q["device"]: q for q in read(DATA/"fab_summary.csv") if q["variant"] == "robust"}
        for q in records("summary"):
            if q["variant"] == "robust":
                old = prior[q["device"]]
                for a, b in (("W", "full_L"), ("nine", "checked_L"), ("holdout", "unseen_L")):
                    self.assertAlmostEqual(float(q[a]), float(old[b]), places=12)

    def test_geometry_rechecks_and_archived_layouts(self):
        layouts = load(DATA/"joint_candidates.npz")
        index = {k: geometry_id(*pair) for k, pair in layouts.items()}
        checks = records("candidates_qa")
        cases = {(*k, g) for k in index for g in (*GEOMETRY, *SPATIAL)}
        self.assertEqual(len(checks), 8100)
        positions = {}
        for q in checks:
            k = q["device"], q["variant"]
            cases.remove((*k, q["geometry"]))
            self.assertEqual(index[k], q["layout_sha256"])
            self.assertEqual(q["strict_ok"], "1")
            self.assertGreaterEqual(min(float(q[t]) for t in ("h_min_um", "g_min_um")), 80.)
            positions[q["layout_sha256"], q["geometry"]] = q
        self.assertFalse(cases)
        self.assertEqual(len(records("winner_qa")), 180)
        for r in records("winner_qa"):
            check = positions[r["layout_sha256"], r["geometry"]]
            for field in ("h_min_um", "g_min_um", "wall_min_um"):
                self.assertAlmostEqual(float(r[field]), float(check[field]), places=8)
        for name, prefix in (("winners", ""), ("secondary", "secondary_")):
            chosen = load(DATA/f"joint_{name}.npz")
            for r in records(prefix+"panel"):
                self.assertEqual(geometry_id(*chosen[r["device"], "robust"]), r["key"])
                check = positions[r["key"], r["geometry"]]
                self.assertAlmostEqual(float(r["width_um"]), float(check["h_min_um"]), places=8)
                self.assertAlmostEqual(float(r["clearance_um"]), float(check["g_min_um"]), places=8)

    def test_two_arm_selection(self):
        data, pairs = analyze(DATA)
        for name, table in data.items():
            self.match(table, records(name))
        saved = load(DATA/"joint_shortlist.npz")
        self.assertEqual(set(pairs), set(saved))
        for k in pairs:
            self.assertEqual(geometry_id(*pairs[k]), geometry_id(*saved[k]))
        arms, paths = extended(DATA)
        self.match(arms, records("extended"))
        self.match(paths, records("evaluation_path"))
        for d in ORDER:
            base, main, alt = bydev(arms, d)
            self.assertEqual(main["feasible"], 1)
            self.assertLessEqual(float(main["train"]), float(base["train"])+1.e-11)
            self.assertNotEqual(alt["key"], main["key"])
            tag, level = pick_secondary(d, bydev(records("front"), d), bydev(records("direct"), d))
            self.assertEqual((tag, level), (alt["tag"], int(alt["level"])))
            direct = bydev(records("secondary_mac"), d)
            self.assertEqual(len(direct), 4)
            self.assertTrue(all(q["key"] == alt["key"] for q in direct))
            for q in direct:
                for col in ("residual_x", "residual_y"):
                    self.assertLess(float(q[col]), 1.e-7)

    def test_channel_accounting_and_inputs(self):
        for prefix in ("", "secondary_"):
            jobs = records(prefix+"replay")
            self.assertEqual(len(jobs), 528)
            keys = {(q["device"], q["mesh"], q["source"]) for q in jobs}
            self.assertEqual(len(keys), len(jobs))
            from .tol_response import SCENARIOS
            self.assertEqual(keys, {(d, str(m), SCENARIOS[s][1]) for d in ORDER for m in MESHES for s in STRESS})
            for q in jobs:
                self.assertLess(float(q["residual"]), 1.e-7)
                fresh = int(q["fresh_solves"])
                self.assertEqual(fresh+int(q["reused_whole"]), 1)
                blocks = sum(int(q[k]) for k in ("new_blocks", "reused_fab", "reused_domain", "reused_tol"))
                self.assertEqual(blocks, fresh*int(q["blocks"]))
        commands = list(plan(DATA/"A", DATA/"B", 2, 2))
        self.assertEqual(sum(a[0] == "joint_replay" for a in commands), 12)
        expected = json.loads((DATA/"joint_evidence.json").read_text(encoding="utf8"))
        self.assertEqual(json.loads(json.dumps(evidence(DATA))), expected)


if __name__ == "__main__":
    unittest.main()
