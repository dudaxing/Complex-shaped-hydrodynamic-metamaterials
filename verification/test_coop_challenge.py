"""Audit additional mixed-wall MAC coverage, shared reference and revised policies."""
import math
import unittest
from collections import Counter
import numpy as np
from .coop_analysis import records, DATA, SOURCES, STARTS, ARMS, MESHES, ORDER, load, geometry_id, harmonize
from .coop_challenge import generate, EXTRA, STATE
from .coop_plus import fp


class Revised(unittest.TestCase):
    def test_nested_decisions(self):
        from .coop_challenge import LAYERS, SHELL
        from .test_coop_study import eligible
        from .coop_analysis import DIMS
        data = {(r["device"], r["variant"], int(r["mesh"]), r["scenario"]):
                {k: float(r[k]) for k in ("L", "F")} for r in records("matched")}
        self.assertEqual([len(s) for s in LAYERS.values()], [6, 14, 16, 17, 57])
        self.assertIn(SHELL, LAYERS["plus17"])
        for name in ("shell", "plus"):
            for r in records(name):
                q = data[r["device"], r["variant"], int(r["mesh"]), r["scenario"]]
                for k in q:
                    self.assertAlmostEqual(q[k], float(r[k]), delta=1.e-12)
        bank = records("revised")
        logs = records("adjudication")
        base = {(q["device"], q["arm"], q["tag"]): float(q["hard"]) for q in records("front")}
        arrays = {s: load(DATA/f"coop_direct{s}.npz") for s in (16, 17)}
        for d in ORDER:
            for arm in ARMS:
                for stage, states in LAYERS.items():
                    pool = [r for r in bank if (r["device"], r["arm"], r["stage"]) == (d, arm, stage)]
                    self.assertEqual(len(pool), 5)
                    for row in pool:
                        i = d, arm, row["tag"]
                        stats = eligible(d, row["name"], states, data)
                        base[i] = max(base[i], stats["Q"])
                        for k, value in stats.items():
                            self.assertAlmostEqual(value, float(row[k]), delta=1.e-10)
                        self.assertAlmostEqual(float(row["hard"]), base[i], delta=1.e-10)
                        self.assertEqual(int(row["feasible"]), max(base[i], stats["P"]) <= 1+1.e-10)
                    for mode, flag in (("standard", "feasible"), ("strict", "strict")):
                        best = min((x for x in pool if int(x[flag])),
                                   key=lambda r: tuple(float(r[k]) for k in ("score", *DIMS)))
                        winner, = [q for q in logs if (q["device"], q["arm"], q["stage"], q["mode"])
                                   == (d, arm, stage, mode)]
                        self.assertEqual(winner["key"], best["key"])
                        if mode == "standard" and len(states) in arrays:
                            self.assertEqual(geometry_id(*arrays[len(states)][d, arm]), best["key"])

    def test_channel(self):
        obs, log = records("plus"), records("plus_mac")
        audit = {(r["device"], r["variant"], int(r["mesh"])): r for r in log}
        self.assertEqual(len(audit), len(log))
        self.assertEqual(set(audit), {(d, v, m) for d in ORDER for v in (*STARTS, *SOURCES) for m in MESHES}
                         | {(*fp.BG, m) for m in MESHES})
        for r in log:
            self.assertTrue(0 <= float(r["residual"]) < 1.e-7)
            self.assertTrue(0 < float(r["seconds"]) < np.inf)
            self.assertEqual(r["state"], STATE)
            self.assertEqual(len(r["field_sha256"]), 64)
        self.assertEqual(len(obs), 216)
        for q in obs:
            r = audit[q["device"], q["variant"], int(q["mesh"])]
            self.assertEqual(q["key"], r["key"])
            self.assertIn(q["scenario"], EXTRA)
            c = np.array([float(q[k]) for k in ("Cxx", "Cxy", "Cyx", "Cyy")]).reshape(2, 2)
            self.assertAlmostEqual(np.linalg.det(c), float(q["gain"])**2, delta=1.e-10)
            self.assertAlmostEqual(float(q["L"]), np.hypot(float(q["E"]), float(q["J"])), delta=1.e-10)

    def test_screened(self):
        matched = records("matched")
        self.assertEqual(len(matched), 6156)
        policy = records("adjudication")
        self.assertEqual(len(policy), 450)
        bank = {"standard": load(DATA/"coop_revised.npz"), "strict": load(DATA/"coop_dual.npz")}
        for q in policy:
            mode = q["mode"]
            if q["stage"] != "panel" or mode not in bank:
                continue
            d, a = q["device"], q["arm"]
            self.assertEqual(geometry_id(*bank[mode][d, a]), q["key"])
            case = [r for r in matched if r["device"] == d and r["variant"] == q["name"]]
            self.assertTrue(all(r["key"] == q["key"] for r in case))
            self.assertEqual(Counter(r["method"] for r in case), {"MAC": 14, "gap_from_MAC": 20, "prediction": 80})
            self.assertEqual(len({(r["mesh"], r["scenario"]) for r in case}), 114)
            self.assertLessEqual(max(float(r["L_ratio"]) for r in case), 1+1.e-10)
            if mode == "strict":
                self.assertLessEqual(max(float(r["F_ratio"]) for r in case), 1+1.e-10)
            self.assertAlmostEqual(max(float(r["L"]) for r in case), float(q["W"]), delta=1.e-12)
            self.assertAlmostEqual(max(float(r["F"]) for r in case), float(q["maxF"]), delta=1.e-12)
        for col in ("feasible", "strict"):
            history = {}
            for r in records("revised"):
                key = (r["device"], r["arm"], r["tag"])
                self.assertGreaterEqual(history.get(key, 1), int(r[col]))
                history[key] = int(r[col])
            self.assertEqual(len(history), 90)

    def test_two_step(self):
        from .coop_model import frozen, SLOTS
        bank, controls = load(DATA/"coop_shortlist.npz"), load(DATA/"coop_second.npz")
        log = records("second_mac")
        self.assertEqual(len(log), 72)
        self.assertEqual(len(records("second_qa")), 540)
        allrows = records("interaction")
        self.assertEqual(len(allrows), 144)
        history = {(q["device"], q["arm"], q["tag"], q["mesh"], q["scenario"]): q for q in records("direct")}
        for r in log:
            d, a = r["device"], r["arm"]
            c = frozen()[d, r["origin"]]
            t, f = (bank[d, a+"_"+step] for step in SLOTS)
            ci = (c[0]!=t[0]) | (c[1]!=t[1]).any(axis=-1)
            ix = (f[0]!=t[0]) | (f[1]!=t[1]).any(axis=-1)
            self.assertEqual(int(r["overlap"]), int((ci & ix).sum()))
            for a1, b1, y in zip(c, f, controls[d, a], strict=True):
                np.testing.assert_array_equal(y[ix], b1[ix])
                np.testing.assert_array_equal(y[~ix], a1[~ix])
            self.assertEqual(geometry_id(*controls[d, a]), r["key"])
            self.assertTrue(0 <= float(r["residual"]) < 1.e-7)
        for r in allrows:
            d, a, m, s = (r[k] for k in ("device", "arm", "mesh", "scenario"))
            for k in ("L", "F", "E", "J", "gain"):
                for v, u in zip((r["origin"], *SLOTS), ("base", "A", "AB"), strict=True):
                    self.assertAlmostEqual(float(history[d, a, v, m, s][k]), float(r[k+"_"+u]), delta=1.e-11)
                c, x, y, z = [float(r[k+"_"+v]) for v in ("base", "A", "B", "AB")]
                self.assertAlmostEqual(z-x-y+c, float(r[k+"_interaction"]), delta=1.e-13)
            self.assertAlmostEqual(float(r["L_B"]), np.hypot(float(r["E_B"]), float(r["J_B"])), delta=1.e-10)

    def test_replay(self):
        for name, rows in generate().items():
            for src, row in zip(harmonize(rows), records(name), strict=True):
                self.assertEqual(set(src), set(row))
                for k, v in src.items():
                    if isinstance(v, (float, np.floating)):
                        self.assertTrue(math.isclose(float(row[k]), v, rel_tol=1.e-9, abs_tol=1.e-10))
                    else:
                        self.assertEqual(str(v), row[k])
