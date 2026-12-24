"""Offline checks of the matched experiment, including the unfitted process challenge."""
import json
import unittest
from collections import Counter
import numpy as np
from . import bridge_analysis as b
from .bridge_comp import integrate, interval
from .bridge_probe import STEPS
from .bridge_gap import run as continuous
from .bridge_model import MESHES, STARTS, origin, SLOTS
from .floor_panel import process
from .bridge_fields import CHANNELS, GROUPS
from .bridge_pipeline import plan
from .bridge_analysis import DATA, ORDER, ARMS, VARIANTS, DIMS, STAGES, EPS, records, geometry_id, load


class TestBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {(r["device"], r["variant"], int(r["mesh"]), r["scenario"]): r for r in records("matched")}
        cls.profile = {(r["device"], r["arm"], r["stage"], r["variant"]): r for r in records("profiles")}

    def test_coverage(self):
        self.assertEqual(len(self.data), 6156)
        counts = Counter((q["device"], q["variant"], q["mesh"], q["method"]) for q in self.data.values())
        for d in ORDER:
            old = [q for q in b.read(DATA/"coop_revised.csv") if q["device"] == d and
                   q["stage"] == "panel" and int(q["dual"])]
            self.assertEqual(min(old, key=lambda r: float(r["score"]))["name"], origin(d, "inc"))
            for v in VARIANTS:
                for m in MESHES:
                    self.assertEqual([counts[d, v, str(m), name] for name in ("MAC", "gap_from_MAC", "prediction")],
                                     [8, 10, 39])
        for (d, v, m, s), q in self.data.items():
            n = self.data[d, "inc", m, s]
            f = lambda r: (2*np.sin(float(r["F"])*np.pi/360) if d.endswith("rot") else float(r["F"]))
            speed = 1.624e6/60/.04/sum(process(s)[2:4])
            self.assertAlmostEqual(float(q["speed"]), speed, places=10)
            self.assertAlmostEqual(float(q["DF"]), (f(q)-f(n))*speed, places=10)
            self.assertAlmostEqual(float(q["DL"]), (float(q["L"])-float(n["L"]))*speed, places=10)
            self.assertAlmostEqual(float(q["L"]), np.hypot(float(q["E"]), float(q["J"])), places=11)

    def test_holdout(self):
        obs, costs = records("holdout"), records("holdout_mac")
        self.assertEqual((len(obs), len(costs)), (108, 110))
        self.assertTrue(all(float(q["residual"]) < 1.e-7 and float(q["seconds"]) > 0 for q in costs))
        self.assertEqual({q["state"] for q in costs}, {"mix_plus"})
        for q in obs:
            x = self.data[q["device"], q["variant"], int(q["mesh"]), q["scenario"]]
            self.assertEqual(x["key"], q["key"])
            self.assertEqual(x["method"], "MAC")
            np.testing.assert_allclose([float(x[k]) for k in b.METRICS], [float(q[k]) for k in b.METRICS], rtol=0)
        self.assertEqual(len(records("held")), 216)
        self.assertEqual(len(records("validation")), 216)
        for q in records("held"):
            k = q["device"], q["variant"], int(q["mesh"]), "mix_plus"
            self.assertAlmostEqual(float(q["delta"]), float(self.data[k]["D"+q["metric"]]), places=10)
            self.assertAlmostEqual(abs(float(q["delta"])-float(q["est_delta"])), float(q["err_delta"]))

    def test_thresholds_and_fronts(self):
        self.assertEqual(len(self.profile), 720)
        self.assertEqual(len(records("outcomes")), 120)
        for outcome in records("outcomes"):
            d, a, stage = key = tuple(outcome[k] for k in ("device", "arm", "stage"))
            names = VARIANTS if a == "union" else STARTS+tuple(a+"_"+t for t in SLOTS)
            pool = [self.profile[key+(v,)] for v in names]
            ok, strict = [], []
            for q in pool:
                if stage != "pilot":
                    points = [self.data[d, q["variant"], m, s] for m, s in STAGES[stage]]
                    for k in ("DL", "DF"):
                        self.assertAlmostEqual(float(q[k]), max(float(x[k]) for x in points), places=10)
                    self.assertAlmostEqual(float(q["W"]), max(float(x["L"]) for x in points), places=12)
                    self.assertAlmostEqual(float(q["N"]), max(float(x["L"]) for x in points
                                                              if x["scenario"] == "nominal"), places=12)
                    self.assertEqual({x["key"] for x in points}, {q["key"]})
                eps = max(0., float(q["DL"]), float(q["DF"]))
                self.assertEqual(float(q["eps_min"]), eps)
                hard = float(q["hard"]) <= 1+1.e-10
                self.assertEqual(int(q["feasible"]), int(hard and eps <= EPS+1.e-9))
                if hard and eps <= EPS+1.e-9:
                    ok.append(q)
                if hard and eps <= 1.e-9:
                    strict.append(q)
            self.assertIn("inc", {q["variant"] for q in strict})
            for q in pool:
                for k, dim in (("front", DIMS), ("nw", DIMS[:2])):
                    diff = np.array([[float(x[j])-float(q[j]) for j in dim] for x in ok])
                    dominated = np.any(np.all(diff <= 0., axis=1) & np.any(diff < 0., axis=1))
                    self.assertEqual(int(q[k]), int(q in ok and not dominated))
            rank = lambda x: tuple(float(x[k]) for k in ("score", *DIMS))
            self.assertEqual(outcome["variant"], min(ok, key=rank)["variant"])
            self.assertEqual(outcome["strict"], min(strict, key=rank)["variant"])
            self.assertEqual(int(outcome["front"]), 1)

    def test_published(self):
        for file, col, stage in (("accepted", "variant", "panel"), ("strict", "strict", "panel"),
                                 ("supported", "variant", "expanded")):
            layouts = load(DATA/f"bridge_{file}.npz")
            self.assertEqual(len(layouts), 24)
            for q in records("outcomes"):
                if q["stage"] == stage:
                    d, a = q["device"], q["arm"]
                    self.assertEqual(geometry_id(*layouts[d, a]), self.profile[d, a, stage, q[col]]["key"])
        points = {}
        for q in records("sensitivity"):
            k = q["device"], q["arm"], q["stage"], q["kind"]
            points.setdefault(k, []).append((float(q["eps"]), float(q["score"])))
        self.assertEqual(len(points), 240)
        for k, group in points.items():
            self.assertTrue(np.all(np.diff([x[1] for x in sorted(group)]) <= 1.e-12))
            if k[-1] == "grid":
                self.assertEqual(len(group), 7)

    def test_budget_and_probe(self):
        costs, ties = records("probe_cost"), records("ties")
        self.assertEqual(len(costs), 1620)
        self.assertEqual(len(ties), 576)
        self.assertLess(max(float(q["residual"]) for q in costs), 1.e-7)
        self.assertEqual(len(records("probe")), 1296)
        self.assertEqual(len(records("timing")), 18)
        for q in records("timing"):
            self.assertEqual([int(q[k]) for k in ("records", "R6", "adjoint", "MAC", "supplementary", "replay")],
                             [36, 400, 1008, 28, 4, 176])
        with np.load(DATA/"bridge_probe.npz") as z:
            for d in ORDER:
                for a in ARMS:
                    for wall in CHANNELS:
                        for m in MESHES:
                            code = f"{d}__{a}__{wall}__M{m}__"
                            self.assertEqual(z[code+"z"].shape, (len(GROUPS[wall]), 7))
                            self.assertEqual(len(set(z[code+"cells"])), 2)
                            for i, h in enumerate(STEPS):
                                high, low = z[code+"corners"+str(i)]
                                dl = (high-low)/(2*h)
                                self.assertLess(np.max(abs(dl-z[code+"dz"])), 2.e-5)
        for metric in ("S", "X", "DL", "DF"):
            lo = [q for q in ties if q["risk"] == metric and float(q["step"]) == min(STEPS)]
            self.assertEqual(len(lo), 36)
            self.assertTrue(all(float(q["derivative"])+float(q["opposite"]) >= -1.e-10 for q in lo))
            self.assertLess(max(float(q["error"]) for q in lo), .01)

    def test_reachability(self):
        shift, capacity = integrate()
        self.assertEqual((len(shift), len(capacity)), (360, 144))
        for q, r in zip(shift, records("shift"), strict=True):
            self.assertEqual((q["key"], q["scenario"]), (r["key"], r["scenario"]))
            self.assertEqual(q["after"], int(r["after"]))
            target = np.sqrt(np.e) if q["device"] == "comp_conc" else 1.5
            for name in ("lo", "hi"):
                if q[name] != "":
                    g = q["gain"]+q[name]
                    u = np.hypot(g, q["b"])*np.exp(1j*np.deg2rad(q["angle_deg"]))
                    L = np.hypot(q["E"], abs(u-target)+q["b"])
                    self.assertLessEqual(abs(target-g)-q["cap"], 1.e-10)
                    self.assertLessEqual(L-q["maxL"], 1.e-10)
                    self.assertLess(min(abs(abs(target-g)-q["cap"]), abs(L-q["maxL"])), 1.e-9)
        self.assertIsNone(interval(2., 0., 0., 1., 1., .1))
        self.assertIsNone(interval(0., .5, np.pi/2., 1., 1., .1))

    def test_replay_and_continuous(self):
        self.assertEqual(len(records("replay")), 3168)
        self.assertLess(max(float(q["residual"]) for q in records("replay")), 1.e-7)
        self.assertEqual(len(records("continuous")), 144)
        self.assertEqual(len(records("monotone")), 48)
        checks = records("gap_pair")
        self.assertEqual(len(checks), 384)
        for q in checks:
            d, v, m, wall = q["device"], q["variant"], int(q["mesh"]), q["wall"]
            self.assertEqual(q["ref"], self.data[d, "inc", m, wall]["key"])
            self.assertEqual(q["key"], self.data[d, v, m, wall]["key"])
            if int(q["passed"]):
                self.assertLess(float(q["cover_upper"]), EPS)
                self.assertLessEqual(float(q["sample_max"]), float(q["cover_upper"])+1.e-9)
            else:
                self.assertGreater(float(q["sample_max"]), EPS)
        for q, r in zip(continuous(devices=("comp_conc",)), (r for r in checks if r["device"] == "comp_conc"),
                        strict=True):
            self.assertEqual(q["passed"], int(r["passed"]))

    def test_spatial_recheck(self):
        from .bridge_scrutiny import revise
        costs = records("outside_mac")
        self.assertEqual(len(costs), 120)
        self.assertTrue(all(float(q["residual"]) < 1.e-7 and float(q["seconds"]) > 0 for q in costs))
        for d in ORDER:
            group = [q for q in costs if q["device"] == d]
            self.assertEqual(len(group), 20)
            self.assertEqual(len({q["map_sha256"] for q in group}), 1)
            self.assertEqual({q["variant"] for q in group}, {"background", *VARIANTS})
        for name, rows in revise().items():
            saved = records("outside_"+name)
            for q, x in zip(rows, saved, strict=True):
                self.assertEqual(q["key"], x["key"])
                if name == "errors":
                    n = self.data[q["device"], q["variant"], q["mesh"], "minus2_background"]
                    self.assertAlmostEqual(q["est_delta"], float(n["D"+q["metric"]]), places=10)
                    self.assertAlmostEqual(q["delta"], float(x["delta"]), places=10)
                if name == "outcomes":
                    self.assertEqual(int(q["feasible"]), 1)
                    self.assertEqual(int(q["same"]), int(x["same"]))
                    self.assertEqual(q["original"], x["original"])

    def test_evidence_and_rebuild(self):
        self.assertEqual(b.evidence(), json.loads((DATA/"bridge_evidence.json").read_text(encoding="utf8")))
        self.assertEqual(len(records("errors")), 1944)
        self.assertEqual(len(records("proposals")), 108)
        for q in records("errors"):
            self.assertLessEqual(float(q["err_L"]), float(q["bound_L"])+1.e-10)
        for k, data in b.generate().items():
            saved = records(k)
            self.assertEqual(len(data), len(saved))
            for q, x in zip(data, saved, strict=True):
                for name in ("device", "variant", "arm", "key", "stage", "strict", "chosen"):
                    if name in q:
                        self.assertEqual(str(q[name]), x[name])
        path = DATA.parent/"output"/"Fresh"
        for name, *_ in plan(path, 2, 2):
            self.assertTrue((DATA.parent/(name+".py")).is_file())
