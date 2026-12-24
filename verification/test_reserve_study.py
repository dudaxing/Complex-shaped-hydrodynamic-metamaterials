"""Offline decision checks, including independent calibration and held-out replacement."""
import json
import unittest
from pathlib import Path
import numpy as np
from . import reserve_analysis as a
from .reserve_analysis import (DATA, ORDER, ARMS, STARTS, SLOTS, VARIANTS, LOCK, LEVELS, METRICS, STAGES,
                               MESHES, DIMS, EPS, TOL, records, read, origin, load, geometry_id)
from .reserve_gap import run
from .reserve_policy import budgets, admissible_scale
from .reserve_pipeline import plan
from .reserve_model import process, allowance, calibration, frozen


class ReserveStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.versions = [{(r["device"], r["variant"], int(r["mesh"]), r["scenario"]): r
                         for r in records(name)} for name in ("matched", "checked")]
        cls.profiles = {(q["device"], q["arm"], q["stage"], q["variant"]): q for q in records("profiles")}
        cls.outcomes = records("outcomes")

    def test_calibration(self):
        # Rebuild the one-sided radii without using the calibration implementation.
        old = read(DATA/"bridge_matched.csv")
        add = read(DATA/"bridge_outside.csv")
        actual = {(x["device"], x["variant"], x["mesh"]): x for x in add}
        groups = {(x["device"], x["variant"], x["mesh"], x["scenario"]): x for x in old}
        for d in ORDER:
            obs = [r for r in read(DATA/"bridge_proposals.csv") if r["device"] == d and r["method"] == "z"]
            self.assertEqual(len(obs), 6)
            self.assertTrue(np.array_equal(allowance(d, "strict"), [0., 0.]))
            for j, k in enumerate(("L", "F")):
                err = max(0., max(float(q["delta"])-float(q["est_delta"]) for stem in ("held", "outside_errors")
                                  for q in read(DATA/f"bridge_{stem}.csv") if q["device"] == d and q["metric"] == k))
                self.assertAlmostEqual(err, calibration(d)[0][j], 12)
                maxima = []
                for q in obs:
                    tag = q["arm"]+"_"+q["tag"]
                    xs = []
                    for m, s in LEVELS["panel"]:
                        def val(v):
                            x = (actual[d,v,str(m)] if s == "minus2_background" else groups[d,v,str(m),s])
                            y = float(x[k])
                            return 2*np.sin(np.pi*y/360) if k == "F" and d.endswith("rot") else y

                        speed = 1.624e6/60/.04/sum(process(s)[2:4])
                        diff = (val(tag)-val("inc"))*speed
                        xs.append(diff+err*int((m, s) not in LEVELS["extended"]))
                    maxima.append(max(xs))
                for measured, prefix in ((False, "pred_"), (True, "")):
                    gap = max(x-float(q[prefix+"D"+k]) for x,q in zip(maxima, obs, strict=True))
                    self.assertAlmostEqual(EPS-max(0., gap), allowance(d, "adaptive", measured)[j], 10)
                    self.assertEqual(allowance(d, "adaptive", measured)[j], allowance(d, "tangent", measured)[j])

    def test_matched(self):
        self.assertEqual(len(self.versions[0]), 6156)
        self.assertEqual(set(self.versions[0]), set(self.versions[1]))
        hold = {(q["device"], q["variant"], int(q["mesh"]), q["scenario"]): q for q in records("critical")}
        self.assertEqual(len(hold), 108)
        for index, q in self.versions[1].items():
            d, v, m, s = index
            r = self.versions[0][index]
            self.assertEqual(q["key"], r["key"])
            if s == LOCK[d]:
                self.assertEqual((r["method"], q["method"]), ("prediction", "MAC"))
                self.assertEqual(q["key"], hold[index]["key"])
                self.assertTrue(all(float(q[k]) == float(hold[index][k]) for k in METRICS))
            else:
                self.assertEqual(q, r)
            self.assertAlmostEqual(float(q["L"]), np.hypot(float(q["E"]), float(q["J"])), places=11)
            self.assertEqual(q["method"] != "prediction", (m, s) in LEVELS["extended"] or s == LOCK[d])
            ref = self.versions[1][d, "inc", m, s]
            speed = 1.624e6/60/.04/sum(process(s)[2:4])
            for j,k in enumerate(("L", "F")):
                def physical(x):
                    f = float(x[k])
                    return abs(1-np.exp(1j*f*np.pi/180)) if d.endswith("rot") and k == "F" else f

                diff = speed*(physical(q)-physical(ref))
                self.assertAlmostEqual(float(q["D"+k]), diff, places=10)
                if v != "inc" and q["method"] == "prediction":
                    diff += calibration(d)[0][j]
                self.assertAlmostEqual(float(q["upper_"+k]), diff, places=10)
        for ver in self.versions:
            for d in ORDER:
                for v in STARTS:
                    key = geometry_id(*frozen()[d,v])
                    self.assertEqual(key, ver[d,v,30,"nominal"]["key"])

    def test_fronts(self):
        self.assertEqual((len(self.profiles), len(self.outcomes)), (864, 144))
        for win in self.outcomes:
            d, a_, stage = group = win["device"], win["arm"], win["stage"]
            names = VARIANTS if a_ == "union" else (*STARTS, *(a_+"_"+t for t in SLOTS))
            pool = [self.profiles[group+(v,)] for v in names]
            ok = []
            for q in pool:
                v = q["variant"]
                table = self.versions[int(stage in ("verified", "panel"))]
                points = [table[d, v, m, s] for m, s in a.cases(d, stage)]
                self.assertEqual(len(points), dict(train=18, direct=34, extended=38, verified=40,
                                                   pilot=114, panel=114)[stage])
                for k in ("DL", "DF", "upper_L", "upper_F"):
                    self.assertAlmostEqual(max(float(x[k]) for x in points), float(q[k]), places=10)
                self.assertAlmostEqual(max(float(p["L"]) for p in points), float(q["W"]), places=11)
                self.assertAlmostEqual(max(float(p["L"]) for p in points if p["scenario"]=="nominal"),
                                       float(q["N"]), places=11)
                passed = float(q["hard"]) <= 1+TOL and all(int(p["reserved"]) for p in points)
                self.assertEqual(passed, bool(int(q["guarded"])))
                if passed:
                    ok.append(q)
            for q in pool:
                for k, dim in (("safe_front", DIMS), ("safe_nw", DIMS[:2])):
                    diff = np.array([[float(x[j])-float(q[j]) for j in dim] for x in ok])
                    dominated = np.any(np.all(diff <= 0., axis=1) & np.any(diff < 0., axis=1))
                    self.assertEqual(int(q[k]), int(q in ok and not dominated))
            expected = min(ok, key=lambda x: tuple(float(x[k]) for k in ("score", *DIMS)))
            self.assertEqual(expected["variant"], win["variant"])
            self.assertEqual(int(win["safe_front"]), 1)

    def test_selection_and_budget(self):
        self.assertEqual(len(records("timing")), 18)
        for q in records("timing"):
            self.assertEqual([int(q[k]) for k in ("records","R6","adjoint","update_columns",
                                                  "MAC","supplementary","critical","replay")],
                             [40,480,1008,1440,28,8,4,176])
        for name, n in (("critical_mac",120), ("extra_mac",144), ("mac",504)):
            rows = records(name)
            self.assertEqual(len(rows),n)
            for q in rows:
                self.assertGreater(float(q["seconds"]),0.)
                value = (max(float(q[k]) for k in ("residual_x","residual_y")) if name=="mac"
                         else float(q["residual"]))
                self.assertLess(value, 1.e-7)
        for file, col, level in (("accepted","variant","panel"), ("raw","raw","panel"),
                                 ("pilot","variant","pilot"), ("strict","strict","panel"),
                                 ("supported","variant","verified")):
            layouts = load(DATA/f"reserve_{file}.npz")
            self.assertEqual(len(layouts),24)
            for q in self.outcomes:
                if q["stage"] != level:
                    continue
                d, arm = q["device"], q["arm"]
                self.assertEqual(geometry_id(*layouts[d,arm]), self.profiles[d,arm,level,q[col]]["key"])
        choices = {(q["device"],q["arm"]): q for q in records("front") if int(q["chosen"])}
        self.assertEqual(len(choices),18)
        for q in self.outcomes:
            if q["arm"] != "union":
                d, a_ = q["device"], q["arm"]
                self.assertEqual(choices[d,a_]["key"], self.profiles[d,a_,q["stage"],q["locked"]]["key"])

    def test_sensitivity_and_transfer(self):
        for k, rows in budgets().items():
            for q, r in zip(rows, records(k), strict=True):
                for field in ("key","count","variant","fp","fn","guarded"):
                    if field in q:
                        self.assertEqual(str(q[field]),r[field])
        points = {}
        for q in records("scaling"):
            key = q["device"], q["arm"]
            points.setdefault(key, []).append((float(q["scale"]), float(q["score"])))
            if float(q["scale"]) == 1.:
                win, = [x for x in self.outcomes if x["stage"] == "panel" and (x["device"],x["arm"]) == key]
                self.assertEqual(win["variant"],q["variant"])
        for rows in points.values():
            self.assertEqual(len(rows),8)
            self.assertTrue(np.all(np.diff([x[1] for x in sorted(rows)]) >= -1.e-10))
        self.assertEqual(len(records("transfer")),72)
        for q in records("transfer"):
            self.assertAlmostEqual(float(q["upper"])-float(q["pred"]),float(q["pred_gap"]))
            self.assertEqual(int(q["post_ok"]),int(float(q["post_gap"])<=float(q["post_reserve"])+10*TOL))

    def test_zero_and_mixed_radii(self):
        self.assertIsNone(admissible_scale([(0., .2, 0.), (0., .01, .01)], True))
        self.assertIsNone(admissible_scale([(.2, .01, .01)], True))
        self.assertIsNone(admissible_scale([(0., .01, .01)], False))
        self.assertEqual(admissible_scale([(0., .1, 0.), (0., .08, .02)], True), (.1-.08)/.02)
        self.assertEqual(admissible_scale([(0., .1, 0.), (0., .08, 0.)], True), np.inf)
        with self.assertRaises(ValueError):
            admissible_scale([(0., .01, -.1)], True)

    def test_continuous(self):
        self.assertEqual(len(records("gap_pair")),384)
        self.assertEqual(len(records("continuous")),144)
        self.assertEqual(len(records("monotone")),48)
        for q in records("gap_pair"):
            d, v, m, wall = q["device"], q["variant"], int(q["mesh"]), q["wall"]
            self.assertEqual(q["ref"], self.versions[1][d,"inc",m,wall]["key"])
            self.assertEqual(q["key"], self.versions[1][d,v,m,wall]["key"])
            if int(q["passed"]):
                self.assertLess(float(q["cover_upper"]),EPS)
            else:
                self.assertGreater(float(q["sample_max"]),EPS)
        for q, r in zip(run(devices=("circ_cloak",)), (r for r in records("gap_pair")
                                                       if r["device"]=="circ_cloak"), strict=True):
            self.assertEqual(int(r["passed"]),q["passed"])

    def test_process_transfer_and_grid(self):
        pool = records("validation")
        self.assertEqual(len(pool), 432)
        self.assertEqual(len({(q["device"], q["variant"], q["scenario"], q["metric"], q["mesh"])
                              for q in pool}), 432)
        previous = {(q["device"], q["variant"], q["mesh"], q["metric"]): q for q in records("paired")}
        for q in pool:
            d, v, m, k = q["device"], q["variant"], q["mesh"], q["metric"]
            x = self.versions[1][d, v, int(m), q["scenario"]]
            self.assertEqual(x["key"], q["key"])
            self.assertAlmostEqual(float(x["D"+k]), float(q["delta"]), 10)
            self.assertLessEqual(float(q["err_delta"]), float(q["absolute_error"])+float(q["control_error"])+1.e-10)
            self.assertEqual(int(q["covered"]), int(float(q["signed"]) <= float(q["reserve"])+10*TOL))
            if q["domain"] == "critical":
                for j in ("guarded", "covered", "passed", "est_pass"):
                    self.assertEqual(q[j], previous[d,v,m,k][j])
        rows = records("grid")
        self.assertEqual(len(rows),324)
        for d in ORDER:
            for v in VARIANTS:
                for stage in ("train", "verified", "panel"):
                    pair = [x for x in rows if (x["device"], x["variant"], x["stage"]) == (d,v,stage)]
                    self.assertEqual({int(q["mesh"]) for q in pair}, set(MESHES))
                    dec = self.profiles[d,"union",stage,v]
                    for k in ("N", "W", "DL", "DF", "upper_L", "upper_F"):
                        self.assertAlmostEqual(max(float(q[k]) for q in pair),float(dec[k]),11)
                    self.assertEqual(int(dec["guarded"]), int(float(dec["hard"]) <= 1+TOL and
                                                             all(int(q["pointwise"]) for q in pair)))

    def test_evidence(self):
        self.assertEqual(a.evidence(), json.loads((DATA/"reserve_evidence.json").read_text(encoding="utf8")))
        self.assertEqual(len(records("errors")),1944)
        self.assertEqual(len(records("replay")),3168)
        for k, rows in a.generate().items():
            for q, x in zip(rows, records(k), strict=True):
                for name in ("device", "variant", "arm", "key", "stage", "strict", "chosen"):
                    if name in q:
                        self.assertEqual(str(q[name]), x[name])
        for name, *_ in plan(Path("output/ReserveNew"),2,2):
            self.assertTrue((DATA.parent/(name+".py")).is_file())
