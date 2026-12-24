"""Offline numerical checks for the two-grid, three-arm short-pillar study."""
import json
import math
from collections import Counter
from itertools import product
import unittest
import numpy as np
from .floor_analysis import (DATA, ALL, SETS, ARMS, ORDER, MESHES, DIMS, SPECIAL,
                             panel, records, generate, evidence)
from .balance_model import CASES
from .balance_continuous import TOL_L, TOL_F, Branch, enclose
from .floor_gain import verify_gain
from .floor_probe import STEPS
from .balance_archive import harmonize


def metrics(device, goal, z):
    x, y, w = z[:3]
    exterior = np.sqrt(.5*(x+w+np.hypot(x-w, 2*y)))
    defect = z[3:].reshape(2, 2)
    c = goal+defect
    if device.endswith("conc"):
        f = abs(np.sqrt(c[0, 0]*c[1, 1]-c[0, 1]*c[1, 0])-goal[0, 0])
    elif device.endswith("rot"):
        t = c@goal.T
        f = abs(np.degrees(np.arctan2(t[1, 0]-t[0, 1], np.trace(t))))
    else:
        f = exterior
    return np.hypot(exterior, np.linalg.norm(defect, 2)), f


class Study(unittest.TestCase):
    def test_perturbations(self):
        rows = records("probe")
        idx = {(q["device"], q["arm"], int(q["mesh"]), q["scenario"], float(q["step"])): q for q in rows}
        self.assertEqual(len(idx), len(rows))
        self.assertEqual(len(idx), 576)
        for k, tol in (("err_z", 5.e-8), ("err_L", 2.e-8), ("err_F", 2.e-6)):
            envelope = np.array([max(float(r[k]) for r in rows if float(r["step"]) == h) for h in STEPS])
            self.assertLess(envelope[-1], tol)
            self.assertTrue(np.all(envelope[1:] < .4*envelope[:-1]))
        work = records("probe_cost")
        self.assertEqual(len(work), 648)
        self.assertEqual(Counter(float(r["t"]) for r in work),
                         Counter({t: 72 for t in (0., *STEPS, *(-h for h in STEPS))}))
        self.assertTrue(all(0 <= float(r["residual"]) < 1.e-7 and float(r["seconds"]) > 0 for r in work))
        with np.load(DATA/"floor_observations.npz") as obs, np.load(DATA/"floor_probe.npz") as trial:
            for d, a, m, w in product(ORDER, ARMS, MESHES, ("nominal", "plus5")):
                names = [w, "short160" if w == "nominal" else SPECIAL]
                ix = [CASES.index((m, s)) for s in names]
                prefix = f"{d}__{a}__{w}__M{m}__"
                z = obs[f"{d}__{a}_local_00__z"][ix]
                dz = obs[f"{d}__{a}_local_01__tangent"][ix]-z
                np.testing.assert_array_equal(trial[prefix+"z"], z)
                np.testing.assert_array_equal(trial[prefix+"dz"], dz)
                self.assertEqual(len(np.unique(trial[prefix+"cells"])), 2)
                for j, h in enumerate(STEPS):
                    hi, lo = trial[prefix+"corners"+str(j)]
                    residual = abs((hi-lo)/(2*h)-dz).max(axis=1)
                    for i, s in enumerate(names):
                        r = idx[d, a, m, s, h]
                        self.assertAlmostEqual(float(r["err_z"]), residual[i], delta=1.e-14)
                        for x, label in ((z, ""), (hi, "plus_"), (lo, "minus_")):
                            for k, value in zip(("L", "F"), metrics(d, obs[d+"__goal"], x[i]), strict=True):
                                self.assertAlmostEqual(float(r[label+k]), value, delta=1.e-11)
                        for k in ("L", "F"):
                            fd = (float(r["plus_"+k])-float(r["minus_"+k]))/(2*h)
                            self.assertAlmostEqual(abs(fd-float(r["d"+k])), float(r["err_"+k]), delta=1.e-11)

    def test_tied_peaks(self):
        ties = records("ties")
        idx = {(r["device"], r["arm"], r["risk"], float(r["step"]), int(r["sign"])): r for r in ties}
        self.assertEqual(len(ties), 288)
        self.assertEqual(len(idx), len(ties))
        for name, tol in (("S", 1.5e-4), ("X", 4.1e-5)):
            envelope = np.array([max(float(r["error"]) for r in ties if float(r["step"]) == h
                                     and r["risk"] == name) for h in STEPS])
            self.assertLess(envelope[-1], tol)
            self.assertTrue(np.all(envelope[1:] < .6*envelope[:-1]))
        for key in product(ORDER, ARMS, ("S", "X"), STEPS):
            hi, lo = (idx[key+(sign,)] for sign in (1, -1))
            for r in (hi, lo):
                self.assertEqual(float(r["derivative"]), max(float(r["M30"]), float(r["M40"])))
                self.assertAlmostEqual(float(r["error"]), abs(float(r["fd"])-float(r["derivative"])))
            for m in ("M30", "M40"):
                self.assertEqual(float(hi[m]), -float(lo[m]))
            self.assertAlmostEqual(float(hi["derivative"])+float(lo["derivative"]),
                                   abs(float(hi["M30"])-float(hi["M40"])))

    def test_replay(self):
        data = panel()
        replays = records("replay")
        self.assertEqual(len(replays), 1584)
        self.assertEqual(len({(q["device"], q["arm"], q["mesh"], q["source"]) for q in replays}), 1584)
        self.assertEqual(Counter(Counter(q["group_checksum"] for q in replays).values()), {3: 528})
        for q in replays:
            self.assertEqual(q["key"], data[q["device"], q["arm"], int(q["mesh"]), "nominal"]["key"])
            for k in ("residual", "symmetry", "flux"):
                self.assertTrue(0 <= float(q[k]) < 1.e-7)
        for d, a, m in product(ORDER, ARMS, MESHES):
            states = {s: data[d, a, m, s] for s in ALL}
            self.assertEqual(Counter(q["method"] for q in states.values()),
                             {"MAC": 5, "gap_from_MAC": 9, "prediction": 43})
            self.assertEqual({s for s, q in states.items() if q["method"] != "prediction"}, set(SETS["fourteen"]))
            self.assertGreaterEqual(min(q[k] for k in ("width_um", "clearance_um")
                                        for q in states.values()), 80.-1.e-8)
            for s, q in states.items():
                if q["method"] == "prediction":
                    for k in ("L", "gain", "dP_Pa", "angle_deg"):
                        self.assertEqual(float(q["estimate_"+k]), q[k])
                for v in ("balance", "full", "free"):
                    r = data[d, v, m, s]
                    if q["key"] == r["key"]:
                        for k in ("L", "F"):
                            self.assertAlmostEqual(q[k], r[k], delta=1.e-8)

    def test_fixed_lid(self):
        data = panel()
        c, p = records("continuous"), records("monotone")
        self.assertEqual((len(c), len(p)), (72, 24))
        proofs = {r["code"]: r for r in p}
        with np.load(DATA/"floor_continuous.npz") as fields, np.load(DATA/"floor_observations.npz") as obs:
            self.assertEqual(set(fields), {q["code"] for q in c})
            for r in c:
                d, a, m, w = r["device"], r["arm"], int(r["mesh"]), r["wall"]
                coeff = fields[r["code"]]
                family = Branch(coeff, d, obs[d+"__goal"])
                cap = float(r["cap"])
                x = enclose(family, cap)
                for k in ("L", "F"):
                    for t in ("0", "1", "_upper", "_lower"):
                        self.assertAlmostEqual(x[k+t], float(r[k+t]), delta=2.e-10)
                self.assertLessEqual(x["F_upper"]-x["F_lower"], cap*TOL_F+1.e-12)
                self.assertLessEqual(x["L_upper"]-x["L_lower"], TOL_L+1.e-12)
                for s in SETS["fourteen"]:
                    q = data[d, a, m, s]
                    if q["plane"] == w:
                        self.assertEqual(q["key"], r["key"])
                        L, F, _ = family.point((float(q["gap_um"])/160.)**3)
                        self.assertAlmostEqual(L, q["L"], delta=1.e-10)
                        self.assertAlmostEqual(F, q["F"], delta=1.e-10)
                if d.endswith("conc"):
                    logged = proofs.pop(r["code"])
                    result = verify_gain(coeff)
                    self.assertLess(result["beta_max"], 0.)
                    self.assertGreater(result["g0"], result["g160"])
                    for k, v in result.items():
                        self.assertAlmostEqual(v, float(logged[k]), delta=1.e-12)
                    self.assertAlmostEqual(x["F_lower"], max(x["F0"], x["F1"]), delta=1.e-10)
        self.assertFalse(proofs)

    def test_pareto_and_thresholds(self):
        front, paths = records("union"), records("paths")
        for d in ORDER:
            bank = [r for r in front if r["device"] == d]
            self.assertEqual(len(bank), len({r["key"] for r in bank}))
            eligible = [r for r in bank if int(r["functional"])]
            for r in eligible:
                risk = lambda r: np.array([float(r[k]) for k in DIMS])
                dominated = any(np.all(risk(q) <= risk(r)) and np.any(risk(q) < risk(r)) for q in eligible)
                self.assertEqual(int(r["front"]), int(not dominated))
            for p in (q for q in paths if q["device"] == d):
                within = [q for q in eligible if int(q["nominal_ok"]) and all(
                    float(q[k]) <= float(p[k+"max"])*(1+1.e-10) for k in ("S", "N"))]
                self.assertEqual(len(within), int(p["count"]))
                if within:
                    self.assertEqual(min(float(q["W"]) for q in within), float(p["W"]))
                else:
                    self.assertEqual(p["name"], "")

    def test_same_pool_ablations(self):
        front, switches, ladder = records("front"), records("switches"), records("ladder")
        self.assertEqual(len(switches), 90)
        self.assertEqual(len(ladder), 21)
        outcomes = {(r["device"], r["arm"]): r for r in records("outcomes")}
        for r in switches:
            d, a, g, w = (r[k] for k in ("device", "arm", "gate", "weight"))
            result = outcomes[d, a]
            if g == w == "full":
                self.assertEqual(r["tag"], result["tag"])
                self.assertEqual(r["common_protected"], "1")
            if g == w == a:
                self.assertEqual(r["tag"], result["native_choice"])
            if g == "full":
                self.assertEqual(int(r["n_excluded_full"]), 0)
            if g == "free":
                other, = [q for q in switches if (q["device"], q["arm"], q["gate"], q["weight"]) ==
                          (d, a, "full", w)]
                self.assertEqual(int(r["n"])-int(r["n_excluded_full"]), int(other["n"]))
                if int(r["common_pass"]):
                    self.assertEqual(r["tag"], other["tag"])
        d = "comp_conc"
        with np.load(DATA/"floor_continuous.npz") as coeff:
            for a in ARMS:
                cases = [r for r in ladder if r["arm"] == a]
                limits = np.array([float(r["limit_lo"]) for r in cases])
                self.assertTrue(np.all(np.diff(limits) <= 0.))
                for r in cases:
                    self.assertLessEqual(float(r["limit_hi"])-float(r["limit_lo"]), 3.e-9)
                    self.assertLessEqual(int(r["guarded_count"]), int(r["eligible_count"]))
                    in_scope = [q for q in front if q["device"] == d and q["arm"] == a and int(q["protected"])]
                    if float(r["fraction"]) == 0:
                        self.assertEqual(int(r["guarded_count"]), len(in_scope))
                        self.assertGreater(float(r["limit_lo"]), 160.-1.e-6)
                    goal = np.exp(.5)*np.eye(2)
                    for m in MESHES:
                        model = Branch(coeff[f"{d}_{a}_{m}_nominal"], d, goal)
                        h, limit = float(r[f"lo{m}"]), float(r[f"limit{m}"])
                        for t in np.linspace(0., (h/160.)**3, 9):
                            self.assertLessEqual(model.point(t)[1], limit+1.e-11)
                        if h < 160.-1.e-6:
                            self.assertGreater(model.point(((h+1.e-6)/160.)**3)[1], limit)

    def test_reproduce_tables(self):
        self.assertEqual(json.loads((DATA/"floor_evidence.json").read_text(encoding="utf8")), evidence())
        for name, generated in generate().items():
            published = records(name)
            self.assertEqual(len(generated), len(published))
            for src, row in zip(harmonize(generated), published, strict=True):
                self.assertEqual(set(src), set(row))
                for k, v in src.items():
                    if isinstance(v, (float, np.floating)):
                        self.assertTrue(math.isclose(float(row[k]), v, abs_tol=1.e-10, rel_tol=1.e-9),
                                        (name, k, v, row[k]))
                    else:
                        self.assertEqual(str(v), row[k])
