"""Offline regression for the pointwise decision, design derivatives and expanded comparison."""
from collections import Counter
from itertools import product
import json
import math
import unittest
import numpy as np
from .coop_analysis import (ARMS, ORDER, STARTS, SLOTS, STAGES, MESHES, SOURCES, STATES, ALL,
                            DATA, DIMS, records, generate, gather, harmonize, geometry_id, evidence)
from .coop_model import frozen, load, STRIP, SEEDS
from .coop_probe import STEPS
from .balance_continuous import Branch, enclose, TOL_L, TOL_F
from .floor_gain import verify_gain


def eligible(d, v, cases, data):
    # Independent observation selection from the old and expanded fields.
    def values(k, who):
        return np.array([[float(data[d, who, m, name][k]) for name in cases] for m in MESHES])
    L, F = (values(k, v) for k in ("L", "F"))
    B, H = (values(k, "full") for k in ("L", "F"))
    j = list(cases).index(STATES[1])
    x = list(cases).index(STATES[-1])
    k = list(cases).index("nominal")
    P, A = np.max(L/B), np.mean(L/B)
    scores = dict(N=max(L[:, k]), W=L.max(), S=max(F[:, j]/H[:, j]), X=max(L[:, x]/B[:, x]),
                  P=P, A=A, Q=max(F.max(axis=1)/H.max(axis=1)))
    n = scores["N"]/max(B[:, k])
    w = scores["W"]/max(data[d, "full", m, s]["L"] for m in MESHES for s in STATES)
    q, u, t = (scores[k] for k in ("Q", "S", "X"))
    f = max(n, w, q, u, t, P)+.24*n+.40*w+.38*u+.15*t+.23*q+.20*P+.24*A
    return scores | dict(Z=np.max(F/H), score=f, worseL=np.sum(L > B*(1+1.e-10)),
                         worseF=np.sum(F > H*(1+1.e-10)))


class CoopStudy(unittest.TestCase):
    def test_choices(self):
        data = gather()
        pilot = {(r["device"], r["arm"], r["tag"]): r for r in records("front")}
        screens = records("screen")
        self.assertEqual(len(screens), 270)
        tags = set(STARTS+SLOTS)
        for d, a in product(ORDER, ARMS):
            hard = {t: float(pilot[d, a, t]["hard"]) for t in tags}
            for stage, cases in STAGES.items():
                rows = [q for q in screens if (q["device"], q["arm"], q["stage"]) == (d, a, stage)]
                self.assertEqual({r["tag"] for r in rows}, tags)
                for q in rows:
                    t = q["tag"]
                    result = eligible(d, q["name"], cases, data)
                    for k, u in result.items():
                        self.assertTrue(math.isclose(u, float(q[k]), rel_tol=1.e-10, abs_tol=1.e-10), (d, a, t, k))
                    hard[t] = max(hard[t], result["Q"])
                    gate = max(hard[t], result["P"])
                    self.assertEqual(int(q["feasible"]), gate <= 1+1.e-10)
                    self.assertEqual(int(q["strict"]), max(gate, result["Z"]) <= 1+1.e-10)
                for field, selected in (("feasible", "chosen"), ("strict", "dual")):
                    pick, = [q for q in rows if int(q[selected])]
                    bank = [q for q in rows if int(q[field])]
                    self.assertIn("full", {q["tag"] for q in bank})
                    self.assertEqual(pick, min(bank, key=lambda r: tuple(float(r[k]) for k in ("score", *DIMS))))
                    self.assertEqual(int(pick["worseL"]), 0)
                    if field == "strict":
                        self.assertEqual(int(pick["worseF"]), 0)
                    else:
                        self.assertEqual(int(pick["front"]), 1)

    def test_layouts(self):
        bank = load(DATA/"coop_shortlist.npz")
        self.assertEqual(len(bank), 36)
        for stem, stage, mode in (("accepted", "panel", "standard"), ("verified", "supported", "standard"),
                                  ("strict", "panel", "strict")):
            layouts = load(DATA/f"coop_{stem}.npz")
            self.assertEqual(len(layouts), 18)
            for r in records("outcomes"):
                if (r["stage"], r["mode"]) != (stage, mode):
                    continue
                d, a, t = r["device"], r["arm"], r["tag"]
                pair = frozen()[d, t] if t in STARTS else bank[d, a+"_"+t]
                self.assertEqual(geometry_id(*layouts[d, a]), r["key"])
                for v, w in zip(layouts[d, a], pair, strict=True):
                    np.testing.assert_array_equal(v, w)
        self.assertEqual(sum(STRIP[:-1] == 0), 9)
        cloak = "circ_cloak"
        for a in ("coop", "peak"):
            r, = [q for q in records("search") if q["device"] == cloak and q["arm"] == a and q["slot"] == "trial"]
            x, y = frozen()[cloak, r["start"]]
            u, v = bank[cloak, a+"_trial"]
            ix = np.flatnonzero((x != u) | (y != v).any(axis=-1))
            self.assertTrue((STRIP[ix] <= 2).all())
            self.assertTrue(any(k in SEEDS for k in ix))
            self.assertTrue(any(STRIP[k] == 1 for k in ix))

    def test_replay(self):
        data = gather()
        log = records("replay")
        self.assertEqual(len(log), 3168)
        self.assertEqual(Counter(Counter(r["group_checksum"] for r in log).values()), {6: 528})
        self.assertEqual(len({(r["device"], r["arm"], r["mesh"], r["source"]) for r in log}), len(log))
        for q in log:
            self.assertEqual(q["key"], data[q["device"], q["arm"], int(q["mesh"]), "nominal"]["key"])
            for k in ("flux", "residual", "symmetry"):
                self.assertTrue(0 <= float(q[k]) < 1.e-7)
        for d, v, m in product(ORDER, SOURCES, MESHES):
            sub = [data[d, v, m, s] for s in ALL]
            self.assertEqual(Counter(r["method"] for r in sub), {"MAC": 5, "gap_from_MAC": 9, "prediction": 43})
            for r in sub:
                self.assertGreaterEqual(min(r["width_um"], r["clearance_um"]), 80.-1.e-8)
                if r["method"] == "prediction":
                    self.assertEqual(r["L"], float(r["estimate_L"]))
        self.assertEqual(len(records("transfer")), 288)
        self.assertEqual(len(records("pairs")), 4104)

    def test_fixed_lid(self):
        data = gather()
        c, p = records("continuous"), records("monotone")
        self.assertEqual((len(c), len(p)), (144, 48))
        proofs = {r["code"]: r for r in p}
        with np.load(DATA/"coop_continuous.npz") as fields, np.load(DATA/"coop_observations.npz") as obs:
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
                for s in STAGES["supported"]:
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


    def test_probe(self):
        self.assertEqual(len(records("probe_cost")), 972)
        self.assertEqual(len(records("ties")), 576)
        self.assertEqual(len(records("probe")), 864)
        index = {}
        for q in records("probe"):
            index.setdefault((q["device"], q["arm"], int(q["mesh"]), q["scenario"]), []).append(q)
        with np.load(DATA/"coop_probe.npz") as z, np.load(DATA/"coop_observations.npz") as states:
            for d, a in product(ORDER, ARMS):
                center = states[f"{d}__{a}_full_00__z"]
                step = states[f"{d}__{a}_full_05__tangent"]-center
                for j, m in enumerate(MESHES):
                    for k, w in enumerate(("nominal", "mix_minus_1640", "plus5")):
                        p = f"{d}__{a}__{w}__M{m}__"
                        i = 6*j+2*k
                        np.testing.assert_array_equal(z[p+"z"], center[i:i+2])
                        np.testing.assert_array_equal(z[p+"dz"], step[i:i+2])
                        self.assertEqual(len(np.unique(z[p+"cells"])), 2)
                        for n, h in enumerate(STEPS):
                            high, low = z[p+"corners"+str(n)]
                            fd = (high-low)/(2*h)
                            for r in range(2):
                                q, = [q for q in index[d, a, m, STATES[k*2+r]] if float(q["step"]) == h]
                                self.assertAlmostEqual(float(q["err_z"]), max(abs(fd[r]-step[i+r])), delta=1.e-13)
        for r in records("ties"):
            self.assertAlmostEqual(abs(float(r["derivative"])-float(r["fd"])), float(r["error"]))
            self.assertGreaterEqual(float(r["derivative"])+float(r["opposite"]), -1.e-13)
        for family, keys in (("probe", ("err_z", "err_L", "err_F")), ("virtual_fd", ("error",))):
            q = records(family)
            for col in keys:
                envelope = [max(float(r[col]) for r in q if float(r["step"]) == h) for h in STEPS]
                self.assertLess(min(envelope[1:]), envelope[0])

    def test_sensitivity(self):
        levels = records("paths")
        self.assertGreater(len(levels), 0)
        for d, a, stage, k in product(ORDER, (*ARMS, "union"), STAGES, ("W", "N", "S", "score")):
            q = [r for r in levels if (r["device"], r["arm"], r["stage"], r["criterion"]) == (d, a, stage, k)]
            self.assertEqual(float(q[0]["epsilon"]), 0.)
            self.assertTrue((np.diff([float(r[k]) for r in q]) <= 1.e-13).all())
            self.assertTrue((np.diff([int(r["count"]) for r in q]) >= 0).all())

    def test_reproduce_tables(self):
        self.assertEqual(json.loads((DATA/"coop_evidence.json").read_text(encoding="utf8")), evidence())
        from .coop_derivative import differences, estimates
        output = generate()
        output.update(virtual_fd=differences(), virtual_prediction=estimates())
        for name, generated in output.items():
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
