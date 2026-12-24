"""Independent checks of the frozen post-selection comparisons."""
import unittest
import numpy as np
from .reserve_analysis import (ORDER, MESHES, ARMS, STARTS, VARIANTS, DIMS, TOL, EPS, records, cases,
                               calibration, scale)
from .reserve_stress import ACTIVE, BG, EXTRA, map_digest, check_active
from .reserve_recheck import tables


class ActiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.initial = {(q["device"], q["variant"], int(q["mesh"]), q["scenario"]): q for q in records("checked")}
        cls.actual = {(q["device"], q["variant"], int(q["mesh"]), q["scenario"]): q for q in records("stress")}

    def test_sources(self):
        check_active()
        costs = records("stress_mac")
        self.assertEqual((len(costs), len(self.actual)), (258,230))
        want = {(d, v, m, s) for d in ORDER for s in ACTIVE[d] for v in (BG, *VARIANTS) for m in MESHES}
        want.update((d, v, m, "expand50") for d, tags in EXTRA.items() for v in tags for m in MESHES)
        for x in costs:
            d, v, m, s = i = x["device"], x["variant"], int(x["mesh"]), x["state"]
            want.remove(i)
            self.assertTrue(0 <= float(x["residual"]) < 1.e-7)
            self.assertTrue(0. < float(x["seconds"]) < np.inf)
            self.assertTrue(int(x["ndof"]) < int(x["nnz"]))
            h, g = ((1640, 80) if s == "mix_minus_1640_80" else
                    (1640, 0) if s == "height1640" else (1600, 0))
            self.assertEqual((int(x["height_um"]),int(x["gap_um"])),(h,g))
            self.assertAlmostEqual(float(x["drag"]), 12.*(800./(h+g))**2, 12)
            if "random" in s:
                signs = np.random.default_rng(984301+int(s[-1])).permutation([1,-1]*1250)
                offset = signs*(-2 if s.startswith("minus") else 2)
            else:
                b = dict(mix_minus_1640_80=-5, mix_outer=2, mix_inner=-2, mix_minus=-5).get(s,0)
                offset = np.full(2500,b)
            self.assertEqual(map_digest(offset),x["map_sha256"])
            if v != BG:
                self.assertEqual(x["key"], self.initial[i]["key"])
                self.assertEqual(x["key"], self.actual[i]["key"])
                self.assertEqual(self.initial[i]["method"], "prediction")
        self.assertFalse(want)

    def test_pairs(self):
        r = records("stress_pairs")
        self.assertEqual(len(r),460)
        for q in r:
            d, v, m, s, k = q["device"], q["variant"], int(q["mesh"]), q["scenario"], q["metric"]
            for tab, field in ((self.initial, "est_delta"),(self.actual,"delta")):
                def magnitude(tag):
                    z = float(tab[d,tag,m,s][k])
                    return abs(np.exp(1j*np.radians(z))-1) if k == "F" and d.endswith("rot") else z
                value = scale(s)*(magnitude(v)-magnitude("inc"))
                self.assertAlmostEqual(value,float(q[field]),10)
            b = 0. if v == "inc" else calibration(d)[0][int(k=="F")]
            self.assertEqual(int(q["covered"]), int(float(q["delta"])-float(q["est_delta"]) <= b+10*TOL))
            self.assertEqual(int(q["guarded"]), int(float(q["est_delta"])+b <= EPS+10*TOL))

    def test_cloak_followup(self):
        from .reserve_analysis import geometry_id, load, DATA
        from .reserve_duel import audit, D, TAGS, STATE
        meta = records("followup_mac")
        self.assertEqual(len(meta), 8)
        signed = 2*np.random.default_rng(984304).permutation([1,-1]*1250)
        self.assertEqual({r["map_sha256"] for r in meta}, {map_digest(signed)})
        self.assertLess(max(float(x["residual"]) for x in meta), 1.e-7)
        direct = {**self.actual, **{(q["device"],q["variant"],int(q["mesh"]),q["scenario"]):q
                                   for q in records("followup")}}
        layouts = load(DATA/"reserve_duel.npz")
        self.assertEqual(set(layouts), {(D, v) for v in TAGS})
        source = records("duel_points")
        self.assertEqual(len(source),342)
        allowed = {*ACTIVE[D],STATE,"expand50"}
        for q in source:
            v,m,s = q["variant"],int(q["mesh"]),q["scenario"]
            actual = direct if s in allowed else self.initial
            self.assertEqual(q["key"],geometry_id(*layouts[D,v]))
            if s in allowed:
                self.assertEqual(q["method"],"MAC")
            for j,k in enumerate(("L","F")):
                value = float(actual[D,v,m,s][k])
                ref = float(actual[D,"inc",m,s][k])
                self.assertAlmostEqual(float(q[k]),value,11)
                b = calibration(D)[0][j] if q["method"]=="prediction" and v!="inc" else 0.
                self.assertAlmostEqual(float(q["upper_"+k]),scale(s)*(value-ref)+b,10)
        summary,points = audit()
        self.assertEqual(len(points),len(source))
        for q,y in zip(records("duel"),summary,strict=True):
            self.assertEqual(q["variant"],y["variant"])
            self.assertAlmostEqual(float(q["score"]),y["score"],11)
            if q["count"]=="24" and q["stage"]=="hybrid":
                labels = [x for x in source if x["variant"]==q["variant"]]
                self.assertEqual(sum(x["method"]=="prediction" for x in labels),66)
                for k in ("upper_L","upper_F"):
                    self.assertAlmostEqual(max(float(x[k]) for x in labels),float(q[k]),11)

    def test_reassess(self):
        old = {(q["device"],q["arm"]): q for q in records("outcomes") if q["stage"]=="panel"}
        profiles = records("stress_profiles")
        outcomes = records("stress_outcomes")
        self.assertEqual((len(profiles),len(outcomes)),(288,48))
        for w in outcomes:
            d, a, s = w["device"], w["arm"], w["stage"]
            group = [q for q in profiles if (q["device"],q["arm"],q["stage"])==(d,a,s)]
            self.assertEqual(len(group),9 if a=="union" else 5)
            ok = []
            for q in group:
                v = q["variant"]
                covered = set(cases(d,"verified")) | {(m,t) for t in ACTIVE[d] for m in MESHES}
                points = covered if s == "supported22" else set(cases(d,"panel"))
                self.assertEqual(len(points),44 if s=="supported22" else 114)
                def obs(m,t):
                    # Uniform expansion is a separate partial test and cannot affect the comparison.
                    return (self.actual if t in ACTIVE[d] else self.initial)[d,v,m,t]
                self.assertAlmostEqual(max(float(obs(m,t)["L"]) for m,t in points),float(q["W"]),11)
                for k in ("L","F"):
                    upper = max(float(self.initial[d,v,m,t]["upper_"+k]) for m,t in points if t not in ACTIVE[d])
                    extra = [float(p["delta"]) for p in records("stress_pairs") if p["device"]==d
                             and p["variant"]==v and p["metric"]==k and p["kind"]=="active"]
                    self.assertEqual(len(extra),4)
                    self.assertAlmostEqual(max(upper,max(extra)),float(q["upper_"+k]),11)
                if float(q["hard"]) <= 1+TOL and max(float(q["upper_"+k]) for k in ("L","F")) <= EPS+10*TOL:
                    ok.append(q)
            self.assertEqual(w["previous"],old[d,a]["variant"])
            self.assertEqual(int(w["previous_pass"]), int(w["previous"] in {q["variant"] for q in ok}))
            winner = min(ok,key=lambda q:tuple(float(q[k]) for k in ("score",*DIMS)))
            self.assertEqual(w["key"],winner["key"])
            self.assertEqual(w["front"],"1")
            for q in ok:
                self.assertEqual(int(q["front"]), int(not any(
                    all(float(x[k]) <= float(q[k]) for k in DIMS) and any(float(x[k]) < float(q[k]) for k in DIMS)
                    for x in ok)))
        for name, data in tables().items():
            for x,y in zip(data,records(name),strict=True):
                for k in ("variant","key","guarded"):
                    self.assertEqual(str(x[k]),y[k])
