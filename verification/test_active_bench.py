"""Offline audits for the fixed-pool acquisition benchmark. No solver or raw cache."""
from collections import Counter
from itertools import combinations
import unittest
from unittest.mock import patch

import numpy as np

from . import active_bench as b


def read(name):
    return b.read(b.DATA/f"active_bench_{name}.csv")


class Acquisition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = {(panel,p.d):p for panel in b.PANELS for p in b.released(panel)}
        cls.answers = {panel:b.sealed(panel) for panel in b.PANELS}

    def test_blind_forecast_and_truth(self):
        # The two independent prior audit tables also check the velocity conversion.
        source = {("fixed",r["device"],r["key"],r["scenario"],r["mesh"],r["metric"]):r
                  for r in b.records("validation")}
        source.update({("post",r["device"],r["key"],r["scenario"],r["mesh"],r["metric"]):r
                       for r in b.records("stress_pairs") if r["kind"]=="active"})
        points = read("points")
        self.assertEqual(Counter(r["panel"] for r in points),{"fixed":408,"post":272})
        for q in points:
            row = source[tuple(q[k] for k in ("panel","device","key","scenario","mesh","metric"))]
            for a,c in (("est_delta","pred"),("delta","actual")):
                self.assertAlmostEqual(float(row[a]),float(q[c]),10)
            self.assertAlmostEqual(float(q["upper"])-float(q["pred"]),float(row["reserve"]),10)
        for p in self.tasks.values():
            self.assertEqual(sum(len(v) for v in p.aliases),7)
            self.assertEqual(p.n,4 if p.d=="comp_conc" else 6)
            self.assertEqual(len(set(p.keys)),p.n+1)
            self.assertEqual(len(p.ref),40 if p.panel=="fixed" else 44)
            for group in p.aliases[1:]:
                for m in b.MESHES:
                    for s in p.states:
                        ys = [b.lf(self.answers[p.panel][p.d,v,m,s]) for v in group]
                        self.assertTrue(np.allclose(ys,ys[0],rtol=0.,atol=1.e-12))

    def test_no_hidden_label_in_public_or_prefix(self):
        # Poison all held-out levels in the public reader. Replace every unpurchased answer
        # by an exception in the scheduler. Prefix traces must remain identical.
        get = b.records
        for panel in b.PANELS:
            def poisoned(name):
                legal = ("panel","critical") if panel=="fixed" else ("panel","extra","critical","stress")
                self.assertIn(name,legal)
                rows = get(name)
                if name==("critical" if panel=="fixed" else "stress"):
                    return [q if q["variant"]==b.H else dict(q,L="masked",F="masked") for q in rows]
                return rows

            with patch.object(b,"records",poisoned):
                visible = list(b.released(panel))
            for x in visible:
                source = self.tasks[panel,x.d]
                np.testing.assert_array_equal(x.centre,source.centre)
                np.testing.assert_array_equal(x.inherited,source.inherited)
                for method in b.METHODS[:-1]:
                    read_count = []
                    def query(i,j):
                        self.assertNotIn((i,j),read_count)
                        read_count.append((i,j))
                        return b.answer(source,self.answers[panel],i,j)

                    emitted = set()
                    for t,state,action,reason in b.replay(x,method,query):
                        self.assertEqual(len(read_count),t)
                        self.assertEqual(emitted,set(read_count))
                        if action is not None:
                            self.assertNotIn(action,emitted)
                            emitted.add(action)
                    self.assertEqual(len(emitted),x.budget)

    def test_oracle_matches_prior_release(self):
        full = {}
        for panel,label,stage in (("fixed","profiles","verified"),("post","stress_profiles","supported22")):
            for q in b.records(label):
                if q["arm"]=="union" and q["stage"]==stage:
                    full[panel,q["device"],q["variant"]] = q
        for x in read("oracle"):
            for v in x["aliases"].split():
                y = full[x["panel"],x["device"],v]
                self.assertEqual(x["key"],y["key"])
                self.assertEqual(x["accepted"],y["guarded"])
                for k in (*b.DIMS,"score"):
                    self.assertAlmostEqual(float(x[k]),float(y[k]),10)

    def test_box_and_nested_hard_limits(self):
        rng = np.random.default_rng(10421)
        for p in self.tasks.values():
            low,mid,high = b.bounds(p,p.centre,np.zeros((p.n,p.k),bool))
            for _ in range(5):
                x = p.centre+rng.uniform(-p.lower,p.upper,p.centre.shape)
                y = b.assess(p,x)
                self.assertTrue(np.all(low.score <= y.score+1.e-11))
                self.assertTrue(np.all(y.score <= high.score+1.e-11))
                if b.certificate((low,mid,high)):
                    self.assertEqual(b.decision(y,y.ok)[0],b.decision(mid,high.ok)[0])
                self.assertTrue(np.all(high.ok <= y.ok))
                self.assertTrue(np.all(y.ok <= low.ok))
            self.assertTrue(np.allclose(low.terms[0],high.terms[0]))
            self.assertAlmostEqual(low.score[0],2.93)

    def test_random_expectation_and_attainability(self):
        # Exhaust every subset of the post panel on the four distinct concentrator layouts.
        p = self.tasks["post","comp_conc"]
        answers = np.array([[b.answer(p,self.answers["post"],i,j)
                             for j in range(p.k)] for i in range(p.n)])
        truth = b.assess(p,answers)
        exact = list(b.random_exact(p,answers,truth))
        limits = [q for q in read("limits") if q["panel"]==p.panel and q["device"]==p.d]
        for t,row in enumerate(exact):
            cases = []
            for sample in combinations(range(p.budget),t):
                mask = np.zeros(p.budget,bool)
                mask[list(sample)] = True
                mask = mask.reshape(p.n,p.k)
                central = np.where(mask[...,None,None],answers,p.centre)
                _,m,h = b.bounds(p,central,mask)
                cases.append(b.result(m,h.ok,truth))
            self.assertEqual(len(cases),row["draws"])
            for k in cases[0]:
                self.assertAlmostEqual(sum(q[k] for q in cases)/len(cases),row[k],11)
            self.assertEqual(sum(q["hit"] for q in cases),int(limits[t]["top_subsets"]))
            self.assertEqual(min(q["fn"] for q in cases),int(limits[t]["min_fn"]))

    def test_reproduction(self):
        tables = b.tables()
        for name,rows in tables.items():
            for a,r in zip(rows,read(name),strict=True):
                self.assertEqual(a.keys(),r.keys())
                for k,x in a.items():
                    if isinstance(x,(float,np.floating)):
                        self.assertAlmostEqual(x,float(r[k]),10)
                    else:
                        self.assertEqual(str(x),r[k])
        self.assertEqual(len(tables["sweep"]),6*len(b.COSTS)*3*4)
        for q in tables["trace"]:
            self.assertEqual(q["mac"],2*q["queries"])
            self.assertEqual(q["fixed_mac"],12 if q["panel"]=="fixed" else 8)
            if q["queries"]==q["saturation"]:
                self.assertEqual(q["hit"],1)
                self.assertEqual(q["error"],0)
                self.assertEqual(q["fp"]+q["fn"],0)
                self.assertAlmostEqual(q["regret"],0.,12)


if __name__ == "__main__":
    unittest.main()
