"""Offline independent action, tail-risk, support and geometry checks."""
from collections import Counter
from itertools import combinations
import unittest
import numpy as np
from .active_model import (ORDER,NEW,STARTS,ALL,DATA,LEVELS,TRAIN,rows,load,prior,frozen,geometry_id,
                           shocks,EPS,grade)
from .active_mac import source
from .active_protocol import HIDDEN, PAID, AVAILABLE
from .test_reserve_search import FIRST,LOCAL


class Design(unittest.TestCase):
    def test_budget(self):
        counts={"search":240,"training":756,"train_front":42,"errors":1296,"panel":4788,"gap":288,
                "factors":2880,"updates":240,"replay":3696,"mac":336,"calibration":1428}
        for label,n in counts.items():
            items=rows(label)
            self.assertEqual(len(items),n)
            self.assertEqual(Counter(q["device"] for q in items),dict.fromkeys(ORDER,n//6))
        for name in ("factors","mac","replay","updates"):
            for q in rows(name):
                if name=="mac":
                    self.assertLess(max(float(q["residual_"+k]) for k in "xy"),1.e-7)
                    self.assertTrue(float(q["ndof"])<float(q["nnz"]))
                elif name=="updates":
                    self.assertEqual(int(q["columns"]),38)
                    self.assertTrue(np.isfinite(float(q["residual"])))
                else:
                    self.assertLess(float(q["residual"]),1.e-7)
        self.assertEqual(len(set(r["group_checksum"] for r in rows("replay"))),528)

    def test_rank_and_envelope(self):
        records=rows("search")
        prior_pool={q["key"] for q in prior("checked")}
        for d in ORDER:
            ref=[q for q in prior("transfer") if q["device"]==d]
            by_key={}
            for q in ref:
                by_key.setdefault(q["key"],{})[q["metric"]]=float(q["extended"])-float(q["pred"])
            self.assertEqual(len(shocks(d)),len(by_key))
            for anchor,v in zip((*STARTS,"feedback"),NEW,strict=True):
                menu=[q for q in records if q["device"]==d and q["center"]==anchor]
                self.assertEqual([(q["rule"],int(q["radius"])) for q in menu],list(LOCAL if v=="refine" else FIRST))
                for q in menu:
                    z=[max(0.,max(float(q[j])+e[j] for j in ("DL","DF"))-EPS) for e in by_key.values()]
                    tail=sum(sorted(z)[-2:])/2
                    self.assertAlmostEqual(min(t+sum(max(0.,u-t) for u in z)/2 for t in z),tail,12)
                    self.assertAlmostEqual(float(q["risk"]),tail,12)
                    self.assertAlmostEqual(float(q["price"]),float(q["score"])+.8*tail+
                                           9*max(0.,float(q["hard"])-1.),11)
                chosen,=[q for q in menu if q["slot"]]
                self.assertEqual(chosen["slot"],v)
                self.assertNotIn(chosen["key"],prior_pool)
                prior_pool.add(chosen["key"])
        self.assertEqual(len({q["key"] for q in records if q["slot"]}),24)

    def test_edits_and_r6(self):
        designs=load(DATA/"active_candidates.npz")
        nominees=load(DATA/"active_shortlist.npz")
        anchors={**frozen(),**nominees}
        steps={}
        for q in rows("steps"):
            steps.setdefault((q["device"],q["variant"]),[]).append((int(q["cell"]),int(q["dest"])))
        self.assertEqual(len(nominees),24)
        with (np.load(DATA/"guard_domain.npz") as f,np.load(DATA/"active_observations.npz") as ob,
              np.load(DATA/"active_finite.npz") as finite):
            for q in rows("search"):
                d,c=q["device"],q["variant"]
                a,p=[x.copy() for x in anchors[d,q["anchor"]]]
                sid,params=f[d+"__sid"],f[d+"__params"]
                edits=steps.get((d,c),[])
                self.assertEqual(len(edits),int(q["radius"]))
                self.assertEqual(len({x[0] for x in edits}),len(edits))
                for i,j in edits:
                    a.flat[i]=sid[j]
                    p.reshape(-1,9)[i]=params[j]
                self.assertEqual(geometry_id(a,p),q["key"])
                self.assertEqual(geometry_id(*designs[d,c]),q["key"])
                if q["slot"]:
                    self.assertEqual(geometry_id(*nominees[d,q["slot"]]),q["key"])
                goal=ob[d+"__goal"]
                vals=grade(d,ob[d+"__"+c+"__z"],goal)
                for k,v in vals.items():
                    self.assertAlmostEqual(float(q[k]),v,10)
                if int(q["index"])>=8:
                    prefix=d+"__"+q["center"]+"__"
                    j=int(finite[prefix+"picked"][int(q["index"])-8])
                    seq=[(r,) for r in range(6)]+list(combinations(range(6),2))
                    self.assertEqual(finite[prefix+"finite"].shape,(21,18,7))
                    self.assertEqual(int(finite[prefix+"admissible"][j]),1)
                    np.testing.assert_equal(finite[prefix+"edits"][list(seq[j])],np.array(edits))

    def test_process_and_support(self):
        panel=rows("panel")
        observed={(q["device"],q["tag"],int(q["mesh"]),q["scenario"]):q for q in rows("training")}
        for q in panel:
            d,v,m,s=q["device"],q["variant"],int(q["mesh"]),q["scenario"]
            self.assertEqual(source(s),q["source"])
            self.assertEqual(q["method"]=="direct",(m,s) in LEVELS["direct"])
            if (m,s) in TRAIN:
                x=observed[d,v,m,s]
                self.assertEqual(x["key"],q["key"])
                for k in ("L","E","F","J","b"):
                    self.assertAlmostEqual(float(x[k]),float(q[k]),11)
            if q["anchor"]!="nominal":
                self.assertIn(q["anchor"],["mix_minus_1640","mix_plus_1640"])
                self.assertTrue(q["source"].startswith(q["anchor"][:-5]))
            else:
                if q["method"]=="prediction":
                    self.assertEqual(q["prior_L"],q["L"])
        for d in ORDER:
            self.assertEqual(len(set(AVAILABLE[d])|set(PAID)|set(HIDDEN[d])),44)
        for q in rows("gap"):
            if int(q["passed"]):
                self.assertLess(float(q["cover_upper"]),EPS)
            else:
                self.assertGreater(float(q["sample_max"]),EPS)

    def test_geometry(self):
        bank=load(DATA/"active_candidates.npz")
        qa=rows("qa")
        self.assertEqual(len(qa),7200)
        self.assertEqual(len({(q["device"],q["variant"],q["geometry"]) for q in qa}),7200)
        hashes={k:geometry_id(*x) for k,x in bank.items()}
        for q in qa:
            self.assertEqual(hashes[q["device"],q["variant"]],q["layout_sha256"])
            self.assertTrue(int(q["qa_ok"]) and int(q["strict_ok"]))
            self.assertGreaterEqual(min(float(q[k]) for k in ("h_min_um","g_min_um")),80.-1.e-8)
