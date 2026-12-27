"""Independent archive, budget, signed response and stopping checks. No external solver."""
from collections import Counter, defaultdict
import json
import math
import unittest
import numpy as np
from . import restore_study as st, restore_analysis as study
from . import restore_archive as ar, restore_forecast as fc, restore_decision as dec, restore_measure as me
from . import restore_search as se, restore_mac as rm
from .stop_model import DATA,ORDER,load,geometry_id,DIMS,EPS,TOL,rows as prior


class Restore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.direct=fc.lookup(fc.rows("direct"))
        cls.fore=fc.lookup(fc.rows("forecast"))
        cls.controls=fc.lookup(fc.rows("controls"))
        cls.checks=fc.rows("screen")
        cls.truth=fc.rows("truth")

    def test_provenance(self):
        for name,f in (("protocol",st.protocol),("evidence",st.evidence)):
            self.assertEqual(json.loads((DATA/f"restore_{name}.json").read_text(encoding="utf8")),
                             json.loads(json.dumps(f())))

    def test_geometries(self):
        a=load(DATA/"restore_candidates.npz")
        b=load(DATA/"restore_designs.npz")
        plans=fc.rows("search")
        self.assertEqual((len(a),len(b),len(plans),len(self.checks)),(216,66,216,48))
        self.assertEqual(Counter(x["device"] for x in plans),dict.fromkeys(ORDER,36))
        self.assertEqual(Counter((p["device"],p["layout"]) for p in fc.rows("steps")),
                         {(q["device"],q["layout"]):int(q["radius"]) for q in plans})
        for q in plans:
            self.assertEqual(geometry_id(*a[q["device"],q["layout"]]),q["key"])
        qa=fc.rows("qa")
        self.assertEqual(len(qa),6480)
        self.assertTrue(all(int(q["strict_ok"]) and int(q["qa_ok"]) for q in qa))
        self.assertEqual(Counter(q["device"] for q in qa),dict.fromkeys(ORDER,1080))
        self.assertEqual(len(self.direct),66*146)
        for (d,v),pair in b.items():
            key=geometry_id(*pair)
            self.assertTrue(all(self.direct[d,v,g,s]["key"]==key for g,s in me.PANEL))

    def test_nomination_and_drifts(self):
        data=list(study.drift())
        self.assertEqual(len(data),48*8)
        nom=fc.lookup(fc.rows("nominal"))
        self.assertEqual(len(nom),48*20)
        for q in data:
            z=nom[q["device"],q["variant"],q["mesh"],q["scenario"]]
            self.assertAlmostEqual(q["actual"],fc.fields(q["device"],z)[1],places=10)
        for d in ORDER:
            for arm in se.ARMS:
                p=[r for r in self.checks if r["arm"]==arm and r["device"]==d]
                self.assertEqual(len({q["key"] for q in p}),4)
                def key(q):
                    return max(0.,float(q[arm+"_checked_gate"])-1.-TOL),float(q[arm+"_checked_price"]),q["key"]
                for j,q in enumerate(sorted(p,key=key)):
                    self.assertEqual(int(q["rank"]),j+1)
                    self.assertEqual(int(q["full"]),int(j<2))

    def test_r6_ledger(self):
        data=fc.rows("factors")
        logs=fc.rows("replay")
        self.assertEqual(len(data),6*3*(24+144))
        self.assertEqual(len(logs),6*4*88)
        for d in ORDER:
            rows=[q for q in data if q["device"]==d]
            self.assertEqual(len(rows)+4*88,856)
            self.assertEqual(sum(int(q["columns"]) for q in rows)+704,2636)
            for arm in se.ARMS:
                sub=[q for q in rows if q["stage"]!="assemble" or
                     (int(q["index"])<6)==(arm=="coupled")]
                self.assertEqual(len(sub)+2*88,464)
                self.assertEqual(sum(int(q["columns"]) for q in sub)+352,1852)
        for q in [*data,*logs,*fc.rows("costs")]:
            self.assertLess(float(q["residual"]),1.e-7)

    def test_panel_and_signed_metrics(self):
        self.assertEqual(len(me.PANEL),len(set(me.PANEL)))
        self.assertEqual(len(me.KNOWN),44)
        self.assertEqual(sorted([*me.KNOWN,*(i for t in me.BLOCKS for i in me.GROUPS[t])]),list(range(146)))
        self.assertEqual(len(self.controls),12)
        for (d,v,g,s),r in self.direct.items():
            c=np.array([float(r["C"+j]) for j in ("xx","xy","yx","yy")]).reshape(2,2)
            A=se.rb.region(d)[2]
            self.assertGreater(np.linalg.det(c),0.)
            j=np.linalg.norm(c-A,2)
            self.assertAlmostEqual(j,float(r["J"]),places=10)
            self.assertAlmostEqual(math.hypot(float(r["E"]),j),float(r["L"]),places=10)
            a,b,c1,e=c.ravel()
            theta=math.degrees(math.atan2(c1-b,a+e))
            self.assertAlmostEqual(theta,float(r["angle_deg"]),places=10)
            self.assertAlmostEqual(math.sqrt(a*e-b*c1),float(r["gain"]),places=10)
            self.assertAlmostEqual(abs(fc.fields(d,r)[1]),float(r["F"]),places=10)
            self.assertEqual(r["source"],rm.mac.source(s))

    def test_masks_and_census(self):
        for mode,counts in zip(me.MODES,((114,114),(114,114),(146,134),(146,134),(146,146),(114,114)),strict=True):
            self.assertEqual(tuple(sum(x) for x in me.support(mode)),counts)
        history={(r["device"],r["variant"]):r for r in prior("truth")}
        self.assertEqual(len(self.truth),6*2*9*6)
        for q in self.truth:
            d,v,mode=q["device"],q["variant"],q["mode"]
            if v in rm.OLD and mode=="legacy":
                u=history[d,v]
                for k in (*DIMS,"score","feasible"):
                    self.assertAlmostEqual(float(q[k]),float(u[k]),places=10)
            if mode!="coupled":
                continue
            a={k:self.direct[d,v,*k] for k in me.PANEL}
            b={k:self.direct[d,me.H,*k] for k in me.PANEL}
            self.assertAlmostEqual(float(q["X"]),max(float(r["L"])/float(b[k]["L"])
                                   for k,r in a.items() if k[1]=="plus5_short160"),places=11)
            nom=max(float(a[g,"nominal"]["F"])/float(self.controls[d,"fab",g,"nominal"]["F"])
                    for g in rm.FINE)
            self.assertAlmostEqual(nom,float(q["fine_ratio"]),places=11)
            if nom>1+TOL:
                self.assertFalse(int(q["feasible"]))
            for j in ("L","F"):
                val=max(fc.number(d,k[1],j,r[j])-fc.number(d,k[1],j,b[k][j]) for k,r in a.items()
                        if k[0] in rm.FINE or r["source"] not in rm.WATCH)
                self.assertAlmostEqual(val,float(q["D"+j]),places=9)

    def test_blind_forecast(self):
        fresh=fc.lookup(fc.predict())
        self.assertEqual(set(fresh),set(self.direct))
        for k,q in fresh.items():
            for j in ("L","F","b","signed","unsigned_F","loF","loL","hiL","hiF"):
                self.assertAlmostEqual(float(q[j]),float(self.fore[k][j]),places=9)
            if int(q["direct"]):
                self.assertAlmostEqual(q["F"],float(self.direct[k]["F"]),places=10)

    def test_release_and_paths(self):
        from . import restore_release as release
        self.assertEqual(len(list(release.verify_nominal())),912)
        bank=load(DATA/"restore_accepted.npz")
        actual=list(release.accepted())
        self.assertEqual(len(actual),4)
        self.assertEqual(set(bank),{(q["device"],q["variant"]) for q,p in actual})
        for q,p in actual:
            self.assertEqual(geometry_id(*bank[q["device"],q["variant"]]),q["key"])
            self.assertTrue(int(q["strict_ok"]))
        self.assertEqual(len(list(release.screen_audit())),480)
        path=list(release.surgery())
        self.assertEqual(len(path),8)
        for q in path:
            self.assertAlmostEqual(q["edit918"]+q["edit485_after918"]+q["remainder"],q["delta_MAC"])
        self.assertEqual(sum(q["reason"]=="risk" for q in fc.rows("partial")),len(list(release.witness())))

    def test_physical_cost(self):
        data=list(study.physical(fc.rows("costs")))
        self.assertEqual(sum(q["distinct"] for q in data if q["role"]=="new"),2840)
        new={q["mesh"]:q["systems"] for q in data if q["role"]=="new"}
        self.assertEqual(sum(new.values()),2846)
        self.assertEqual(set(new),set(study.GRIDS))

    def test_actual_gate_survival(self):
        data=list(study.drift())
        for arm,n in zip(("coupled","coarse"),(3,0),strict=True):
            group=defaultdict(list)
            for q in data:
                if (q["device"],q["arm"],q["scenario"])==("comp_rot",arm,"nominal") and q["mesh"]>40:
                    cap=float(self.controls["comp_rot","fab",q["mesh"],"nominal"]["F"])
                    group[q["variant"]].append(abs(q["actual"])<=cap*(1+TOL))
            self.assertEqual(sum(map(all,group.values())),n)
        for d in ("comp_conc","circ_conc"):
            self.assertFalse(any(int(q["feasible"]) for q in self.truth if q["device"]==d and
                                 q["mode"] in ("strict","coupled")))

    def test_empty_and_risk(self):
        self.assertTrue(dec.risk_check([1.]*8,43,8.5))
        self.assertFalse(dec.risk_check([1.]*8,43,43.))
        self.assertEqual(dec.LEVEL,960)
        self.assertEqual(len(fc.rows("repeated")),216)
        checks={(q["device"],q["arm"],q["mode"],q["policy"]):q for q in fc.rows("decisions")}
        for d in ORDER:
            for arm in se.ARMS:
                for mode in st.EVAL:
                    vs=st.pool(d,arm,self.checks)
                    caps=st.ceiling(d,self.controls)
                    tab=st.truth(d,arm,vs,self.direct,caps,mode)
                    fresh=st.compare(d,arm,mode,vs,tab,self.direct,self.fore,caps,1)
                    for q in fresh["decisions"]:
                        z=checks[d,arm,mode,q["policy"]]
                        for j in ("mac","risk","failure","variant","empty","score_cut","miss"):
                            self.assertEqual(str(q[j]),z[j])
                        self.assertLessEqual(q["mac"],1030)
                        self.assertEqual(bool(q["empty"]),me.best(tab.values()) is None)
                        if q["policy"]=="census":
                            self.assertEqual([q["m"+str(g)] for g in study.GRIDS],[442,442,73,73])
                        if q["empty"]:
                            self.assertEqual(q["risk"]+q["score_cut"]+q["dominated"],0)
                        else:
                            self.assertTrue(tab[q["variant"]]["feasible"])


if __name__=="__main__":
    unittest.main()
