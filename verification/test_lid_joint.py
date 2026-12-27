"""Offline validation using stored statistics and fingerprints only."""
import json
import unittest
import numpy as np
from . import lid_risk as risk, lid_study as study, lid_states as st, lid_batch as lb
from . import lid_vertical as vert, lid_evidence as proof, lid_bounds as bd
from .lid_study import md, me, lm


class Joint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank=st.load_bank()
        cls.pairs=study.layouts()

    def test_evidence(self):
        self.assertEqual(proof.records(),json.loads((lm.DATA/"lid_evidence.json").read_text(encoding="utf8")))
        self.assertEqual(len(lm.rows("mac")),len({q["field_sha256"] for q in lm.rows("mac")}))
        self.assertLess(max(float(q["residual"]) for q in lm.rows("mac")),1.e-7)
        source=lm.rows("source")
        self.assertEqual(len(source),6*7*102)
        self.assertLess(max(float(q["err"]) for q in source),1.e-9)
        self.assertEqual(len(st.INDEX),102)
        self.assertEqual(len({(m,lm.MAC.source(s)) for j,(m,s) in enumerate(me.PANEL) if j in me.KNOWN}),16)

    def test_geometry_ledger(self):
        for prefix in ("","flat_"):
            qa=lm.rows(prefix+"qa")
            self.assertEqual(len(qa),3240)
            self.assertTrue(all(int(q["qa_ok"]) and int(q["strict_ok"]) for q in qa))
            factors=lm.rows(prefix+"factors")
            proposals=lm.load(lm.DATA/("lid_"+prefix+"proposals.npz"))
            self.assertEqual(len(proposals),108)
            for (d,v),p in proposals.items():
                if d=="circ_conc":
                    self.assertTrue(bd.rc.protected(p))
            screen=lm.rows(prefix+"screen")
            self.assertEqual(len(screen),6*4*14)
            for d in lm.DEVICES:
                a=[q for q in factors if q["device"]==d]
                self.assertEqual(len(a)+3*24,384)
                self.assertEqual(sum(int(q["columns"]) for q in a)+3*356,2028)
                self.assertLess(max(float(q["residual"]) for q in a),1.e-7)
                z=[q for q in screen if q["device"]==d]
                self.assertEqual({q["slot"] for q in z},set(lb.SLOTS))
                self.assertEqual(len({q["key"] for q in z}),4)
                k=lm.geometry_id(*self.pairs[d,"flat" if prefix else "adaptive"])
                self.assertEqual({q["key"] for q in z if int(q["winner"])},{k})
                self.assertEqual(min(z,key=md.rank)["key"],k)
                if md.reference(d)[2]=="flat":
                    self.assertEqual(lm.geometry_id(*self.pairs[d,"adaptive"]),lm.geometry_id(*self.pairs[d,"flat"]))

    def test_reassemble_and_promote(self):
        from .lid_search import objective
        for prefix in ("","flat_"):
            beams=lm.rows(prefix+"beam")
            proposed=lm.load(lm.DATA/("lid_"+prefix+"proposals.npz"))
            lifting=lm.rows(prefix+"lifting")
            screen=lm.rows(prefix+"screen")
            with np.load(lm.DATA/("lid_"+prefix+"features.npz")) as bank:
                for d in lm.DEVICES:
                    scores={}
                    for n,v in enumerate(md.rb.CENTERS[d]):
                        base=d+"__"+v+"__"
                        tangent=bank[base+"tangent"].swapaxes(0,1)
                        gate,price=objective(d,n,tangent,bool(prefix))
                        for j,y in (("gate",gate),("price",price)):
                            np.testing.assert_allclose(y,bank[base+j],rtol=1.e-8,atol=1.e-9)
                        for i,z in enumerate(bank[base+"predicted"]):
                            label=v+"_"+str(i)
                            self.assertEqual(np.count_nonzero(bank[base+"codes"][i]!=bank[base+"cur"]),md.rs.RADII[i])
                            k=lm.geometry_id(*proposed[d,label])
                            ref=[q for q in lifting if q["device"]==d and q["label"]==label]
                            self.assertEqual({q["key"] for q in ref},{k})
                            for x,a in zip(ref,md.optimal(d,z),strict=True):
                                for field,t in a.items():
                                    self.assertAlmostEqual(float(x[field]),t,delta=2.e-8)
                            scores[label]=min(ref,key=md.rank)
                    used={lm.geometry_id(*p) for (dev,_),p in lm.upstream().items() if dev==d}
                    for j,v in enumerate((*md.rb.CENTERS[d],None)):
                        valid=[q for q in scores.values() if q["key"] not in used]
                        leader=min([q for q in valid if q["start"]==v] or valid,key=md.rank)
                        slot=lb.SLOTS[j]
                        picked=next(q for q in beams if q["device"]==d and q["slot"]==slot)
                        self.assertEqual(leader["key"],picked["key"])
                        used.add(leader["key"])
                        ref=[q for q in screen if q["device"]==d and q["slot"]==slot]
                        z=bank[d+"__"+slot+"__updated"]
                        for x,a in zip(ref,md.optimal(d,z),strict=True):
                            for field,t in a.items():
                                self.assertAlmostEqual(float(x[field]),t,delta=2.e-8)

    def test_old_and_new(self):
        truth={(q["device"],q["arm"],q["variant"]):q for q in lm.rows("truth")
               if q["mode"]=="strict" and q["space"]=="joint"}
        self.assertEqual(len(truth),6*3*21)
        for d in lm.DEVICES:
            old=st.scenarios(d,self.bank[st.bank_tag(d,"inc",0)],0,[0])[0]
            np.testing.assert_allclose(old,study.data(d,"inc"),atol=1.e-9,rtol=0)
            for arm in md.ARMS:
                items=study.menu(d,arm,self.bank,self.pairs)
                if arm=="generic":
                    np.testing.assert_allclose(items["r0g0"][-1],study.data(d,lm.baseline()[d]),atol=1.e-9,rtol=0)
                q=list(study.observe(d,arm,items))
                me.fronts(q)
                for a in q:
                    z=truth[d,arm,a["variant"]]
                    self.assertEqual(a["key"],z["key"])
                    for k in ("chosen","nw","front","feasible"):
                        self.assertEqual(a[k],int(z[k]))
                    for k in (*study.DIMS,"score","pressure","margin"):
                        self.assertAlmostEqual(float(z[k]),a[k],delta=2.e-9)
                job=risk.prepare(d,arm,items)
                full=risk.run(job,"census")[0]
                self.assertEqual(full["mac"],risk.bill(arm)["full"])
                self.assertLessEqual(full["mac"],1148)
                for policy in ("risk","front","exact"):
                    out=risk.run(job,policy)[0]
                    self.assertEqual(out["choice"],full["choice"])
                    self.assertLessEqual(out["mac"],full["mac"])
        self.assertEqual(len(lm.rows("direct")),6*3*14*146)
        rows=lm.rows("forecast")
        self.assertEqual(len(rows),2*6*22*29)
        self.assertLess(max(abs(float(q["err_L"])) for q in rows if q["method"]=="screen"
                            and q["scenario"] in ("nominal","short160")),1.e-7)

    def test_vertical(self):
        self.assertEqual(len(self.bank),42)
        for x in self.bank.values():
            self.assertEqual(x.shape,(102,52))
            self.assertTrue(np.isfinite(x).all())
        rows=list(vert.slopes(self.bank))
        self.assertLess(max(q["err_eighth"] for q in rows),1.e-8)
        self.assertLess(max(q["error"] for q in vert.interpolation(self.bank) if q["source"]=="nominal"),1.e-12)
        rng=np.random.default_rng(163)
        for _ in range(30):
            A=rng.normal(size=(2,2))*.003+np.eye(2)*.02
            K=np.array([[.01,.001],[.001,.015]])
            q=2.9
            a,b=.002,.015
            X,Y=(bd.close(A,K,q,t) for t in (a,b))
            I=np.eye(2)
            Z=(b-a)/(1-a)*(I-q*K)@np.linalg.inv(I-b*q*K)
            np.testing.assert_allclose(Y,X+(I/q-X)@Z,rtol=0.,atol=1.e-15)

    def test_exclusion(self):
        tab=list(bd.compute(self.bank))
        self.assertEqual(len(tab),252)
        for d,slack in zip(bd.DEV,(.524532,.003911),strict=True):
            z=[q for q in tab if q["device"]==d and q["mesh"]==60 and not q["rise"] and not q["gap"]
               and q["kappa"]==1 and (d=="comp_conc" or q["frame"])]
            self.assertEqual(len(z),1)
            self.assertAlmostEqual(z[0]["excess_um_s"],slack,delta=1.e-6)
        for q in tab:
            self.assertGreater(q["pd"],0)
            self.assertEqual(q["excluded"],int(q["excess_um_s"]>0))
        for d in bd.DEV:
            for arm in md.ARMS:
                for k in bd.STRESS:
                    a=study.menu(d,arm,self.bank,self.pairs,k,True)
                    for q in study.observe(d,arm,a):
                        if q["feasible"]:
                            self.assertFalse(any(t["excluded"] for t in tab if t["device"]==d
                                  and t["rise"]==q["rise"] and t["gap"]==q["gap"] and t["kappa"]==k))

    def test_selected(self):
        from .lid_release import record
        pairs,rows,checks=record()
        self.assertEqual(len(checks),6*3*21)
        saved=lm.load(lm.DATA/"lid_accepted.npz")
        self.assertEqual(set(pairs),set(saved))
        for k in pairs:
            for a,b in zip(pairs[k],saved[k],strict=True):
                np.testing.assert_array_equal(a,b)

    def test_transfer(self):
        from . import lid_transfer as transfer
        y=list(transfer.compute(self.bank,self.pairs))
        self.assertEqual(len(y),24)
        self.assertTrue(all(1<q["kappa"]<2 and q["root60_right"]-q["root60_left"]<2.e-7 for q in y))
        for q in y:
            if q["mesh"]==60 and q["rise"]==0:
                self.assertEqual(q["excluded"],int(q["device"]=="comp_conc"))

    def test_risk(self):
        self.assertEqual(risk.LEVEL,1680)
        self.assertFalse(risk.reject([1.],10,10.))
        self.assertTrue(risk.reject([1.]*9,43,9.1))
        self.assertFalse(risk.reject([1.]*9,43,43.))
        self.assertTrue(all(int(q["mac"])<=1148 for q in lm.rows("paths")))


if __name__=="__main__":
    unittest.main()
