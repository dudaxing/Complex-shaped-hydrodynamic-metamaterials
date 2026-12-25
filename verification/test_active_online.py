"""Independent accounting, interval arithmetic, ranking and non-leakage checks."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import unittest
import numpy as np
from .active_model import ALL, ORDER, MESHES, DIMS, DATA, TOL, EPS, LEVELS, scale, rows, prior, load, geometry_id
from .active_protocol import PAID, AVAILABLE, HIDDEN, TAGS
from .active_decision import MODES, radius, penalty, base_panel, indexes, radii, actions
from .active_mac import BG, siblings, source, offsets, map_digest
from .active_review import generate, evidence
from .active_pipeline import plan


class Online(unittest.TestCase):
    def test_discontinuous_risk(self):
        for a,b in ((-.2,-.1),(.1,.1),(.1,.1001),(-.1,.2),(.18,.3)):
            center=(penalty(a)+penalty(b))/2
            worst=max(abs(penalty(y)-center) for y in np.linspace(a,b,401))
            self.assertAlmostEqual(worst,radius(a,b),12)
            for guess in np.linspace(center-1.,center+1.,101):
                self.assertGreaterEqual(max(abs(penalty(a)-guess),abs(penalty(b)-guess))+1.e-12,worst)

    def test_source_and_budget(self):
        logs=rows("actions")
        costs={(q["device"],int(q["mesh"]),q["source"],q["variant"]):q for q in rows("costs")}
        union=set()
        for a in MODES:
            bought=set()
            waves=set()
            for q in logs:
                if q["strategy"]!=a:
                    continue
                d,m,t=q["device"],int(q["mesh"]),q["source"]
                wave=int(q["wave"])
                self.assertNotIn((d,m,wave),waves)
                waves.add((d,m,wave))
                self.assertIn(t,AVAILABLE[d])
                self.assertNotIn(t,PAID+HIDDEN[d])
                v=q["buy"].split()
                self.assertEqual(len(v),int(q["cost"]))
                self.assertEqual(len(v),4 if a in ("balanced","active") else 8)
                prev={k[3] for k in bought if k[:3]==(d,m,t)}
                if prev:
                    self.assertEqual(len(prev),4)
                    self.assertEqual(set(v)|prev,set(TAGS))
                else:
                    self.assertTrue({BG,"inc"}<=set(v))
                for name in v:
                    key=d,m,t,name
                    self.assertNotIn(key,bought)
                    self.assertEqual(costs[key]["role"],"search")
                    bought.add(key)
            self.assertEqual(len(bought),192)
            for m in MESHES:
                self.assertEqual(sum(i[1]==m for i in bought),96)
                for d in ORDER:
                    amount=sum(i[:2]==(d,m) for i in bought)
                    self.assertTrue(8<=amount<=24 if a=="active" else amount==16)
                    ledger,=[r for r in rows("budget") if r["strategy"]==a and r["device"]==d]
                    self.assertEqual(amount,int(ledger["mac"+str(m)]))
            union.update(bought)
        self.assertEqual(union,{k for k,q in costs.items() if q["role"]=="search"})
        for i in {k[:3] for k in costs}:
            self.assertEqual({k[3] for k in costs if k[:3]==i},set(TAGS))
        self.assertEqual(len(rows("charges")),960)

    def test_empirical_intervals(self):
        cal={(q["device"],q["variant"],int(q["mesh"]),q["scenario"]):q for q in rows("calibration")}
        old=prior("validation")+prior("stress_pairs")
        data=rows("radii")
        self.assertEqual(len(data),144)
        for q in data:
            d,v,m,j=q["device"],q["variant"],int(q["mesh"]),q["metric"]
            gap=[float(x["delta"])-float(x["est_delta"]) for x in old if x["device"]==d and int(x["mesh"])==m
                 and x["metric"]==j and x["variant"]!="inc" and source(x["scenario"]) not in HIDDEN[d]]
            errs=[]
            for mm,s in LEVELS["direct"]:
                if mm!=m or source(s)=="nominal":
                    continue
                x=cal[d,v,m,s]
                a,b=[float(x[k+"_"+j]) for k in ("direct","anchor")]
                if d.endswith("rot") and j=="F":
                    a,b=[abs(1.-np.exp(1j*np.radians(z))) for z in (a,b)]
                errs.append(scale(s)*abs(a-b))
            c=max(errs)
            self.assertAlmostEqual(float(q["anchored"]),c,10)
            self.assertAlmostEqual(float(q["high"]),max(c,max(gap)),10)
            self.assertAlmostEqual(float(q["low"]),max(c,-min(gap)),10)

    def test_frozen_marginal(self):
        # Independently enumerate the 15 possible first pairs at each channel.
        s,rad=indexes(base_panel(),radii())
        start=[q for q in rows("profiles") if q["stage"]=="start"]
        from .active_decision import plot_points
        for d in ORDER:
            win,=[r for r in start if r["device"]==d and int(r["chosen"])]
            points=plot_points(d,s[d],rad)
            risk=defaultdict(lambda:np.zeros(2))
            for p in points:
                v,m,t=p["variant"],p["mesh"],p["source"]
                if v=="inc" or t not in AVAILABLE[d]:
                    continue
                r,=[q for q in start if q["device"]==d and q["variant"]==v]
                z=(float(win["score"])-float(r["score"]))/.01
                w=.02+int(r["possible"])*(1.+max(z,0.))/(1.+max(-z,0.))
                for j in ("L","F"):
                    a,b=p["lower_"+j],p["upper_"+j]
                    c=rad[d,v,m,j][2]
                    x=p["D"+j]
                    risk[m,t,v]+=np.array([radius(a,b),radius(max(a,x-c),min(b,x+c))])*w
            for q in actions(d,s[d],rad,"balanced"):
                m,t=q["mesh"],q["source"]
                def gain(pair):
                    return sum(risk[m,t,v][0]-(0. if v in pair else risk[m,t,v][1]) for v in ALL[1:])
                best=max(gain(pair) for pair in combinations(ALL[1:],2))
                self.assertAlmostEqual(q["weight"]*4.,best,10)
                self.assertAlmostEqual(gain(q["buy"].split()[2:]),best,10)

    def test_direct_observations(self):
        self.assertEqual((len(rows("audit_mac")),len(rows("audit"))),(192,182))
        sec=rows("costs")+rows("audit_mac")
        self.assertEqual(len({(q["device"],q["variant"],q["mesh"],q["source"]) for q in sec}),len(sec))
        for q in sec:
            self.assertTrue(float(q["residual"])<1.e-7 and float(q["seconds"])>0.)
            self.assertEqual(map_digest(offsets(q["device"],q["source"])),q["map_sha256"])
        for k in ("panel","acquired","audit"):
            grouped=defaultdict(list)
            for q in rows(k):
                d,m,v,s=q["device"],int(q["mesh"]),q["variant"],q["scenario"]
                if k=="audit":
                    self.assertIn(source(s),HIDDEN[d])
                elif k=="acquired":
                    self.assertIn(source(s),AVAILABLE[d])
                grouped[d,m,source(s),v].append(s)
                self.assertAlmostEqual(float(q["L"]),np.hypot(float(q["J"]),float(q["E"])),11)
            for key,x in grouped.items():
                self.assertEqual(set(siblings(key[2])),set(x))
            for i in {k[:3] for k in grouped}:
                self.assertEqual({k[3] for k in grouped if k[:3]==i},set(ALL))

    def test_pareto_and_choices(self):
        groups=defaultdict(list)
        for q in rows("profiles"):
            groups[q["device"],q["stage"],q["strategy"]].append(q)
        self.assertEqual(len(groups),6*(5+6*5))
        for r in rows("outcomes"):
            pool=groups[r["device"],r["stage"],r["strategy"]]
            self.assertEqual(len(pool),7)
            ok=[q for q in pool if float(q["hard"])<=1+TOL and max(float(q[k]) for k in ("upper_L","upper_F"))<=EPS+10*TOL]
            for q in pool:
                self.assertEqual(q in ok,bool(int(q["feasible"])))
                for cols,k in ((DIMS,"front"),(DIMS[:2],"nw")):
                    self.assertEqual(int(q[k]),int(q in ok and not any(
                        all(float(x[y])<=float(q[y]) for y in cols) and any(float(x[y])<float(q[y]) for y in cols)
                        for x in ok)))
            best=min(ok,key=lambda x:tuple(float(x[k]) for k in ("score",*DIMS)))
            self.assertEqual(r["key"],best["key"])
        layouts=load(DATA/"active_locked.npz")
        self.assertEqual(len(layouts),30)
        for q in rows("outcomes"):
            if q["stage"]=="locked":
                self.assertEqual(q["key"],geometry_id(*layouts[q["device"],q["strategy"]]))

    def test_sensitivity(self):
        sweep=rows("sensitivity")
        cmp=rows("comparison")
        for a in ("shared",*MODES):
            for m in ("guarded","point"):
                for d in ORDER:
                    items=[q for q in sweep if (q["strategy"],q["mode"],q["device"])==(a,m,d)]
                    self.assertAlmostEqual(sum(float(q["mass"]) for q in items),1.,12)
                    self.assertEqual(float(items[0]["left"]),0.)
                    self.assertEqual(float(items[-1]["right"]),.20)
                    for x,y in zip(items,items[1:]):
                        self.assertEqual(x["right"],y["left"])
                        self.assertGreater(float(x["mass"]),0.)
                    if a=="shared" and m=="point":
                        continue
                    stage="start" if a=="shared" else ("point" if m=="point" else "locked")
                    q,=[r for r in items if float(r["left"])==EPS]
                    ref,=[r for r in cmp if (r["strategy"],r["stage"],r["device"],r["reference"])==
                          (a,stage,d,"common")]
                    self.assertEqual((q["variant"],q["hit"],q["false_safe"],q["false_reject"]),
                                     (ref["policy"],ref["hit"],ref["accept_fp"],ref["accept_fn"]))
                    self.assertEqual(int(q["front_diff"]),int(ref["pareto_fp"])+int(ref["pareto_fn"]))

    def test_after_lock(self):
        update=rows("update_errors")
        self.assertEqual(len(update),3456)
        for n in ("1","2"):
            for j in ("L","F"):
                z=[r for r in update if r["cells"]==n and r["metric"]==j]
                err=[np.mean([float(r["absolute"]) for r in z if r["model"]==k])
                     for k in ("linear","finite")]
                self.assertLess(err[1],err[0])
        curves=rows("curves")
        cmp=rows("comparison")
        for a in MODES:
            q=[r for r in curves if r["strategy"]==a and r["total"]=="192"]
            self.assertEqual(len(q),18)
            for r in q:
                other,=[x for x in cmp if x["strategy"]==a and x["stage"]=="locked"
                        and x["reference"]==r["reference"] and x["device"]==r["device"]]
                for key in ("key","hit","admitted","robust","regret"):
                    self.assertEqual(r[key],other[key])
        grid=rows("grid")
        self.assertEqual(len(grid),168)
        for r in rows("profiles"):
            if r["stage"] in ("common","updated"):
                z=[x for x in grid if x["key"]==r["key"] and x["stage"]==r["stage"]]
                self.assertEqual(len(z),2)
                for c in ("N","DL","DF","upper_L","upper_F","L"):
                    self.assertAlmostEqual(max(float(x[c]) for x in z),float(r[c if c!="L" else "W"]),11)
                self.assertEqual(sum(int(x["direct"]) for x in z),int(r["direct"]))
        e=rows("residuals")
        n=sum(x["group"]=="union" and x["model"]=="depth" for x in rows("errors_transfer"))
        for a in MODES:
            p=[r for r in e if r["strategy"]==a]
            self.assertEqual(sum(int(r["count"]) for r in p if r["method"]=="all"),n)
            for k in ("count","absolute_sum","width_sum","false_safe","false_reject","above","below"):
                self.assertAlmostEqual(sum(float(r[k])*(1 if r["method"]=="all" else -1) for r in p),0.,9)
            for r in p:
                if r["method"]=="direct":
                    self.assertAlmostEqual(float(r["absolute_sum"]),0.,10)
                    self.assertEqual(int(r["above"])+int(r["below"]),0)

    def test_replay_and_release(self):
        for label,items in generate().items():
            for q,r in zip(items,rows(label),strict=True):
                for k in ("strategy","stage","key","variant","device","chosen","hit","admitted",
                          "feasible","raw","possible","front","nw","covered","passed"):
                    if k in q:
                        self.assertEqual(str(q[k]),r[k])
        for name,*_ in plan(Path("output/ActiveNew"),2,2):
            self.assertTrue((DATA.parent/(name+".py")).is_file())
        self.assertEqual(evidence(),json.loads((DATA/"active_evidence.json").read_text(encoding="utf8")))
