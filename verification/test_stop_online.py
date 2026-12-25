"""Independent checks of the search, complete reference and finite risk argument."""
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
import json
import math
import unittest
import numpy as np

from .stop_model import (BASE, DATA, ORDER, ALL, STARTS, NEW, MESHES, LEVELS, DIMS, TRAIN, EPS,
                         rows, load, geometry_id, frozen, up, grade, shocks)
from .stop_forecast import build,lookup
from .stop_engine import (M, P, CAP, EXTRA, GROUP, POINTS, SEED, POLICIES, RANDOM, TRIALS, SINGLE,
                          log_capital, risk_pass, simulate)
from .stop_study import evidence, protocol
from .stop_certify import stress, witnesses
from .active_mac import offsets, map_digest, source, siblings, BG
from .stop_pipeline import plan


class Limits(unittest.TestCase):
    def test_pathwise(self):
        self.assertAlmostEqual(SINGLE,1/720,16)
        for population in ((0,1,3,6),(1,2,3,4,5,6),(0,0,2,7,1)):
            paths=0
            hits=Counter()
            for path in permutations(population):
                paths+=1
                cap,peak=1.,1.
                for i,x in enumerate(path):
                    cap=cap*(len(path)-i)*x/sum(path[i:]) if x else 0.
                    peak=max(peak,cap)
                    val=log_capital(path[:i+1],len(path),sum(path))
                    self.assertAlmostEqual(cap,math.exp(val),10)
                    self.assertLessEqual(math.exp(log_capital(path[:i+1],len(path),sum(path)+2)),cap+1.e-12)
                for z in (1.1,2,10,720):
                    hits[z]+=peak>=z
            for z,n in hits.items():
                self.assertLessEqual(z*n,paths+1.e-12)
        self.assertFalse(risk_pass([1.]*4,8,8))
        self.assertTrue(risk_pass([1.]*6,12,6))
        with self.assertRaises(ValueError):
            log_capital([-1],2,3)

    def test_exhaustive(self):
        for x,r in zip(stress(),rows("stress"),strict=True):
            self.assertLessEqual(x["probability"],x["bound"])
            self.assertEqual(x["crossings"],int(r["crossings"]))
            if x["size"]==12 and x["threshold"]==720:
                self.assertEqual(x["crossings"],1)

    def test_proof_products(self):
        self.assertEqual(len(rows("witnesses")),sum(q["reason"]=="risk" for q in rows("proofs")))
        for q,r in zip(witnesses(),rows("witnesses"),strict=True):
            self.assertGreater(q["ratio"],1.)
            self.assertAlmostEqual(q["ratio"],float(r["ratio"]),delta=abs(q["ratio"])*1.e-10)

    def test_generation(self):
        bank=load(DATA/"stop_candidates.npz")
        new=load(DATA/"stop_shortlist.npz")
        full={**frozen(),**new}
        known={r["key"] for r in up.rows("train_front")+up.prior("checked")}
        self.assertEqual(len({geometry_id(*p) for p in new.values()}-known),24)
        steps={}
        for r in rows("steps"):
            steps.setdefault((r["device"],r["variant"]),[]).append((int(r["cell"]),int(r["dest"])))
        with np.load(DATA/"guard_domain.npz") as lib,np.load(DATA/"stop_observations.npz") as obs:
            for q in rows("search"):
                d=q["device"]
                k=d,q["variant"]
                edit=steps.get(k,[])
                self.assertEqual(len({a for a,b in edit}),int(q["radius"]))
                sid,params=[x.copy() for x in full[d,q["anchor"]]]
                for a,b in edit:
                    sid.flat[a]=lib[d+"__sid"][b]
                    params.reshape(-1,9)[a]=lib[d+"__params"][b]
                self.assertEqual(q["key"],geometry_id(sid,params))
                self.assertEqual(q["key"],geometry_id(*bank[k]))
                if q["slot"]:
                    self.assertEqual(q["key"],geometry_id(*new[d,q["slot"]]))
                for name,value in grade(d,obs[d+"__"+q["variant"]+"__z"],obs[d+"__goal"]).items():
                    self.assertAlmostEqual(value,float(q[name]),10)
                adverse=sorted(max(0.,max(float(q["DL"])+l,float(q["DF"])+f)-EPS+.01)
                               for l,f in shocks(d))
                self.assertAlmostEqual(float(q["risk"]),.75*adverse[-1]+.25*adverse[-2],11)
        for label,n in (("factors",480),("mac",56),("updates",40),("replay",616),("search",40),
                        ("qa",1200),("gap",48),("train_front",7),("training",126),("panel",798)):
            self.assertEqual(Counter(q["device"] for q in rows(label)),dict.fromkeys(ORDER,n))
        for q in rows("qa"):
            self.assertTrue(int(q["strict_ok"]) and int(q["qa_ok"]))
            self.assertGreaterEqual(min(float(q[k]) for k in ("h_min_um","g_min_um")),80.-1.e-8)
        for q in rows("gap"):
            if int(q["passed"]):
                self.assertLess(float(q["cover_upper"]),EPS)
            else:
                self.assertGreater(float(q["sample_max"]),EPS)
        for q in rows("factors")+rows("replay"):
            self.assertTrue(0<=float(q["residual"])<1.e-7)
        for q in rows("updates"):
            self.assertEqual(int(q["columns"]),38)

    def test_identity(self):
        self.assertEqual(evidence(),json.loads((DATA/"stop_evidence.json").read_text(encoding="utf8")))
        self.assertEqual(json.loads(json.dumps(protocol())),json.loads((DATA/"stop_protocol.json").read_text(encoding="utf8")))
        for name,*args in plan(Path("output/StopNew"),4,4):
            self.assertTrue((DATA.parent/(name+".py")).exists())
        expected=lookup(build())
        saved=lookup(rows("forecast"))
        self.assertEqual(set(expected),set(saved))
        for k,q in saved.items():
            self.assertEqual(int(q["direct"]),int(k[2:] in LEVELS["direct"]))
            for col in ("L","F","DL","DF","loL","hiL","loF","hiF"):
                self.assertAlmostEqual(float(q[col]),float(expected[k][col]),10)
            if k[1]=="inc":
                self.assertEqual(float(q["DL"]),0.)
                self.assertEqual(float(q["DF"]),0.)

    def test_census(self):
        costs=rows("costs")
        self.assertEqual(len(costs),3552)
        self.assertEqual({(r["device"],int(r["mesh"]),r["source"],r["variant"]) for r in costs},
                         {(d,m,t,v) for d in ORDER for m in MESHES for t in EXTRA for v in (BG,*ALL)})
        layouts={**frozen(),**load(DATA/"stop_shortlist.npz")}
        for q in costs:
            self.assertEqual(q["map_sha256"],map_digest(offsets(q["device"],q["source"])))
            self.assertLess(float(q["residual"]),1.e-7)
            self.assertGreater(float(q["seconds"]),0.)
            if q["variant"]!=BG:
                self.assertEqual(q["key"],geometry_id(*layouts[q["device"],q["variant"]]))
        self.assertEqual(len(lookup(rows("points"))),4788)
        self.assertEqual(len(lookup(rows("census"))),3360)
        for q in rows("census"):
            self.assertEqual(q["source"],source(q["scenario"]))
            self.assertAlmostEqual(float(q["L"]),math.hypot(float(q["J"]),float(q["E"])),11)
        new=rows("resolution")
        for d in ("comp_rot","comp_conc"):
            for v in NEW:
                subset=[q for q in new if q["device"]==d and q["variant"]==v]
                self.assertEqual([int(q["mesh"]) for q in subset],[30,40,50,60])
                self.assertEqual({q["key"] for q in subset},{geometry_id(*layouts[d,v])})
                for q in subset:
                    self.assertEqual(int(q["passed"]),int(max(float(q["DL"]),float(q["DF"]))<=EPS+1.e-9))

    def test_stream(self):
        pred=lookup(rows("forecast"))
        direct=lookup(rows("census"))
        decisions={(r["policy"],r["device"]):r for r in rows("decisions")}
        ledger=defaultdict(list)
        for r in rows("charges"):
            ledger[r["policy"],r["device"]].append(r)
        selected=load(DATA/"stop_selected.npz")
        self.assertEqual(len(selected),60)
        for d in ORDER:
            for p in POLICIES:
                book=ledger[p,d]
                self.assertEqual(len({(q["source"],q["variant"]) for q in book}),len(book))
                calls=[]
                def paid(*k):
                    calls.append(k)
                    return direct[k]
                act=simulate(d,pred,p,paid)
                expected=[(d,q["variant"],*POINTS[i]) for q in book if q["variant"]!=BG
                          for i in GROUP[q["source"]]]
                self.assertEqual(calls,expected)
                for a,b in zip(act["charges"],book,strict=True):
                    self.assertEqual({k:str(v) for k,v in a.items()},b)
                out=act["decisions"][0]
                q=decisions[p,d]
                for k in ("key","mac","variant","m30","m40","risk"):
                    self.assertEqual(str(out[k]),q[k])
                self.assertEqual(q["key"],geometry_id(*selected[d,p]))
                self.assertEqual(len(book),int(q["m30"]))
                self.assertEqual(q["m30"],q["m40"])
                self.assertLessEqual(2*len(book),CAP)
                self.assertEqual(int(q["admitted"]),1)
                if p=="census":
                    self.assertEqual(2*len(book),CAP)
                if p in ("exact","front","census","shuffle"):
                    self.assertLess(abs(float(q["regret"])),1.e-9)

    def test_bounds(self):
        table=rows("truth")
        for d in ORDER:
            pool=[q for q in table if q["device"]==d]
            self.assertEqual(len(pool),7)
            ok=[r for r in pool if float(r["hard"])<=1.+1.e-10 and
                max(float(r["DL"]),float(r["DF"]))<=EPS+1.e-9]
            for q in pool:
                for tag,cols in (("front",DIMS),("nw",DIMS[:2])):
                    self.assertEqual(int(q[tag]),int(q in ok and not any(
                        all(float(r[k])<=float(q[k]) for k in cols) and
                        any(float(r[k])<float(q[k]) for k in cols) for r in ok)))
        for x in rows("proofs"):
            true,=[q for q in table if q["key"]==x["key"]]
            for k in (*DIMS,"hard","score"):
                self.assertLessEqual(float(x[k]),float(true[k])+1.e-10)
                if x["reason"]=="complete":
                    self.assertAlmostEqual(float(x[k]),float(true[k]),10)
            for key,field in (("eligible","feasible"),("front","front"),("nw","nw")):
                self.assertLessEqual(int(x[key+"_lo"]),int(true[field]))
                self.assertGreaterEqual(int(x[key+"_hi"]),int(true[field]))
                if x["policy"] in ("front","census") and key!="eligible":
                    self.assertEqual(x[key+"_lo"],x[key+"_hi"])

    def test_secondary(self):
        from .stop_extra import observations, combine, bands, paired_failures, rotation
        extra=list(observations())
        self.assertEqual(len(extra),270)
        self.assertEqual(len(rows("extra_costs")),110)
        grid=list(combine(extra))
        for name,items in (("extra_points",extra),("extra_grid",grid),("extra_bands",bands(grid)),
                           ("failure_grids",paired_failures(extra)),("rotation",rotation(extra))):
            for q,r in zip(items,rows(name),strict=True):
                for k,value in q.items():
                    if isinstance(value,str):
                        self.assertEqual(value,r[k])
                    else:
                        self.assertAlmostEqual(value,float(r[k]),9)
        angles={(r["variant"],r["mesh"]):r for r in rotation(extra)}
        self.assertEqual(len(angles),28)
        for q in grid:
            if q["metric"]=="nominal_angle":
                self.assertAlmostEqual(q["ratio"],angles[q["variant"],q["mesh"]]["ratio"],10)
        coarse=[q for q in bands(grid) if q["band"]=="coarse"]
        self.assertEqual({(q["device"],q["variant"]) for q in coarse if not q["passed"]},
                         {("circ_conc","seek"),("comp_rot","seek"),("comp_rot","refine"),
                          ("comp_conc","refine"),("comp_conc","guard"),("comp_conc","hedge")})
        truth={(x["device"],x["variant"]):x for x in rows("truth")}
        for q in coarse:
            if q["metric"]=="W10":
                self.assertAlmostEqual(q["value"],float(truth[q["device"],q["variant"]]["W"]),12)
                self.assertAlmostEqual(q["reference"],float(truth[q["device"],"inc"]["W"]),12)
        failed=[q for q in rows("points") if not int(q["passed"])]
        required={(q["device"],q["key"],q["scenario"],m) for q in failed for m in (30,40,50,60)}
        matches=list(paired_failures(extra))
        self.assertEqual({(q["device"],q["key"],q["scenario"],q["mesh"]) for q in matches},required)
        self.assertEqual(len(matches),len(required))
        self.assertEqual(sum(q["mesh"]<=40 and not q["passed"] for q in matches),len(failed))

    def test_diagnostics(self):
        from .stop_diagnostics import diagnostics
        for name,items in diagnostics().items():
            for q,r in zip(items,rows(name),strict=True):
                for k,value in q.items():
                    if isinstance(value,str):
                        self.assertEqual(value,r[k])
                    else:
                        self.assertAlmostEqual(value,float(r[k]),8)

    def test_validation(self):
        from .stop_spatial import history
        old={q.key for g in history()[0].values() for q in g}
        counts=Counter()
        for q in rows("forecast_errors"):
            if q["age"]=="new":
                self.assertNotIn(q["key"],old)
                if q["model"]=="space":
                    counts[q["split"]]+=1
            y,p=float(q["actual"]),float(q["predicted"])
            self.assertAlmostEqual(abs(y-p),float(q["absolute"]),10)
            self.assertEqual(int(q["covered"]),int(float(q["lo"])-1.e-9<=y<=float(q["hi"])+1.e-9))
        self.assertEqual(counts,dict(novel=832,opposite=288,seen=320,uniform=2400))
        repeats=rows("repetitions")
        self.assertEqual(len(repeats),len(RANDOM)*len(ORDER)*TRIALS)
        self.assertEqual({int(q["seed"]) for q in repeats},set(range(SEED,SEED+TRIALS)))
        for q in repeats:
            self.assertTrue(0<int(q["mac"])<=CAP)
            if q["policy"]=="shuffle":
                self.assertEqual(q["violation"],"0")
