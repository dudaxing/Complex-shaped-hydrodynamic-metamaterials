"""Selection and blind, billed replays on the same two nine-layout menus."""
import argparse
from collections import Counter
from pathlib import Path
import json
import math
import numpy as np
from . import restore_forecast as fc, restore_decision as dec, restore_measure as me
from . import restore_search as se, restore_mac as rm
from .restore_archive import save,previous
from .restore_forecast import rows,lookup
from .stop_study import digest
from .stop_model import ORDER, DATA, DIMS, TOL, EPS
from .stop_engine import SLACK

BASE="14ca6cba073c5740222b528554dd2e1312995d2a"
FILES=("mac","operator","basis","search","batch","archive","measure","forecast","decision")
EVAL=("coupled","uncapped")


def protocol(dest=DATA):
    return dict(base=BASE,starts=se.rb.CENTERS,arms=se.ARMS,width=se.WIDTH,radii=se.RADII,
                meshes=[30,40,*rm.FINE],panels=me.PANEL,known=me.KNOWN,blocks=me.BLOCKS,
                costs=dict(starts=3,nominees=4,full=2,r6=464,mac=dec.CAP,initial=dec.START),
                modes=me.MODES,primary=["coupled","coupled","risk"],evaluation=EVAL,
                policies=dec.POLICIES,level=dec.LEVEL,trials=dec.TRIALS,seed=dec.SEED,
                eps=EPS,tol=TOL,files={k:digest(dest.parent/("restore_"+k+".py")) for k in FILES},
                evidence=digest(dest/"stop_evidence.json"))


def emit(dest,tag,z):
    (dest/f"restore_{tag}.json").write_text(json.dumps(z,ensure_ascii=False,sort_keys=True,indent=2)
                                          +"\n",encoding="utf8",newline="\n")


def evidence(dest=DATA):
    old=json.loads((dest/"stop_evidence.json").read_text(encoding="utf8"))
    for cat in ("code","data"):
        folder=dest if cat=="data" else dest.parent
        for name,sha in old[cat].items():
            if digest(folder/name)!=sha:
                raise ValueError("Upstream changed: "+name)
    data=[p for p in sorted(dest.glob("restore_*")) if p.suffix in (".csv",".npz")]
    return dict(base=BASE,code={f.name:digest(f) for f in sorted(dest.parent.glob("*restore*.py"))},
                data={f.name:digest(f) for f in [*data,dest/"restore_protocol.json",dest/"stop_evidence.json"]})


def pool(d,arm,checks):
    a=tuple(q["tag"] for q in checks if q["device"]==d and q["arm"]==arm and int(q["full"]))
    if len(a)!=2 or len(set(a))!=2:
        raise ArithmeticError("Incorrect finalist count")
    return (*rm.OLD,*a)


def ceiling(d,controls):
    return [float(controls[d,"fab",g,"nominal"]["F"]) for g in rm.FINE]


def truth(d,arm,variants,direct,caps,mode):
    h=me.pack(direct,d,me.H)
    out=[]
    for v in variants:
        x=me.pack(direct,d,v)
        q=me.complete(d,v,direct[d,v,*me.PANEL[0]]["key"],x,h,caps,mode)
        a,b=me.support(mode)
        terms=[me.pair_point(d,s,*x[i,:2],*h[i,:2]) for i,(g,s) in enumerate(me.PANEL)]
        def arg(column,mask):
            j=max(np.flatnonzero(mask),key=lambda i:column[i])
            return str(me.PANEL[j][0])+"_"+me.PANEL[j][1]
        excess=(max(q["DL"],q["DF"])-EPS)/10.
        # Smallest additional *relative* fab allowance at fixed pair and all other caps.
        uncapped=dict(me.fixed(d,v,q["key"],x,h,caps,mode),cap=0.)
        z=me.lower(uncapped,me.aggregate(d,x,h,range(me.M),mode))
        q.update(arm=arm,peak_W=arg(x[:,0],a),peak_K=arg(x[:,1],a),
                 peak_DL=arg(np.array(terms)[:,0],b),peak_DF=arg(np.array(terms)[:,1],b),
                 pair=max(q["DL"],q["DF"]),fine_pass=int(q["fine_ratio"]<=1+TOL),
                 other_pass=z["feasible"],min_relax=max(0.,q["fine_ratio"]-1.) if z["feasible"] else "",
                 violation=max(0.,q["hard"]-1.,excess))
        out.append(q)
    me.fronts(out)
    for q in out:
        # Kept separate from the feasible Pareto front.
        q["trade"]=int(not any(me.dominates(p,q,("violation","score")) for p in out))
    return {q["variant"]:q for q in out}


def check_run(result,table):
    final,partial,trace=result
    best=me.best(table.values())
    if (best is None)!=bool(final["empty"]):
        raise ArithmeticError("Inconsistent feasibility")
    v=final["variant"]
    regret=0.
    if best is not None:
        if not table[v]["feasible"] or abs(final["score"]-table[v]["score"])>SLACK:
            raise ArithmeticError("Invalid release")
        regret=table[v]["score"]-best["score"]
    final.update(regret=regret if v else "",miss=int(regret>final["tau"]+SLACK),
                 oracle="" if best is None else best["variant"])
    for q in partial:
        target=table[q["variant"]]
        if (q["score"]>target["score"]+SLACK or any(q[k]>target[k]+SLACK for k in DIMS)
              or not q["feasible"] and target["feasible"]):
            raise ArithmeticError("Invalid lower bound")
        if trace and any(not q[j+"_lo"]<=target[j]<=q[j+"_hi"] for j in ("nw","front")):
            raise ArithmeticError("Front enclosure failed")
        if q["reason"]=="complete" and abs(q["score"]-target["score"])>SLACK:
            raise ArithmeticError("Inconsistent terminal score")
        if final["policy"]=="front" and (target["front"] or target["nw"]) and q["reason"]!="complete":
            raise ArithmeticError("Lost Pareto member")
    if final["policy"] not in dec.BET and final["miss"]:
        raise ArithmeticError("Unsafe deterministic stop")
    if final["policy"]=="census" and final["mac"]!=dec.CAP:
        raise ArithmeticError("Incomplete census")
    return final


def compare(d,arm,mode,vs,table,direct,fore,caps,repeats=dec.TRIALS):
    plans=[dec.plan(d,vs,fore,caps,mode,u) for u in (False,True)]
    if plans[0][-2]!=plans[1][-2]:
        raise ArithmeticError("Drifted identity")
    query=dec.buy_oracle(d,direct,plans[0][-2],mode,{})
    out=dict(decisions=[],partial=[],trace=[],repeated=[],predicted=[])
    for u,p in enumerate(plans):
        for q in p[-1]:
            v=q["variant"]
            a=table[v]
            out["predicted"].append(dict(q,arm=arm,unsigned=u,true_feasible=a["feasible"],
                                          true_score=a["score"],true_chosen=a["chosen"]))
    for policy in dec.POLICIES:
        plan=plans[int(policy=="unsigned")]
        stats=[]
        n=repeats if policy in dec.RANDOM else 1
        for j in range(n):
            run=dec.run(d,arm,plan,policy,query,dec.SEED+j,j==0)
            z=check_run(run,table)
            stats.append(z)
            if j==0:
                out["decisions"].append(z)
                out["partial"].extend(run[1])
                out["trace"].extend(run[2])
        cost=[q["mac"] for q in stats]
        regs=[q["regret"] for q in stats if not q["empty"]]
        out["repeated"].append(dict(device=d,arm=arm,mode=mode,policy=policy,replicates=n,
                     mean=float(np.mean(cost)),std=float(np.std(cost)),lo=min(cost),
                     p95=float(np.quantile(cost,.95)),hi=max(cost),miss=sum(q["miss"] for q in stats),
                     regret_max=max(regs,default=""),risk_total=sum(q["risk"] for q in stats),
                     winners=json.dumps(Counter(q["variant"] or "empty" for q in stats),sort_keys=True)))
    return out


def study(dest=DATA,repeats=dec.TRIALS):
    if json.loads((dest/"restore_protocol.json").read_text(encoding="utf8"))!=json.loads(json.dumps(protocol(dest))):
        raise ValueError("Protocol changed")
    checks=rows("screen",dest)
    direct=lookup(rows("direct",dest))
    fore=lookup(rows("forecast",dest))
    caps=lookup(rows("controls",dest))
    if len(fore)!=len(direct) or len(direct)!=11*6*me.M:
        raise ValueError("Panel size")
    for k,r in direct.items():
        if r["key"]!=fore[k]["key"] or any(int(fore[k]["direct"]) and
            abs(float(r[j])-float(fore[k][j]))>SLACK for j in ("L","F","b")):
            raise ArithmeticError("Prediction join mismatch")
    out={"truth":[]}
    for d in ORDER:
        c=ceiling(d,caps)
        for arm in se.ARMS:
            vs=pool(d,arm,checks)
            for mode in me.MODES:
                tab=truth(d,arm,vs,direct,c,mode)
                out["truth"].extend(tab.values())
                if mode in EVAL:
                    data=compare(d,arm,mode,vs,tab,direct,fore,c,repeats)
                    for j,a in data.items():
                        out.setdefault(j,[]).extend(a)
            print("replay",d,arm,flush=True)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",action="store_true")
    p.add_argument("--evidence",action="store_true")
    a=p.parse_args()
    if a.protocol:
        emit(DATA,"protocol",protocol())
    elif a.evidence:
        emit(DATA,"evidence",evidence())
    else:
        for j,records in study().items():
            save(DATA,j,records)
