"""Replay the locked policies against billed observations, then score on the census."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import math
import numpy as np

from .stop_engine import (ALL, NEW, MESHES, ORDER, DIMS, TRAIN, LEVELS, CAP, COST, P, M, EXTRA,
                          SEED, TRIALS, ALPHA, SINGLE, POLICIES, RANDOM, GROUP, EPS, TOL, POINTS,
                          simulate, prepare, contribution, fixed, combine, threshold, decision, bound,
                          lookup, profiles, fronts, pick, scale, equiv)
from .stop_forecast import build, physical
from .stop_model import BASE, DATA, rows, write_table, load, frozen, geometry_id
from .active_mac import BG, source, SPATIAL
from .active_decision import number
from .fab_archive import write_npz

FILES=("stop_model","stop_generate","stop_batch","stop_archive","stop_replay",
       "stop_panel","stop_forecast","stop_engine","stop_spatial")
EPS_NUM=1.e-9


def digest(p):
    data=p.read_bytes()
    if p.suffix in (".py",".json"):
        data=data.replace(b"\r\n",b"\n")
    return hashlib.sha256(data).hexdigest()


def protocol(dest=DATA):
    return dict(base=BASE,seed=SEED,trials=TRIALS,alpha=ALPHA,allocation=SINGLE,
                policies=POLICIES,cap=CAP,warmup=56,
                files={name+".py":digest(dest.parent/(name+".py")) for name in FILES},
                forecast=digest(dest/"stop_forecast.csv"))


def lock(dest=DATA):
    # This stage requires the R6 panel, never the independent archive.
    write_table(dest/"stop_forecast.csv",build(dest))
    p=dest/"stop_protocol.json"
    data=json.dumps(protocol(dest),indent=2)+"\n"
    if p.is_file() and p.read_text(encoding="utf8")!=data:
        raise ValueError("Frozen forecast or decision rule changed")
    p.write_text(data,encoding="utf8")


def stream(pred,direct):
    def paid(d,v,m,s):
        return direct[d,v,m,s]
    records=defaultdict(list)
    for d in ORDER:
        for a in POLICIES:
            for name,items in simulate(d,pred,a,paid).items():
                records[name].extend(items)
    return dict(records)


def exact(pred,direct):
    truth={**pred,**direct}
    scores,points,grid=[],[],[]
    for d in ORDER:
        state={(v,m,s):truth[d,v,m,s] for v in ALL for m,s in POINTS}
        set_d=profiles(d,state)
        for q in set_d:
            v=q["variant"]
            q.update(chosen=int(q is pick(set_d)),age="new" if v in NEW else "prior")
            scores.append(q)
            for m in MESHES:
                block=[]
                for mm,s in POINTS:
                    if mm!=m:
                        continue
                    a,h=state[v,m,s],state["inc",m,s]
                    if (m,s) not in LEVELS["direct"] and (d,v,m,s) not in direct:
                        raise ValueError("Incomplete direct support")
                    if a["key"]!=q["key"]:
                        raise ValueError("Mismatched observation")
                    z={j:float(a[j]) for j in ("L","F","b")}
                    for j in ("L","F"):
                        z["D"+j]=number(d,s,j,a[j])-number(d,s,j,h[j])
                    block.append(dict(device=d,mesh=m,scenario=s,source=source(s),variant=v,key=q["key"],**z,
                                      spatial=int(source(s) in SPATIAL),
                                      passed=int(max(z["DL"],z["DF"])<=EPS+10*TOL)))
                points.extend(block)
                stats=dict(device=d,mesh=m,variant=v,key=q["key"],chosen=q["chosen"],
                           N=block[0]["L"],nominal_F=block[0]["F"],fails=sum(1-r["passed"] for r in block))
                for col in ("L","F","DL","DF"):
                    worst=max(block,key=lambda r:r[col])
                    stats.update({col:worst[col],col+"_case":worst["scenario"]})
                grid.append(stats)
    return dict(truth=scores,points=points,grid=grid)


def errors(pred,direct):
    from .stop_spatial import history,fit
    samples,scales=history()
    analogues={(k,model):fit(k[0],group,scales[k],model)
               for k,group in samples.items() for model in ("white","constant")}
    old={x.key for group in samples.values() for x in group}
    for (d,v,m,s),q in direct.items():
        if v=="inc":
            continue
        h=direct[d,"inc",m,s]
        f=pred[d,v,m,s]
        for j in ("L","F"):
            y=number(d,s,j,q[j])-number(d,s,j,h[j])
            if v in NEW and q["key"] in old:
                raise ValueError("Calibration overlap")
            k=d,m,j
            split="uniform"
            if source(s) in SPATIAL:
                split=("seen" if any(x.source==s for x in samples[k]) else
                       "opposite" if any(x.mode==s.split("_",1)[1] for x in samples[k]) else "novel")
            for model in (("raw","shift","width","space","white","constant") if split!="uniform"
                          else ("raw","space")):
                p=float(f[("raw_" if model in ("raw","width") else "")+"D"+j])
                tag="raw_" if model in ("raw","shift") else ""
                l,u=p-float(f[tag+"lo"+j]),p+float(f[tag+"hi"+j])
                if model in ("white","constant"):
                    reg,w=analogues[k,model]
                    x=float(f["raw_D"+j])
                    delta,amp=reg.predict(s,x)
                    ref=number(d,s,j,pred[d,"inc",m,s][j])
                    p=number(d,s,j,physical(d,s,j,ref+x+delta))-ref
                    l,u=p-amp*w[0],p+amp*w[1]
                yield dict(device=d,mesh=m,scenario=s,variant=v,key=q["key"],model=model,metric=j,split=split,
                           spatial=int(source(s) in SPATIAL),age="new" if v in NEW else "prior",
                           predicted=p,actual=y,error=y-p,absolute=abs(y-p),lo=l,hi=u,width=u-l,
                           covered=int(l-EPS_NUM<=y<=u+EPS_NUM),above=int(y>u+EPS_NUM),
                           accepted=int(u<=EPS+EPS_NUM),point=int(p<=EPS+EPS_NUM),passed=int(y<=EPS+EPS_NUM))


def test_against(pool,truth,chosen):
    reference={q["variant"]:q for q in truth}
    oracle=pick(truth)
    sel=reference[chosen]
    out=dict(hit=int(sel["key"]==oracle["key"]),optimum=oracle["variant"],admitted=sel["feasible"],
             regret=sel["score"]-oracle["score"] if sel["feasible"] else "",pareto=sel["front"])
    for key in ("feasible","front","nw"):
        for sign,tag in ((1,"fp"),(-1,"fn")):
            out[key+"_"+tag]=sum(q[key]-reference[q["variant"]][key]==sign for q in pool)
    return out


def compare(t):
    targets={d:[q for q in t["truth"] if q["device"]==d] for d in ORDER}
    def group(name,d,p):
        return [q for q in t[name] if q["device"]==d and q["policy"]==p]
    for q in t["decisions"]:
        d,a=q["device"],q["policy"]
        partials=group("proofs",d,a)
        oracle=targets[d]
        est=group("estimated",d,a)
        q.update(test_against(est,oracle,q["variant"]))
        q["violation"]=int(not q["admitted"] or q["regret"]>q["tau"]+SLACK_REVIEW)
        for name,k in (("eligible","feasible"),("front","front"),("nw","nw")):
            lo,hi=name+"_lo",name+"_hi"
            q[lo]=sum(r[lo] for r in partials)
            q[hi]=sum(r[hi] for r in partials)
            for r in partials:
                val=next(x[k] for x in oracle if x["variant"]==r["variant"])
                if not r[lo]<=val<=r[hi]:
                    raise ArithmeticError("Invalid Pareto enclosure")
        exact=next(x for x in oracle if x["variant"]==q["variant"])
        if not exact["feasible"] or abs(q["score"]-exact["score"])>1.e-10:
            raise ValueError("Unverified incumbent")
    results=[]
    for d in ORDER:
        for a in POLICIES:
            for n in range(1 if a=="cold" else 3):
                z=[x for x in group("prefix",d,a) if x["blocks"]==n]
                for method in ("point","guarded"):
                    pool=[dict(x,feasible=x["feasible" if method=="point" else "guarded"]) for x in z]
                    fronts(pool)
                    chosen=pick(pool)["variant"]
                    results.append(dict(policy=a,device=d,mode=method,blocks=n,mac=16*n,variant=chosen,
                                        **test_against(pool,targets[d],chosen)))
    return results


SLACK_REVIEW=1.e-9

def repetitions(pred,direct,observed,policies=RANDOM,trials=TRIALS):
    # Faster post-census Monte Carlo. Cache all potential block statistics, but
    # only index the next member after the current decision returns "continue".
    truth={**pred,**direct}
    for d in ORDER:
        state={(v,m,s):truth[d,v,m,s] for v in ALL for m,s in POINTS}
        oracle=pick(profiles(d,state))
        index={v:fixed(d,state,v) for v in ALL}
        paid={v:contribution(d,state,v,range(P)) for v in ALL}
        block={(v,t):contribution(d,state,v,GROUP[t]) for v in ALL for t in EXTRA}
        inc=bound(index["inc"],contribution(d,state,"inc",range(M)))
        for p in policies:
            if p not in RANDOM:
                raise ValueError("Not a randomized policy")
            cash,warm,order,_,_=prepare(d,pred,p,lambda *k:direct[k])
            remaining=[t for t in EXTRA if t not in warm]
            tau=.005 if p=="relaxed" else 0.
            point,=[q for q in observed if q["policy"]==p and q["device"]==d]
            for k in range(trials):
                seed=SEED+k
                winners=[inc]
                mac=cash.charges()
                rejected=0
                for v in order:
                    agg=paid[v]
                    for t in warm:
                        agg=combine(agg,block[v,t])
                    known=agg[2]
                    path=remaining.copy()
                    np.random.default_rng([seed,ORDER.index(d),ALL.index(v)]).shuffle(path)
                    seen=[]
                    for j in range(len(path)+1):
                        how,q,_,_=decision(p,index[v],agg,known,winners,seen,len(path)-j,len(path),tau)
                        if how!="continue":
                            break
                        a=block[v,path[j]]
                        seen.append(a[2])
                        agg=combine(agg,a)
                        mac+=COST
                    rejected+=int(how=="risk")
                    if how=="complete" and q["feasible"]:
                        winners.append(q)
                win=threshold(winners)
                regret=win["score"]-oracle["score"]
                if k==0 and (mac!=point["mac"] or win["key"]!=point["key"] or rejected!=point["risk"]):
                    raise ValueError("Offline permutations and streaming disagree")
                yield dict(policy=p,device=d,seed=seed,variant=win["variant"],
                           mac=mac,hit=int(win["key"]==oracle["key"]),risk_cuts=rejected,
                           regret=regret,violation=int(regret>tau+SLACK_REVIEW))


def resolution(t,dest):
    identity={(q["key"],int(q["mesh"]),q["scenario"]):q for q in t["points"]}
    out=[]
    for x in rows("high_points",dest):
        m=int(x["mesh"])
        d=x["device"]
        if not x["variant"].startswith("next_") or m!=50:
            continue
        series=sorted([q for q in rows("high_points",dest) if q["key"]==x["key"]],key=lambda q:int(q["mesh"]))
        if len(series)!=2:
            raise ArithmeticError("Incomplete grid challenge")
        series=[identity[x["key"],g,x["scenario"]] for g in MESHES]+series
        v=x["variant"].removeprefix("next_")
        for y in series:
            if y["device"]!=d or y["scenario"]!=x["scenario"] or y["key"]!=x["key"]:
                raise ValueError("Wrong critical case")
            out.append(dict(device=d,variant=v,key=x["key"],scenario=x["scenario"],mesh=int(y["mesh"]),
                            **{k:float(y[k]) for k in ("L","F","DL","DF")},passed=int(y["passed"])))
    if len(out)!=32:
        raise ValueError("Missing new critical challenge")
    return out


def evidence(dest=DATA):
    up=json.loads((dest/"active_evidence.json").read_text(encoding="utf8"))
    for tag in ("code","data"):
        root=dest if tag=="data" else dest.parent
        if any(digest(root/p)!=h for p,h in up[tag].items()):
            raise ValueError("Upstream drift")
    files=[f for f in sorted(dest.glob("stop_*")) if f.suffix in (".csv",".npz")]
    return dict(base=BASE,data={f.name:digest(f) for f in [*files,dest/"stop_protocol.json",
                      dest/"stop_lock.json",dest/"active_evidence.json"]},
                code={p.name:digest(p) for p in sorted(dest.parent.glob("*stop*.py"))})


def evaluate(dest=DATA):
    if json.loads((dest/"stop_protocol.json").read_text(encoding="utf8"))!=json.loads(json.dumps(protocol(dest))):
        raise ValueError("Protocol changed")
    pred=lookup(rows("forecast",dest))
    direct=lookup(rows("census",dest))
    if len(direct)!=3360 or len(pred)!=4788:
        raise ValueError("Census coverage")
    t=stream(pred,direct)
    write_table(dest/"stop_charges.csv",t["charges"])
    locked=dict(choices={p:{r["device"]:r["key"] for r in t["decisions"] if r["policy"]==p}
                         for p in POLICIES},charges=digest(dest/"stop_charges.csv"))
    path=dest/"stop_lock.json"
    if path.is_file() and json.loads(path.read_text(encoding="utf8"))!=locked:
        raise ValueError("Query log changed")
    path.write_text(json.dumps(locked,indent=2)+"\n",encoding="utf8")
    t.update(exact(pred,direct))
    t["screen"]=compare(t)
    t["forecast_errors"]=list(errors(pred,direct))
    t["resolution"]=resolution(t,dest)
    for k,v in t.items():
        write_table(dest/("stop_"+k+".csv"),v)
    designs={**frozen(),**load(dest/"stop_shortlist.npz")}
    release={}
    for q in t["decisions"]:
        d=q["device"]
        pair=designs[d,q["variant"]]
        if q["key"]!=geometry_id(*pair):
            raise ValueError("Bad release")
        release[d,q["policy"]]=pair
    write_npz(dest/"stop_selected.npz",release)
    write_npz(dest/"stop_verified.npz",{(d,"winner"):release[d,"census"] for d in ORDER})
    print({k:len(v) for k,v in t.items()},flush=True)
    repeats=list(repetitions(pred,direct,t["decisions"]))
    write_table(dest/"stop_repetitions.csv",repeats)
    print("repeat",len(repeats),flush=True)


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage",choices=("lock","evaluate","manifest"),default="evaluate")
    stage=ap.parse_args().stage
    if stage=="lock":
        lock()
    elif stage=="evaluate":
        evaluate()
    else:
        (DATA/"stop_evidence.json").write_text(json.dumps(evidence(),indent=2)+"\n",encoding="utf8")
