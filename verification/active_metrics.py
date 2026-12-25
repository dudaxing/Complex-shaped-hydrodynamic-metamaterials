"""Post-lock learning curves and matched observations. Never imported by acquisition."""
from collections import defaultdict
from math import fsum
from .active_model import ALL, ORDER, MESHES, EPS, TOL
from .active_decision import MODES, JOBS


def learning(tables):
    ref={}
    for q in tables["profiles"]:
        if q["stage"] in ("blind","common","updated"):
            ref.setdefault((q["stage"],q["device"]),{})[q["variant"]]=q
    paths=defaultdict(list)
    for q in tables["outcomes"]:
        if q["stage"]=="start":
            paths["shared",-1].append(dict(q,n30=0,n40=0))
    for q in tables["sequence"]:
        paths[q["strategy"],q["wave"]].append(q)
    for (strategy,wave),group in paths.items():
        if {r["device"] for r in group}!=set(ORDER) or len(group)!=len(ORDER):
            raise ValueError("Incomplete decision wave")
        if sum(r["n30"]-r["n40"] for r in group)!=0:
            raise ValueError("Unbalanced grids")
        for stage in ("blind","common","updated"):
            for q in group:
                pool=ref[stage,q["device"]]
                oracle,=[r for r in pool.values() if r["chosen"]]
                actual=pool[q["variant"]]
                if actual["key"]!=q["key"]:
                    raise ValueError("Incorrect counterfactual geometry")
                yield dict(strategy=strategy,wave=wave,reference=stage,device=q["device"],
                           total=sum(r["n30"]+r["n40"] for r in group),n30=q["n30"],n40=q["n40"],
                           variant=q["variant"],key=q["key"],optimum=oracle["variant"],
                           hit=int(q["key"]==oracle["key"]),admitted=actual["feasible"],
                           robust=actual["front"],score=actual["score"],oracle=oracle["score"],
                           regret=actual["score"]-oracle["score"] if actual["feasible"] else "")


def profile_by_mesh(tables):
    groups=defaultdict(list)
    for q in tables["points"]:
        if q["strategy"]=="shared":
            groups[q["device"],q["mesh"],q["variant"]].append(q)
    for d in ORDER:
        for m in MESHES:
            for stage in ("common","updated"):
                selected=None
                for v in ALL:
                    group=[r for r in groups[d,m,v] if stage=="updated" or r["method"]=="direct"]
                    nominal,=[r for r in group if r["scenario"]=="nominal"]
                    cases={q["scenario"] for q in group}
                    if len(cases)!=len(group) or (selected is not None and cases!=selected):
                        raise ValueError("Inconsistent mesh supports")
                    selected=cases
                    out=dict(device=d,mesh=m,stage=stage,variant=v,key=nominal["key"],cases=len(cases),
                             direct=sum(r["method"]=="direct" for r in group),N=nominal["L"],nominal_F=nominal["F"])
                    for k in ("L","F","DL","DF","upper_L","upper_F"):
                        x=max(group,key=lambda r:r[k])
                        out[k]=x[k]
                        out[k+"_case"]=x["scenario"]
                        out[k+"_method"]=x["method"]
                    yield out


def residuals(tables):
    # Paired pre-closure errors on exactly the same union of acquired channels.
    # Include measurements as zero in total error, and isolate pending entries separately.
    rows=tables["points"]
    index={(r["device"],r["mesh"],r["variant"],r["scenario"],r["metric"]):r
           for r in tables["errors_transfer"] if r["group"]=="union" and r["model"]=="depth"}
    groups=defaultdict(list)
    for r in rows:
        if r["strategy"] not in MODES or r["variant"]=="inc":
            continue
        for j in JOBS:
            key=r["device"],r["mesh"],r["variant"],r["scenario"],j
            if key not in index:
                continue
            if r["key"]!=index[key]["key"]:
                raise ValueError("Stale geometry in error comparison")
            actual=index[key]["direct"]
            e=actual-r["D"+j]
            if r["method"]=="direct" and abs(e)>1.e-10:
                raise ArithmeticError("Direct observation disagrees with closure")
            for kind in ("all",r["method"]):
                groups[r["strategy"],r["device"],r["mesh"],j,kind].append(
                    (actual,e,r["lower_"+j],r["upper_"+j]))
    tol=10*TOL
    for (a,d,m,j,kind),values in groups.items():
        yield dict(strategy=a,device=d,mesh=m,metric=j,method=kind,count=len(values),
                   absolute_sum=fsum(abs(e) for y,e,l,u in values),worst=max(abs(e) for y,e,l,u in values),
                   squared_sum=fsum(e*e for y,e,l,u in values),width_sum=fsum(u-l for y,e,l,u in values),
                   below=sum(y<l-tol for y,e,l,u in values),above=sum(y>u+tol for y,e,l,u in values),
                   false_safe=sum(u<=EPS+tol<y for y,e,l,u in values),
                   false_reject=sum(y<=EPS+tol<u for y,e,l,u in values))


def finite_check(dest):
    import numpy as np
    from .active_model import rows, observed, TRAIN, equiv, scale
    with (np.load(dest/"active_observations.npz") as ob,
          np.load(dest/"active_finite.npz") as f):
        for q in rows("search",dest):
            k=int(q["index"])-8
            if k<0:
                continue
            d=q["device"]
            prefix=d+"__"+q["center"]+"__"
            i=int(f[prefix+"picked"][k])
            x=ob[d+"__"+q["variant"]+"__z"]
            goal=ob[d+"__goal"]
            for model in ("linear","finite"):
                y=f[prefix+model][i]
                for j,truth,est in zip(JOBS,observed(d,x,goal)[:2],observed(d,y,goal)[:2],strict=True):
                    for (m,s),t,a in zip(TRAIN,truth,est,strict=True):
                        def unit(b):
                            return scale(s)*(equiv(d,b) if j=="F" else b)
                        yield dict(device=d,center=q["center"],variant=q["variant"],key=q["key"],
                                   cells=k+1,model=model,mesh=m,scenario=s,metric=j,estimated=a,
                                   assembled=t,absolute=abs(unit(t)-unit(a)))


def sensitivity(tables,limit=.20):
    # With the search and observations fixed, only eligibility changes with tolerance.
    from .reserve_select import fronts, pick
    groups=defaultdict(list)
    for r in tables["profiles"]:
        groups[r["strategy"],r["stage"],r["device"]].append(r)

    def compare(pool,epsilon,point):
        cols=("DL","DF") if point else ("upper_L","upper_F")
        out=[]
        for q in pool:
            threshold=round(max(q[k] for k in cols)-10*TOL,12)
            ok=q["hard"]<=1+TOL and threshold<=epsilon
            out.append(dict(q,feasible=int(ok),threshold=threshold))
        fronts(out)
        return out,pick(out)

    for d in ORDER:
        truth=groups["shared","common",d]
        for strategy in ("shared",*MODES):
            group=groups[strategy,"start" if strategy=="shared" else "locked",d]
            for point in (False,True):
                pivots={0.,limit,EPS}
                for p,flag in ((truth,False),(group,point)):
                    for q in compare(p,0.,flag)[0]:
                        if 0.<q["threshold"]<limit:
                            pivots.add(q["threshold"])
                cuts=sorted(pivots)
                for lo,hi in zip(cuts,cuts[1:]):
                    raw,best=compare(group,lo,point)
                    ref,oracle=compare(truth,lo,False)
                    if [x["key"] for x in raw]!=[x["key"] for x in ref]:
                        raise ValueError("Mismatched sensitivity controls")
                    matched,=[q for q in ref if q["key"]==best["key"]]
                    yield dict(device=d,strategy=strategy,mode="point" if point else "guarded",
                               left=lo,right=hi,mass=(hi-lo)/limit,variant=best["variant"],
                               optimum=oracle["variant"],admitted=matched["feasible"],
                               hit=int(matched["key"]==oracle["key"]),
                               false_safe=sum(x["feasible"]>y["feasible"] for x,y in zip(raw,ref)),
                               false_reject=sum(x["feasible"]<y["feasible"] for x,y in zip(raw,ref)),
                               front_diff=sum(x["front"]!=y["front"] for x,y in zip(raw,ref)))


def metrics(tables,dest):
    return dict(sensitivity=list(sensitivity(tables)),update_errors=list(finite_check(dest)),
                curves=list(learning(tables)),grid=list(profile_by_mesh(tables)),
                residuals=list(residuals(tables)))
