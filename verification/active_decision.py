"""Signed paired discrepancy boxes, guarded Pareto rankings and verification priorities."""
from functools import lru_cache
import numpy as np
from .active_model import (ORDER, MESHES, ALL, NEW, DATA, EPS, TOL, DIMS, prior, rows, criterion,
                           values, report, scale, equiv, LEVELS, TRAIN)
from .active_protocol import PAID, AVAILABLE, HIDDEN, SIZE, TAGS
from .active_mac import source, siblings, BG
from .active_panel import KEYS
from .reserve_select import fronts, pick

MODES=("fixed","peak","full","balanced","active")
POINTS=LEVELS["panel"]
TAGS_X=ALL[1:]
JOBS=("L","F")


def number(d,s,k,value):
    z=float(value)
    return float(scale(s)*(equiv(d,z) if k=="F" else z))


@lru_cache(None)
def envelope(d,m,j):
    # Only prior studies. Exclude both current audit sources for this device.
    data=prior("validation")+prior("stress_pairs")
    gap=[float(q["delta"])-float(q["est_delta"]) for q in data
         if q["device"]==d and int(q["mesh"])==m and q["metric"]==j
         and source(q["scenario"]) not in HIDDEN[d] and q["variant"]!="inc"]
    return max(0.,-min(gap)),max(0.,max(gap))


def radii(dest=DATA,devices=ORDER):
    train={(q["device"],q["variant"],int(q["mesh"]),q["scenario"]):q for q in rows("calibration",dest)}
    result=[]
    for d in devices:
        for m in MESHES:
            for v in TAGS_X:
                for j in JOBS:
                    err=[]
                    for mm,s in LEVELS["direct"]:
                        if mm!=m or source(s)=="nominal":
                            continue
                        t=train[d,v,m,s]
                        a=number(d,s,j,t["anchor_"+j])
                        b=number(d,s,j,t["direct_"+j])
                        err.append((abs(a-b),s))
                    c,arg=max(err)
                    l,u=envelope(d,m,j)
                    result.append(dict(device=d,variant=v,mesh=m,metric=j,old_lo=l,old_hi=u,
                                       low=max(l,c),high=max(u,c),anchored=c,trigger=arg))
    return result


def base_panel(dest=DATA):
    out={}
    for q in rows("panel",dest):
        d,v,m,s=q["device"],q["variant"],int(q["mesh"]),q["scenario"]
        out[d,v,m,s]=dict(q,mesh=m,**{k:float(q[k]) for k in KEYS})
    return out


def indexes(base,radii_rows,channel="depth"):
    states={}
    for (d,v,m,s),q in base.items():
        current=q.copy()
        if channel=="nominal" and q["method"]=="prediction":
            current.update({k:float(q["prior_"+k]) for k in KEYS})
        states.setdefault(d,{})[v,m,s]=current
    radii_idx={(q["device"],q["variant"],int(q["mesh"]),q["metric"]):
               tuple(float(q[k]) for k in ("low","high","anchored")) for q in radii_rows}
    return states,radii_idx


def width(d,v,m,k,method,radii_idx,mode):
    if v=="inc" or method=="direct" or mode=="point":
        return 0.,0.
    l,u,c=radii_idx[d,v,m,k]
    if mode=="pooled":
        data=[radii_idx[d,v,g,k] for g in MESHES]
        l,u,c=np.max(data,axis=0)
    if method=="anchor" and mode!="wide":
        return c,c
    return l,u


def plot_points(d,states,radii_idx,mode="grid"):
    for v in ALL:
        for m,s in POINTS:
            q,h=states[v,m,s],states["inc",m,s]
            r=dict(device=d,variant=v,key=q["key"],mesh=m,scenario=s,source=q["source"],
                   method=q["method"],L=float(q["L"]),F=float(q["F"]))
            for k in JOBS:
                delta=number(d,s,k,q[k])-number(d,s,k,h[k])
                lo,hi=width(d,v,m,k,q["method"],radii_idx,mode)
                r.update({"D"+k:delta,"lower_"+k:delta-lo,"upper_"+k:delta+hi})
            yield r


def results(d,states,radii_idx,mode="grid",supported=False):
    # Primary comparison always inherits exactly the same 9 and 17 conditions.
    points=list(plot_points(d,states,radii_idx,mode))
    common=[p for p in POINTS if all(states[v,p[0],p[1]]["method"]=="direct" for v in ALL)]
    full=LEVELS["direct"]+tuple(p for p in common if p not in LEVELS["direct"]) if supported else POINTS
    if len(set(full))!=len(full) or tuple(full[:12])!=TRAIN[:12]:
        raise ValueError("Invalid score ordering")
    out=[]
    for v in ALL:
        domain=[r for r in points if r["variant"]==v and (not supported or r["method"]=="direct"
                                                            and (r["mesh"],r["scenario"]) in common)]
        if len(domain)!=len(full) or len({r["key"] for r in domain})!=1:
            raise ValueError("Unmatched geometry")
        hard=0.
        for subset in (TRAIN,LEVELS["direct"],full):
            L0,F0,_=values(d,[states["inc",m,s] for m,s in subset])
            velocities=np.array([scale(s) for m,s in subset])
            obs=values(d,[states[v,m,s] for m,s in subset])
            z=report(criterion(d,*obs,inherited=hard,reference=(L0,F0,velocities)))
            hard=z["hard"]
        signed={col:max(r[col] for r in domain) for col in ("lower_L","lower_F","upper_L","upper_F")}
        for k in JOBS:
            if abs(max(r["D"+k] for r in domain)-z["D"+k])>1.e-9:
                raise ArithmeticError("Signed change mismatch")
        potential=hard<=1+TOL and max(signed["lower_L"],signed["lower_F"])<=EPS+10*TOL
        safe=hard<=1+TOL and max(signed["upper_L"],signed["upper_F"])<=EPS+10*TOL
        ix=max(((r["upper_"+j],r["mesh"],r["scenario"],j) for r in domain for j in JOBS))
        raw=z.pop("feasible")
        out.append(dict(device=d,variant=v,key=domain[0]["key"],**z,**signed,raw=raw,
                     possible=int(potential),feasible=int(safe),active_mesh=ix[1],active_case=ix[2],
                     active_metric=ix[3],direct=sum(r["method"]=="direct" for r in domain),
                     anchored=sum(r["method"]=="anchor" for r in domain)))
    fronts(out)
    win=pick(out)
    if win is None or not win["front"]:
        raise ArithmeticError("Missing feasible frontier")
    for r in out:
        r["chosen"]=int(r is win)
    return out,points


def penalty(x):
    return float(x>EPS+10*TOL)+max(x-EPS,0.)/EPS+.02*x/EPS


def radius(lo,hi):
    return .5*(penalty(hi)-penalty(lo))


def priorities(d,states,radii_idx):
    profiles,points=results(d,states,radii_idx)
    win=pick(profiles)
    weights={}
    for q in profiles[1:]:
        z=(win["score"]-q["score"])/.01
        weights[q["variant"]]=(.02+float(q["possible"])*(1+max(z,0.))/(1+max(-z,0.)))
    benefit={}
    for q in points:
        v,m,t=q["variant"],q["mesh"],q["source"]
        if v=="inc" or t not in AVAILABLE[d] or q["method"]=="direct":
            continue
        a=benefit.setdefault((m,t),{})
        before,after,peak=a.get(v,(0.,0.,-np.inf))
        for j in JOBS:
            x=q["D"+j]
            lo,hi=q["lower_"+j],q["upper_"+j]
            c=radii_idx[d,v,m,j][2]
            before+=weights[v]*radius(lo,hi)
            after+=weights[v]*radius(max(lo,x-c),min(hi,x+c))
            peak=max(peak,x)
        a[v]=before,after,peak
    return win,benefit


def actions(d,states,radii_idx,strategy):
    # Quotes before buying a source. Anchoring credit uses a frozen-center proxy.
    win,x=priorities(d,states,radii_idx)
    options=[]
    for (m,t),r in x.items():
        pending=tuple(v for v in TAGS_X if v in r)
        amount=sum(r[v][0] for v in pending)
        total=amount
        if strategy in ("peak","fixed","full"):
            if len(pending)!=6:
                raise ArithmeticError("Incomplete full packet")
            buy=TAGS
            if strategy=="peak":
                total=max(y[2] for y in r.values())
            if strategy=="fixed":
                if t not in ("mix_plus","minus2_background"):
                    continue
                total=float(t=="mix_plus")
        elif len(pending)==6:
            top=sorted(pending,key=lambda v:(-r[v][1],-r[v][0],v))[:2]
            buy=(BG,"inc",*top)
            total=amount-sum(r[v][1] for v in pending if v not in top)
        elif len(pending)==4:
            buy=pending
        else:
            raise ValueError("Invalid partial packet")
        options.append(dict(device=d,mesh=m,source=t,buy=" ".join(buy),cost=len(buy),
                            kind="complete" if BG not in buy else "all" if len(buy)==8 else "anchor",
                            weight=total/len(buy),debt=amount,before=win["variant"],score=win["score"]))
    return sorted(options,key=lambda q:(-q["weight"],q["mesh"],q["device"],q["source"]))


def choose(states,radii_idx,strategy,wave,spent):
    # A whole-device call has one mesh; balance M30 and M40 separately.
    if strategy not in MODES:
        raise ValueError(strategy)
    options={d:actions(d,states[d],radii_idx,strategy) for d in states}
    chosen=[]
    for m in MESHES:
        quotes=[next(q for q in v if q["mesh"]==m) for d,v in options.items() if spent[d,m]<24]
        if strategy=="active" and wave>=2:
            # First two rounds serve everyone. Four more serve half per mesh per round.
            # Reserve enough future capacity to avoid an impossible final round.
            slots=len(states)//2
            if len(states)%2:
                raise ValueError("Pooled allocation requires an even number of devices")
            quotes.sort(key=lambda q:(-q["weight"],q["device"]))
            quotes=quotes[:slots]
            if len(quotes)!=slots:
                raise ArithmeticError("Insufficient pooled capacity")
        chosen.extend(quotes)
    return chosen


def rounds(strategy):
    return dict(fixed=2,peak=2,full=2,balanced=4,active=6)[strategy]
