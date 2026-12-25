"""Frozen, pre-census forecasts. No direct values beyond the paid 17 cases."""
import numpy as np
from .active_mac import source, SPATIAL
from .active_decision import envelope, number, JOBS
from .stop_model import (DATA, rows, write_table, ALL, NEW, ORDER, MESHES, TRAIN, LEVELS, DIMS,
                         values, report, criterion, scale, EPS, TOL)
from .stop_spatial import adjust
from .reserve_select import fronts, pick

POINTS=LEVELS["direct"]+tuple(x for x in LEVELS["panel"] if x not in LEVELS["direct"])
M=len(POINTS)
P=len(LEVELS["direct"])
if POINTS[:P]!=LEVELS["direct"] or POINTS[:len(TRAIN)]!=TRAIN or M!=114:
    raise ValueError("Changed manufacturing panel")


def physical(d,s,j,y):
    z=max(0.,y/scale(s))
    if j=="F" and d.endswith("rot"):
        return float(360/np.pi*np.arcsin(min(z/2.,1.)))
    return z


def lookup(records):
    return {(q["device"],q["variant"],int(q["mesh"]),q["scenario"]):q for q in records}


def profiles(d,states):
    """Recompute the three nested gates with actual H on the current support."""
    out=[]
    for v in ALL:
        hard=0.
        for subset in (TRAIN,LEVELS["direct"],POINTS):
            h,g,_=values(d,[states["inc",m,s] for m,s in subset])
            obs=values(d,[states[v,m,s] for m,s in subset])
            z=report(criterion(d,*obs,inherited=hard,reference=(h,g,np.array([scale(s) for _,s in subset]))))
            hard=z["hard"]
        out.append(dict(device=d,variant=v,key=states[v,*POINTS[0]]["key"],**z))
    fronts(out)
    return out


def build(dest=DATA):
    cal=lookup(rows("calibration",dest))
    init=lookup(rows("panel",dest))
    if len(init)!=len(ALL)*len(ORDER)*M:
        raise ValueError("Incomplete panel")
    result=[]
    for d in ORDER:
        for v in ALL:
            width={}
            for m in MESHES:
                for j in JOBS:
                    cases=[cal[d,v,g,s] for g,s in LEVELS["direct"] if g==m and source(s)!="nominal"]
                    c=max(abs(number(d,q["scenario"],j,q["direct_"+j])-
                              number(d,q["scenario"],j,q["anchor_"+j])) for q in cases)
                    width[m,j]=tuple(max(z,c) for z in envelope(d,m,j))
            for m,s in POINTS:
                r=init[d,v,m,s]
                h=init[d,"inc",m,s]
                exact=r["method"]=="direct"
                if (exact!=((m,s) in LEVELS["direct"]) or h["method"]!=r["method"] or
                        r["source"]!=source(s) or h["source"]!=source(s) or
                        r["key"]!=init[d,v,*POINTS[0]]["key"] or h["key"]!=init[d,"inc",*POINTS[0]]["key"]):
                    raise ValueError("Invalid frozen support or identity")
                row=dict(device=d,variant=v,mesh=m,scenario=s,key=r["key"],source=source(s),
                         spatial=int(source(s) in SPATIAL),direct=int(exact),b=r["b"])
                for j in JOBS:
                    ref=number(d,s,j,h[j])
                    p=number(d,s,j,r[j])-ref
                    lo,hi=width[m,j] if not exact and v!="inc" else (0.,0.)
                    if row["spatial"] and not exact and v!="inc":
                        a,b,c=adjust(d,m,s,j,p)
                    else:
                        a,b,c=p,lo,hi
                    z=physical(d,s,j,ref+a) if a!=p else float(r[j])
                    row.update({"raw_"+j:r[j],j:z,"raw_D"+j:p,"D"+j:number(d,s,j,z)-ref,
                                "raw_lo"+j:lo,"raw_hi"+j:hi,"lo"+j:b,"hi"+j:c})
                result.append(row)
    return result


def score_initial(pred,mode,d):
    states={}
    for (dev,v,m,s),q in pred.items():
        if d!=dev:
            continue
        r=dict(q)
        if mode=="raw":
            for k in ("L","F","DL","DF","loL","hiL","loF","hiF"):
                r[k]=q["raw_"+k]
        states[v,m,s]=r
    return states


if __name__=="__main__":
    write_table(DATA/"stop_forecast.csv",build())
