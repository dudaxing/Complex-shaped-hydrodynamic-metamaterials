"""Forecast unpurchased fields. Neither the low-grid replay nor transfer sees the census."""
from pathlib import Path
import argparse
import math
import numpy as np
from . import restore_archive as ar, restore_measure as me
from . import restore_batch as batch, restore_mac as rm
from .active_panel import second_anchor, region
from .floor_panel import raw
from .stop_forecast import lookup,physical
from . import stop_spatial as spatial
from .active_decision import number
from .stop_model import DATA,rows as upstream, read, geometry_id, scale


def rows(label,dest=DATA):
    return read(dest/f"restore_{label}.csv")


def fields(d,x):
    goal=region(d)[2]
    if d.endswith("rot"):
        y=float(x["angle_deg"])-math.degrees(math.atan2(goal[1,0],goal[0,0]))
        if abs(y)>90:
            raise ArithmeticError("Outside the local angle chart")
    elif d.endswith("conc"):
        y=float(x["gain"])-goal[0,0]
    else:
        y=float(x["E"])
    if abs(abs(y)-float(x["F"]))>1.e-10:
        raise ArithmeticError("Sign or target mismatch")
    return np.array([float(x["L"]),y,float(x["F"]),float(x["b"])])


def build_low(root,d,old):
    """Only direct sources 1..7 per low mesh. All other observations from R6."""
    layouts=batch.layouts(root,d)
    u,logs=raw(root,d,layouts)
    owners=batch.owner(root,d)
    out=[]
    for m in rm.mac.MESHES:
        paid={rm.mac.source(s) for j,s in me.LOW[:me.P] if j==m}
        for v in (*rm.OLD,*batch.chosen(root,d)):
            key=geometry_id(*rm.layout(root,d,v))
            if v not in rm.OLD:
                full={t:rm.get(root,d,owners[v],m,t)[0] for t in paid}
            for t in rm.mac.SOURCES:
                if v not in rm.OLD:
                    if t in paid:
                        x=full[t]
                    else:
                        anchor=second_anchor(t)
                        x=full[anchor]+(u[v,m,t]-u[v,m,anchor])
                    bg=ar.low_bg(root,d,m,t)
                for s in rm.mac.siblings(t):
                    if v in rm.OLD:
                        q=old[d,v,m,s]
                        if q["key"]!=key or (q["method"]=="direct")!=(t in paid):
                            raise ValueError("Wrong upstream support")
                    else:
                        q=ar.measurement(d,s,x,bg)
                    out.append(ar.row(d,v,key,m,t,s,q))
    return out,logs


def low_all(root,dest=DATA):
    low=[];logs=[]
    old=lookup(upstream("panel"))
    for d in batch.ORDER:
        y,cost=build_low(root,d,old)
        low.extend(y);logs.extend(cost)
        print("R6",d,len(y),len(cost),flush=True)
    ar.save(dest,"replay",logs)
    ar.save(dest,"low",low)


def bought(d,variants,direct):
    """Copy only the common initial support and H. Further queries require the audit ledger."""
    return {(v,m,s):direct[d,v,m,s] for v in variants for i,(m,s) in enumerate(me.PANEL)
            if i in me.KNOWN or v==me.H}


def anchor(s):
    if s.startswith("plus5_short"):
        return s[6:]
    return "nominal"


def calibration(d,keys):
    """Drop every menu geometry, including historical re-uses, from transfer training."""
    widths={};models={}
    history,_=spatial.history()
    nonspace=read(DATA/"reserve_validation.csv")+read(DATA/"reserve_stress_pairs.csv")
    for g in rm.mac.MESHES:
        for j in ("L","F"):
            errors=[float(r["delta"])-float(r["est_delta"]) for r in nonspace if
                    r["device"]==d and int(r["mesh"])==g and r["metric"]==j and
                    r["key"] not in keys and r["variant"]!=me.H and r["scenario"] not in spatial.INDEX]
            a=max(map(abs,errors),default=me.EPS)/2
            w=np.array([max(a,-min(errors,default=0.)),max(a,max(errors,default=0.))])
            points=[x for x in history[d,g,j] if x.key not in keys]
            widths[g,j]=w
            models[g,j]=spatial.fit(d,points,w) if points else (None,w)
    return widths,models


def forecast(d,variants,initial,model):
    widths,models=calibration(d,{initial[v,*me.PANEL[0]]["key"] for v in variants})
    h=me.H
    def low(v,g,s):
        return fields(d,model[d,v,g,s])
    def known(v,g,s):
        return fields(d,initial[v,g,s])
    for v in variants:
        key=initial[v,*me.PANEL[0]]["key"]
        for i,(m,s) in enumerate(me.PANEL):
            t=rm.mac.source(s)
            r=known(h,m,s)
            paid=i in me.KNOWN or v==h
            if paid:
                y=known(v,m,s)
                if i<me.P:
                    np.testing.assert_allclose(y,low(v,m,s),atol=1.e-10,rtol=0.)
                direct=y[2]
                width=0.
            elif m in rm.FINE:
                a=anchor(s)
                delta=known(v,m,a)-known(h,m,a)
                z=[]
                for g in rm.mac.MESHES:
                    z.append(low(v,g,s)-low(h,g,s)-(known(v,g,a)-known(h,g,a)))
                y=r+delta+.5*(z[0]+z[1])
                direct=low(v,40,s)[2]
                width=np.abs(z[1]-z[0])
            else:
                y=r+low(v,m,s)-low(h,m,s)
                direct=low(v,m,s)[2]
                width=np.zeros(4)
            l=max(0.,y[0])
            f=abs(y[1]) if not d.endswith("cloak") else max(0.,y[1])
            q=dict(device=d,variant=v,mesh=m,scenario=s,key=key,source=t,direct=int(paid),
                   b=max(0.,y[3]),signed=y[1],copy_F=direct,unsigned_F=max(0.,y[2]),raw_F=f,raw_L=l)
            for j,value,k in (("L",l,0),("F",f,1)):
                ref=number(d,s,j,r[k])
                a=number(d,s,j,value)-ref
                if paid:
                    left=right=0.
                elif m in rm.FINE:
                    margin=max(widths[40,j])
                    u=scale(s)*width[k]*(math.pi/180 if j=="F" and d.endswith("rot") else 1.)
                    left=right=margin+u
                elif t in rm.mac.SPATIAL:
                    reg,w=models[m,j]
                    drift,amp=reg.predict(s,a) if reg is not None else (0.,1.)
                    a+=drift
                    left,right=w*amp
                    value=physical(d,s,j,ref+a)
                else:
                    left,right=widths[m,j]
                q.update({j:value,"lo"+j:left,"hi"+j:right})
            if not all(math.isfinite(float(q[k])) for k in ("L","F","b","signed","unsigned_F")):
                raise ArithmeticError("Nonfinite transfer")
            yield q


def predict(dest=DATA):
    direct=lookup(rows("direct",dest))
    model=lookup(rows("low",dest))
    out=[]
    for d in batch.ORDER:
        vs=tuple(dict.fromkeys(v for dev,v,m,s in direct if dev==d))
        out.extend(forecast(d,vs,bought(d,vs,direct),model))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path)
    a=p.parse_args()
    if a.root:
        low_all(a.root.resolve())
    else:
        ar.save(DATA,"forecast",predict())
