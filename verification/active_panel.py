"""Matched field replay with direct training anchors and same-cross-section depth transfer."""
import argparse
from functools import lru_cache
from pathlib import Path
import numpy as np
from reproduction import geometry
from .active_model import (ORDER,MESHES,DATA,ALL,NEW,STARTS,CHECKS,LEVELS,CHANNELS,read,write_table,field,
                           process,masks,geometry_id,function,prior,origin,scale,equiv)
from .active_replay import group
from .active_mac import source, siblings, SOURCES, ALL_STATES, fp, BG
from .active_protocol import PAID
from .reserve_fields import location, spatial, background
from .floor_panel import raw, backgrounds
from .bridge_analysis import METRICS,check
from .balance_continuous import compact
from .balance_comp import Family
from .bridge_gap import certify

KEYS=(*fp.MODEL_DATA,"Cxx","Cxy","Cyx","Cyy","F","b")


def planar(base,d,v,pair,m,s):
    if v=="inc" and s in CHECKS:
        # Three H controls were carried through the Coop archive. Their two
        # held-out fields are under checks, unlike the training channels.
        key=geometry_id(*pair)
        matches=[r for r in read(DATA/"coop_mac.csv") if r["key"]==key and int(r["mesh"])==m and r["state"]==s]
        if matches:
            r=matches[0]
            p=location(base.parent/("Coop1_"+r["arm"])/"checks",m,s,(d,r["tag"]))
            with np.load(p,allow_pickle=False) as f:
                if f["key"]!=key or r["field_sha256"]!=spatial._hash(f["fields"]):
                    raise ValueError("Historical check changed")
                return f["fields"]
    return field(base,d,v,pair,m,s)


@lru_cache(None)
def region(d):
    core,_,ext=masks(geometry,d)
    with np.load(DATA/"reserve_observations.npz") as f:
        return core,ext,f[d+"__goal"]


def metrics(d,s,x,y,nominal):
    h,g=process(s)[2:4]
    a,b=(fp.couple(u,(h+g)/800.,g/800.) for u in (x,y))
    r=fp.metrics(a,b,2.*nominal,*region(d))
    r.update(F=function(d,r["E"],r["angle_deg"],r["gain"]),
             b=.5*np.hypot(r["Cxx"]-r["Cyy"],r["Cxy"]+r["Cyx"]))
    check(d,r)
    return {k:r[k] for k in KEYS}


def paired_fields(d,s,forecast,h,bg,nominal):
    return {v:metrics(d,s,h+forecast[v]-forecast["inc"],bg,nominal) if v!="inc"
            else metrics(d,s,h,bg,nominal) for v in ALL}


def second_anchor(src):
    # Only use the five search channels for transport. Do not interpolate from test labels.
    if src in ("mix_minus","mix_minus_1560","mix_minus_1720"):
        return "mix_minus_1640"
    if src in ("mix_plus","mix_plus_1560","mix_plus_1720"):
        return "mix_plus_1640"
    return "nominal"


def build(base,devices,dest):
    dest.mkdir(exist_ok=True,parents=True)
    refs=backgrounds(base,devices)
    historical={(q["device"],q["variant"],int(q["mesh"]),q["scenario"]):q for q in prior("matched")}
    table,replay,cal,gap=[],[],[],[]
    for d in devices:
        pairs=group(base,d)
        u,logs=raw(base,d,pairs)
        replay.extend(logs)
        for m in MESHES:
            mac={(v,source(s)):planar(base,d,v,pairs[d,v],m,s) for v in ALL for s in (*CHANNELS,*CHECKS)}
            controls={source(s):background(base.parent,d,m,s) for s in (*CHANNELS,*CHECKS)}
            nom=controls["nominal"]
            def corrected(v,t,anchor):
                q0=refs[m,anchor,d] if v==BG else u[v,m,anchor]
                q=refs[m,t,d] if v==BG else u[v,m,t]
                a=controls[anchor] if v==BG else mac[v,anchor]
                return a+(q-q0)
            for t in SOURCES:
                base_fields={v:corrected(v,t,"nominal") for v in (*ALL,BG)}
                anchor=second_anchor(t)
                model={v:corrected(v,t,anchor) for v in (*ALL,BG)}
                if t not in PAID:
                    np.savez_compressed(base/f"forecast_{d}_{m}_{t}.npz",**model,nominal_bg=nom)
                for s in siblings(t):
                    if t in PAID:
                        measured=paired_fields(d,s,base_fields,mac["inc",t],controls[t],nom)
                    for v in ALL:
                        key=geometry_id(*pairs[d,v])
                        raw_pred=metrics(d,s,base_fields[v],base_fields[BG],nom)
                        pred=metrics(d,s,model[v],model[BG],nom)
                        direct=t in PAID
                        val=metrics(d,s,mac[v,t],controls[t],nom) if direct else pred
                        if v in STARTS:
                            old=historical[d,origin(d,v),m,s]
                            y=val if direct else raw_pred
                            if old["method"]=="prediction" or direct:
                                if old["key"]!=key or max(abs(float(old[k])-y[k]) for k in METRICS)>1.e-10:
                                    raise ArithmeticError(("Baseline changed",d,v,m,s))
                        if direct:
                            cal.append(dict(device=d,variant=v,mesh=m,source=t,scenario=s,key=key,
                                            **{mode+"_"+j:q[j] for j in ("L","F") for mode,q in
                                               (("nominal",raw_pred),("anchor",measured[v]),("direct",val))}))
                        table.append(dict(device=d,variant=v,mesh=m,source=t,scenario=s,key=key,
                                          method="direct" if direct else "prediction",anchor=anchor,
                                          **val,**{"prior_"+k:raw_pred[k] for k in KEYS}))
            for wall in ("nominal","plus5"):
                fam={v:Family(compact(mac[v,wall],controls[wall],d)) for v in ALL}
                for v in ALL[1:]:
                    for row in certify(fam[v],fam["inc"],d,region(d)[2]):
                        gap.append(dict(device=d,variant=v,mesh=m,wall=wall,key=geometry_id(*pairs[d,v]),**row))
        print("panel",d,flush=True)
    for label,items,n in (("panel",table,798),("calibration",cal,238),("replay",replay,616),("gap",gap,48)):
        if len(items)!=len(devices)*n:
            raise ValueError(label)
        write_table(dest/f"active_{label}.csv",items)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("--out",type=Path,default=DATA)
    p.add_argument("--devices",nargs="+",choices=ORDER,default=ORDER)
    a=p.parse_args()
    if list(a.devices)!=list(ORDER) and a.out.resolve()==DATA.resolve():
        p.error("Partial run requires a scratch output")
    build(a.base.resolve(),a.devices,a.out)
