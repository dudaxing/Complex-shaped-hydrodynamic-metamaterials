"""Rebuild the common starting panel before collecting new validation fields."""
from pathlib import Path
import argparse
import numpy as np
from .active_panel import (BG,backgrounds,raw,source,background,SOURCES,second_anchor,PAID,siblings,
                           paired_fields,metrics,METRICS,KEYS,Family,compact,certify,region)
from . import active_model as up
from .stop_model import (ORDER,MESHES,DATA,ALL,STARTS,CHECKS,CHANNELS,write_table,
                         field,geometry_id,origin)
from .stop_replay import group


def build(base,devices,dest):
    dest.mkdir(exist_ok=True,parents=True)
    refs=backgrounds(base,devices)
    historical={(q["device"],q["variant"],int(q["mesh"]),q["scenario"]):q for q in up.rows("panel")}
    table,replay,cal,gap=[],[],[],[]
    for d in devices:
        pairs=group(base,d)
        u,logs=raw(base,d,pairs)
        replay.extend(logs)
        for m in MESHES:
            mac={(v,source(s)):field(base,d,v,pairs[d,v],m,s) for v in ALL for s in (*CHANNELS,*CHECKS)}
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
                            y=val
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
        write_table(dest/f"stop_{label}.csv",items)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("--out",type=Path,default=DATA)
    p.add_argument("--devices",nargs="+",choices=ORDER,default=ORDER)
    a=p.parse_args()
    if list(a.devices)!=list(ORDER) and a.out.resolve()==DATA.resolve():
        p.error("Partial run requires a scratch output")
    build(a.base.resolve(),a.devices,a.out)
