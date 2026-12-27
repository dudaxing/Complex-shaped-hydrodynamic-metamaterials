"""Offline regeneration of R6 gates and finite-population witnesses, plus research layouts."""
from collections import defaultdict
from fractions import Fraction
import math
import numpy as np
from . import restore_study as st, restore_measure as me, restore_decision as dec
from . import restore_search as se, restore_mac as rm
from .restore_forecast import rows,lookup,fields
from .restore_archive import save
from .fab_archive import write_npz
from .stop_model import ORDER,DATA,load,geometry_id,TOL


def screen_audit(dest=DATA):
    direct=lookup(rows("direct",dest))
    controls=lookup(rows("controls",dest))
    checks={(q["device"],q["tag"]):q for q in rows("screen",dest)}
    with np.load(dest/"restore_features.npz") as f:
        z=dict(f)
    for q in rows("search",dest):
        d,v,a,i=q["device"],q["slot"],q["anchor"],int(q["index"])
        ref=[direct[d,"inc",g,s] for g in rm.FINE for s in ("nominal","short160")]
        h=np.array([[float(r["L"]),float(r["F"])] for r in ref])
        caps=np.array(st.ceiling(d,controls))
        p=d+"__"+a+"__"
        goal=z[p+"goal"]
        trials={"tangent":z[p+"tangent"][i],"assembled":z[p+"predicted"][:,i]}
        if v:
            trials["nominal"]=z[d+"__"+v+"__checked"]
        for stage,features in trials.items():
            g,price=se.grade(d,features[:,None],goal,(h,caps),q["arm"])
            label=("tangent_" if stage=="tangent" else q["arm"]+
                   ("_" if stage=="assembled" else "_checked_"))
            record=checks[d,v] if stage=="nominal" else q
            err=max(abs(g[0]-float(record[label+"gate"])),abs(price[0]-float(record[label+"price"])))
            if err>2.e-9:
                raise ArithmeticError(("Changed grading",d,v,q["layout"],stage,err))
            y=se.signed(d,features,goal)
            ratio=max(abs(y[[18,20]])/caps)
            yield dict(device=d,arm=q["arm"],layout=q["layout"],slot=v,stage=stage,
                       full=checks[d,v]["full"] if v else 0,gate=g[0],price=price[0],roundtrip=err,
                       fine_ratio=ratio,passed=int(ratio<=1+TOL),screen_ok=int(g[0]<=1+TOL))


def surgery(dest=DATA):
    """Ordered R6 path for the complex rotor. No additional solves or new candidates."""
    d="comp_rot";a="guard";v="coupled0"
    p=d+"__"+a+"__"
    with np.load(dest/"restore_features.npz") as f:
        goal=f[p+"goal"]
        pred=f[p+"predicted"]
        z=f[p+"base"]
        codes=f[p+"codes"]
        cur=f[p+"cur"]
        end=f[d+"__"+v+"__checked"]
    if (list(np.flatnonzero(codes[0]!=cur))!=[918] or list(np.flatnonzero(codes[1]!=codes[0]))!=[485]):
        raise ValueError("Unexpected edit path")
    u,x,y,w=[se.signed(d,f,goal) for f in (z,pred[:,0],pred[:,1],end)]
    for i,(g,s) in enumerate(se.rb.TRAIN):
        if s in ("nominal","short160"):
            yield dict(device=d,variant=v,mesh=g,scenario=s,base=u[i],edit918=x[i]-u[i],
                       edit485_after918=y[i]-x[i],delta_r6=y[i]-u[i],
                       delta_MAC=w[i]-u[i],remainder=w[i]-y[i],signed=w[i])


def witness(dest=DATA):
    table=lookup(rows("direct",dest))
    traces=defaultdict(list)
    for q in rows("trace",dest):
        traces[tuple(q[j] for j in ("device","arm","mode","policy","variant"))].append(q)
    for (d,arm,mode,policy,v),seq in traces.items():
        last=seq[-1]
        if last["reason"]!="risk":
            continue
        n=0
        capital=Fraction(1)
        null=Fraction(float(last["null"]))
        total=Fraction(0)
        blocks=len(me.BLOCKS)-int(last["warm"])
        for q in seq[1+int(last["warm"]):]:
            src=q["source"]
            ix=[me.PANEL[i] for i in me.GROUPS[src]]
            val=math.fsum(float(table[d,v,*k]["L"])/float(table[d,me.H,*k]["L"]) for k in ix)
            capital*=Fraction(val)*(blocks-n)/(null-total)
            n+=1
            total+=Fraction(val)
        if capital<=dec.LEVEL or abs(float(total)-float(last["sum_seen"]))>1.e-10:
            raise ArithmeticError("Invalid finite-population certificate")
        yield dict(device=d,arm=arm,mode=mode,policy=policy,variant=v,draws=n,
                   size=blocks,capital=float(capital),level=dec.LEVEL,threshold=float(null),
                   numerator_bits=capital.numerator.bit_length())


def accepted(dest=DATA):
    truth=rows("truth",dest)
    layouts=load(dest/"restore_designs.npz")
    for d in ORDER:
        results=[q for q in truth if q["device"]==d and q["mode"]=="coupled"
                 and q["arm"]=="coupled" and int(q["chosen"])]
        if len(results)>1:
            raise ArithmeticError("Multiple releases")
        if not results:
            continue
        q=results[0]
        v=q["variant"]
        alt=next(x for x in truth if x["device"]==d and x["mode"]=="strict" and
                 x["arm"]=="coupled" and x["variant"]==v)
        if geometry_id(*layouts[d,v])!=q["key"] or not int(q["feasible"]):
            raise ArithmeticError("Invalid layout")
        yield dict(device=d,variant=v,key=q["key"],strict_ok=alt["feasible"],
                   strict_chosen=alt["chosen"],score=q["score"],DL=q["DL"],DF=q["DF"],
                   margin=me.EPS-max(float(q["DL"]),float(q["DF"]))),layouts[d,v]


def archive_fab(root,dest=DATA):
    fields={}
    for d in ORDER:
        for g in rm.FINE:
            x,_,role=rm.get(root,d,"fab",g,"nominal")
            if role=="new":
                fields[f"{d}__fab__{g}"]=x
    np.savez_compressed(dest/"restore_fab_fields.npz",**fields)


def verify_nominal(dest=DATA):
    """Recompute both fabrication references and all high-mesh nominee observations."""
    from .restore_archive import measurement, NAMES
    with np.load(dest/"restore_nominal_fields.npz") as a,np.load(dest/"restore_fab_fields.npz") as b:
        fields={**dict(a),**dict(b)}
    direct=lookup(rows("direct",dest))
    nominal=lookup(rows("nominal",dest))
    controls=lookup(rows("controls",dest))
    mapped={(q["device"],q["tag"]):q["owner"] for q in rows("screen",dest)}
    bank={}
    for q in rows("costs",dest):
        v,g,d=q["variant"],int(q["mesh"]),q["device"]
        if g in rm.FINE and q["source"]=="nominal":
            x=(fields[f"{d}__{v}__{g}"] if q["role"]=="new" else rm.old_bank()[rm.token(q)][0])
            if rm.mac._hash(x)!=q["field_sha256"]:
                raise ArithmeticError("Invalid nominal digest")
            bank[d,v,g]=x
    for d in ORDER:
        for g in rm.FINE:
            bg=bank[d,rm.BG,g]
            for table,vs in ((nominal,[v for dev,v in mapped if dev==d]),(direct,rm.OLD),(controls,["fab"])):
                for v in vs:
                    x=bank[d,mapped.get((d,v),v),g]
                    for s in (["nominal"] if v=="fab" else rm.mac.siblings("nominal")):
                        q=table[d,v,g,s]
                        y=measurement(d,s,x,bg)
                        error=max(abs(float(q[k])-y[k]) for k in NAMES)
                        if error>1.e-9:
                            raise ArithmeticError("Nominal observation mismatch")
                        yield error


if __name__=="__main__":
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path)
    arg=parser.parse_args()
    if arg.root:
        archive_fab(arg.root.resolve())
    print("Max high-grid nominal replay error",max(verify_nominal()))
    save(DATA,"screen_audit",screen_audit())
    save(DATA,"path",surgery())
    w=list(witness())
    if w:
        save(DATA,"witness",w)
    a=list(accepted())
    save(DATA,"accepted",(q for q,pair in a))
    write_npz(DATA/"restore_accepted.npz",{(q["device"],q["variant"]):p for q,p in a})
