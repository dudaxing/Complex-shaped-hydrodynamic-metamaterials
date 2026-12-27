"""Freeze new cross-sections before the nominal and final MAC purchases."""
import argparse
from pathlib import Path
from time import sleep
import numpy as np
from . import lid_mac as lm, lid_search as ls, lid_model as model
from . import restore_basis as rb
from .fab_archive import write_npz

SLOTS=tuple("slot"+str(i) for i in range(4))


def decision(root,d):
    updated={};rows=[];field={}
    for v,(pair,q,z) in ls.shortlist(root,d).items():
        bank={}
        for r in lm.RISES:
            for m in lm.GRIDS:
                bank[r,m]=[lm.read_field(root,d,a,m,"nominal",r) for a in (v,lm.BG)]
        actual=z.copy()
        for i,(r,g) in enumerate(model.VERTICAL):
            for j in (*model.NOM,*model.SHORT):
                m,s=rb.TRAIN[j]
                actual[i,j]=model.feature(d,s,*bank[r,m],r,g)
        scores=[dict(device=d,slot=v,label=q["label"],key=q["key"],rise=r,gap=g,**item)
                for (r,g),item in zip(model.VERTICAL,model.optimal(d,actual),strict=True)]
        updated[v]=min(scores,key=model.rank)
        rows.extend(scores)
        field[v]=actual
    win=min(updated,key=lambda v:model.rank(updated[v]))
    for q in rows:
        q["winner"]=int(q["slot"]==win)
        q["top"]=int(q is updated[q["slot"]])
    return win,rows,field


def selected(root,d):
    v=(root/f"select_{d}.txt").read_text(encoding="ascii")
    if v not in SLOTS:
        raise ValueError("Wrong finalist")
    return v


def campaign(root,devices,workers,stage,wait):
    for d in devices:
        marker=root/(f"lock_{d}.npz" if stage=="screen" else f"select_{d}.txt")
        while wait and not marker.is_file():
            sleep(20)
        print("phase",stage,d,flush=True)
        if stage=="screen":
            lm.sweep(root,[d],SLOTS,lm.RISES,lm.GRIDS,workers,True)
            v,rows,_=decision(root,d)
            path=root/f"select_{d}.txt"
            if path.exists() and selected(root,d)!=v:
                raise ArithmeticError("Changed shortlist")
            path.write_text(v,encoding="ascii")
            print("chosen",d,v,[(q["slot"],q["rise"],q["gap"],round(q["regret"],6))
                                for q in rows if q["top"]],flush=True)
        else:
            lm.sweep(root,[d],[selected(root,d)],lm.RISES,((30,40) if stage=="low" else (50,60)),workers)
        print("complete",stage,d,flush=True)


def collect(root,workers,dest=lm.DATA):
    from .fab_qa import evaluate
    prefix_out="flat_" if root!=lm.common(root) else ""
    scenarios=[];proposals=[];ledger=[];steps=[];selections=[];times=[]
    bank={};geometries={};winners={}
    for d in lm.DEVICES:
        win,rows,actual=decision(root,d)
        if win!=selected(root,d):
            raise ArithmeticError("Changed finalist")
        selections.extend(rows)
        slots={q["label"]:q["slot"] for q in rows}
        for v,z in actual.items():
            bank[d+"__"+v+"__updated"]=z
        for v in rb.CENTERS[d]:
            prefix=d+"__"+v+"__"
            with np.load(root/f"beam_{d}_{v}.npz") as f:
                times.append(dict(device=d,start=v,seconds=float(f["seconds"])))
                for j in ("anchor","tangent","predicted","gate","price","cur","codes"):
                    bank[prefix+j]=f[j]
                for stage,m,t,i,r,n,h in f["logs"]:
                    ledger.append(dict(device=d,start=v,stage=stage,mesh=int(m),source=t,index=int(i),
                                       residual=float(r),columns=int(n),seconds=float(h)))
        for label,pair,q,z in ls.proposals(root,d):
            geometries[d,label]=pair
            scenarios.extend(q)
            r=min(q,key=model.rank)
            tag=slots.get(label,"")
            proposals.append(dict(r,slot=tag,full=int(tag==win),kind="flat" if prefix_out else model.reference(d)[2]))
            i=r["index"]
            prefix=d+"__"+r["start"]+"__"
            x=bank[prefix+"cur"];y=bank[prefix+"codes"][i]
            for j in np.flatnonzero(x!=y):
                steps.append(dict(device=d,label=label,cell=int(j),old=int(x[j]),new=int(y[j])))
        for name,src in (("generic","generic"),("adaptive",win)):
            winners[d,name]=lm.pair(root,d,src)
        print("collect",d,win,flush=True)
    qa=evaluate(geometries,workers)
    if len(qa)!=108*30 or any(not int(q[j]) for q in qa for j in ("qa_ok","strict_ok")):
        raise ArithmeticError("Manufacturing QA")
    for label,info in (("beam",proposals),("lifting",scenarios),("screen",selections),
                       ("factors",ledger),("edits",steps),("qa",qa),("search_cost",times)):
        lm.save(prefix_out+label,info,dest)
    write_npz(dest/f"lid_{prefix_out}designs.npz",winners)
    write_npz(dest/f"lid_{prefix_out}proposals.npz",geometries)
    np.savez_compressed(dest/f"lid_{prefix_out}features.npz",**bank)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--phase",choices=("screen","low","high","collect"),required=True)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--devices",choices=lm.ORDER,nargs="+",default=lm.DEVICES)
    p.add_argument("--wait",action="store_true")
    a=p.parse_args()
    if a.phase=="collect":
        collect(a.root.resolve(),a.workers)
    else:
        campaign(a.root.resolve(),a.devices,a.workers,a.phase,a.wait)
