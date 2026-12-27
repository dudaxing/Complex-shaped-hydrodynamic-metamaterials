"""Reconstruct nominations, bill both arms and pack the directly supported response table."""
import argparse
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import restore_batch as batch, restore_mac as rm, restore_search as search, restore_basis as rb
from . import restore_measure as measure
from .active_panel import metrics,KEYS
from .fab_archive import write_npz
from .stop_model import DATA,rows as upstream,write_table,geometry_id
from .stop_high import observe

NAMES=("E","J","L","F","b","gain","angle_deg","Cxx","Cxy","Cyx","Cyy","dP_Pa")
COST=("field_sha256","map_sha256","ndof","nnz","seconds","peak_mib","sealed","depth_um","drag",
      "samples","residual_x","residual_y","residual","identity","pardiso")


def save(dest,label,records):
    write_table(dest/f"restore_{label}.csv",list(records))


@lru_cache(None)
def previous():
    p=[x for x in upstream("panel") if x["method"]=="direct"]+upstream("census")
    direct={(r["device"],r["variant"],int(r["mesh"]),r["scenario"]):r for r in p}
    if len(direct)!=4788:
        raise ValueError("Incomplete baseline")
    return direct


@lru_cache(None)
def old_costs():
    return {(r["device"],r["variant"],int(r["mesh"]),r["source"]):r for r in upstream("costs")}


@lru_cache(256)
def low_bg(root,d,m,t):
    # All low-grid controls were already solved in the previous project.
    for s in (*rm.prior.CHANNELS,*rm.prior.CHECKS):
        if rm.mac.source(s)==t:
            return rb.rf.background(root.parent,d,m,s)
    q=old_costs()[d,rm.BG,m,t]
    for where in ("Stop1_vault","Active1_mac","Active1_audit"):
        p=rm.mac.location(root.parent/where,m,t,(q["original_device"],q["original_tag"]))
        if p.exists():
            with np.load(p,allow_pickle=False) as f:
                if rm.mac._hash(f["fields"])==q["field_sha256"] and q["map_sha256"]==f["map_sha256"]:
                    return f["fields"]
    raise FileNotFoundError((d,m,t))


def measurement(d,s,x,bg):
    a,g=rm.mac.process(s)[2:4]
    u,w=[rm.mac.fp.couple(y,(a+g)/800.,g/800.) for y in (x,bg)]
    return observe(d,u,w)


def row(d,v,key,m,t,s,q):
    return dict(device=d,variant=v,key=key,mesh=m,source=t,scenario=s,**{j:float(q[j]) for j in NAMES})


def cost(d,v,m,t,x,archive):
    return dict(device=d,variant=v,mesh=m,source=t,key=x["key"],role=archive,
                **{j:x[j] for j in COST})


def pool(root,d):
    return (*rm.OLD,*batch.chosen(root,d))


def pack_one(root,d):
    owners=batch.owner(root,d)
    full=batch.chosen(root,d)
    billed={};data=[];controls=[];cache={};audit=[]
    for m in batch.GRIDS:
        fine=m in rm.FINE
        for t in (rm.HIGH if fine else rm.mac.SOURCES):
            if fine:
                bg,q,a=rm.get(root,d,rm.BG,m,t)
                billed[rm.BG,m,t]=cost(d,rm.BG,m,t,q,a)
                if t=="nominal":
                    x,q,a=rm.get(root,d,"fab",m,t)
                    billed["fab",m,t]=cost(d,"fab",m,t,q,a)
                    controls.append(row(d,"fab",q["key"],m,t,t,measurement(d,t,x,bg)))
            else:
                bg=low_bg(root,d,m,t)
            for v in (*rm.OLD,*(batch.NOMS if t=="nominal" else full)):
                owner=owners.get(v,v)
                key=geometry_id(*rm.layout(root,d,v))
                if not fine and v in rm.OLD:
                    for s in rm.mac.siblings(t):
                        q=previous()[d,v,m,s]
                        if q["key"]!=key or q["source"]!=t:
                            raise ValueError("Historical geometry changed")
                        data.append(row(d,v,key,m,t,s,q))
                    continue
                x,q,a=rm.get(root,d,owner,m,t)
                if q["key"]!=key:
                    raise ValueError("Invalid geometry")
                billed[owner,m,t]=cost(d,owner,m,t,q,a)
                for s in rm.mac.siblings(t):
                    val=measurement(d,s,x,bg)
                    z=row(d,v,key,m,t,s,val)
                    if v not in rm.OLD and t=="nominal":
                        audit.append(z)
                    if v in full or v in rm.OLD:
                        data.append(z)
                # The fine fields used in the nominal feasibility test are archived separately.
                if fine and t=="nominal" and (a=="new" or v in full):
                    cache[f"{d}__{owner}__{m}"]=x
    if len(data)!=11*measure.M:
        raise ValueError("Incomplete device table")
    return data,controls,list(billed.values()),cache,audit


def pack(root,dest=DATA):
    records=[];refs=[];ledger=[];bank={};screen=[]
    for d in batch.ORDER:
        points,caps,costs,fields,audit=pack_one(root,d)
        records.extend(points);refs.extend(caps);ledger.extend(costs)
        bank.update(fields);screen.extend(audit)
        print("packed",d,len(points),len(costs),flush=True)
    save(dest,"direct",records)
    save(dest,"controls",refs)
    save(dest,"costs",ledger)
    save(dest,"nominal",screen)
    np.savez_compressed(dest/"restore_nominal_fields.npz",**bank)


def collect(root,workers,dest=DATA):
    from .fab_qa import evaluate
    history=[];proposals=[];checks=[];layouts={};z={};steps=[];logs=[]
    for d in batch.ORDER:
        p,selected=search.nominate(root,d)
        names={k:v for v,k in selected.items()}
        results,direct=batch.select(root,d)
        if batch.chosen(root,d)!=tuple(q["tag"] for q in results if q["full"]):
            raise ValueError("Revised nominees")
        checks.extend(results)
        for v,x in direct.items():
            z[d+"__"+v+"__checked"]=x
        for anchor in rb.CENTERS[d]:
            key=d+"__"+anchor
            with np.load(root/f"proposals_{d}_{anchor}.npz") as f:
                for col in ("cur","codes","goal","base","predicted","tangent"):
                    z[key+"__"+col]=f[col]
                for i,m,t,err,s in zip(*(f[k] for k in ("indices","mesh","state","residual","cost")),strict=True):
                    logs.append(dict(device=d,anchor=anchor,stage="assemble",index=int(i),mesh=int(m),
                                     state=str(t),residual=float(err),columns=2,seconds=float(s)))
                history.append(dict(device=d,anchor=anchor,seconds=float(f["seconds"])))
            for level in ("low","fine"):
                with np.load(root/f"basis_{d}_{anchor}_{level}.npz") as f:
                    tasks=[(m,t) for m,t in rb.SYSTEMS if (m in rm.FINE)==(level=="fine")]
                    for (m,t),res in zip(tasks,f["residuals"].reshape(-1,2),strict=True):
                        for j,r in enumerate(res):
                            logs.append(dict(device=d,anchor=anchor,stage=("center","adjoint")[j],index=-1,
                                         mesh=m,state=t,residual=float(r),
                                         columns=2+14*j*len(rb.rf.GROUPS[t]),seconds=""))
                    history[-1][level+"_basis_s"]=float(f["seconds"])
        for k,(r,pair,_,_,_,_,code) in p.items():
            anchor,i=k
            label=f"{anchor}_{i:02d}"
            layouts[d,label]=pair
            proposals.append(dict(r,layout=label,slot=names.get(k,"")))
            cur=z[d+"__"+anchor+"__cur"]
            for j in np.flatnonzero(cur!=code):
                steps.append(dict(device=d,layout=label,cell=j,old=cur[j],new=code[j]))
    qa=evaluate(layouts,workers=workers)
    if len(qa)!=len(layouts)*30 or not all(int(r["strict_ok"]) and int(r["qa_ok"]) for r in qa):
        raise ArithmeticError("Fabrication audit")
    for label,table in (("search",proposals),("screen",checks),("steps",steps),("qa",qa),
                        ("factors",logs),("search_cost",history)):
        save(dest,label,table)
    write_npz(dest/"restore_candidates.npz",layouts)
    np.savez_compressed(dest/"restore_features.npz",**z)
    write_npz(dest/"restore_designs.npz",{(d,v):rm.layout(root,d,v) for d in rm.ORDER for v in pool(root,d)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--collect",action="store_true")
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    if a.collect:
        collect(a.root.resolve(),a.workers)
    else:
        pack(a.root.resolve())
