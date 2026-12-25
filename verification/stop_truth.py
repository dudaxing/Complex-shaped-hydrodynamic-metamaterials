"""Independent finite-panel census; no imports from policy, no fitted decisions.

The oracle archive is used for blind, cost-accounted replay. Reduce only exactly
matching systems: the wall map, mesh, layout, planar source and solver must agree.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import argparse
import time
import numpy as np
from . import active_model as up
from .active_mac import (BG,fp,initialize,run,read,job,SOURCES,siblings,source)
from .active_panel import KEYS,metrics
from .active_protocol import PAID
from .reserve_fields import background
from .stop_model import DATA,ORDER,MESHES,ALL,STARTS,NEW,write_table,origin,rows,frozen,geometry_id
from .stop_batch import layouts

EXTRA=tuple(s for s in SOURCES if s not in PAID)


def token(req):
    q=req[2]
    return tuple(q[k] for k in ("key","map_sha256","mesh","source","identity","samples","depth_um","drag"))


def archive(base):
    lookup={}
    old={**up.frozen(),**up.load(DATA/"active_shortlist.npz")}
    for group,folder in (("costs","mac"),("audit_mac","audit")):
        root=base.parent/("Active1_"+folder)
        for q in up.rows(group):
            d,v=q["device"],q["variant"]
            pair=fp.uniform() if v==BG else old[d,v]
            r=job(root,d,v,pair,int(q["mesh"]),q["source"])
            if r[0].exists():
                if any(q[k]!=str(r[2][k]) for k in ("identity","key","map_sha256")):
                    raise ValueError("Inconsistent archive")
                lookup.setdefault(token(r),(r,"archive",q["field_sha256"]))
    return lookup


def census(base,mode):
    root=base.with_name(base.name+"_vault")
    old=archive(base)
    bank={**frozen(),**{(d,BG):fp.uniform() for d in ORDER}}
    tags=(BG,*STARTS)
    if mode!="starts":
        for d in ORDER:
            bank.update(layouts(base,d))
        tags+=NEW
    ids={}
    for t in EXTRA:
        for d in ORDER:
            for v in tags:
                for m in MESHES:
                    index=d,m,t,v
                    r=job(root,d,v,bank[d,v],m,t)
                    u=token(r)
                    prev=old.get(u)
                    if prev is None:
                        old[u]=r,"fresh",None
                        ids[index]=old[u]
                    else:
                        rr,label,digest=prev
                        if not all(np.array_equal(x,y) for x,y in zip(r[1],rr[1],strict=True)):
                            raise ValueError("Layout alias mismatch")
                        ids[index]=(rr,label if label=="archive" else "shared",digest)
    return ids


def build(base,mode,workers):
    if workers<1:
        raise ValueError("Positive pool size required")
    root=base.with_name(base.name+"_vault")
    initialize(root)
    spec=census(base,mode)
    todo=[r for r,label,_ in spec.values() if label=="fresh" and not r[0].exists()]
    if len(set(r[0] for r in todo))!=len(todo):
        raise ValueError("Duplicate requests")
    print("systems",len(spec),"fresh",sum(q[1]=="fresh" for q in spec.values()),"pending",len(todo),flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for _ in pool.map(run,todo):
            pass
    (root/("complete_"+mode)).write_text("complete",encoding="ascii")


def publish(base,dest=DATA):
    direct,ledger=[],[]
    spec=census(base,"all")
    controls={(d,m):background(base.parent,d,m,"nominal") for d in ORDER for m in MESHES}
    for d in ORDER:
        for m in MESHES:
            for t in EXTRA:
                for v in (BG,*ALL):
                    r,label,sha=spec[d,m,t,v]
                    x,q=read(r)
                    if sha is not None and sha!=q["field_sha256"]:
                        raise ValueError("Prior field digest failed")
                    ledger.append(dict(q,original_device=q["device"],original_tag=q["variant"],
                                       device=d,variant=v,role=label))
                    if v==BG:
                        bg=x
                        continue
                    for s in siblings(t):
                        val=metrics(d,s,x,bg,controls[d,m])
                        direct.append(dict(device=d,variant=v,mesh=m,source=t,scenario=s,key=q["key"],**val))
        print("checked",d,flush=True)
    if len(direct)!=3360 or len(ledger)!=3552:
        raise ValueError("Incomplete census")
    write_table(dest/"stop_costs.csv",ledger)
    write_table(dest/"stop_census.csv",direct)


def complement(base,workers):
    """Optional parallel complement to a forward starts process.

    All new designs are independent. When working backwards from the other end
    of the start list, leave a guard band for the forward workers and queue only
    one small wave at a time. The serial 'all' entry needs no second process.
    """
    root=base.with_name(base.name+"_vault")
    initialize(root)
    spec=census(base,"all")
    new=[r for (d,m,t,v),(r,label,_) in spec.items() if label=="fresh" and v in NEW and not r[0].exists()]
    starts=[r for (d,m,t,v),(r,label,_) in spec.items() if label=="fresh" and v not in NEW]
    print("new",len(new),"starts",len(starts),flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for _ in pool.map(run,new):
            pass
        cursor=len(starts)
        while cursor:
            first=next((i for i in range(cursor) if not starts[i][0].is_file()),cursor)
            lo=max(0,first+32,cursor-2*workers)
            if lo>=cursor:
                break
            for _ in pool.map(run,starts[lo:cursor][::-1]):
                pass
            cursor=lo
    print("complement complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("--mode",choices=("starts","all","publish","complement"),default="all")
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    if a.mode=="complement":
        complement(a.base.resolve(),a.workers)
    elif a.mode=="publish":
        publish(a.base.resolve())
    else:
        build(a.base.resolve(),a.mode,a.workers)
