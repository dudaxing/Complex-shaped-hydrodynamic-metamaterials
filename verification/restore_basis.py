"""R6 reassembly, calibrated observations and signed increment libraries at three starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from functools import lru_cache
import numpy as np
from . import restore_mac as rm, restore_operator as op, reserve_fields as rf
from . import stop_model as prior
from .fab_adjoint import evaluate
from .fab_search import moves_for,unpack,adjacency
from .fab_generate import Filter
from .joint_catalog import domain
from .balance_search import start_codes
from .neighbor_fields import archived_workflow,persist,geometry_id
from .active_panel import region
from .stop_high import observe

CENTERS={
    "comp_rot":("guard","best","refine"),"comp_conc":("refine","hedge","best"),
    "circ_rot":("refine","lead","best"),"circ_conc":("lead","refine","best"),
    "comp_cloak":("refine","lead","best"),"circ_cloak":("refine","guard","best")}
SYSTEMS=tuple(rf.SYSTEMS)+tuple((m,"nominal") for m in rm.FINE)
TRAIN=prior.TRAIN+tuple((m,s) for m in rm.FINE for s in ("nominal","short160"))


@lru_cache(None)
def previous(d,v):
    tab=prior.rows("training")
    return [q for q in tab if q["device"]==d and q["tag"]==v]


def catalog(root,d,v):
    a,b,_,menu,sig=domain(root.parent/"Joint1",d)
    cur,pair=start_codes(d,a,b,menu,rm.layout(root,d,v),previous(d,v))
    return a,b,menu,sig,cur,pair


def checks(root,a,b):
    f=Filter(archived_workflow(root)[0])
    return adjacency(f,[f.register(int(k),p) for k,p in zip(a,b,strict=True)])


def system(root,d,m,t,a,b,sig,v,pair):
    if m in rm.FINE:
        lib=op.library(root,m,t,a,b,micro=archived_workflow(root)[0])
        truth=rm.get(root,d,v,m,t)[0]
        bg=rm.get(root,d,rm.BG,m,t)[0]
    else:
        lib=rf.library(root.parent/"Bridge1",d,m,t,sig,rf.signature(a,b))
        truth=prior.field(root.parent/"Stop1",d,v,pair,m,t)
        bg=rf.background(root.parent,d,m,t)
    return lib,rf.refs(bg,t),truth.reshape(-1,2,2)


def setup(root,d,v):
    a,b,menu,sig,cur,pair=catalog(root,d,v)
    core,ext,goal=region(d)
    obs=core.ravel(),ext.ravel(),goal
    shell=prior.masks(rm.mac.geometry,d)[1].ravel()
    moves=moves_for(cur,menu)
    if not np.all(menu[:,~shell]==cur[~shell]):
        raise ValueError("Changed protected cells")
    return a,b,sig,cur,pair,obs,shell,moves


def fit(job):
    root,d,v,level=job
    a,b,sig,cur,pair,obs,shell,moves=setup(root,d,v)
    start=perf_counter()
    file=root/f"basis_{d}_{v}_{level}.npz"
    key=geometry_id(*pair)
    if file.exists():
        with np.load(file) as f:
            if f["key"]!=key or not np.array_equal(moves,f["moves"]):
                raise ValueError("Wrong cache")
        return
    results={};vals=[];der=[];resids=[]
    for m,t in SYSTEMS:
        if (m in rm.FINE)!=(level=="fine"):
            continue
        lib,refs,truth=system(root,d,m,t,a,b,sig,v,pair)
        ids=rf.ids_for(cur,t,shell,len(a))
        raw,_,_,r0=evaluate(lib,ids,refs,obs)
        offset=truth-raw
        _,val,diff,r=evaluate(lib,ids,refs,obs,moves=moves,offset=offset)
        results[f"d{m}_{t}"]=offset
        vals.extend(val);der.extend(diff);resids.extend((r0,r))
    values=np.stack(vals)
    if level=="low":
        actual=prior.values(d,previous(d,v))
        for u,w in zip(prior.observed(d,values,obs[-1]),actual,strict=True):
            if w is not None:
                np.testing.assert_allclose(u[:len(w)],w,atol=1.e-10,rtol=0)
    results.update(key=key,moves=moves,cur=cur,goal=obs[-1],residuals=resids,
                   values=values,der=np.stack(der),seconds=perf_counter()-start)
    persist(file,**results)
    print("ready",d,v,level,len(moves),round(results["seconds"],2),max(resids),flush=True)


def features(root,d,v):
    with np.load(root/f"basis_{d}_{v}_low.npz") as a,np.load(root/f"basis_{d}_{v}_fine.npz") as b:
        for name in ("cur","moves","goal","key"):
            if not np.array_equal(a[name],b[name]):
                raise ValueError("Misaligned catalogues")
        return a["cur"],a["moves"],a["goal"],np.vstack((a["values"],b["values"])),np.vstack((a["der"],b["der"]))


def reassemble(root,d,v,codes):
    a,b,sig,cur,pair,obs,shell,moves=setup(root,d,v)
    outputs=[];ledger=[]
    for m,t in SYSTEMS:
        lib,refs,_=system(root,d,m,t,a,b,sig,v,pair)
        with np.load(root/f"basis_{d}_{v}_{'fine' if m in rm.FINE else 'low'}.npz") as f:
            offset=f[f"d{m}_{t}"]
        z=[]
        for i,ids in enumerate(codes):
            start=perf_counter()
            _,values,_,r=evaluate(lib,rf.ids_for(ids,t,shell,len(a)),refs,obs,offset=offset)
            ledger.append((i,m,t,r,perf_counter()-start))
            z.append(values)
        outputs.extend(np.stack(z,axis=1))
    return np.stack(outputs),ledger


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--level",choices=["low","fine"],required=True)
    p.add_argument("--devices",nargs="+",choices=rm.ORDER,default=list(CENTERS))
    args=p.parse_args()
    tasks=[(args.root.resolve(),d,v,args.level) for d in args.devices for v in CENTERS[d]]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(fit,tasks))
