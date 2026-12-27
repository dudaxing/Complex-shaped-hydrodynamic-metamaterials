"""Direct two-load archive for the resolution-restoration study.

Only exact matches of geometry, mesh, signed map, depth and formulation are reused.
A common background is billed to each device even when physically shared.
"""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import argparse
import hashlib
import numpy as np
from . import active_mac as mac
from . import stop_model as prior
from .balance_model import historic
from .stop_extra import label
from .stop_high import name

DATA=prior.DATA
ORDER=prior.ORDER
OLD=prior.ALL
FINE=(50,60)
BASE=("nominal","plus5")
WATCH=("minus2_background","d1680","d1720","mix_outer","minus2_gradient")
HIGH=BASE+WATCH
BG=mac.BG


@lru_cache(None)
def historical():
    return {**prior.frozen(),**prior.load(DATA/"stop_shortlist.npz"),
            **{(d,"fab"):historic()[d,"fab"] for d in ORDER}}


def layout(root,d,v):
    if v==BG:
        return mac.fp.uniform()
    if (d,v) in historical():
        return historical()[d,v]
    return prior.load(root/f"{d}_{v}.npz")[d,v]


def token(q):
    return tuple(str(q[k]) for k in ("key","map_sha256","mesh","source","depth_um","drag","samples"))


@lru_cache(None)
def old_bank():
    out={}
    for short in ("extra","high"):
        with np.load(DATA/f"stop_{short}_fields.npz",allow_pickle=False) as f:
            for q in prior.rows(short+"_costs"):
                m=int(q["mesh"])
                if m not in FINE:
                    continue
                d,v=q["device"],q["variant"]
                x=f[label(dict(q,tag=v)) if short=="extra" else name(d,v,m)]
                if mac._hash(x)!=q["field_sha256"] or not 0<=float(q["residual"])<1.e-7:
                    raise ValueError("Invalid upstream digest or residual")
                if token(q) in out and out[token(q)][1]["field_sha256"]!=q["field_sha256"]:
                    raise ValueError("Conflicting upstream controls")
                out[token(q)]=(x,q,short)
    return out


@lru_cache(None)
def signature():
    h=hashlib.sha256(mac.identity().encode())
    h.update(Path(__file__).read_bytes().replace(b"\r\n",b"\n"))
    return h.hexdigest()


def request(root,d,v,m,t):
    if m not in (*mac.MESHES,*FINE) or t not in mac.SOURCES:
        raise ValueError("Invalid MAC request")
    pair=layout(root,d,v)
    _,_,q=mac.job(root,d,v,pair,40,t)
    path=root/"direct"
    # Identical uniform controls have one physical owner for each source.
    owner=ORDER[0] if v==BG and t not in mac.SPATIAL else d
    return mac.location(path,m,t,(owner,v)),pair,dict(q,device=owner,mesh=m,identity=signature())


def verify(job):
    p,pair,q=job
    if mac.geometry_id(*pair)!=q["key"] or q["identity"]!=signature():
        raise ValueError("Changed solver or layout")
    with np.load(p,allow_pickle=False) as f:
        mac.validate(f,q)
        return f["fields"],dict(**{k:f[k].item() for k in (
            "mesh","source","device","key","map_sha256","identity","field_sha256","ndof",
            "nnz","sealed","seconds","peak_mib","samples","depth_um","drag","pardiso")},
            variant=q["tag"],residual_x=float(f["residuals"][0]),residual_y=float(f["residuals"][1]),
            residual=float(max(f["residuals"])))


def run(job):
    p,pair,q=job
    if p.exists():
        return verify(job)[1]
    from .tol_geometry import ProcessWall
    micro=mac.archived_workflow(p.parent)[0]
    start=perf_counter()
    m,t=q["mesh"],q["source"]
    if t in mac.SPATIAL:
        shift=mac.offsets(q["device"],t)
        a,b=np.unique(shift)
        phases={i:ProcessWall(micro,float(dx),0.,0.,samples=mac.SAMPLES) for i,dx in enumerate((a,b))}
        grids=mac.assemble(phases,pair,m,(shift==b).astype(int))
        result=dict(sealed=mac._connected(grids),**mac.solve(grids,m,q["drag"]))
    else:
        wall=ProcessWall(micro,*q["geometry"],samples=mac.SAMPLES)
        result=mac.direct(wall,pair,m,q["drag"])
    result.update(q,seconds=perf_counter()-start,field_sha256=mac._hash(result["fields"]))
    mac.validate(result,q)
    mac.persist(p,**result)
    print("done",p.name,round(result["seconds"],2),result["ndof"],flush=True)
    return verify(job)[1]


def get(root,d,v,m,t):
    job=request(root,d,v,m,t)
    if m in FINE and token(job[2]) in old_bank():
        return old_bank()[token(job[2])]
    x,q=verify(job)
    return x,q,"new"


def pending(root,indices):
    todo={}
    for d,v,m,t in indices:
        req=request(root,d,v,m,t)
        if m in FINE and token(req[2]) in old_bank():
            continue
        if not req[0].exists():
            todo[req[0]]=req
    return list(todo.values())


def compute(root,indices,workers):
    mac.initialize(root/"direct")
    todo=pending(root,indices)
    print("requested",len(indices),"pending",len(todo),flush=True)
    if todo:
        with ProcessPoolExecutor(workers) as pool:
            for _ in pool.map(run,todo):
                pass
    if pending(root,indices):
        raise ValueError("Incomplete batch")


def old_jobs(sources,devices=ORDER):
    return [(d,v,m,t) for t in sources for d in devices for v in
            ((BG,"fab",*OLD) if t=="nominal" else (BG,*OLD)) for m in FINE]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--sources",nargs="+",choices=HIGH,default=HIGH)
    parser.add_argument("--devices",nargs="+",choices=ORDER,default=ORDER)
    a=parser.parse_args()
    compute(a.root.resolve(),old_jobs(a.sources,a.devices),a.workers)
