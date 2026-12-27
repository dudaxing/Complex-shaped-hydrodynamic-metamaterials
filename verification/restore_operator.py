"""Reusable sixth-order finite-depth tile catalogue on meshes M30 through M60.

The cache stores only geometry-dependent Schur blocks. Every layout receives
its own two-column interface solve. Values are raw planar means, before gap
closure or the direct-field anchor correction.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np

from . import port_operator as op
from .neighbor_fields import archived_workflow, geometry_id
from .tol_flow import GEOMETRY, SAMPLES, identity, layout_ids
from .tol_response import ALL_STATES

ORDER=6
DIM=8*ORDER+5
MESHES=(30,40,50,60)
STATES=tuple(s for s,(_,h,k) in ALL_STATES.items() if h>0 and k==1.)
DOMAIN=Path(__file__).with_name("data")/"guard_domain.npz"
DEVICES=("comp_rot","comp_conc","circ_cloak","comp_cloak","circ_conc","circ_rot")
TILE=np.dtype([("S","<f8",(DIM,DIM)),("d","<f8",(DIM,2)),("B","<f8",(2,2)),
               ("changed","<i8",3),("asym","<f8")])
CHUNK=64


def _settings(root,mesh,state):
    if not isinstance(mesh,(int,np.integer)) or mesh not in MESHES or state not in STATES:
        raise ValueError("Expected a supported mesh and uniform planar source")
    profile,depth,_=ALL_STATES[state]
    drag=12./(depth/800.)**2
    config=(identity(),int(mesh),state,GEOMETRY[profile],drag,SAMPLES,ORDER,TILE.descr)
    version=hashlib.sha256(repr(config).encode()).digest()
    path=Path(root)/"restore_r6"/f"M{mesh}_{state}_{version.hex()[:16]}.sqlite"
    return path,version,profile,drag


def _catalogue(sid,params):
    sid,params=np.asarray(sid),np.asarray(params,dtype=np.float64)
    if (not sid.size or sid.dtype.kind not in "iu" or params.shape!=(*sid.shape,9)
            or not np.isin(sid,np.arange(6)).all() or not np.isfinite(params).all()
            or np.any(params[...,:2]<=0.)):
        raise ValueError("Invalid tile parameters")
    return sid,params


def _validate(records):
    if (np.any(records["changed"]<0) or np.any(records["changed"][:,:2])
            or not np.all((records["asym"]>=0.) & (records["asym"]<1.e-8))
            or not all(np.isfinite(records[k]).all() for k in ("S","d","B"))):
        raise ArithmeticError("Invalid local block or clipped interface")


def _blocks(root,mesh,state,keys,micro):
    """Read and verify batches by physical tile identity. Transactions contain no solves."""
    path,version,profile,drag=_settings(root,mesh,state)
    path.parent.mkdir(parents=True,exist_ok=True)
    records=np.empty(len(keys),dtype=TILE)
    wall=None
    nnew=0
    with closing(sqlite3.connect(path,timeout=120.)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS tiles (k BLOB PRIMARY KEY, a BLOB, digest BLOB)")
        for first in range(0,len(keys),CHUNK):
            batch=keys[first:first+CHUNK]
            idx={bytes((k,))+np.frombuffer(b,dtype=np.float64).astype("<f8",copy=False).tobytes():j
                 for j,(k,b) in enumerate(batch,first)}
            query="SELECT k,a,digest FROM tiles WHERE k IN ("+",".join("?" for _ in idx)+")"
            for key,raw,checksum in db.execute(query,tuple(idx)):
                if len(raw)!=TILE.itemsize or hashlib.sha256(version+key+raw).digest()!=checksum:
                    raise ValueError("Corrupt R6 tile")
                records[idx.pop(key)]=np.frombuffer(raw,dtype=TILE)[0]
            if not idx:
                continue
            if wall is None:
                from .tol_geometry import ProcessWall
                if micro is None:
                    micro=archived_workflow(Path(root).resolve())[0]
                wall=ProcessWall(micro,*GEOMETRY[profile],samples=SAMPLES)
            pending=[]
            for key,j in idx.items():
                kind,p=keys[j]
                sdf,flags=op.distances(wall,kind,np.frombuffer(p,dtype=np.float64),mesh)
                if any(flags[:2]):
                    raise ValueError(f"Trace clipping for M{mesh} {state}, tile {j}")
                records[j]=op.condense_tile(sdf,flags,mesh,ORDER,drag)
                raw=records[j].tobytes()
                pending.append((key,raw,hashlib.sha256(version+key+raw).digest()))
            nnew+=len(pending)
            with db:
                db.executemany("INSERT OR IGNORE INTO tiles VALUES (?,?,?)",pending)
    _validate(records)
    return records,nnew


def library(root,mesh,state,sid,params,micro=None):
    """Return (S,d,B) in input tile order for fab_adjoint.evaluate, including duplicates."""
    sid,params=_catalogue(sid,params)
    keys,ids=layout_ids({0:(sid,params)})
    records,_=_blocks(root,mesh,state,keys,micro)
    return tuple(np.ascontiguousarray(records[k][ids[0]]) for k in ("S","d","B"))


def solve(root,mesh,state,layouts,micro=None):
    """Return two dictionaries keyed like layouts, containing unintegrated fields and costs."""
    if not layouts:
        raise ValueError("No layouts")
    begin=perf_counter()
    pairs={v:_catalogue(*pair) for v,pair in layouts.items()}
    digest={v:geometry_id(*pair) for v,pair in pairs.items()}
    keys,ids=layout_ids(pairs)
    records,misses=_blocks(root,mesh,state,keys,micro)
    lib=list(zip(records["S"],records["d"],records["B"],strict=True))
    setup=perf_counter()-begin
    fields,info={},{}
    for v,ix in ids.items():
        start=perf_counter()
        u,d=op._global([lib[i] for i in ix],50,ORDER)
        fields[v]=u
        info[v]=dict(mesh=mesh,state=state,key=digest[v],residual=d["rel_res"],
                     flux=d["flux_res"],symmetry=d["reciprocity"],ndof=d["ndof"],
                     seconds=perf_counter()-start,nlib=len(keys),sealed=int(records["changed"][ix,2].sum()),
                     group_misses=misses,group_setup_seconds=setup,columns=2)
    return fields,info


def prepare(task):
    root,device,m,s=task
    start=perf_counter()
    with np.load(DOMAIN,allow_pickle=False) as f:
        a,b=_catalogue(f[device+"__sid"],f[device+"__params"])
    keys,_=layout_ids({0:(a,b)})
    records,nnew=_blocks(root,m,s,keys,None)
    print("restore R6",device,m,s,len(records),nnew,round(perf_counter()-start,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--devices",nargs="+",choices=DEVICES,default=DEVICES)
    p.add_argument("--meshes",nargs="+",type=int,choices=MESHES,default=(50,60))
    p.add_argument("--states",nargs="+",choices=STATES,default=("nominal",))
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    root=a.root.resolve()
    jobs=[(root,d,m,s) for d in a.devices for s in a.states for m in reversed(a.meshes)]
    if a.workers<1 or len(set(jobs))!=len(jobs):
        p.error("Use unique jobs and a positive worker count")
    archived_workflow(root)
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(prepare,jobs))
