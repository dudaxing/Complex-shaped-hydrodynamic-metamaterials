"""Generate the body-fitted finite-element tile blocks serially."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from . import lid_limit_fem as th
from .lid_limit_mac import fm,geometries
from .tol_flow import layout_ids

FITTED=(8,12,16,20,24)
TILE_STATS=("triangles","wall_nodes","fluid","hmax","quality","dof","local_res",
            "asym","delta_area","cad_area")


def catalogue():
    keys,ids=layout_ids(geometries())
    return keys,{v:ix.reshape(50,50) for v,ix in ids.items()}


def stamp(keys,q,phase,chord,depth):
    h=hashlib.sha256(Path(th.__file__).read_bytes().replace(b"\r\n",b"\n"))
    h.update(Path(__file__).read_bytes().replace(b"\r\n",b"\n"))
    h.update(fm.fingerprint().encode())
    h.update(repr((q,phase,chord,depth)).encode())
    for k,p in keys:
        h.update(bytes([int(k)])+p)
    return h.hexdigest()


def label(q,phase,chord,depth):
    return f"P{q}_D{depth}_s{phase}_c{chord:.8g}"


def path(root,q,phase,chord,depth):
    return root/(label(q,phase,chord,depth)+".npz")


def signature(banks):
    h=hashlib.sha256()
    for b in banks:
        h.update(np.ascontiguousarray(b).data)
    return h.hexdigest()


def build(root,q,phase,chord,depth):
    from .tol_geometry import ProcessWall
    wall=ProcessWall(fm.archived_workflow(root)[0],samples=fm.SAMPLES)
    keys,_=catalogue()
    identity=stamp(keys,q,phase,chord,depth)
    k=20*q
    upper=np.triu_indices(k)
    S=np.empty((len(keys),len(upper[0])))
    d=np.empty((len(keys),k,2))
    B=np.empty((len(keys),2,2))
    stats=np.empty((len(keys),len(TILE_STATS)))
    banks=S,d,B,stats
    start=perf_counter()
    mesh=hashlib.sha256()
    for j,(kind,raw) in enumerate(keys):
        p=np.frombuffer(raw,dtype=float)
        xyz=wall.shape_local_polygon(kind,p)
        c,s=np.cos(p[2]),np.sin(p[2])
        poly=xyz@np.array([[c,s],[-s,c]])
        w,delta,area=th.profile(poly,q,chord)
        coords,v,pr,a=th.triangulate(w,q,phase)
        for array in (coords,v,pr):
            mesh.update(np.ascontiguousarray(array).data)
        K,d[j],B[j],b=th.condense(*th.mixed(coords,v,pr,q,drag=12./(depth/800.)**2),q)
        S[j]=K[upper]
        record=dict(a,**b,delta_area=delta,cad_area=area)
        stats[j]=[record[n] for n in TILE_STATS]
        if j%100==99:
            print("fitted",q,phase,j+1,round(perf_counter()-start,2),flush=True)
    target=path(root,q,phase,chord,depth)
    part=target.with_suffix(".tmp.npz")
    np.savez(part,S=S,d=d,B=B,stats=stats,mesh_sha256=mesh.hexdigest(),digest=signature(banks),identity=identity,
             seconds=perf_counter()-start)
    part.replace(target)
    print("library",target.name,len(keys),round(perf_counter()-start,2),flush=True)


def read(root,q,phase,chord,depth):
    keys,_=catalogue()
    with np.load(path(root,q,phase,chord,depth),allow_pickle=False) as f:
        if f["identity"]!=stamp(keys,q,phase,chord,depth):
            raise ValueError("Changed fitted mesh catalogue or local assembly")
        banks=tuple(f[k] for k in ("S","d","B","stats"))
        if f["digest"]!=signature(banks):
            raise ValueError("Corrupt finite element blocks")
        return *banks,str(f["identity"]),float(f["seconds"]),str(f["mesh_sha256"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--meshes",nargs="+",type=int,default=FITTED)
    parser.add_argument("--phase",type=int,default=0)
    parser.add_argument("--chord",type=float,default=th.WALL_CHORD)
    parser.add_argument("--depths",type=int,nargs="+",choices=(1600,1680),default=(1600,1680))
    a=parser.parse_args()
    root=a.root.resolve()
    root.mkdir(exist_ok=True,parents=True)
    for q in a.meshes:
        for depth in a.depths:
            if path(root,q,a.phase,a.chord,depth).exists():
                read(root,q,a.phase,a.chord,depth)
            else:
                build(root,q,a.phase,a.chord,depth)
