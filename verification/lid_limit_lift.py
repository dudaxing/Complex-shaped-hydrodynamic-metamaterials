"""Recover all fitted unknowns and test the original mixed equations at P16."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import splu

from . import lid_limit_archive as ar
from . import lid_limit_nested as nest
from .lid_limit_archive import DATA,DEPTHS,TAGS,fm,lib,fit,rm,write_table
from .tol_direct import _peak_mb

Q=16
BATCH=32


def nodes(root,q,depth,budget,grids):
    """Repeat trace elimination, exposing every seam in the global numbering."""
    S,d,B,*_=lib.read(root,q,0,.012,depth)
    tree=nest.Tree(50,q,S,d,B,verify=True)
    roots=[tree.node(grids[v]) for v in TAGS]
    offsets=2*q*(tree.width*np.arange(50)[:,None]+np.arange(50))
    sites=(tree.labels+offsets.reshape(-1,1))
    labels,ids=np.unique(sites,return_inverse=True)
    y=np.zeros((len(TAGS),len(labels),2))
    with TemporaryDirectory(dir=root) as temp:
        tree.factor(Path(temp),budget=budget)
        for j,r in enumerate(roots):
            tree.trace.fill(np.nan)
            _,stats=tree.solve(r)
            if stats["ndof"]!=len(labels) or not np.isfinite(tree.trace[labels]).all():
                raise ArithmeticError("Unrecorded interface node")
            y[j]=tree.trace[labels]
    return y,ids.reshape(sites.shape)


def mixed(wall,kind,raw,q,depth,mesh):
    p=np.frombuffer(raw,dtype=float)
    c,s=np.cos(p[2]),np.sin(p[2])
    poly=wall.shape_local_polygon(kind,p)@np.array([[c,s],[-s,c]])
    w,*_=lib.th.profile(poly,q,.012)
    coords,v,pr,_=lib.th.triangulate(w,q,0)
    for a in (coords,v,pr):
        mesh.update(np.ascontiguousarray(a).data)
    return lib.th.mixed(coords,v,pr,q,drag=12./(depth/800.)**2)


def lift(root,depth,budget):
    from .tol_geometry import ProcessWall
    start=perf_counter()
    mesh=sha256()
    wall=ProcessWall(fm.archived_workflow(root)[0],samples=fm.SAMPLES)
    saved=fit.read(root,Q,0,.012,depth)
    keys,grids=lib.catalogue()
    y,ids=nodes(root,Q,depth,budget,grids)
    k=20*Q
    R=np.zeros_like(y)
    b=np.zeros_like(y)
    err=np.zeros((len(TAGS),2))
    rhs=np.zeros_like(err)
    dofs=np.full(len(TAGS),y.shape[1])
    which=np.stack([grids[v].ravel() for v in TAGS])
    fields=np.full((*which.shape,2,2),np.nan)
    for j,(kind,raw) in enumerate(keys):
        A,F=mixed(wall,kind,raw,Q,depth,mesh)
        # Pivot policy and RHS differ from precomputed Schur responses.
        solve=splu(A[k:,k:])
        a,t=np.nonzero(which==j)
        for step in range(0,len(a),BATCH):
            g,h=a[step:step+BATCH],t[step:step+BATCH]
            ix=g[:,None],ids[h]
            m=len(g)
            Y=y[ix].transpose(1,0,2).reshape(k,2*m)
            f=np.tile(F,(1,m))
            u=np.vstack((Y,solve.solve(f[k:]-A[k:,:k]@Y)))
            r=(A@u-f).reshape(len(F),m,2)
            np.add.at(R,ix,r[:k].transpose(1,0,2))
            np.add.at(b,ix,F[:k])
            np.add.at(err,g,np.sum(r[k:]**2,axis=0))
            np.add.at(rhs,g,np.sum(F[k:]**2,axis=0))
            np.add.at(dofs,g,len(F)-k)
            fields[g,h]=(F.T@u).reshape(2,m,2).transpose(1,0,2)
        if j%100==99:
            print("lift",depth,j+1,round(perf_counter()-start,2),flush=True)
    if mesh.hexdigest()!=saved["mesh_sha256"]:
        raise ValueError("Independent assembly does not match the fitted mesh")
    res=np.sqrt((err+np.sum(R**2,axis=1))/(rhs+np.sum(b**2,axis=1)))
    rows=[]
    for i,v in enumerate(TAGS):
        x=saved[v+"__fields"]
        z=fields[i].reshape(x.shape)
        diff=float(np.max(abs(x-z)))
        if (dofs[i]!=saved[v+"__dof"] or not diff<1.e-11 or not np.max(res[i])<1.e-7):
            raise ArithmeticError((v,depth,diff,res[i]))
        rows.append(dict(variant=v,mesh=Q,depth_um=depth,key=ar.key(v),field_sha256=fm._hash(x),
                         mesh_sha256=mesh.hexdigest(),ndof=dofs[i],residual_x=res[i,0],
                         residual_y=res[i,1],field_max_abs=diff,peak_mib=_peak_mb(),
                         seconds=perf_counter()-start if v==rm.BG else ""))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--dest",type=Path,default=DATA)
    p.add_argument("--ram",type=float,default=4.)
    a=p.parse_args()
    rows=[]
    for depth in DEPTHS:
        rows.extend(lift(a.root.resolve(),depth,a.ram))
        print("passed",depth,rows[-1],flush=True)
    write_table(a.dest/"lid_limit_lift.csv",rows)
