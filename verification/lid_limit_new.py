"""After selection, test the locked adaptive cross-section on two fitted grids.

--solve output/LidLimit reads the frozen slot in output/Lid1.
--pack output/LidLimit exports the four new two-load fields.
With no flags, verify them against the archived adaptive layout.
"""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from . import lid_limit as audit
from . import lid_limit_lift as lift
from .lid_limit_archive import DEPTHS, D, TAGS, DATA, fm, fit, lib, name
from .stop_model import read,write_table,load
from .tol_direct import _peak_mb

V="adaptive"
MESHES=(16,24)
SYSTEMS=tuple(("P",m,d) for m in MESHES for d in DEPTHS)


def selected(root):
    folder=root.parent/"Lid1"
    v=(folder/f"select_{D}.txt").read_text(encoding="ascii").strip()
    if v not in ("slot0","slot1","slot2","slot3"):
        raise ValueError("Missing adaptive selection")
    return load(folder/f"lock_{D}.npz")[D,v]


def identity(pair,m,d):
    h=sha256(fit.identity(lib.stamp(lib.catalogue()[0],m,0,.012,d)).encode())
    h.update(fm.geometry_id(*pair).encode())
    for path in (__file__,lift.__file__):
        h.update(Path(path).read_bytes().replace(b"\r\n",b"\n"))
    return h.hexdigest()


def target(root,pair,m,d):
    return root/f"adaptive_{fm.geometry_id(*pair)}_P{m}_{d}.npz"


def catalogue(pair):
    keys,ids=lib.layout_ids({V:pair})
    lookup={k:j for j,k in enumerate(lib.catalogue()[0])}
    take=np.array([lookup.get(k,-1) for k in keys])
    return keys,ids[V].reshape(50,50),take


def assemble(root,pair,m,depth):
    """Reuse only bitwise identical geometries from the independent FEM study."""
    from .tol_geometry import ProcessWall
    wall=ProcessWall(fm.archived_workflow(root)[0],samples=fm.SAMPLES)
    keys,grid,take=catalogue(pair)
    *banks,_,_,mesh_digest=lib.read(root,m,0,.012,depth)
    mesh=sha256(mesh_digest.encode())
    S,d,B,stats=[b[take] for b in banks]
    del banks
    dof=stats[:,lib.TILE_STATS.index("dof")].copy()
    error=stats[:,lib.TILE_STATS.index("local_res")].copy()
    upper=np.triu_indices(20*m)
    for j in np.flatnonzero(take<0):
        A,F=lift.mixed(wall,*keys[j],m,depth,mesh)
        k,d[j],B[j],info=lib.th.condense(A,F,m)
        S[j]=k[upper]
        dof[j],error[j]=info["dof"],info["local_res"]
    return grid,S,d,B,dof,dict(tiles=len(keys),new_tiles=int(sum(take<0)),
                               mesh_sha256=mesh.hexdigest(),max_local_res=max(error))


def solve(root,pair,m,depth,budget):
    start=perf_counter()
    grid,S,d,B,dof,info=assemble(root,pair,m,depth)
    print("assembled",m,depth,info,flush=True)
    ans=dict(fit.nest.solve_batch(root,{V:grid},m,S,d,B,budget))
    x,r=ans[V]
    info.update(variant=V,device=D,key=fm.geometry_id(*pair),mesh=m,depth_um=depth,
                field_sha256=fm._hash(x),identity=identity(pair,m,depth),trace=r["ndof"],
                ndof=int(r["ndof"]+sum(dof[grid.ravel()]-20*m)),peak_mib=_peak_mb(),
                residual_x=r["residuals"][0],residual_y=r["residuals"][1],seconds=perf_counter()-start)
    p=target(root,pair,m,depth)
    tmp=p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,fields=x,**info)
    tmp.replace(p)
    print("checked",m,depth,info["ndof"],max(r["residuals"]),round(info["seconds"],2),flush=True)


def verify(pair,m,d,x,q):
    keys,_,take=catalogue(pair)
    ref=dict(device=D,variant=V,key=fm.geometry_id(*pair),mesh=m,depth_um=d,field_sha256=fm._hash(x),
             identity=identity(pair,m,d),tiles=len(keys),new_tiles=int(sum(take<0)))
    if (any(str(q[k])!=str(v) for k,v in ref.items()) or len(q["mesh_sha256"])!=64
            or x.shape!=(50,50,2,2) or not np.isfinite(x).all()
            or not audit.positive(x.mean(axis=(0,1)),12./(d/800.)**2)
            or not 0<int(q["trace"])<int(q["ndof"])
            or not all(0<float(q[k])<np.inf for k in ("peak_mib","seconds"))
            or not all(0<=float(q[k])<1.e-7 for k in ("residual_x","residual_y","max_local_res"))):
        raise ValueError("Stale adaptive validation")


def get(root,pair,m,d):
    with np.load(target(root,pair,m,d),allow_pickle=False) as f:
        x=f["fields"]
        q={k:f[k].item() for k in f if k!="fields"}
    verify(pair,m,d,x,q)
    return x,q


def pack(root,dest):
    pair=selected(root)
    bank={}
    rows=[]
    for s,m,d in SYSTEMS:
        x,q=get(root,pair,m,d)
        bank[name(s,m,d,V)]=x
        rows.append(q)
    np.savez_compressed(dest/"lid_limit_new_fields.npz",sid=pair[0],params=pair[1],**bank)
    write_table(dest/"lid_limit_new_ledger.csv",rows)
    return pair


def replay(dest=DATA,pair=None):
    with np.load(dest/"lid_limit_fields.npz",allow_pickle=False) as f:
        bank={name(s,m,d,v):f[name(s,m,d,v)] for s,m,d in SYSTEMS for v in TAGS}
    with np.load(dest/"lid_limit_new_fields.npz",allow_pickle=False) as f:
        labels={name(*s,V) for s in SYSTEMS}
        if set(f.files)!=labels|{"sid","params"}:
            raise ValueError("Unexpected adaptive fields")
        witness=f["sid"],f["params"]
        if pair is not None and fm.geometry_id(*witness)!=fm.geometry_id(*pair):
            raise ValueError("Changed selection")
        pair=witness
        bank.update({k:f[k] for k in labels})
    layout=dest/"lid_designs.npz"
    if layout.exists() and fm.geometry_id(*pair)!=fm.geometry_id(*load(layout)[D,V]):
        raise ValueError("The released layout differs from the frozen selection")
    led=read(dest/"lid_limit_new_ledger.csv")
    for (s,m,d),row in zip(SYSTEMS,led,strict=True):
        verify(pair,m,d,bank[name(s,m,d,V)],row)
    for m in MESHES:
        if len({row["mesh_sha256"] for row in led if int(row["mesh"])==m})!=1:
            raise ValueError("Inconsistent fitted extension")
    obs,roots=audit.measure(bank,SYSTEMS,primary=V)
    conflicts=audit.conflicts(bank,SYSTEMS,primary=V)
    return dict(vertical=audit.vertical(obs,variant=V),conflict=conflicts,roots=roots)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solve",type=Path)
    p.add_argument("--meshes",type=int,nargs="+",choices=MESHES,default=MESHES)
    p.add_argument("--ram",type=float,default=3.)
    p.add_argument("--pack",type=Path)
    p.add_argument("--dest",type=Path,default=DATA)
    a=p.parse_args()
    if a.solve:
        root=a.solve.resolve()
        pair=selected(root)
        for m in a.meshes:
            for d in DEPTHS:
                if not target(root,pair,m,d).is_file():
                    solve(root,pair,m,d,a.ram)
                get(root,pair,m,d)
        if not a.pack:
            return
    pair=pack(a.pack.resolve(),a.dest) if a.pack else None
    tables=replay(a.dest,pair)
    for k,rows in tables.items():
        f=a.dest/f"lid_limit_new_{k}.csv"
        if a.pack:
            write_table(f,rows)
        audit.compare(rows,read(f))
        print(k,len(rows))


if __name__=="__main__":
    main()
