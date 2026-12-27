"""Run the five open Brinkman FEM solves by exact sparse static condensation."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from . import lid_limit_build as lib
from . import lid_limit_nested as nest
from .lid_limit_mac import TAGS,geometries,fm
from .tol_direct import _peak_mb


def target(root,q,phase,chord,depth):
    return root/("solve_"+lib.label(q,phase,chord,depth)+".npz")


def identity(build):
    h=hashlib.sha256(build.encode())
    for src in (__file__,nest.__file__):
        h.update(Path(src).read_bytes().replace(b"\r\n",b"\n"))
    return h.hexdigest()


def solve(root,q,phase,chord,depth,budget):
    start=perf_counter()
    S,d,B,info,digest,sec,mesh_sha256=lib.read(root,q,phase,chord,depth)
    _,grids=lib.catalogue()
    out=dict(identity=identity(digest),mesh=q,phase=phase,chord=chord,depth_um=depth,
             mesh_sha256=mesh_sha256,library_seconds=sec,profile_stats=info)
    print("solve",q,phase,chord,depth,round(perf_counter()-start,2),flush=True)
    for tag,(x,row) in nest.solve_batch(root,grids,q,S,d,B,budget=budget):
        key=fm.geometry_id(*geometries()[tag])
        aux=info[grids[tag].ravel()]
        stats={k:aux[:,i] for i,k in enumerate(lib.TILE_STATS)}
        records=dict(row,fields=x,key=key,field_sha256=fm._hash(x),triangles=int(sum(stats["triangles"])),
                     dof=int(row["ndof"]+sum(stats["dof"]-20*q)),hmax=max(stats["hmax"]),
                     delta_area=stats["delta_area"].mean(),min_quality=min(stats["quality"]))
        out.update({tag+"__"+k:v for k,v in records.items()})
        print("FEM",tag,round(perf_counter()-start,2),records["dof"],max(row["residuals"]),
              round(_peak_mb()),flush=True)
    out.update(seconds=perf_counter()-start,peak_mib=_peak_mb())
    file=target(root,q,phase,chord,depth)
    tmp=file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**out)
    tmp.replace(file)


def read(root,q,phase,chord,depth):
    file=target(root,q,phase,chord,depth)
    with np.load(file,allow_pickle=False) as f:
        data=dict(f)
    keys=lib.catalogue()[0]
    if data["identity"]!=identity(lib.stamp(keys,q,phase,chord,depth)):
        raise ValueError("Changed FEM implementation")
    for v in TAGS:
        if (fm.geometry_id(*geometries()[v])!=data[v+"__key"] or
                fm._hash(data[v+"__fields"])!=data[v+"__field_sha256"] or
                not max(data[v+"__residuals"])<1.e-7):
            raise ValueError("Changed FEM response")
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--meshes",nargs="+",type=int,default=lib.FITTED)
    p.add_argument("--phase",type=int,default=0)
    p.add_argument("--chord",type=float,default=lib.th.WALL_CHORD)
    p.add_argument("--ram",type=float,default=4.,help="GiB of RAM reserved for retained factors")
    p.add_argument("--depths",type=int,nargs="+",choices=(1600,1680),default=(1600,1680))
    a=p.parse_args()
    root=a.root.resolve()
    for q in a.meshes:
        for depth in a.depths:
            if not target(root,q,a.phase,a.chord,depth).is_file():
                solve(root,q,a.phase,a.chord,depth,a.ram)
            read(root,q,a.phase,a.chord,depth)
