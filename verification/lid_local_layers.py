"""Depth sensitivity and small-gap study, using independently stacked velocity slices."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
from . import lid_local_height as alt, lid_local_run as primary, lid_local as flow
from .lid_local_run import MARKS, DATA, sources, write_table

LABELS=("bg","X33_16_inc","R33_31_inc")
LEVELS=((40,40),(40,80),(40,160),(80,80))
DEPTHS=(1600,1680)
GAPS=(0,20,40,80,160)


@lru_cache(None)
def fingerprint():
    h=sha256(primary.fingerprint().encode())
    for p in (Path(__file__),Path(alt.__file__)):
        h.update(p.read_bytes().replace(b"\r\n",b"\n"))
    return h.hexdigest()


def file(root,q,m,mz,depth,g):
    return root/f"height_{q.label}_{m}_{mz}_{depth}_{g}.npz"


def check(path,q,m,mz,depth,g):
    with np.load(path,allow_pickle=False) as f:
        z={k:f[k].item() for k in f.files}
    keys=("label","key","sig","mesh","mz","depth_um","gap_um")
    if (tuple(z[k] for k in keys)!=(q.label,q.key,fingerprint(),m,mz,depth,g)
            or not 0<=z["residual"]<5.e-9 or not 0<=max(z["power"],z["rec"])<1.e-6
            or z["gap_nodes"]*800!=mz*g):
        raise ValueError(path)
    return z


def run(job):
    root,q,m,mz,depth=job
    from .tol_geometry import ProcessWall
    from .study_lattice_mfdco import archived_workflow
    wall=ProcessWall(archived_workflow(root)[0],samples=2880)
    d=flow.distances(wall,q.kind,np.array(q.values),m)
    K=alt.planar(d,depth)
    for g in GAPS:
        path=file(root,q,m,mz,depth,g)
        if path.exists():
            check(path,q,m,mz,depth,g)
            continue
        start=perf_counter()
        reused=(m==mz and depth==1600 and g in primary.GAPS)
        if reused:
            info,a=primary.read(primary.file(root,q,m,g),q,m,g)
            flux,top=a["flux"],a["top"]
            stat={k:info[k] for k in ("iterations","residual","rec","power","div","dof",
                                     "w_fraction","w_max","gap_nodes")}
        else:
            flux,top,stat=alt.run_case(d,mz,depth,g)
        info=dict(label=q.label,key=q.key,sig=fingerprint(),mesh=m,mz=mz,depth_um=depth,
                  gap_um=g,reuse=int(reused),seconds=perf_counter()-start,**stat)
        for k,a in (("Q",flux),("T",top),("K",K)):
            info.update({k+j:v for j,v in zip(MARKS,a.ravel(),strict=True)})
        tmp=path.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez_compressed(f,**info)
        tmp.replace(path)
        check(path,q,m,mz,depth,g)
        print("height",q.label,m,mz,depth,g,stat["iterations"],stat["residual"],
              round(info["seconds"],2),flush=True)


def collect(root,jobs,dest=DATA):
    rows=[]
    for _,q,m,mz,depth in jobs:
        rows.extend(check(file(root,q,m,mz,depth,g),q,m,mz,depth,g) for g in GAPS)
    write_table(dest/"lid_local_height.csv",rows)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--workers",default=1,type=int)
    p.add_argument("--collect",action="store_true")
    a=p.parse_args()
    root=a.root.resolve()
    targets=[q for q in sources()[0] if q.label in LABELS]
    if len(targets)!=len(LABELS):
        raise ValueError("Missing pinned geometry")
    jobs=[(root,q,m,z,h) for m,z in LEVELS for h in DEPTHS for q in targets]
    if a.collect:
        collect(root,jobs)
    else:
        from .study_lattice_mfdco import archived_workflow
        archived_workflow(root)
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(run,jobs))
