"""Biparametric source ledger for the local 3D gap audit.

Run python -B -m verification.lid_local_run output/LidLocal --workers 2
and python -B -m verification.lid_local_run output/LidLocal --collect
after solving. Restrict BLAS and OpenMP to one thread per worker.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np

from . import lid_local as flow
from .stop_model import DATA, load, write_table
from .balance_model import historic

C="comp_conc"
R="circ_conc"
MESHES=(20,30,40,60,80)
GAPS=(0,80,160)
# Include all changed profiles for C: B -> C, B -> coupled3
# and R: L -> coupled1. H and fab coincide at some sites.
REQUESTS=(
    (C,0,0,("inc",)),
    (C,21,15,("inc","best","hedge","fab")),
    (C,39,29,("inc","best","hedge","fab")),
    (C,33,16,("inc","fab","best","coupled3")),
    (R,21,8,("inc","fab","lead","coupled1")),
    (R,28,41,("inc","fab","lead","coupled1")),
    (R,33,31,("inc","fab","lead","coupled1")),
    (C,10,37,("inc","fab","best")),
    (R,6,24,("inc","fab","lead")),
)
MARKS=("xx","xy","yx","yy")


@dataclass(frozen=True)
class Source:
    label: str
    key: str
    kind: int
    values: tuple


def sources():
    pool=load(DATA/"restore_designs.npz")
    chain=historic()
    out={}
    names=[]
    for d,i,j,variants in REQUESTS:
        for v in variants:
            kinds,params=(chain if v=="fab" else pool)[d,v]
            k=int(kinds[i,j])
            p=np.asarray(params[i,j],dtype="<f8")
            key=sha256(bytes([k])+p.tobytes()).hexdigest()
            label="bg" if i==0 else f"{'X' if d==C else 'R'}{i}_{j}_{v}"
            q=out.setdefault(key,Source(label,key,k,tuple(p)))
            names.append(dict(device=d,variant=v,i=i,j=j,label=q.label,key=q.key,kind=q.kind,
                              **{f"p{l}":x for l,x in enumerate(p)}))
    return list(out.values()),names


@lru_cache(None)
def fingerprint():
    h=sha256()
    for p in (Path(__file__),Path(flow.__file__),Path(__file__).with_name("tol_geometry.py")):
        h.update(p.read_bytes().replace(b"\r\n",b"\n"))
    return h.hexdigest()


def file(root,q,m,g):
    return root/f"local_{q.label}_{m}_{g}.npz"


def run(job):
    root,q,m=job
    from .tol_geometry import ProcessWall
    from .study_lattice_mfdco import archived_workflow
    wall=ProcessWall(archived_workflow(root)[0],samples=2880)
    d=flow.distances(wall,q.kind,np.array(q.values),m)
    for g in (-1,*GAPS):
        path=file(root,q,m,g)
        if path.exists():
            read(path,q,m,g)
            continue
        start=perf_counter()
        if m*max(g,0)%800:
            raise ValueError("Inexact gap")
        s=flow.system(d,max(g,0)*m//800,g<0)
        x,n,r=flow.solve(s)
        flux,top,stat=flow.metrics(s,x)
        u,v,*w=s.lift(x)
        z=np.stack([u.mean(axis=(0,1)),v.mean(axis=(0,1))],axis=1)
        normw=np.linalg.norm(w[0].reshape(m*m,s.n,2),axis=0)/m if w else np.zeros((1,2))
        del u,v,s,w,x
        info=dict(key=q.key,label=q.label,sig=fingerprint(),m=m,g=g,residual=r,
                  iterations=n,seconds=perf_counter()-start,**stat)
        tmp=path.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez_compressed(f,flux=flux,top=top,z=z,normw=normw,**info)
        tmp.replace(path)
        read(path,q,m,g)
        print("local",q.label,m,g,n,r,round(info["seconds"],2),flush=True)


def read(path,q,m,g):
    with np.load(path,allow_pickle=False) as f:
        arrays={k:f[k] for k in ("flux","top","z","normw")}
        rest={k:f[k].item() for k in f.files if k not in arrays}
    if ([rest[k] for k in ("key","label","sig","m","g")]!=[q.key,q.label,fingerprint(),m,g] or
            not 0<=rest["residual"]<=5.e-9 or not 0<=max(rest["rec"],rest["power"])<=1.e-6):
        raise ValueError(f"Invalid source {path}")
    z=arrays["z"]
    h=1./m if g>=0 else 1.
    layers=0 if g<0 else g*m//800
    np.testing.assert_allclose(h*z.sum(0),arrays["flux"],atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(h*z[len(z)-layers:].sum(0),arrays["top"],atol=1.e-12,rtol=0.)
    if g<0:
        rest.update(w_fraction="",w_max="",gap_nodes="")
    for name,code in (("flux","Q"),("top","T")):
        rest.update({code+j:v for j,v in zip(MARKS,arrays[name].ravel(),strict=True)})
    return rest,arrays


def collect(root,dest=DATA):
    designs,names=sources()
    raw=[];prof={}
    for q in designs:
        for m in MESHES:
            for g in (-1,*GAPS):
                s,a=read(file(root,q,m,g),q,m,g)
                raw.append(s)
                if g>=0:
                    prof[f"{q.label}__{m}__{g}"]=np.column_stack((a["z"].reshape(2*m,4),a["normw"]))
    write_table(dest/"lid_local_sources.csv",names)
    write_table(dest/"lid_local_raw.csv",raw)
    np.savez_compressed(dest/"lid_local_profiles.npz",**prof)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--workers",default=1,type=int)
    parser.add_argument("--meshes",choices=MESHES,type=int,nargs="+",default=MESHES)
    parser.add_argument("--collect",action="store_true")
    a=parser.parse_args()
    root=a.root.resolve()
    if a.collect:
        collect(root)
    else:
        from .study_lattice_mfdco import archived_workflow
        archived_workflow(root)
        jobs=[(root,q,m) for m in a.meshes for q in sources()[0]]
        if len(set(a.meshes))!=len(a.meshes):
            raise ValueError("Duplicate meshes")
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(run,jobs))
