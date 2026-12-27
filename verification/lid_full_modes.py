"""Publish cell means of the three velocity profiles for two independent repeats.

The full campaign archives the flux, the pressure multiplier and solver
diagnostics. Repeat a small vertically enriched subset and retain the
velocity coefficients and weak pressure moments as well.
"""
import argparse
import hashlib
from pathlib import Path
import sys
from time import perf_counter
import subprocess
import numpy as np

from . import lid_full as flow, lid_full_audit as audit
from .stop_model import DATA,read,write_table

MESH=8
LEVEL=2
HEIGHT=1600
FIELDS=DATA/"lid_full_modes.npz"
COSTS=DATA/"lid_full_modes.csv"


def label(d,g):
    return audit.key(d,"inc",MESH,g,LEVEL,HEIGHT)


def lift(tab,y):
    """Each output cell stores xy coefficients of F, w coefficients of J,
    and pressure moments against admissible horizontal modes.
    """
    m,h,c,reg,pi,pr,wd,high=(tab[k] for k in
        ("m","h","c","reg","pi","pressure","wdiv","high"))
    N=len(tab["valid"])
    n=N//m
    result=np.zeros((len(c),n,n,4,2))
    sol=np.split(y,np.cumsum([op.shape[1] for op in pr]))
    X,lam=sol[:-1],sol[-1]
    D=[op@v for op,v in zip(wd,X,strict=True)]
    p=np.zeros((N*N,2))
    p[slice(None) if tab["gap"] else pi]=lam/h

    def mean(z):
        return z.reshape(n,m,n,m,2).mean((1,3))

    for i,x in enumerate(X):
        a=np.zeros((len(tab["g"]),2))
        a[tab["fj"] if i<reg else slice(None)]=x
        u,v=(a[ix] for ix in high.faces)
        result[i,:,:,:2,:]=flow._means((u,v,None),m)
        result[i,:,:,2,:]=mean((tab["E"]@a)/h)
        moment=c[i]*p
        if i<reg:
            moment[~tab["valid"].ravel()]=0.
        if i:
            # Vertical weak equation. T is assembled only for i<=j.
            correction=np.zeros_like(D[i])
            for j,z in enumerate(D):
                if not j:
                    continue
                mat=flow.wblock(tab,i,j) if j>=i else flow.wblock(tab,j,i).T
                correction+=mat@z
            moment[pi if i<=reg else slice(None)]+=correction/h
        result[i,:,:,3,:]=mean(moment)
    return result


def profile(a,g,depth=HEIGHT,level=LEVEL):
    """At all Gauss points return z in micrometres, dz in pitch, velocity in solver units."""
    _,blocks=flow.profile(g/800,level,depth=depth/800)
    z=[];dz=[];v=[]
    for k,(weights,F,_,J,_) in enumerate(blocks):
        x=np.polynomial.legendre.leggauss(len(weights))[0]
        lo,hi=(0,depth-g) if not k else (depth-g,depth)
        z.append(lo+.5*(x+1)*(hi-lo))
        dz.append(weights)
        U=np.tensordot(F.T,a[:,:,:,:2],axes=1)
        W=np.tensordot(J.T,a[:,:,:,2:3],axes=1)
        v.append(np.concatenate((U,W),axis=3))
    return np.concatenate(z),np.concatenate(dz),np.concatenate(v)


def signature():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def repeat(root,d,g):
    from .tol_geometry import ProcessWall
    k=label(d,g)
    path=root/f"modes_{k}.npz"
    pair=flow.case(d,"inc")
    key=flow.geometry_id(*pair)
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            if (f["key"].item(),f["source"].item(),f["model"].item())!=(key,signature(),flow.signature()):
                raise ValueError("Stale repeat")
        return
    wall=ProcessWall(flow.archived_workflow(root)[0],0.,samples=2880)
    start=perf_counter()
    grids=flow.assemble(wall,*pair,MESH)
    sealed=flow._connected(grids)
    tab=flow.forms(grids,MESH,g/800,LEVEL,HEIGHT/800)
    upper=flow.assembly(tab)
    y,res,peak,r=flow.solve(upper,tab["rhs"])
    del upper
    result=flow.outputs(tab,y)
    modes=lift(tab,y)
    with np.load(root/f"{k}.npz",allow_pickle=False) as f:
        if f["key"].item()!=key or f["signature"].item()!=flow.signature() or f["sealed"]!=sealed:
            raise ValueError("Mismatched original solve")
        for name,arr in result.items():
            np.testing.assert_allclose(arr,f[name],atol=1.e-9,rtol=1.e-8)
    flow.persist(path,coeff=modes,device=d,gap_um=g,label=k,key=key,source=signature(),
                 model=flow.signature(),sha256=audit.array_hash(modes),
                 residual=max(res),peak_mib=peak,refinements=r,seconds=perf_counter()-start)


def collect(root):
    fields={};rows=[]
    for d in audit.DEVICES:
        for g in audit.GAPS:
            k=label(d,g)
            with np.load(root/f"modes_{k}.npz",allow_pickle=False) as f:
                fields[k]=f["coeff"]
                rows.append({name:f[name].item() for name in f.files if name!="coeff"})
    return fields,rows


def validate(fields,rows,bank,costs):
    data={q["label"]:q for q in costs}
    if set(fields)!={label(d,g) for d in audit.DEVICES for g in audit.GAPS}:
        raise ValueError("Incomplete profiles")
    if len(rows)!=len(fields) or {q["label"] for q in rows}!=set(fields):
        raise ValueError("Incomplete ledger")
    for q in rows:
        d,g=q["device"],int(q["gap_um"])
        k=label(d,g)
        a=fields[k]
        c,_=flow.profile(g/800,LEVEL,depth=HEIGHT/800)
        if (not np.isfinite(a).all() or a.shape!=(len(c),50,50,4,2)
                or q["label"]!=k or q["model"]!=flow.signature() or q["source"]!=signature()
                or q["key"]!=data[k]["key"] or q["sha256"]!=audit.array_hash(a)
                or not 0<=float(q["residual"])<1.e-7):
            raise ValueError("Stale coefficients")
        z,dz,u=profile(a,g)
        np.testing.assert_allclose(np.tensordot(dz,u[:,:,:,:2],axes=1),bank[k],
                                   atol=1.e-9,rtol=1.e-8)
        np.testing.assert_allclose(np.tensordot(c,a[:,:,:,2],axes=1),0.,atol=1.e-8)
        if not g:
            np.testing.assert_allclose(a[0,:,:,3]/c[0],bank[k+"__p"],atol=1.e-9,rtol=1.e-8)
        rms=(dz@np.mean(u[:,:,:,2]**2,axis=(1,2))/sum(dz))**.5
        ref=[float(data[k]["vertical_rms_"+j]) for j in "xy"]
        if np.any(rms<=0) or np.max(rms-ref)>1.e-9:
            raise ArithmeticError("Inconsistent mean vertical velocity")
        print(k,"rms of cell means",rms,"z samples",len(z))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("output/LidFull"))
    p.add_argument("--single",choices=tuple(audit.DEVICES))
    p.add_argument("--gap",type=int,choices=audit.GAPS)
    p.add_argument("--run",action="store_true")
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    if args.single:
        if args.gap is None:
            p.error("Specify --gap")
        repeat(args.root.resolve(),args.single,args.gap)
    elif args.run:
        for d in audit.DEVICES:
            for g in audit.GAPS:
                subprocess.run([sys.executable,"-B","-m","verification.lid_full_modes",
                                "--root",str(args.root),"--single",d,"--gap",str(g)],check=True)
    else:
        if args.write:
            fields,rows=collect(args.root)
        else:
            with np.load(FIELDS,allow_pickle=False) as f:
                fields=dict(f)
            rows=read(COSTS)
        validate(fields,rows,audit.archived(),read(DATA/"lid_full_costs.csv"))
        if args.write:
            np.savez_compressed(FIELDS,**fields)
            write_table(COSTS,rows)
