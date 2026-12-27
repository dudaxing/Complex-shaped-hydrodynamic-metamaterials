"""Compare two independent algebraic realizations of the same MAC problem."""
import argparse
from pathlib import Path
import numpy as np

from . import lid_limit as a
from . import lid_limit_stream as stream
from .lid_limit_archive import lm,fm,DATA,key

CASES=((30,1680,a.FAB),(80,1600,a.U))


def collect(root,dest):
    out={}
    for m,d,v in CASES:
        x=stream.read(root,v,m,d)
        label=lm.D+"_"+str(m)+"__"
        out.update({label+k:z for k,z in x.items()})
    np.savez_compressed(dest/"lid_limit_stream.npz",**out)


def replay(dest=DATA):
    result=[]
    with np.load(dest/"lid_limit_stream.npz",allow_pickle=False) as f:
        bank=dict(f)
    ledger=a.read(dest/"lid_limit_ledger.csv")
    with np.load(dest/"lid_limit_fields.npz",allow_pickle=False) as f:
        for m,d,v in CASES:
            label=lm.D+"_"+str(m)+"__"
            p={k[len(label):]:z for k,z in bank.items() if k.startswith(label)}
            fm.validate(p,stream.request(dest,v,m,d)[2])
            orig=next(r for r in ledger if r["method"]=="M" and int(r["mesh"])==m
                      and int(r["depth_um"])==d and r["variant"]==v)
            ref=f[a.ar.name("M",m,d,v)]
            bg=f[a.ar.name("M",m,d,a.BG)]
            if (orig["source"]!="MAC" or orig["field_sha256"]!=fm._hash(ref)
                    or orig["key"]!=key(v) or int(p["ndof"])!=int(p["rank"])+2*int(p["pressure"])
                    or any(int(orig[c])!=int(p[c]) for c in ("ndof","nnz","sealed"))):
                raise ValueError("Changed reference system")
            x=p["fields"]
            diff=float(np.max(abs(x-ref)))
            angle=loss=0.
            for g in a.GAPS:
                z,y=(a.observe_gap(w,bg,d,g) for w in (x,ref))
                angle=max(angle,abs(z["signed_deg"]-y["signed_deg"]))
                loss=max(loss,abs(z["L"]-y["L"]))
            if not (diff<1.e-8 and angle<1.e-5 and loss<1.e-6):
                raise ArithmeticError("Disagreement between MAC factorizations")
            result.append(dict(mesh=m,depth_um=d,variant=v,rank=int(p["rank"]),
                               pressure=int(p["pressure"]),ndof=int(p["ndof"]),
                               max_residual=max(p["residuals"]),field_max_abs=diff,
                               max_angle_deg=angle,max_L=loss,peak_mib=float(p["peak_mib"]),
                               seconds=float(p["seconds"]),reference_seconds=float(orig["seconds"]),
                               reference_peak_mib=float(orig["peak_mib"])))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack",type=Path)
    p.add_argument("--dest",type=Path,default=DATA)
    args=p.parse_args()
    if args.pack:
        collect(args.pack.resolve(),args.dest)
    rows=replay(args.dest)
    file=args.dest/"lid_limit_stream.csv"
    if args.pack:
        a.write_table(file,rows)
    a.compare(rows,a.read(file))
    print(rows)
