"""Lift the two-height R6 operator and reassemble each entire edited layout."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import argparse
import numpy as np
from . import lid_mac as lm, lid_model as model
from . import restore_basis as rb, restore_search as rs
from .fab_adjoint import evaluate
from .fab_search import unpack
from .neighbor_fields import persist, geometry_id

# Each of the old 12 systems is used as a signed anchor. Four new systems
# resolve the second spacer. Field-level transport is only used for screening.
MESHES=lm.GRIDS


def secant(z,h):
    """Transport in the drag parameter, matching both nominal end points."""
    out=z.copy()
    for i,(m,s) in enumerate(rb.TRAIN):
        a=rb.TRAIN.index((m,"nominal"))
        j=MESHES.index(m)
        h0,g=lm.MAC.process(s)[2:4]
        r=((h0+g+80.)**-2-(h0+g)**-2)/(1680.**-2-1600.**-2)
        p=(g/160.)**3
        out[i]+=r*((1.-p)*(h[2*j]-z[a])+p*(h[2*j+1]-z[a+1]))
    return out


def objective(d,n,y,flat=False):
    z=y[:22]
    plus=secant(z,y[22:])
    gate,price=model.grade(d,z,n,flat)
    g2,p2=model.grade(d,plus,n,flat)
    return np.where(price<=p2,gate,g2),np.minimum(price,p2)


def reconstruct(d,raw):
    """Exact gap re-evaluation on R6 fields and a shifted nonnominal surrogate."""
    for rise,gap in model.VERTICAL:
        vals=[]
        for m,s in rb.TRAIN:
            t=lm.MAC.source(s)
            x,y=raw[m,t]
            if rise:
                depth=sum(lm.MAC.process(s)[2:4])
                factor=((depth+rise)**-2-depth**-2)/(1680.**-2-1600.**-2)
                (a,b),(c,e)=raw[m,"nominal"],raw[m,"d1680"]
                x=x+factor*(c-a)
                y=y+factor*(e-b)
            vals.append(model.feature(d,s,x,y,rise,gap))
        yield np.array(vals)


def run(task):
    root,d,v=task
    saved=root/f"beam_{d}_{v}.npz"
    if saved.is_file():
        with np.load(saved) as f:
            if str(f["device"])!=d or str(f["start"])!=v:
                raise ValueError("Mismatched cache")
        return
    old=root.parent/"Restore1"
    timer=perf_counter()
    n=rb.CENTERS[d].index(v)
    a,b,sig,initial,pair,obs,shell,catalog=rb.setup(old,d,v)
    safe=rb.checks(old,a,b)
    cur,moves,goal,z,der=rb.features(old,d,v)
    if not np.array_equal(moves,catalog) or not np.array_equal(initial,cur):
        raise ValueError("Mismatched R6 library")
    add=[];grad=[];stats=[];sample={};correct={}
    def log(stage,m,t,i,r,cols,start):
        stats.append((stage,m,t,i,r,cols,perf_counter()-start))
        if not 0<=r<1.e-7:
            raise ArithmeticError("Failed R6")
    def extra(m):
        return rb.op.library(lm.common(root),m,"d1680",a,b,micro=rb.archived_workflow(old)[0])
    for m in MESHES:
        start=perf_counter()
        lib=extra(m)
        wanted=lm.old_field(root,d,v,m,"d1680").reshape(-1,2,2)
        bg=lm.old_field(root,d,lm.BG,m,"d1680")
        refs=[(2.1,0.,bg),(2.1,.2,bg)]
        x,_,_,r=evaluate(lib,cur,refs,obs)
        log("center",m,"d1680",-1,r,2,start)
        correct[m]=wanted-x
        start=perf_counter()
        _,y,dz,r=evaluate(lib,cur,refs,obs,moves=moves,offset=correct[m])
        log("adjoint",m,"d1680",-1,r,30,start)
        add.extend(y);grad.extend(dz)
        sample[m]=refs
    h=np.stack(add)
    full=np.vstack([z,h])
    tangent=np.vstack([der,np.stack(grad)])
    choices=rs.extend(cur,moves,tangent,full,safe,lambda y:objective(d,n,y,root!=lm.common(root)))
    edits,linear,gate,price=map(np.stack,zip(*choices))
    bank=[{} for _ in choices]
    for m,t in rb.SYSTEMS:
        lib,refs,_=rb.system(old,d,m,t,a,b,sig,v,pair)
        with np.load(old/f"basis_{d}_{v}_{'fine' if m>=50 else 'low'}.npz") as f:
            delta=f[f"d{m}_{t}"]
        for i,ids in enumerate(edits):
            start=perf_counter()
            x,_,_,r=evaluate(lib,rb.rf.ids_for(ids,t,shell,len(a)),refs,obs)
            log("assemble",m,t,i,r,2,start)
            bank[i][m,lm.MAC.source(t)]=((x+delta).reshape(50,50,2,2),refs[0][2])
    for m,refs in sample.items():
        lib=extra(m)
        for i,ids in enumerate(edits):
            start=perf_counter()
            x,_,_,r=evaluate(lib,ids,refs,obs)
            log("assemble",m,"d1680",i,r,2,start)
            bank[i][m,"d1680"]=((x+correct[m]).reshape(50,50,2,2),refs[0][2])
    truth=np.stack([list(reconstruct(d,w)) for w in bank])
    persist(saved,device=d,start=v,anchor=full,cur=cur,codes=edits,base_key=geometry_id(*pair),
            predicted=truth,tangent=linear,gate=gate,price=price,logs=np.array(stats),seconds=perf_counter()-timer)
    print("ready",d,v,round(perf_counter()-timer,2),np.round(gate,4),flush=True)


def proposals(root,d):
    for v in rb.CENTERS[d]:
        a,b,*_=rb.catalog(root.parent/"Restore1",d,v)
        with np.load(root/f"beam_{d}_{v}.npz") as f:
            for i,c in enumerate(f["codes"]):
                pair=unpack(c,a,b)
                key=geometry_id(*pair)
                if (c!=f["cur"]).sum()!=rs.RADII[i]:
                    raise ArithmeticError("Edit count")
                table=model.optimal(d,f["predicted"][i])
                label=f"{v}_{i}"
                points=[dict(device=d,start=v,index=i,label=label,key=key,radius=rs.RADII[i],rise=r,
                             gap=g,**q) for (r,g),q in zip(model.VERTICAL,table,strict=True)]
                yield label,pair,points,f["predicted"][i]


def shortlist(root,d):
    options={label:(pair,min(q,key=model.rank),z) for label,pair,q,z in proposals(root,d)}
    used={geometry_id(*pair) for (device,_),pair in lm.upstream().items() if d==device}
    work={}
    for j,v in enumerate((*rb.CENTERS[d],None)):
        candidates=[k for k,(p,q,z) in options.items() if q["key"] not in used and (not v or q["start"]==v)]
        if not candidates:
            candidates=[k for k,(p,q,z) in options.items() if q["key"] not in used]
        label=min(candidates,key=lambda k:model.rank(options[k][1]))
        used.add(options[label][1]["key"])
        work[f"slot{j}"]=options[label]
    return work


def generate(root,devices,workers):
    from .fab_archive import write_npz
    root.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(workers) as pool:
        for d in devices:
            if root!=lm.common(root) and model.reference(d)[2]=="flat":
                # Exact same beam, anchors, scores and tie rules. No extra solves.
                from shutil import copyfile
                for v in rb.CENTERS[d]:
                    file=root/f"beam_{d}_{v}.npz"
                    copyfile(lm.common(root)/file.name,file)
            else:
                list(pool.map(run,[(root,d,v) for v in rb.CENTERS[d]]))
            picks=shortlist(root,d)
            file=root/f"lock_{d}.npz"
            if not file.exists():
                write_npz(file,{(d,v):p for v,(p,q,z) in picks.items()})
            for v,(_,q,_) in picks.items():
                if geometry_id(*lm.pair(root,d,v))!=q["key"]:
                    raise ValueError("Changed proposal")
            print("nominees",d,[(v,q["label"],q["rise"],q["gap"],round(q["regret"],6))
                                for v,(_,q,_) in picks.items()],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--devices",choices=lm.ORDER,nargs="+",default=lm.DEVICES)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    generate(args.root.resolve(),args.devices,args.workers)
