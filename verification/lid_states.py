"""Exact sufficient statistics for the depth-integrated closure at any gap."""
import argparse
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import lid_mac as lm, lid_batch as lb, lid_model as md
from . import restore_forecast as fc, restore_measure as me
from .stop_high import observe
from .tol_response import MU,Q,PITCH
from .stop_model import DATA,ORDER
from .active_panel import region

LABELS=("inc","generic","adaptive","flat")
BIT=("E","J","L","F","b","gain","angle_deg","dP_Pa","Cxx","Cxy","Cyx","Cyy")
REGIMES=((0,0),(1,0),(1,80),(2,0),(2,80),(3,0),(3,80))
SOURCES=tuple((m,t) for m in lm.GRIDS for t in lm.sources(m))
INDEX={q:i for i,q in enumerate(SOURCES)}
if len(INDEX)!=102:
    raise ValueError("Changed nominal MAC ledger")


def encode(x,bg,d):
    core,out,_=region(d)
    I=np.broadcast_to(np.eye(2),x[out].shape)
    Z=np.concatenate(((x-bg)[out],bg[out],I),axis=2).reshape(-1,6)
    raw=np.concatenate([a.ravel() for a in (x.mean((0,1)),bg.mean((0,1)),
                        x[core].mean(axis=0),bg[core].mean(axis=0),Z.T@Z)])
    if raw.shape!=(52,) or not np.isfinite(raw).all():
        raise ArithmeticError("Invalid feature bank")
    return raw


def decode(u):
    return [u[...,i:i+4].reshape(*u.shape[:-1],2,2) for i in (0,4,8,12)]+[u[...,16:].reshape(*u.shape[:-1],6,6)]


def dual(k,drag,a):
    I=np.eye(2)
    p=np.linalg.inv(I-(a*drag)[...,None,None]*k)*(1.-a)[...,None,None]
    return p,(a/drag)[...,None,None]*(I-drag[...,None,None]*(k@p))


def trans(x):
    return x.swapaxes(-1,-2)


def evaluate(d,u,D,g,kappa=1.):
    """Vectorized replay. kappa multiplies the cubic transfer only in sensitivity studies."""
    D=np.asarray(D,dtype=float)
    g=np.asarray(g,dtype=float)
    a=kappa*(g/D)**3
    q=12./(D/800.)**2
    if np.any(D<=0) or np.any(a<0) or np.any(a>=1) or not np.isfinite(a).all():
        raise ValueError("Unphysical lid")
    k,kb,x,y,S=decode(u)
    p,c=dual(k,q,a)
    t,e=dual(kb,q,a)
    C=(x@p+c)@np.linalg.inv(y@t+e)
    R=np.concatenate([p,p-t,c-e],axis=-2)
    B=np.concatenate([np.zeros_like(t),t,e],axis=-2)
    norm=trans(B)@S@B
    gram=trans(R)@S@R
    val,vec=np.linalg.eigh(norm)
    if np.min(val)<=0 or np.min(np.linalg.det(C))<=0:
        raise ArithmeticError("Singular normalization")
    W=(vec/np.sqrt(val)[...,None,:])@trans(vec)
    E=np.sqrt(np.maximum(np.linalg.eigvalsh(W@gram@W)[...,-1],0.))
    goal=region(d)[2]
    J=np.linalg.norm(C-goal,ord=2,axis=(-2,-1))
    rate=(k@p+c)[...,0,0]*D/800.
    f,h,i,j=C[...,0,0],C[...,0,1],C[...,1,0],C[...,1,1]
    angle=np.rad2deg(np.arctan2(i-h,f+j))
    b=.5*np.hypot(f-j,h+i)
    gain=np.sqrt(np.linalg.det(C))
    if d.endswith("rot"):
        signed=(angle-np.rad2deg(np.arctan2(goal[1,0],goal[0,0]))+180.)%360.-180.
    else:
        signed=gain-goal[0,0] if d.endswith("conc") else E
    if np.any(rate<=0.):
        raise ArithmeticError("Nonpositive power")
    return np.stack([E,J,np.hypot(E,J),abs(signed),b,gain,angle,MU*Q/(PITCH**3*rate),f,h,i,j],axis=-1)


def scenarios(d,bank,rise,gaps=lm.GAPS,kappa=1.):
    z=[INDEX[m,lm.MAC.source(s)] for m,s in me.PANEL]
    h,g=np.array([lm.MAC.process(s)[2:4] for m,s in me.PANEL],float).T
    return evaluate(d,bank[z],(h+g+rise)[None,:],g[None,:]+np.array(gaps)[:,None],kappa)


def bank_tag(d,v,r):
    return f"{d}__{v}__{r}"


def state(root,d,v,m,t,r):
    if v=="inc" and r!=0:
        raise ValueError("Unbudgeted reference")
    bg=lm.read_field(root,d,lm.BG,m,t,r)
    x=lm.read_field(root,d,v,m,t,r)
    return encode(x,bg,d),x,bg


def check_rows(root,d,v,r,observed):
    for m,t in SOURCES:
        raw,x,bg=state(root,d,v,m,t,r)
        hf=lm.MAC._hash(x);bf=lm.MAC._hash(bg)
        phys=lm.physical(t)[1]+r
        errors=[]
        for s in lm.MAC.siblings(t):
            if (m,s) not in me.PANEL:
                continue
            for gap in (0,80):
                h,g=md.dimensions(s,r,gap)
                if h+g!=phys:
                    raise ArithmeticError("Invalid depth")
                coupled=[lm.MAC.fp.couple(z,phys/800.,g/800.) for z in (x,bg)]
                a=observe(d,*coupled)
                exact=evaluate(d,raw,phys,g)
                errors.append(np.max(abs(np.array([a[j] for j in BIT])-exact)))
                if not (gap or r or v.startswith("slot")):
                    name="inc" if v=="inc" else lm.baseline()[d]
                    q=observed[d,name,m,s]
                    errors.append(np.max(abs(np.array([float(q[j]) for j in BIT])-exact)))
        if max(errors)>1.e-9:
            raise ArithmeticError((d,v,m,t,"Blocked replay",max(errors)))
        yield raw,dict(device=d,variant=v,mesh=m,source=t,rise=r,depth=phys,
                       key=lm.geometry_id(*lm.pair(root,d,v)),field=hf,background=bf,err=max(errors))


def pack(root,dest=DATA):
    observed=fc.lookup(fc.rows("direct"))
    packed={};report=[]
    for d in lm.DEVICES:
        cache=root/f"stats_{d}.npz"
        for idx,r in REGIMES:
            v=LABELS[idx]
            tag=bank_tag(d,v,r)
            src=root.parent/"LidFlat" if v=="flat" else root
            who=lb.selected(src,d) if v in ("adaptive","flat") else v
            z,log=zip(*check_rows(src,d,who,r,observed))
            packed[tag]=np.stack(z)
            report.extend(dict(q,alias=v) for q in log)
            print("stats",d,v,r,max(q["err"] for q in log),flush=True)
        if not cache.exists():
            np.savez_compressed(cache,**{k:x for k,x in packed.items() if k.startswith(d+"__")})
    lm.save("source",report,dest)
    np.savez_compressed(dest/"lid_states.npz",**packed)


def ledger(root,dest=DATA):
    # Include discarded screening fields, distinct physical jobs only.
    jobs={}
    for src,d in ((s,d) for s in (root,root.parent/"LidFlat") for d in lm.DEVICES):
        for v in ((lm.BG,"generic",*lb.SLOTS) if src==root else lb.SLOTS):
            screen=v.startswith("slot") and v!=lb.selected(src,d)
            for m in lm.GRIDS:
                for t in (("nominal",) if screen else lm.sources(m)):
                    for r in lm.RISES:
                        if v in (lm.BG,"generic") and lm.legacy_source(m,t,r):
                            continue
                        a=lm.task(src,d,v,m,t,r)
                        jobs.setdefault(a[0],a)
    costs=[]
    for path,job in jobs.items():
        _,q=lm.rm.verify(lm.normalized(job))
        costs.append(q)
    if set((root/"mac").glob("*.npz"))!=set(jobs):
        raise ArithmeticError("Physical ledger mismatch")
    lm.save("mac",costs,dest)


def load_bank(dest=DATA):
    with np.load(dest/"lid_states.npz",allow_pickle=False) as f:
        return dict(f)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    pack(a.root.resolve())
    ledger(a.root.resolve())
