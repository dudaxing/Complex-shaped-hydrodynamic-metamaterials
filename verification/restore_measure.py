"""Nested hard limits and monotone objective bounds on a partially refined panel."""
from functools import lru_cache
import math
import numpy as np
from . import restore_mac as rm
from .stop_forecast import POINTS as LOW, P
from .stop_model import criterion, report, values, scale, equiv, DIMS, TOL, EPS, TRAIN
from .stop_engine import SLACK

FINE=tuple((m,s) for m in rm.FINE for t in rm.HIGH for s in rm.mac.siblings(t))
PANEL=(*LOW,*FINE)
M=len(PANEL)
H="inc"
MODES=("legacy","lift","uncapped","coupled","strict","nominal")
# The two workload units in each block are always spent together.
GROUPS={("L" if i<len(LOW) else "F")+":"+rm.mac.source(s):[] for i,(m,s) in enumerate(PANEL)}
for i,(m,s) in enumerate(PANEL):
    GROUPS[("L" if i<len(LOW) else "F")+":"+rm.mac.source(s)].append(i)
KNOWN=tuple(i for i,(m,s) in enumerate(PANEL)
            if i<P or m in rm.FINE and s in rm.mac.siblings("nominal"))
BLOCKS=tuple(k for k,u in GROUPS.items() if u[0] not in KNOWN)
if M!=146 or len(KNOWN)!=44 or len(BLOCKS)!=43 or len(LOW)!=114:
    raise ValueError("Restoration support changed")


def pair_point(d,s,L,F,l,f):
    return scale(s)*(L-l),scale(s)*(equiv(d,F)-equiv(d,f))


def pack(table,d,v):
    pts=[table[d,v,m,s] for m,s in PANEL]
    if len({q["key"] for q in pts})!=1:
        raise ValueError("Geometry mismatch across grids")
    x=np.array([[float(q[j]) for j in ("L","F","b")] for q in pts])
    if not np.isfinite(x).all() or x.min()<0:
        raise ValueError("Invalid hydraulic observations")
    return x


@lru_cache(None)
def support(mode):
    if mode not in MODES:
        raise ValueError(mode)
    low=np.arange(M)<len(LOW)
    watch=np.array([rm.mac.source(s) in rm.WATCH for m,s in PANEL])
    full=mode in ("uncapped","coupled","strict")
    panel=(np.ones(M,dtype=bool) if full else
           (low!=watch if mode=="lift" else low))
    # The lift comparator uses fine results in place of low results on WATCH.
    paired=panel.copy()
    if mode in ("uncapped","coupled"):
        paired&=~(low&watch)
    return panel,paired


def fixed(d,v,key,x,h,caps,mode="coupled"):
    """Use only training, check, and fine nominal fields of x. All of H is paid."""
    if min(h[:,0])<=0 or min(caps)<=0:
        raise ArithmeticError("Invalid control")
    a,b=support(mode)
    hard=0.
    for n in (len(TRAIN),P):
        ref=h[:n,0],h[:n,1],np.array([scale(s) for m,s in PANEL[:n]])
        q=report(criterion(d,x[:n,0],x[:n,1],x[:n,2] if d.endswith("rot") else None,
                           inherited=hard,reference=ref))
        hard=q["hard"]
    ids=lambda s:[i for i in KNOWN if a[i] and PANEL[i][1]==s]
    n,short=(ids(s) for s in ("nominal","short160"))
    N=float(max(x[n,0]))
    S=float(max(x[short,1]/h[short,1]))
    gate=max(float(x[PANEL.index((m,"nominal")),1])/float(cap) for m,cap in zip(rm.FINE,caps,strict=True))
    used=gate if mode in ("nominal","coupled","strict") else 0.
    return dict(device=d,variant=v,key=key,mode=mode,hard17=hard,fine_ratio=gate,cap=used,
                size=int(a.sum()),N=N,n=N/float(max(h[n,0])),S=S,
                WH=float(max(h[a,0])),FH=float(max(h[a,1])),
                WL=float(max(h[:len(LOW),0])),FL=float(max(h[:len(LOW),1])))


def aggregate(d,x,h,indices,mode):
    a,b=support(mode)
    w=f=wl=fl=X=0.
    dl=df=-math.inf
    terms=[]
    for i in indices:
        y,g=map(float,x[i][:2])
        u,t=map(float,h[i][:2])
        if min(y,g)<0. or not math.isfinite(y+g):
            raise ValueError("Unmeasured point")
        if a[i]:
            w=max(w,y)
            f=max(f,g)
            terms.append(y/u)
            if PANEL[i][1]=="plus5_short160":
                X=max(X,y/u)
        if i<len(LOW):
            wl=max(wl,y)
            fl=max(fl,g)
        if b[i]:
            l,r=pair_point(d,PANEL[i][1],y,g,u,t)
            dl=max(dl,l)
            df=max(df,r)
    return w,f,math.fsum(terms),dl,df,wl,fl,X


def add(a,b):
    return tuple(x+y if i==2 else max(x,y) for i,(x,y) in enumerate(zip(a,b,strict=True)))


def lower(c,z):
    W,f,total,DL,DF,wl,fl,X=z
    n,w,S,K=c["n"],W/c["WH"],c["S"],f/c["FH"]
    base=max(n,w,S,X,K)+.30*n+.45*w+.50*S+.19*X+.25*K+.012*(DL+DF)
    hard=max(c["hard17"],n,w,K,c["cap"])
    # Preserve both earlier absolute low-grid peak guards when extending the support.
    if c["mode"]!="lift":
        hard=max(hard,wl/c["WL"],fl/c["FL"])
    A=total/c["size"]
    return dict(**c,W=W,X=X,A=A,K=K,DL=DL,DF=DF,Wlow=wl,Klow=fl/c["FL"],
                hard=hard,base=base,score=base+.24*A,
                feasible=int(hard<=1.+TOL and max(DL,DF)<=EPS+10*TOL))


def complete(d,v,key,x,h,caps,mode):
    return lower(fixed(d,v,key,x,h,caps,mode),aggregate(d,x,h,range(M),mode))


def dominates(a,b,cols):
    return all(a[k]<=b[k] for k in cols) and any(a[k]<b[k] for k in cols)


def best(pool):
    return min((q for q in pool if q["feasible"]),
               key=lambda q:(q["score"],*(q[k] for k in DIMS),q["key"]),default=None)


def fronts(pool):
    first=best(pool)
    for q in pool:
        q["chosen"]=int(q is first)
        for name,cols in (("front",DIMS),("nw",DIMS[:2])):
            q[name]=int(q["feasible"] and not any(x["feasible"] and dominates(x,q,cols) for x in pool))
    return first
