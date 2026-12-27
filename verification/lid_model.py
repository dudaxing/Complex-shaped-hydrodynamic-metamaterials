"""Frozen information set, vertical controls and device-specific MF-DCO search losses."""
from functools import lru_cache
import numpy as np
from . import restore_basis as rb, restore_search as rs, restore_measure as me
from . import lid_mac as lm
from . import bridge_model as bm
from .stop_model import TOL,EPS
from .active_panel import region
from .fab_adjoint import describe

TRAIN=rb.TRAIN
NOM=tuple(i for i,(m,s) in enumerate(TRAIN) if s=="nominal")
SHORT=tuple(i for i,(m,s) in enumerate(TRAIN) if s=="short160")
VERTICAL=tuple((r,g) for r in lm.RISES for g in lm.GAPS)
# Discrete row ordering is identical for every device and generator.
GRIDS=lm.GRIDS
ARMS=("generic","flat","adaptive")
NAMES=("hard","pair","cap","price","gate","score","regret")
LEGACY=range(18)


def dimensions(s,rise,gap):
    h,g=lm.MAC.process(s)[2:4]
    h1,g1=h+rise-gap,g+gap
    if (h1<=0 or g1<0 or h1+g1!=h+g+rise):
        raise ValueError("Invalid lid assembly")
    return h1,g1


def feature(d,s,x,y,rise,gap):
    core,ext,goal=region(d)
    h,g=dimensions(s,rise,gap)
    return describe(x.reshape(-1,2,2),y,(h+g)/800.,g/800.,core.ravel(),ext.ravel(),goal,False)[0]


@lru_cache(None)
def reference(d):
    from .restore_forecast import rows,lookup
    table=lookup(rows("direct"))
    ctrl=lookup(rows("controls"))
    h=np.array([[float(table[d,"inc",m,s][k]) for k in ("L","F")] for m,s in TRAIN])
    caps=np.array([float(ctrl[d,"fab",m,"nominal"]["F"]) for m in (50,60)])
    np.testing.assert_allclose(h[:18].T,np.array(bm.constants(d,"train")[:2]),rtol=0.,atol=2.e-10)
    strength=max(h[[18,20],1]/caps)
    kind="flat" if strength<=.85 else "drift" if d.endswith("rot") else "gain"
    return h,caps,kind


def assess(d,z,rule=0,flat=False):
    """Return dimensionless inherited gates, velocity violations and ordering score."""
    h,caps,kind=reference(d)
    goal=region(d)[2]
    L,F,b=rs.prev.observed(d,z,goal)
    (N,W,S,X,A,K,dl,df),hard,_,score,_=bm.criterion(d,L[:18],F[:18],b)
    ref=bm.expand(h[:,0],L);func=bm.expand(h[:,1],L)
    speed=bm.expand(np.array([bm.scale(s) for _,s in TRAIN]),L)
    vel=np.maximum((L-ref)*speed,(bm.equiv(d,F)-bm.equiv(d,func))*speed)
    pair=vel.max(axis=0)
    high=F[[18,20]]
    cap=bm.expand(caps,high)
    capratio=(high/cap).max(axis=0)
    gate=np.maximum(np.maximum(hard,capratio),1.+(pair-EPS)/10.)
    cost=score+.12*(L[18:]/ref[18:]).mean(axis=0)
    # Uniform physical shortage for disjoint tolerances. No safety slack in final tests.
    fine=(bm.equiv(d,high)-bm.equiv(d,cap))*bm.scale("nominal")
    gap=np.maximum.reduce([10.*(hard-1.),pair-EPS,fine.max(axis=0)])
    if flat or kind=="flat":
        priority=score+.20*S+.12*X+.08*(N/h[[0,6],0].max())
        price=priority+15.*np.maximum(hard-.9999,0.)+2.*np.maximum(pair-.09,0.)
    elif kind=="drift":
        buffer=(.002,.004,.007)[rule]
        price=cost+40.*np.maximum(hard-.9997,0.)+8.*np.maximum(pair-.08,0.)
        price+=5.*np.maximum(fine.max(axis=0)+buffer*bm.scale("nominal")*np.pi/180,0.)
        price+=.14*S+.08*X
    else:
        # Penalize the worst physical shortage before the ratio. Vary the
        # balance with the historical absolute limits across the three starts.
        a=np.maximum(fine.max(axis=0),0.)
        excess=np.maximum(pair-.09,0.)
        inherited=10.*np.maximum(hard-.9997,0.)
        trade=(.85,1.,1.25)[rule]
        price=cost+3.*np.maximum.reduce([trade*a,excess,inherited])+.35*(a+excess+inherited)
    return hard,pair,capratio,price,gate,score,gap


def grade(d,z,rule=0,flat=False):
    q=assess(d,z,rule,flat)
    return q[4],q[3]


def rank(q):
    return max(0.,float(q["regret"])-10*TOL),float(q["price"]),float(q["gate"]),q["key"]


def optimal(d,features):
    # Choose the best height pair for each layout before allocating a MAC slot.
    z=np.moveaxis(features,0,1)
    stats=assess(d,z)
    return [dict(zip(NAMES,map(float,r),strict=True)) for r in zip(*stats,strict=True)]
