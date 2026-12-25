"""Frozen upstream anchors, empirical transfer risk and common MF-DCO menus."""
from functools import lru_cache
import numpy as np
from .reserve_model import (ORDER, MESHES, BUDGET, DATA, TRAIN, LEVELS, EPS, TOL, DIMS, read,
                            write_table, load, scale, equiv, values, criterion, report, joint,
                            observed, old, masks, function, process)
from . import active_model as up
from .active_panel import planar
from .reserve_fields import CHECKS, CHANNELS, geometry_id

BASE = "ac811e71f102f27f63c0762928fbf252bf128923"
STARTS, NEW, ALL = up.STARTS, up.NEW, up.ALL
# Third start includes the two excluded near-winners as adverse design centers.
ORIGIN = dict(comp_conc=("lead","refine"), circ_cloak=("refine","guard"),
              comp_cloak=("refine","lead"), circ_conc=("refine","lead"),
              circ_rot=("refine","lead"), comp_rot=("best","lead"))
RULES = (("risk",(1,2,5)),("pair",(2,4)),("margin",(1,4)))
LOCAL = (("risk",(1,2,3)),("pair",(2,4)),("margin",(1,2)))


def rows(label,dest=DATA):
    return read(dest/f"stop_{label}.csv")


def origin(d,v):
    return ("inc",*ORIGIN[d])[STARTS.index(v)]


@lru_cache(None)
def frozen():
    archive={**up.frozen(),**load(DATA/"active_shortlist.npz")}
    return {(d,v):archive[d,origin(d,v)] for d in ORDER for v in STARTS}


@lru_cache(None)
def history(d,v):
    points={(int(r["mesh"]),r["scenario"]):r for r in up.rows("training")
            if r["device"]==d and r["tag"]==origin(d,v)}
    return [points[k] for k in TRAIN]


def field(base,d,v,pair,m,s):
    if v in STARTS:
        return planar(base.parent/"Active1",d,origin(d,v),pair,m,s)
    return up.field(base,d,v,pair,m,s)


@lru_cache(None)
def shocks(d):
    train={r["key"]:r for r in up.rows("train_front") if r["device"]==d}
    return np.array([[float(q[k])-float(train[q["key"]][k]) for k in ("DL","DF")]
                     for q in up.rows("profiles") if q["device"]==d and q["stage"]=="common"
                     and q["variant"]!="inc"])


def tail(d,dl,df):
    s=shocks(d)
    e=np.maximum(np.asarray(dl)[...,None]+s[:,0],np.asarray(df)[...,None]+s[:,1])-EPS+.01
    worst=np.maximum(np.sort(e,axis=-1)[...,-2:],0.)
    return .75*worst[...,1]+.25*worst[...,0]


def grade(d, z, goal):
    r = report(criterion(d,*observed(d,z,goal)))
    risk = float(tail(d,r["DL"],r["DF"]))
    return dict(r, risk=risk, price=r["score"]+1.2*risk+9*max(0.,r["hard"]-1.))


def merit(d, z, goal, rule):
    terms, hard, _, score, _ = criterion(d,*observed(d,z,goal))
    N,W,S,X,A,K,dl,df = terms
    risk = tail(d,dl,df)
    if rule == "margin":
        guide = .7*N/old.constants(d,"train")[0][[0,6]].max()
    else:
        guide = joint(d,z,goal,S,X)*(.28 if rule=="risk" else 1.)
    return score+9*np.maximum(hard-1.+.00015,0.)+1.2*risk+guide


def order(r):
    return (int(not r["feasible"]),r["price"],r["score"],r["key"])
