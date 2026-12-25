"""Frozen upstream anchors, empirical transfer risk and common MF-DCO menus."""
from functools import lru_cache
import numpy as np
from .reserve_model import (ORDER, MESHES, BUDGET, DATA, TRAIN, LEVELS, EPS, TOL, DIMS, read,
                            write_table, load, scale, equiv, values, criterion, report, joint,
                            observed, old, masks, function, process)
from .reserve_analysis import records as prior, frozen as previous
from .reserve_fields import field as known_field, location, CHECKS, CHANNELS, spatial, geometry_id

BASE = "abe236caf1ffbdaff4ef81e500fa1902df0dfec9"
STARTS = ("inc","best","hedge")
NEW = ("seek","lead","guard","refine")
ALL = STARTS+NEW
ORIGIN = dict(comp_conc=("adaptive_trial","strict_refine"),
              circ_cloak=("adaptive_refine","strict_refine"),
              comp_cloak=("adaptive_refine","tangent_refine"),
              circ_conc=("tangent_refine","adaptive_refine"),
              circ_rot=("adaptive_refine","strict_refine"),
              comp_rot=("adaptive_refine","tangent_refine"))
RULES = (("risk",(1,3,6)),("pair",(2,4)),("margin",(1,3)))
LOCAL = (("risk",(1,2,4)),("pair",(2,4)),("margin",(1,2)))


def rows(label, dest=DATA):
    return read(dest/f"active_{label}.csv")


def origin(d,v):
    return ("inc",*ORIGIN[d])[STARTS.index(v)]


@lru_cache(None)
def frozen():
    archive = {**previous(),**load(DATA/"reserve_shortlist.npz")}
    return {(d,v):archive[d,origin(d,v)] for d in ORDER for v in STARTS}


@lru_cache(None)
def history(d, v):
    points = {(int(r["mesh"]),r["scenario"]):r for r in prior("checked")
              if r["device"] == d and r["variant"] == origin(d,v)}
    return [points[k] for k in TRAIN]


@lru_cache(None)
def hashes():
    return {(r["device"],r["arm"]+"_"+r["tag"],int(r["mesh"]),r["state"]):r["field_sha256"]
            for r in prior("mac")}


def field(base,d,v,pair,m,s):
    if v == "inc":
        return known_field(base,d,v,pair,m,s)
    if v in STARTS:
        arm,tag = origin(d,v).split("_")
        x = known_field(base.parent/("Reserve1_"+arm),d,tag,pair,m,s)
        if spatial._hash(x) != hashes()[d,origin(d,v),m,s]:
            raise ValueError("Pinned center changed")
        return x
    if v not in NEW:
        raise ValueError(v)
    role = "checks" if s in CHECKS else "trials"
    with np.load(location(base/role,m,s,(d,v))) as f:
        if geometry_id(*pair)!=f["key"] or spatial._hash(f["fields"])!=f["field_sha256"]:
            raise ValueError("Stale direct observation")
        return f["fields"]


@lru_cache(None)
def shocks(d):
    # Same historical geometry supplies the paired shocks to the two constraints.
    gaps = {}
    for r in prior("transfer"):
        if r["device"] == d:
            gaps.setdefault(r["key"],{})[r["metric"]] = float(r["extended"])-float(r["pred"])
    return np.array([[q["DL"],q["DF"]] for q in gaps.values()])


def tail(d, dl, df):
    # Conditional mean of the two largest historical joint excesses.
    s = shocks(d)
    e = np.maximum(np.asarray(dl)[...,None]+s[:,0],np.asarray(df)[...,None]+s[:,1])-EPS
    return np.maximum(np.sort(e,axis=-1)[...,-2:],0.).mean(axis=-1)


def grade(d, z, goal):
    r = report(criterion(d,*observed(d,z,goal)))
    risk = float(tail(d,r["DL"],r["DF"]))
    return dict(r, risk=risk, price=r["score"]+.8*risk+9*max(0.,r["hard"]-1.))


def merit(d, z, goal, rule):
    terms, hard, _, score, _ = criterion(d,*observed(d,z,goal))
    N,W,S,X,A,K,dl,df = terms
    risk = tail(d,dl,df)
    if rule == "margin":
        guide = .7*N/old.constants(d,"train")[0][[0,6]].max()
    else:
        guide = joint(d,z,goal,S,X)*(.28 if rule=="risk" else 1.)
    return score+9*np.maximum(hard-1.+.00015,0.)+.8*risk+guide


def order(r):
    return (int(not r["feasible"]),r["price"],r["score"],r["key"])
