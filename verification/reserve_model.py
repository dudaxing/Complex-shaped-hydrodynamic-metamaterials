"""Frozen geometry, unspent pointwise allowance and historical calibration."""
from functools import lru_cache
import numpy as np
from . import bridge_model as old
from .bridge_model import (ORDER, MESHES, DATA, TOL, observed, polar, expand, SLOTS, load, read,
                           STATES, write_table, masks, function, process, LAYERS, TRAIN, EXTRA, MIX,
                           SHELL, EPS, DIMS, COSTS, criterion, report, scale, equiv, values, joint)
from .bridge_holdout import STATE as FULL
from .bridge_outside import STATE as OUT

ARMS = ("adaptive", "strict", "tangent")
STARTS = ("inc", "elite", "buffer")
ORIGIN = dict(comp_conc=("inc", "plain_refine", "zero_refine"),
              circ_cloak=("inc", "zero_refine", "plain_trial"),
              comp_cloak=("inc", "bridge_refine", "zero_trial"),
              circ_conc=("inc", "bridge_trial", "zero_refine"),
              circ_rot=("inc", "zero_refine", "bridge_refine"),
              comp_rot=("inc", "alt", "zero_trial"))
LEVELS = dict(train=TRAIN, direct=old.LEVELS["direct"],
              extended=old.LEVELS["direct"]+tuple((m, s) for m in MESHES for s in (FULL, OUT)),
              panel=old.LEVELS["panel"])
BUDGET = 10
RULES = (("risk", (1, 3, 6)), ("pair", (2, 4)), ("margin", (1, 3)))
LOCAL = (("risk", (1, 2, 4)), ("pair", (2, 4)), ("margin", (1, 2)))


def folder(base, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return base.with_name(base.name+"_"+arm)


def origin(d, tag):
    return ORIGIN[d][STARTS.index(tag)]


@lru_cache(None)
def frozen():
    pairs = {**old.frozen(), **load(DATA/"bridge_shortlist.npz")}
    return {(d, t): pairs[d, origin(d, t)] for d in ORDER for t in STARTS}


@lru_cache(None)
def prior():
    obs = {(r["device"], r["variant"], int(r["mesh"]), r["scenario"]): r
           for r in read(DATA/"bridge_matched.csv")}
    for q in read(DATA/"bridge_outside.csv"):
        x = obs[q["device"], q["variant"], int(q["mesh"]), q["scenario"]]
        if x["method"] != "prediction" or x["key"] != q["key"]:
            raise ValueError("Spatial history mismatch")
        x.update(q, method="MAC")
    return obs


def history(d, tag, stage="train"):
    return [prior()[d, origin(d, tag), m, s] for m, s in LEVELS[stage]]


@lru_cache(None)
def calibration(d):
    """Use only the previous release. Volumes are in equivalent micrometres/second."""
    obs = prior()
    records = [q for q in read(DATA/"bridge_proposals.csv") if q["device"] == d and q["method"] == "z"]
    discrepancy = np.zeros(2)
    for name in ("held", "outside_errors"):
        for q in read(DATA/f"bridge_{name}.csv"):
            if q["device"] == d and q["variant"] != "inc":
                j = ("L", "F").index(q["metric"])
                discrepancy[j] = max(discrepancy[j], float(q["delta"])-float(q["est_delta"]))
    train, post, caps = [], [], []
    for q in records:
        v = q["arm"]+"_"+q["tag"]
        peak = []
        for m, s in LEVELS["panel"]:
            x, ref = (obs[d, u, m, s] for u in (v, "inc"))
            if q["key"] != x["key"] or x["method"] != ref["method"]:
                raise ValueError("Historical layout")
            dl = float(x["L"])-float(ref["L"])
            df = equiv(d, float(x["F"]))-equiv(d, float(ref["F"]))
            peak.append(scale(s)*np.array([dl, df])+(discrepancy if x["method"] == "prediction" else 0.))
        envelope = np.max(peak, axis=0)
        caps.append(envelope)
        for dest, prefix in ((train, "pred_"), (post, "")):
            dest.append(envelope-np.array([float(q[prefix+k]) for k in ("DL", "DF")]))
    if len(records) != 6:
        raise ValueError("Calibration support")
    return discrepancy, np.array(train), np.array(post), np.array(caps)


def allowance(d, arm, measured=False):
    if arm == "common":
        return np.full(2, EPS)
    if arm == "strict":
        return np.zeros(2)
    if arm not in ("adaptive", "tangent"):
        raise ValueError(arm)
    r = calibration(d)[1+int(measured)]
    return EPS-np.maximum(0., r.max(axis=0))


def budgeted(d, arm, stats, measured=False):
    terms, hard, _, score, fab = stats
    dl, df = terms[-2:]
    l, f = allowance(d, arm, measured)
    gate = np.maximum(hard, 1+np.maximum(dl-l, df-f)/10)
    return terms, hard, gate, score, fab


def grade(d, arm, z, goal):
    return report(budgeted(d, arm, criterion(d, *observed(d, z, goal))))


def key_rank(r):
    return max(0., float(r["gate"])-1-TOL), float(r["score"])


def merit(d, arm, z, goal, rule):
    stats = criterion(d, *observed(d, z, goal))
    terms, hard, gate, score, _ = budgeted(d, arm, stats)
    N, W, S, X, A, K, DL, DF = terms
    pad = .001 if rule == "margin" else .00015
    penalty = 9*np.maximum(0., hard-1+pad)+8*np.maximum(0., gate-1+pad)
    if rule == "margin":
        guide = .7*N/old.constants(d, "train")[0][[0, 6]].max()
    else:
        guide = joint(d, z, goal, S, X)*(.28 if rule == "risk" else 1.)
    return score+penalty+guide
