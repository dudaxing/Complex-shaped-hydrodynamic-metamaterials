"""Matched ablations for independent short-pillar limits and the crossed process."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from .balance_model import (anchor, field, DATA, read, load, limits, names, values,
                            observed, TOL, MESHES, CASES, PRIORITY as DEVICES)

ORDER = ("circ_cloak", "comp_conc", "comp_rot", "circ_rot", "comp_cloak", "circ_conc")
ARMS = ("full", "free", "five")
STARTS = ("local", "guard", "joint")
SLOTS = ("trial", "refine")
OLD = ("fab", "joint", "secondary", "robustness", "nominal", "margin", "update",
       "balanced", "nom", "peak", "local")
DIMS = ("N", "W", "R", "S", "X")
RULES = (("risk", (2, 6, 16, 36)), ("repair", (3, 10, 26)), ("margin", (4, 12)))
LOCAL = (("risk", (1, 3, 7, 14)), ("repair", (2, 6, 12)), ("margin", (3, 8)))
BUDGET = sum(len(radii) for _, radii in RULES)+1


def folder(base, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return base.with_name(base.name+"_"+arm)


@lru_cache(None)
def frozen():
    return load(DATA/"balance_shortlist.npz")


@lru_cache(None)
def history(d, tag):
    return [q for q in read(DATA/"balance_direct.csv") if q["device"] == d and q["tag"] == tag]


def source(root, d, tag, pair, mesh, state):
    base = root.parent/"Balance1" if tag in OLD else root
    a = field(base, d, tag, pair, mesh, state)
    if tag in OLD[7:]:
        if str(a["field_sha256"]) != hashes()[d, tag, mesh, state]:
            raise ValueError("Balance MAC channel signature")
    return a


@lru_cache(None)
def hashes():
    return {(r["device"], r["tag"], int(r["mesh"]), r["state"]): r["field_sha256"]
            for r in read(DATA/"balance_mac.csv") if r["role"] == "trials"}


@lru_cache(None)
def constants(d, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    caps, n, _, _, _ = limits(d)
    base, function, _ = values(d, history(d, "local"))
    guard = values(d, history(d, anchor(d, "guard")))[0]
    short = function[[1, 7]]
    active = np.array([i for i in range(12) if i % 6 != 5 or arm != "five"])
    tail = active[active % 6 != 0]
    w = min(guard[active].max(), base[active].max())
    if min(short.min(), base.min(), caps.min()) <= 1.e-12:
        raise ValueError("Invalid relative denominator")
    return caps, n, base, short, active, tail, w


def reduce(d, arm, loss, functional, b):
    """First axis is the ordered 12 states. Remaining axes are arbitrary proposal batches."""
    caps, n, base, short, active, tail, w = constants(d, arm)
    axes = (slice(None),)+(None,)*(loss.ndim-1)
    if loss.shape != functional.shape or loss.shape[0] != 12:
        raise ValueError("Channel dimensions")
    nominal = [0, 6]
    v = [loss[nominal], functional[nominal],
         np.stack([functional[i:i+5].max(axis=0) for i in nominal]), loss[[4, 10]]]
    if d.endswith("rot"):
        v.append(b[nominal])
    if arm != "five":
        v.append(np.stack([functional[i:i+6].max(axis=0) for i in nominal]))
    H = np.concatenate(v, axis=0)
    fac = H/caps[:len(H)][axes]
    N = loss[nominal].max(axis=0)
    W = loss[active].max(axis=0)
    R = (loss[tail]/base[tail][axes]).max(axis=0)
    # Ablations do not read their withheld response into any decision quantity.
    S = (functional[[1, 7]]/short[axes]).max(axis=0) if arm != "free" else np.ones_like(N)
    X = (loss[[5, 11]]/base[[5, 11]][axes]).max(axis=0) if arm != "five" else np.ones_like(N)
    return N, W, R, S, X, fac


def score(d, arm, measures, rule="risk", final=False):
    N, W, R, S, X, fac = measures
    _, n, base, _, active, _, w = constants(d, arm)
    a, b = N/base[[0, 6]].max(), W/w
    # The maximum and sum are both evaluated on the retained coordinates only.
    peak = np.maximum(np.maximum(a, b), .65+.35*R)
    val = .18*a+.40*b+.16*R
    if arm != "free":
        peak = np.maximum(peak, .30+.70*S)
        val = val+.36*S
    if arm != "five":
        peak = np.maximum(peak, .5+.5*X)
        val = val+.16*X
    if final:
        return peak+val
    if rule == "repair":
        if arm != "free":
            val = val+(1.65 if d.endswith("conc") else .30)*S
        if arm != "five":
            val = val+(.80 if d.endswith("cloak") else .25)*X
        val = val+.25*b
    if rule == "margin":
        val = val+.65*a
    pad = .006 if rule == "margin" else .0008
    v = np.maximum(fac-1+pad, 0.)
    penalty = 8*v.max(axis=0)+2*v.sum(axis=0)+5*np.maximum(N/n-1+pad, 0.)
    if arm != "free":
        penalty = penalty+4*np.maximum(S-1+pad, 0.)
    return peak+val+penalty+1.5*np.maximum(b-1, 0.)


def report(d, arm, measures):
    N, W, R, S, X, fac = measures
    _, n, base, _, active, _, w = constants(d, arm)
    rho = float(fac.max())
    gate = max(rho, N/n, S if arm != "free" else 0.)
    if not np.isfinite([rho, gate, N, W, R, S, X]).all():
        raise ValueError("Non-finite risk")
    return dict(zip(DIMS, map(float, measures[:5]), strict=True),
                rho=rho, binding=names(d)[int(fac.argmax())], gate=float(gate),
                functional=int(rho <= 1+TOL), feasible=int(gate <= 1+TOL),
                protected=int(max(gate, N/base[[0, 6]].max(), W/base[active].max()) <= 1+TOL),
                score=float(score(d, arm, measures, final=True)),
                merit=float(score(d, arm, measures)))


def grade(d, arm, z, goal):
    return report(d, arm, reduce(d, arm, *observed(d, z, goal)))


def key_rank(r):
    return (max(0., float(r["gate"])-1-TOL), -int(r["protected"]),
            float(r["merit"]), float(r["score"]))
