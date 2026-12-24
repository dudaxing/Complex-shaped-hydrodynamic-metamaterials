"""Pointwise minimax and device-specific R6 search objectives on the frozen Floor reference."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import floor_model as old
from .floor_model import DATA, MESHES, CASES, read, load, values, observed, TOL
from .fab_mac import pending, location

ORDER = ("comp_conc", "circ_cloak", "comp_cloak", "circ_conc", "circ_rot", "comp_rot")
ARMS = ("coop", "fixed", "peak")
STARTS = OLD = old.ARMS
SLOTS = ("trial", "refine")
DIMS = ("N", "W", "S", "X", "P", "A", "Q")
RULES = (("risk", (2, 5, 12, 24)), ("couple", (2, 6, 14)), ("margin", (3, 9)))
LOCAL = (("risk", (1, 3, 6, 12)), ("couple", (2, 4, 8)), ("margin", (2, 5)))
BUDGET = 10
SEEDS = (682, 716, 783, 835, 863, 1636, 1664, 1783, 1817)
STRIP = np.array([min(max(abs(i//50-j//50), abs(i%50-j%50)) for j in SEEDS) for i in range(2500)]+[0])


def folder(base, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return base.with_name(base.name+"_"+arm)


@lru_cache(None)
def frozen():
    return load(DATA/"floor_winners.npz")


@lru_cache(None)
def prior():
    picks = {(q["device"], q["arm"]): q for q in read(DATA/"floor_front.csv") if int(q["chosen"])}
    result = {key: [] for key in picks}
    for q in read(DATA/"floor_direct.csv"):
        key = q["device"], q["arm"]
        if q["tag"] == picks[key]["tag"]:
            if q["key"] != picks[key]["key"]:
                raise ValueError("Stale Floor point")
            result[key].append(dict(q, tag=key[1]))
    if len(result) != 18 or any(len(v) != 12 for v in result.values()):
        raise ValueError("Missing starting layout")
    return result


def history(d, tag):
    return prior()[d, tag]


def source(root, d, tag, pair, m, state):
    if tag not in OLD:
        return old.source(root, d, tag, pair, m, state)
    base = root.parent/("Floor1_"+tag)/("trials" if state == "nominal" else "checks")
    key = d, "robust"
    if pending(base, {key: pair}, (m,), (state,)):
        raise FileNotFoundError((d, tag, m, state))
    with np.load(location(base, m, state, key)) as f:
        return dict(f)


@lru_cache(None)
def constants(d):
    base, func, _ = values(d, history(d, "full"))
    fab, n, _, short, *_ = old.constants(d, "full")
    joint = old.history(d, "joint")
    target = np.array([float(joint[j]["gain"]) for j in (1, 7)])
    if min(base.min(), func.min()) <= 1.e-12:
        raise ValueError("Vanishing denominator")
    return base, func, fab, n, short, target


def expand(x, a):
    return x[(slice(None),)+(None,)*(a.ndim-1)]


def risks(d, L, F, b):
    base, func, _, n, short, _ = constants(d)
    ratios = L/expand(base, L)
    point = F/expand(func, F)
    peak = np.stack((F[:6].max(axis=0), F[6:].max(axis=0)))/expand(func.reshape(2, 6).max(axis=1), F)
    N = L[[0, 6]].max(axis=0)
    W = L.max(axis=0)
    S = point[[1, 7]].max(axis=0)
    X = ratios[[5, 11]].max(axis=0)
    P = ratios.max(axis=0)
    A = ratios.mean(axis=0)
    Q = peak.max(axis=0)
    rho = old.reduce(d, "full", L, F, b)[-1].max(axis=0)
    gate = np.maximum.reduce((rho, N/n, S, Q, (F[[1, 7]]/expand(short, F)).max(axis=0)))
    return (N, W, S, X, P, A, Q), gate, point.max(axis=0), rho


def objective(d, terms, drop=False):
    base = constants(d)[0]
    N, W, S, X, P, A, Q = terms
    n, w = N/base[[0, 6]].max(), W/base.max()
    peak = np.maximum.reduce((n, w, S, X, Q))
    total = .24*n+.40*w+.38*S+.15*X+.23*Q
    if drop:
        return peak+total
    return np.maximum(peak, P)+total+.20*P+.24*A


def report(d, arm, stats):
    terms, threshold, Z, rho = stats
    P = terms[4]
    limit = threshold if arm == "peak" else max(threshold, P)
    score = objective(d, terms, arm == "peak")
    return dict(zip(DIMS, map(float, terms), strict=True), rho=float(rho), hard=float(threshold),
                Z=float(Z), gate=float(limit), score=float(score),
                feasible=int(limit <= 1+TOL), strict=int(max(threshold, P, Z) <= 1+TOL))


def polar(z, goal):
    x, y, w, i, j, k, l = np.moveaxis(z, -1, 0)
    p, q, r, s = i+goal[0, 0], j+goal[0, 1], k+goal[1, 0], l+goal[1, 1]
    E = np.sqrt(np.maximum(.5*(x+w+np.hypot(x-w, 2*y)), 0.))
    b = .5*np.hypot(p-s, q+r)
    theta = np.arctan2(r-q, p+s)
    gain = np.sqrt(np.maximum(0., p*s-q*r))
    return E, b, theta, gain


def guidance(d, z, goal, L, F, S, X):
    base, func, _, _, _, target = constants(d)
    E, b, theta, gain = polar(z, goal)
    scale = expand(base, L)
    if d.endswith("conc"):
        plus = [4, 10]
        short = [1, 7]
        g = goal[0, 0]
        # The circular device has no superior historical Joint endpoint.
        aim = expand(target, L) if d == "comp_conc" else g
        shift = np.maximum(aim-gain[short], 0.)
        a = np.hypot(gain[plus]+shift, b[plus])
        J = np.hypot(a-g*np.cos(theta[plus]), g*np.sin(theta[plus]))+b[plus]
        price = (np.hypot(E[plus], J)/scale[plus]).max(axis=0)
        return 1.8*S+1.25*price+.4*((E[plus]+b[plus])/scale[plus]).mean(axis=0)
    if d == "circ_cloak":
        n = old.constants(d, "full")[1]
        w = old.constants(d, "full")[-1]
        return 1.65*np.maximum(L[6]/n, L[5]/w)+.5*X+.35*(F/expand(func, F)).max(axis=0)
    if d.endswith("cloak"):
        return 1.5*(F/expand(func, F)).max(axis=0)+.75*X
    return .8*S+.6*(b/scale).max(axis=0)+.55*(E/scale).max(axis=0)


def merit(d, arm, z, goal, rule, values=None):
    L, F, b = observed(d, z, goal) if values is None else values
    terms, gate, Z, _ = risks(d, L, F, b)
    N, W, S, X, P, A, Q = terms
    cost = objective(d, terms, arm == "peak")
    pad = .002 if rule == "margin" else .00015
    cost = cost + 9*np.maximum(0., gate-1+pad)
    if arm != "peak":
        cost = cost + 8*np.maximum(0., P-1+pad)
    if rule == "margin":
        cost = cost + .5*N/constants(d)[0][[0, 6]].max()
    if rule == "risk" and arm != "fixed":
        cost = cost + .30*guidance(d, z, goal, L, F, S, X)
    if rule == "couple":
        cost = cost + (.75*S+.55*X if arm == "fixed" else guidance(d, z, goal, L, F, S, X))
    return cost


def grade(d, arm, z, goal):
    return report(d, arm, risks(d, *observed(d, z, goal)))


def key_rank(r):
    return max(0., float(r["gate"])-1-TOL), float(r["score"])
