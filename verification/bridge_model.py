"""Physical allowance, joint channel pricing and matched decision rules."""
from functools import lru_cache
import numpy as np
from . import coop_model as prev
from .coop_model import ORDER, MESHES, DATA, TOL, observed, polar, expand, SLOTS, load, read
from .balance_model import STATES, write_table, masks, function
from .floor_panel import process
from .tol_response import Q
from .coop_challenge import LAYERS
from .bridge_library import MIX, SHELL

ARMS = ("bridge", "plain", "zero")
STARTS = ("inc", "alt", "repair")
ORIGIN = dict(comp_conc=("full", "free", "fixed_refine"),
              circ_cloak=("fixed_refine", "full", "coop_refine"),
              comp_cloak=("coop_refine", "full", "peak_refine"),
              circ_conc=("full", "fixed_refine", "coop_refine"),
              circ_rot=("fixed_refine", "coop_refine", "peak_refine"),
              comp_rot=("full", "coop_refine", "peak_trial"))
# Preserve the old order of the first twelve points for the Fab and Balance tests.
EXTRA = (MIX, "mix_plus_1560_80", SHELL)
TRAIN = tuple((m, s) for states in (STATES, EXTRA) for m in MESHES for s in states)
LEVELS = {"train": TRAIN}
for _name, _sub in (("direct", "plus17"), ("panel", "panel")):
    LEVELS[_name] = (*TRAIN, *((m, s) for m in MESHES for s in LAYERS[_sub] if (m, s) not in TRAIN))
EPS = .10  # allowance in equivalent micrometres per second
DIMS = ("N", "W", "S", "X", "A", "K", "DL", "DF")
RULES = (("risk", (1, 4, 9)), ("pair", (2, 4, 8)), ("margin", (2, 6)))
LOCAL = (("risk", (1, 3, 6)), ("pair", (2, 4, 6)), ("margin", (1, 4)))
BUDGET = 9
COSTS = (0., .025, .05, .1, .2, .5, 1.)


def folder(base, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return base.with_name(base.name+"_"+arm)


def origin(d, tag):
    return ORIGIN[d][STARTS.index(tag)]


@lru_cache(None)
def frozen():
    old = {**prev.frozen(), **load(DATA/"coop_shortlist.npz")}
    return {(d, t): old[d, origin(d, t)] for d in ORDER for t in STARTS}


@lru_cache(None)
def prior():
    obs = {}
    for r in read(DATA/"coop_matched.csv"):
        d, v = r["device"], r["variant"]
        obs[d, v, int(r["mesh"]), r["scenario"]] = r
    # The four C components are needed for the complex-coordinate diagnostic.
    for name in ("direct", "plus", "shell"):
        for r in read(DATA/f"coop_{name}.csv"):
            if name == "direct":
                v = r["tag"] if r["tag"] in prev.STARTS else r["arm"]+"_"+r["tag"]
            else:
                v = r["variant"]
            target = obs[r["device"], v, int(r["mesh"]), r["scenario"]]
            if target["key"] != r["key"] or abs(float(target["L"])-float(r["L"])) > 1.e-10:
                raise ValueError("Mismatched previous controls")
            target.update({k: r[k] for k in ("Cxx", "Cxy", "Cyx", "Cyy")})
            target["b"] = .5*np.hypot(float(r["Cxx"])-float(r["Cyy"]), float(r["Cxy"])+float(r["Cyx"]))
    return obs


def history(d, tag, stage="train"):
    return [prior()[d, origin(d, tag), m, s] for m, s in LEVELS[stage]]


def values(d, rows):
    return tuple(np.array([float(q[k]) for q in rows[:12 if k == "b" else len(rows)]])
                 if k != "b" or d.endswith("rot") else None for k in ("L", "F", "b"))


def scale(s):
    h, g = process(s)[2:4]
    return Q*1.e12/(.04*(h+g))


def equiv(d, f):
    return 2*np.sin(np.deg2rad(f)/2) if d.endswith("rot") else f


@lru_cache(None)
def constants(d, stage):
    rows = history(d, "inc", stage)
    l, f, _ = values(d, rows)
    speeds = np.array([scale(s) for m, s in LEVELS[stage]])
    if not min(l.min(), f.min()) > 0:
        raise ArithmeticError("Degenerate reference")
    return l, f, speeds


def criterion(d, L, F, b, stage="train", eps=EPS, inherited=0., reference=None):
    ref, func, speeds = constants(d, stage) if reference is None else reference
    if len(L) != len(ref) or L.shape != F.shape:
        raise ValueError("Paired design dimensions")
    _, _, _, n, short, _ = prev.constants(d)
    fab = prev.old.reduce(d, "full", L[:12], F[:12], None if b is None else b[:12])[-1].max(axis=0)
    nom, gap, both = [0, 6], [1, 7], [5, 11]
    N, W = L[nom].max(axis=0), L.max(axis=0)
    S = (F[gap]/expand(func[gap], F)).max(axis=0)
    X = (L[both]/expand(ref[both], L)).max(axis=0)
    A = (L/expand(ref, L)).mean(axis=0)
    K = F.max(axis=0)/func.max()
    dl = (L-expand(ref, L))*expand(speeds, L)
    df = (equiv(d, F)-expand(equiv(d, func), F))*expand(speeds, F)
    DL, DF = dl.max(axis=0), df.max(axis=0)
    u, w = N/ref[nom].max(), W/ref.max()
    short_cap = (F[gap]/expand(short, F)).max(axis=0)
    hard = np.maximum(inherited, np.maximum.reduce([u, w, K, N/n, short_cap, fab]))
    # Physical inequalities checked separately. The scale below only nondimensionalizes violation.
    gate = np.maximum(hard, 1+(np.maximum(DL, DF)-eps)/10.)
    score = (np.maximum.reduce([u, w, S, X, K])+.30*u+.45*w+.50*S+.19*X+.24*A+.25*K
             +.012*DL+.012*DF)
    return (N, W, S, X, A, K, DL, DF), hard, gate, score, fab


def report(stats):
    terms, hard, gate, score, fab = stats
    if not np.isfinite([*terms, hard, gate, score, fab]).all():
        raise ValueError("Nonfinite objective")
    return dict(dict(zip(DIMS, map(float, terms), strict=True)), hard=float(hard), gate=float(gate),
                score=float(score), fab=float(fab), feasible=int(gate <= 1+TOL),
                zero=int(hard <= 1+TOL and max(terms[-2:]) <= 10*TOL))


def grade(d, arm, z, goal):
    return report(criterion(d, *observed(d, z, goal), eps=0. if arm == "zero" else EPS))


def key_rank(r):
    return max(0., float(r["gate"])-1-TOL), float(r["score"])


GROWTH = [4, 10, 12, 15, 13, 16, 14, 17]


def joint(d, z, goal, S, X):
    """Use exact complex moduli, including the quadratic response to turning."""
    e, b, theta, k = polar(z, goal)
    l0, _, _ = constants(d, "train")
    l = expand(l0, e)
    idx = GROWTH
    # Lateral displacement in the antilinear complex plane, including unmatched dispersion.
    a, h, j, c = np.moveaxis(z[..., 3:], -1, 0)
    v = .5*((a-c)+1j*(h+j))
    ref = reference_v(d)
    dv = v-expand(ref, v)
    r = (2*(expand(ref.conjugate(), v)*dv).real+abs(dv)**2)/(l*l)
    debt = np.maximum(0., r[idx]).max(axis=0)
    # price of recovering the missing gain on every growth branch
    if d.endswith("conc"):
        aim = expand(prev.constants(d)[-1], k) if d == "comp_conc" else goal[0, 0]
        shift = np.maximum(0., aim-k[[1, 7]])
        g = goal[0, 0]
        w = k[idx]+np.concatenate([shift]*4)
        a = np.hypot(w, b[idx])
        J = np.hypot(a-g*np.cos(theta[idx]), g*np.sin(theta[idx]))+b[idx]
        T = np.hypot(e[idx], J)/l[idx]
        return 1.55*S+1.45*T.max(axis=0)+.50*T.mean(axis=0)+1.4*debt
    if d.endswith("cloak"):
        return 1.20*X+.75*(e/l).max(axis=0)+.35*(b[idx]/l[idx]).max(axis=0)+1.4*debt
    return .9*S+.45*(e/l).max(axis=0)+.50*(b/l).max(axis=0)+.75*debt


@lru_cache(None)
def reference_v(d):
    return np.array([.5*complex(float(r["Cxx"])-float(r["Cyy"]), float(r["Cxy"])+float(r["Cyx"]))
                     for r in history(d, "inc")])


def merit(d, arm, z, goal, rule):
    L, F, b = observed(d, z, goal)
    eps = 0. if arm == "zero" else EPS
    terms, hard, gate, score, _ = criterion(d, L, F, b, eps=eps)
    N, W, S, X, A, K, DL, DF = terms
    pad = .001 if rule == "margin" else .00015
    penalty = 9*np.maximum(0., hard-1+pad)+8*np.maximum(0., gate-1+pad)
    if rule == "margin":
        guide = .7*N/constants(d, "train")[0][[0, 6]].max()
    elif arm == "plain":
        guide = .70*S+.55*X if rule == "pair" else 0.
    else:
        guide = joint(d, z, goal, S, X)*(.28 if rule == "risk" else 1.)
    return score+penalty+guide
