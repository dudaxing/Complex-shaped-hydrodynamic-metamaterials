"""Six states from three MAC channels. Independent functional and nominal requirements."""
from functools import lru_cache
from pathlib import Path
import argparse
import numpy as np
from reproduction import geometry
from .fab_panel import DATA, read, control, MODEL_DATA
from .fab_generate import load
from .guard_model import TOL, observed, function, names as original_names, old_tag
from .joint_select import SOURCES, MESHES, PAIRED, direct_fields
from .tol_response import metrics, couple, SCENARIOS, write_table
from .neighbor_fields import target, masks, geometry_id, archived_workflow

PRIORITY = ("comp_rot", "comp_conc", "circ_cloak", "circ_rot", "comp_cloak", "circ_conc")
HISTORY = ("fab", "joint", "secondary", "robustness", "nominal", "margin", "update")
STARTS = ("guard", "near", "joint")
SLOTS = ("balanced", "nom", "peak")
SPECIAL = "plus5_short160"
STATES = ("nominal", "short160", PAIRED, "mix_minus_1640_0", "plus5", SPECIAL)
CASES = [(m, name) for m in MESHES for name in STATES]
SEED = DATA/"balance_history.csv"


def state(name):
    if name == SPECIAL:
        return "plus5", 1440, 160
    _, src, h, g, _ = SCENARIOS[name]
    s = PAIRED if src == "mix_minus_1640" else src
    if s not in SOURCES or SCENARIOS[s][1] != src or sum(SCENARIOS[s][2:4]) != h+g:
        raise ValueError("Wrong channel")
    return s, h, g


@lru_cache(None)
def anchor(dev, v):
    rows = [q for q in read(DATA/"guard_front.csv") if q["device"] == dev]
    best, = [q["tag"] for q in rows if int(q["chosen"])]
    if v == "guard":
        return best
    if v == "near":
        return min((q for q in rows if q["tag"] in HISTORY[3:] and q["tag"] != best),
                   key=lambda q: (max(float(q["max_ratio"])-1-TOL, 0), float(q["N"])))["tag"]
    return v


def source(root, dev, tag):
    if tag in HISTORY[:3]:
        return root.parent/"Joint1", old_tag(dev, tag)
    return (root.parent/"Guard1" if tag in HISTORY else root), tag


@lru_cache(None)
def historic():
    return load(DATA/"guard_shortlist.npz")


def field(root, dev, tag, pair, m, s):
    base, label = source(root, dev, tag)
    a = direct_fields(base, dev, label, pair, m, s)
    if tag in HISTORY[3:]:
        if str(a["field_sha256"]) != hashes()[dev, tag, m, s]:
            raise ValueError("Historical field mismatch")
    return a


@lru_cache(None)
def hashes():
    return {(q["device"], q["tag"], int(q["mesh"]), q["state"]): q["field_sha256"]
            for q in read(DATA/"guard_mac.csv") if q["role"] == "trials"}


def direct(root, dev, tag, pair, goal):
    core, _, outer = masks(geometry, dev)
    fields = {(m, s): field(root, dev, tag, pair, m, s)["fields"] for m in MESHES for s in SOURCES}
    bg = {(m, s): control(root.parent, m, s) for m in MESHES for s in SOURCES}
    rows = []
    for m, name in CASES:
        s, h, g = state(name)
        u, b = (couple(x, (h+g)/800, g/800) for x in (fields[m, s], bg[m, s]))
        r = metrics(u, b, 2*bg[m, "nominal"], core, outer, goal)
        rows.append(dict(device=dev, tag=tag, key=geometry_id(*pair), mesh=m, scenario=name, source=s,
                         **{k: r[k] for k in (*MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")},
                         F=function(dev, r["E"], r["angle_deg"], r["gain"]),
                         b=.5*np.hypot(r["Cxx"]-r["Cyy"], r["Cxy"]+r["Cyx"])))
    return rows


def seed(root):
    cap = archived_workflow(root)[2]
    old = {(q["device"], q["tag"], int(q["mesh"]), q["scenario"]): q
           for q in read(DATA/"guard_direct.csv")}
    rows = []
    for d in PRIORITY:
        for t in HISTORY:
            for r in direct(root, d, t, historic()[d, t], target(cap, d)):
                if r["scenario"] != SPECIAL:
                    q = old.pop((d, t, r["mesh"], r["scenario"]))
                    if q["key"] != r["key"] or any(abs(r[k]-float(q[k])) > 1.e-10
                                                  for k in (*MODEL_DATA, "b", "F")):
                        raise ValueError("Stale reference")
                rows.append(r)
    if old:
        raise ValueError("Unused observations")
    write_table(SEED, rows)


@lru_cache(None)
def history(dev, tag):
    return [q for q in read(SEED) if q["device"] == dev and q["tag"] == tag]


def values(dev, rows):
    if [(int(r["mesh"]), r["scenario"]) for r in rows] != CASES:
        raise ValueError("Invalid observation order")
    return tuple(np.array([float(q[k]) for q in rows]) if k != "b" or dev.endswith("rot") else None
                 for k in ("L", "F", "b"))


def components(L, F, b):
    n, p = [0, 6], [4, 10]
    peaks = lambda k: np.stack([F[i:i+k].max(axis=0) for i in n])
    parts = [L[n], F[n], peaks(5), L[p]]
    if b is not None:
        parts.append(b[n])
    parts.append(peaks(6))
    return np.concatenate(parts, axis=0)


def names(dev):
    return original_names(dev)+["F6_30", "F6_40"]


@lru_cache(None)
def limits(dev):
    caps = components(*values(dev, history(dev, "fab")))
    g, j = [values(dev, history(dev, anchor(dev, t)))[0] for t in ("guard", "joint")]
    ref = np.minimum(g, j)
    n = min(g[[0, 6]].max(), j[[0, 6]].max())
    if not min(ref.min(), caps.min()) > 1.e-12:
        raise ValueError("Invalid relative limit")
    return caps, n, g.max(), min(j.max(), g.max()), ref


def reduce_cases(dev, L, F, b):
    caps, n, w, ideal, ref = limits(dev)
    col = (slice(None),)+(None,)*(L.ndim-1)
    H = components(L, F, b)
    ratio = H/caps[col]
    N = L[[0, 6]].max(axis=0)
    W = L.max(axis=0)
    tail = (L/ref[col]).reshape((2, 6)+L.shape[1:])[:, 1:]
    R = tail.max(axis=(0, 1))
    # Augmented achievement scalarization. Reserve priority to hard limits.
    score = np.maximum(np.maximum(N/n, W/ideal), 1+.35*(R-1))+.12*(N/n+W/ideal+R)
    return N, W, R, H, ratio, score


def fit(dev, obs, rule="balance"):
    caps, n, w, ideal, ref = limits(dev)
    N, W, R, H, ratios, score = obs
    if rule == "peak":
        obj = W/ideal+.12*R+.12*N/n
    elif rule == "nominal":
        obj = N/n+.12*W/ideal+.08*R
    elif rule == "regret":
        obj = R+.25*W/ideal+.18*N/n
    else:
        obj = score
    v = np.maximum(ratios-1.+(.009 if rule == "margin" else .001), 0.)
    return (obj+7*v.max(axis=0)+2*v.sum(axis=0)+
            4*np.maximum(0., N/n-.999)+np.maximum(0., W/w-1.))


def assess(dev, obs):
    caps, n, w, ideal, ref = limits(dev)
    N, W, R, H, ratios, score = obs
    i = np.argmax(ratios)
    if not np.isfinite([N, W, R, score, *ratios]).all():
        raise ArithmeticError("Invalid observations")
    success = int(ratios[i] <= 1.+TOL)
    eligible = int(success and N/n <= 1.+TOL)
    return dict(N=float(N), W=float(W), R=float(R), score=float(score), max_ratio=float(ratios[i]),
                binding=names(dev)[i], functional=success, feasible=eligible,
                protected=int(eligible and W/w <= 1.+TOL),
                **dict(zip(names(dev), map(float, H), strict=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    seed(p.parse_args().root.resolve())
