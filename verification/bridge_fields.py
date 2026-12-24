"""Matched MAC sources and extended R6 libraries, in a fixed channel order."""
from functools import lru_cache
import numpy as np
from reproduction import geometry
from . import coop_shell as spatial
from .bridge_model import (origin, prev, STARTS, SLOTS, MESHES, TRAIN, EXTRA, MIX, SHELL, DATA,
                           history, read, masks, function)
from .bridge_library import system, signature
from .fab_mac import pending, location, validate
from .fab_panel import control, uniform, BG, MODEL_DATA
from .balance_model import metrics, couple
from .neighbor_fields import geometry_id
from .joint_select import PAIRED, EXTRA as CHECKS

CHANNELS = ("nominal", PAIRED, "plus5", MIX, SHELL)
SYSTEMS = [(m, s) for states in (CHANNELS[:3], CHANNELS[3:]) for m in MESHES for s in states]
GROUPS = dict(zip(CHANNELS, (("nominal", "short160"), (PAIRED, "mix_minus_1640_0"),
                            ("plus5", "plus5_short160"), EXTRA[:2], (SHELL,)), strict=True))
assert tuple((m, t) for m, s in SYSTEMS for t in GROUPS[s]) == TRAIN
LIB = dict(zip(CHANNELS, ("nominal", "mix_minus_1640", "plus5", "mix_plus_1640", "plus2"), strict=True))


def refs(bg, s):
    return {CHANNELS[0]: [(2., 0., bg), (2., .2, bg)], PAIRED: [(2.05, .1, bg), (2.05, 0., bg)],
            "plus5": [(2., 0., bg), (2., .2, bg)], MIX: [(2.05, 0., bg), (2.05, .1, bg)],
            SHELL: [(2., 0., bg)]}[s]


def library(base, dev, m, s, sig, key, nom=None):
    lib = system(base, dev, m, LIB[s], sig, key)
    if s == SHELL:
        # Entry zero is uniform. It also occurs inside some shells, so duplicate
        # the unmodified tile for immutable cells outside the shell only.
        if nom is None:
            nom = system(base, dev, m, "nominal", sig, key)
        lib = tuple(np.concatenate([a, b[:1]]) for a, b in zip(lib, nom, strict=True))
    return lib


def ids_for(ids, s, shell, count):
    if s != SHELL:
        return ids
    if np.any(ids[~shell] != 0):
        raise ValueError("Unexpected nonshell geometry")
    return np.where(shell, ids, count)


def shell_meta(d, tag, pair, m):
    return dict(device=d, tag=tag, key=geometry_id(*pair), mesh=m, state=SHELL, identity=spatial.identity(),
                map_sha256=spatial.map_digest(spatial.shift_for(d)), height_um=1600, gap_um=0, drag=3.,
                samples=spatial.SAMPLES)


def jobs(directory, pairs, states):
    todo = pending(directory, pairs, MESHES, tuple(s for s in states if s != SHELL))
    if SHELL in states:
        for (d, t), pair in pairs.items():
            for m in MESHES:
                p = location(directory, m, SHELL, (d, t))
                meta = shell_meta(d, t, pair, m)
                if p.exists():
                    with np.load(p) as f:
                        validate(f, meta)
                else:
                    todo.append((p, pair, meta))
    return todo


@lru_cache(None)
def old_sha():
    raw = {}
    for name in ("plus_mac", "shell_mac"):
        for q in read(DATA/f"coop_{name}.csv"):
            raw[q["device"], q["variant"], int(q["mesh"]), q["state"]] = q["field_sha256"]
    for q in read(DATA/"coop_mac.csv"):
        raw[q["device"], q["arm"]+"_"+q["tag"], int(q["mesh"]), q["state"]] = q["field_sha256"]
    return raw


def prior_field(parent, d, v, m, s, key):
    dirname = "Coop1_shell" if s == SHELL else "Coop1_plus" if s == MIX else "Coop1_"+v.split("_")[0]+"/trials"
    tag = v if s in (MIX, SHELL) else v.split("_")[1]
    with np.load(location(parent/dirname, m, s, (d, tag))) as f:
        a = f["fields"]
        sha = spatial._hash(a)
        if sha != old_sha()[d, v, m, s] or sha != f["field_sha256"] or key != f["key"]:
            raise ValueError("Unverified previous MAC field")
        return a


@lru_cache(96)
def background(parent, d, m, s):
    if s not in (MIX, SHELL):
        return control(parent, m, s)
    return prior_field(parent, *((d, spatial.BG) if s == SHELL else BG), m, s, geometry_id(*uniform()))


def field(root, d, tag, pair, m, s):
    if tag in STARTS:
        v = origin(d, tag)
        if v in prev.STARTS and s not in (SHELL, MIX):
            return prev.source(root, d, v, pair, m, s)["fields"]
        return prior_field(root.parent, d, v, m, s, geometry_id(*pair))
    if tag not in SLOTS:
        raise ValueError(tag)
    role = "checks" if s in CHECKS else "trials"
    with np.load(location(root/role, m, s, (d, tag))) as f:
        if f["key"] != geometry_id(*pair) or spatial._hash(f["fields"]) != f["field_sha256"]:
            raise ValueError("Stale nomination")
        return f["fields"]


def direct(root, d, tag, pair, goal):
    core, _, ext = masks(geometry, d)
    rows = []
    for m, s in SYSTEMS:
        a = field(root, d, tag, pair, m, s)
        nominal = background(root.parent, d, m, "nominal")
        for t, (h, g, bg) in zip(GROUPS[s], refs(background(root.parent, d, m, s), s), strict=True):
            u, b = (couple(x, h, g) for x in (a, bg))
            r = metrics(u, b, 2*nominal, core, ext, goal)
            rows.append(dict(device=d, tag=tag, key=geometry_id(*pair), mesh=m, scenario=t, source=s,
                             **{k: r[k] for k in (*MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")},
                             F=function(d, r["E"], r["angle_deg"], r["gain"]),
                             b=.5*np.hypot(r["Cxx"]-r["Cyy"], r["Cxy"]+r["Cyx"])))
    return rows
