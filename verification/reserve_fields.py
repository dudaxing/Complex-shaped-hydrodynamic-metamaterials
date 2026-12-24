"""Reuse the five verified Bridge channels at each new center."""
import numpy as np
from reproduction import geometry
from . import bridge_fields as original
from .bridge_fields import (GROUPS, SYSTEMS, CHANNELS, CHECKS, background, library, ids_for,
                            signature, refs, jobs, location, spatial, SHELL, MODEL_DATA,
                            couple, metrics, geometry_id)
from .reserve_model import STARTS, origin, old, masks, function, DATA, read
from functools import lru_cache


@lru_cache(None)
def previous_sha():
    return {(q["device"], q["arm"]+"_"+q["tag"], int(q["mesh"]), q["state"]): q["field_sha256"]
            for q in read(DATA/"bridge_mac.csv")}


def field(root, d, tag, pair, m, s):
    if tag not in STARTS:
        return original.field(root, d, tag, pair, m, s)
    v = origin(d, tag)
    if v in old.STARTS:
        return original.field(root, d, v, pair, m, s)
    a, label = v.split("_")
    x = original.field(root.parent/("Bridge1_"+a), d, label, pair, m, s)
    if spatial._hash(x) != previous_sha()[d, v, m, s]:
        raise ValueError("Stale center")
    return x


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
