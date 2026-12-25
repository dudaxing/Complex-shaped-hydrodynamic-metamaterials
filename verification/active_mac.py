"""Spawn-safe active whole-device solves for all 57 manufacturing scenarios.

One job corresponds to a field before gap closure. Submit only unique paths.
Create all jobs served by a process pool under the same initialized root.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from reproduction import geometry

from . import fab_panel as fp
from .coop_shell import assemble, map_digest
from .fab_mac import (SAMPLES, GEOMETRY, archived_workflow, direct, fingerprint,
                      geometry_id, location, persist, validate)
from .reserve_model import DATA, LEVELS, MESHES, ORDER, function, masks, process
from .tol_direct import _connected, _hash, solve
from .tol_extra import SPATIAL, pattern
from .tol_response import ALL_STATES

BG = "background"
SCENARIOS = tuple(s for m, s in LEVELS["panel"] if m == MESHES[0])
SOURCES = tuple(dict.fromkeys(process(s)[1] for s in SCENARIOS))
GROUPS = {t: tuple(s for s in SCENARIOS if process(s)[1] == t) for t in SOURCES}


def source(s):
    """Canonical planar source, e.g. d1640 for height1640 and raised40."""
    if s in GROUPS:
        return s
    if s not in SCENARIOS:
        raise ValueError(f"Outside manufacturing panel: {s}")
    return process(s)[1]


def siblings(s):
    """All scenarios jointly supported by one unintegrated solution."""
    return GROUPS[source(s)]


def offsets(d, s):
    """Signed wall offset in micrometres attached to each originating pillar."""
    if d not in ORDER:
        raise ValueError(d)
    t = source(s)
    if t in SPATIAL:
        label, mode = t.split("_")
        return {"plus2": 2, "minus2": -2}[label]*pattern(mode, d)
    return np.full((50, 50), GEOMETRY[ALL_STATES[t][0]][0], dtype=int)


def identity():
    digest = hashlib.sha256(fingerprint().encode())
    for name in ("active_mac.py", "tol_extra.py", "tol_response.py", "floor_panel.py", "coop_shell.py"):
        digest.update(Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def initialize(root):
    """Install the pinned V6 workflow before launching workers."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    archived_workflow(root)


def job(root, d, v, pair, m, s):
    """Return a pickleable (path, layout, expected metadata) triple."""
    if d not in ORDER or m not in MESHES or not isinstance(m, (int, np.integer)):
        raise ValueError("Unknown device or mesh")
    if not isinstance(v, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", v):
        raise ValueError("Invalid layout tag")
    sid, params = pair
    if (sid.dtype.kind not in "iu" or not np.isin(sid, np.arange(6)).all()
            or params.dtype != np.float64 or not np.isfinite(params).all() or np.any(params[..., :2] <= 0.)):
        raise ValueError("Invalid pillar geometry")
    key = geometry_id(*pair)
    if v == BG and key != geometry_id(*fp.uniform()):
        raise ValueError("Expected a uniform reference layout")
    t = source(s)
    profile, depth, viscosity = ALL_STATES[t if t not in SPATIAL else "nominal"]
    for member in siblings(t):
        kind, plane, h, g, factor = process(member)
        if (plane != t or (kind == "spatial") != (t in SPATIAL) or h + g != depth
                or not 0 <= g < depth or factor != 1. or viscosity != 1.):
            raise ValueError("Incompatible channel definitions")
    shift = offsets(d, t)
    if t in SPATIAL and (len(np.unique(shift)) != 2 or not np.isin(shift, (-2, 0, 2)).all()):
        raise ValueError("Unsupported spatial map")
    path = location(Path(root).resolve(), int(m), t, (d, v))
    meta = dict(device=d, tag=v, key=key, mesh=int(m), source=t, state=t, identity=identity(),
                map_sha256=map_digest(shift), samples=SAMPLES, depth_um=depth, drag=12./(depth/800.)**2,
                geometry=GEOMETRY[profile])
    return path, pair, meta


def _verify(request):
    path, pair, meta = request
    expected, _, current = job(path.parent, meta["device"], meta["tag"], pair, meta["mesh"], meta["source"])
    if expected != path or meta != current:
        raise ValueError("Changed MAC path, code, layout or process")


def read(request):
    """Validate an existing file and return its unintegrated fields and historical cost."""
    _verify(request)
    path, _, meta = request
    with np.load(path, allow_pickle=False) as data:
        validate(data, meta)
        info = dict(device=meta["device"], variant=meta["tag"],
                    **{k: data[k].item() for k in ("mesh", "source", "state", "key", "identity", "field_sha256",
                        "seconds", "peak_mib", "ndof", "nnz", "sealed", "depth_um", "drag", "samples",
                        "map_sha256", "pardiso")}, residual=float(np.max(data["residuals"])),
                    residual_x=float(data["residuals"][0]), residual_y=float(data["residuals"][1]))
        return data["fields"], info


def run(request):
    """Solve or validate a cached job. Never rewrite a failed cache entry."""
    path, pair, meta = request
    if path.exists():
        return read(request)[1]
    _verify(request)
    from .tol_geometry import ProcessWall
    micro = archived_workflow(path.parent)[0]
    start = perf_counter()
    m, t = meta["mesh"], meta["source"]
    if t in SPATIAL:
        shift = offsets(meta["device"], t)
        lower, upper = np.unique(shift)
        phases = {i: ProcessWall(micro, float(delta), 0., 0., samples=SAMPLES)
                  for i, delta in enumerate((lower, upper))}
        grids = assemble(phases, pair, m, (shift == upper).astype(int))
        sealed = _connected(grids)
        result = dict(sealed=sealed, **solve(grids, m, meta["drag"]))
    else:
        wall = ProcessWall(micro, *meta["geometry"], samples=SAMPLES)
        result = direct(wall, pair, m, meta["drag"])
    result.update(meta, seconds=perf_counter()-start, field_sha256=_hash(result["fields"]))
    _verify(request)
    validate(result, meta)
    persist(path, **result)
    print("done", path.name, round(result["seconds"], 2), result["ndof"], flush=True)
    return read(request)[1]


@lru_cache(None)
def _goal(d):
    with np.load(DATA/"bridge_observations.npz", allow_pickle=False) as f:
        return f[d+"__goal"]


def observe(request, bgjob, s, *, parent=None):
    """Recover the two physical responses with the same gap and the correct matched background."""
    a, b = request[2], bgjob[2]
    if (s not in SCENARIOS or source(s) != a["source"] or b["tag"] != BG or a["tag"] == BG
            or any(a[k] != b[k] for k in ("device", "mesh", "source", "map_sha256", "identity", "depth_um"))):
        raise ValueError("Unmatched observation or background")
    d, m = a["device"], a["mesh"]
    _, _, h, g, _ = process(s)
    u, bg = (fp.couple(read(req)[0], (h+g)/800., g/800.) for req in (request, bgjob))
    core, _, ext = masks(geometry, d)
    base = Path(parent) if parent is not None else request[0].parent.parent
    row = fp.metrics(u, bg, 2*fp.control(base, m, "nominal"), core, ext, _goal(d))
    return dict(device=d, variant=a["tag"], mesh=m, key=a["key"], scenario=s,
                b=.5*np.hypot(row["Cxx"]-row["Cyy"], row["Cxy"]+row["Cyx"]),
                F=function(d, row["E"], row["angle_deg"], row["gain"]),
                **{k: row[k] for k in (*fp.MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")})
