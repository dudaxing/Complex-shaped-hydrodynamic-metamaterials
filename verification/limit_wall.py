"""One unit-pitch wall convention for V6 open MAC and the R6 operator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import port_operator as op
from .grid_panel import NAMES, panel
from .neighbor_fields import (archived_workflow, bind, geometry_id, masks, norms, observation,
                              persist, target, velocity)
from .study_lattice_mfdco import dump

TOL = 1.e-12
MESH = (20, 25, 30)
HOLD = 35
ORDER = 6


class Wall:
    def __init__(self, micro):
        self.micro = micro
        self.shape_local_polygon = micro.shape_local_polygon

    def eval_shape_sdf_world(self, x, y, cx, cy, kind, p, poly):
        d = self.micro.eval_shape_sdf_world(x, y, cx, cy, kind, p, poly)
        d[np.abs(d) <= TOL] = 0.
        return d


def uniform(n=50):
    params = np.zeros((n, n, 9))
    params[..., :2] = .56
    return np.zeros((n, n), int), params


@lru_cache(maxsize=16)
def offsets(m):
    # One mesh step beyond the cell contains the neighbours of every cut.
    c = (np.arange(-1, m+1)+.5)/m-.5
    f = np.arange(-1, m+2)/m-.5
    loc = [np.meshgrid(x, y, indexing="ij") for x, y in ((c, c), (f, c), (c, f))]
    return [np.concatenate([t[j].ravel() for t in loc]) for j in (0, 1)]


def tile(wall, m, kind, p):
    x, y = offsets(m)
    poly = wall.shape_local_polygon(kind, p, n_pts=80) if kind in (4, 5) else None
    d = wall.eval_shape_sdf_world(x, y, 0., 0., kind, p, poly)
    if not np.all(np.isfinite(d)):
        raise ValueError("nonfinite distance")
    k = m+2
    pp, u, v = np.split(d, [k*k, k*k+k*(k+1)])
    return pp.reshape(k, k), u.reshape(k+1, k), v.reshape(k, k+1)


def assemble(wall, sid, params, m):
    """Open MAC. Only the sign and cut-link distances are used by the stencil."""
    n = len(sid)
    if sid.shape != (n, n) or params.shape != (n, n, 9):
        raise ValueError("inconsistent geometry")
    size = n*m+2
    grids = [np.full(s, np.inf) for s in ((size, size), (size+1, size), (size, size+1))]
    cache = {}
    for i, j in np.ndindex(n, n):
        p, kind = params[i, j], int(sid[i, j])
        key = kind, p.tobytes()
        if key not in cache:
            cache[key] = tile(wall, m, kind, p)
        for a, d in zip(grids, cache[key], strict=True):
            v = a[i*m:i*m+d.shape[0], j*m:j*m+d.shape[1]]
            np.minimum(v, d, out=v)
    return tuple(z[1:-1, 1:-1] for z in grids)


def raw(work, layout, m):
    key = geometry_id(*layout)
    path = work/f"snap_{m}_{key}.npz"
    if not path.is_file():
        micro, _, cap = archived_workflow(work)
        t = perf_counter()
        sdf = assemble(Wall(micro), *layout, m)
        pitch = cap.DOMAIN_SIZE_MM/50
        value = cap.solve_stokes_mac_two_basis(pitch/m, *(q*pitch for q in sdf))
        fields = {k: value[k] for k in ("ux_x", "uy_x", "ux_y", "uy_y", "p_x", "p_y",
                                         "ndof", "rel_res")}
        persist(path, **fields, key=key, mesh=m, sec=perf_counter()-t,
                ties=[int(np.count_nonzero(q == 0)) for q in sdf])
        print("MAC", m, key[:9], round(perf_counter()-t, 1), flush=True)
    with np.load(path, allow_pickle=False) as a:
        data = dict(a)
    if data["key"].item() != key or data["mesh"].item() != m:
        raise ValueError("cache mismatch")
    return data


def measure(work, dev, layout, m):
    _, _, cap = archived_workflow(work)
    data, bg = raw(work, layout, m), raw(work, uniform(), m)
    core, _, outer = masks(cap, dev)
    f = observation(velocity(data), velocity(bg), core, outer)
    met = norms(f, target(cap, dev))
    ev = cap.evaluate_continuous_omnidirectional(data, bg, dev)
    np.testing.assert_allclose([met["E"], met["J"]], [ev["E_worst"], ev["J_core_spectral"]],
                               atol=1.e-10, rtol=1.e-9)
    v = np.linalg.norm(velocity(data)[core], axis=1)
    met.update(sec=float(data["sec"]), res=float(data["rel_res"]), ndof=int(data["ndof"]),
               ties=data["ties"].tolist(), key=data["key"].item(), mesh=m,
               cv=float((v.std(axis=0)/v.mean(axis=0)).mean()),
               **{k: float(ev[k]) for k in ("polar_iso_gain", "polar_rot_deg", "Ep_worst_mPa")})
    return f, met


def init(work):
    bind(work)
    archived_workflow(work)
    sig = {p: hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
           for p in ("limit_wall.py", "port_operator.py", "neighbor_schur.py")}
    file = work/"wall.json"
    if file.is_file():
        if json.loads(file.read_text()) != sig:
            raise ValueError("use fresh wall cache")
    else:
        dump(file, sig)


def warm(task):
    work, name, m = task
    raw(work, uniform() if not name else panel(name)[0], m)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    work = a.work.resolve()
    init(work)
    jobs = [(work, None, m) for m in (*MESH, HOLD)]+[(work, n, 20) for n in NAMES]
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(warm, jobs))
