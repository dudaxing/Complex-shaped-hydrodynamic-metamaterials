"""Cell-average observations for matched Stokes and Darcy calculations.

The Stokes cache is indexed by the actual ordered geometry, not optimizer labels.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .study_lattice_mfdco import DATA, DEVICES, REV, archived_workflow, background
from .replay_lattice_mfdco import geometry

M = 14
BASE = "lattice_mfdco_results.json"
CACHE = "mac-v1"


def read_report():
    return json.loads((DATA/BASE).read_text(encoding="utf8"))


def geometry_id(sid, params):
    if sid.shape != (50, 50) or params.shape != (50, 50, 9):
        raise ValueError("invalid device shape")
    return hashlib.sha256(sid.astype("<i4").tobytes()+params.astype("<f8").tobytes()).hexdigest()


def cache_path(work, mesh, key):
    return work/f"{CACHE}-{mesh}-{key}.npz"


def persist(file, **data):
    import os
    tmp = file.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(file)


@lru_cache(maxsize=6)
def reference(work, mesh):
    file = cache_path(work, mesh, "background")
    if not file.exists():
        _, _, cap = archived_workflow(work)
        persist(file, **background(cap, mesh))
    with np.load(file) as f:
        return dict(f)


def stokes(work, sid, params, mesh):
    key = geometry_id(sid, params)
    file = cache_path(work, mesh, key)
    if not file.exists():
        _, _, cap = archived_workflow(work)
        sdf = cap.build_assembled_tomas_sdf(sid, params, M_cell=mesh)
        raw = cap.solve_stokes_mac_two_basis(*sdf)
        persist(file, **{k: raw[k] for k in ("ux_x", "uy_x", "ux_y", "uy_y", "p_x", "p_y",
                                            "ndof", "rel_res")})
    with np.load(file) as f:
        return dict(f)


def velocity(fields):
    return np.stack([fields[s] for s in ("ux_x", "ux_y", "uy_x", "uy_y")], -1).reshape(50, 50, 2, 2)


def masks(cap, dev):
    x, y = cap.unit_centroids_mm()
    core, shell, outer = cap.device_region_masks(x, y, dev)
    return core, shell, outer & (np.abs(x) < 1.84) & (np.abs(y) < 1.84)


def observation(u, bg, core, outer):
    b = bg[outer].reshape(-1, 2)
    eig, vec = np.linalg.eigh(b.T@b)
    if eig[0] <= 0:
        raise ValueError("rank-deficient reference")
    W = (u[outer].reshape(-1, 2)-b) @ ((vec/np.sqrt(eig))@vec.T)
    C = u[core].mean(axis=0) @ np.linalg.inv(bg[core].mean(axis=0))
    return np.vstack([W, C])


def target(cap, dev):
    g, angle = cap._target_specs(dev)
    c, s = np.cos(angle), np.sin(angle)
    return g*np.array([[c, -s], [s, c]])


def norms(f, goal):
    # Both blocks have just two columns.
    w, c = f[:-2], f[-2:]
    e = np.sqrt(max(0., np.linalg.eigvalsh(w.T@w)[-1]))
    j = np.linalg.norm(c-goal, 2)
    return dict(E=float(e), J=float(j), L=float(np.hypot(e, j)), C=c.tolist())


def mac_observation(work, dev, sid, params, mesh):
    _, _, cap = archived_workflow(work)
    raw, bg = stokes(work, sid, params, mesh), reference(work, mesh)
    core, _, outer = masks(cap, dev)
    f = observation(velocity(raw), velocity(bg), core, outer)
    met = norms(f, target(cap, dev))
    ev = cap.evaluate_continuous_omnidirectional(raw, bg, dev)
    np.testing.assert_allclose([met["E"], met["J"]], [ev["E_worst"], ev["J_core_spectral"]],
                               atol=1.e-10, rtol=1.e-9)
    cv = np.linalg.norm(velocity(raw)[core], axis=1)
    met.update(res=float(raw["rel_res"]), ndof=int(raw["ndof"]),
               cv=float(np.mean(cv.std(axis=0)/cv.mean(axis=0))),
               **{name: float(ev[name]) for name in ("polar_iso_gain", "polar_rot_deg",
                  "Ep_worst_mPa", "alpha_worst_deg")})
    return f, met


def darcy(grid, setup, mask):
    """V6 Q1 discretization for 50 x 50 elements, exposing both response fields."""
    n, h, m, g, i, j, bc, free, p0 = setup
    if n != 50 or grid.shape != (50, 50, 2, 2):
        raise ValueError("expected one tensor per cell")
    values = sum(k.ravel()[:, None]*gg.ravel()[None, :] for k, gg in
                 zip((grid[..., 0, 0], grid[..., 0, 1], grid[..., 1, 1]), g))
    a = sparse.coo_matrix((values.ravel(), (i, j)), shape=(m*m, m*m)).tocsr()
    p = p0.copy()
    rhs = -a[free, :][:, bc] @ p[bc]
    p[free] = splu(a[free, :][:, free].tocsc()).solve(rhs)
    p = p.reshape(m, m, 2)
    x = ((p[1:, :-1]-p[:-1, :-1])+(p[1:, 1:]-p[:-1, 1:]))*(.5/h)
    y = ((p[:-1, 1:]-p[:-1, :-1])+(p[1:, 1:]-p[1:, :-1]))*(.5/h)
    u = -(n*h)*(grid @ np.stack([x, y], axis=-2))
    core, _, outer = mask
    return observation(u, np.broadcast_to(np.eye(2), u.shape), core, outer)


def warm(task):
    work, dev, mesh = task
    if not dev:
        return "reference", mesh, float(reference(work, mesh)["rel_res"])
    case = read_report()["cases"][dev+"_deployed"]
    with np.load(DATA/"lattice_mfdco_layouts.npz") as table:
        sid, p, _ = geometry(case, table)
    for stage in (0, 1):
        start = time.perf_counter()
        _, metrics = mac_observation(work, dev, sid[stage], p[stage], mesh)
        if mesh == 20:
            np.testing.assert_allclose(metrics["L"], case["passes"][stage]["M20"]["L_comb"], atol=1e-7)
        print(dev, stage+1, mesh, round(metrics["L"], 6), round(time.perf_counter()-start, 1), flush=True)
    return dev, mesh


def bind(work):
    """Invalidate stale MAC cache when any source in the observation changes."""
    from .study_lattice_mfdco import dump
    files = [Path(__file__), DATA.parent/"study_v2.py", DATA.parents[1]/"reproduction/geometry.py",
             DATA/BASE, DATA/"lattice_mfdco_layouts.npz"]
    sig = dict(V6=REV, cache=CACHE, hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                           for p in files})
    work.mkdir(exist_ok=True, parents=True)
    file = work/"mac_manifest.json"
    if file.exists():
        if json.loads(file.read_text()) != sig:
            raise ValueError("source changes require new MAC cache")
    elif any(work.iterdir()):
        raise ValueError("use a fresh workspace")
    else:
        dump(file, sig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    work = args.work.resolve()
    bind(work)
    archived_workflow(work)
    with ProcessPoolExecutor(args.workers) as pool:
        print(list(pool.map(warm, [(work, None, m) for m in (M, 20, 25)])), flush=True)
        print(list(pool.map(warm, [(work, d, m) for m in (20, M) for d in DEVICES])), flush=True)


if __name__ == "__main__":
    main()
