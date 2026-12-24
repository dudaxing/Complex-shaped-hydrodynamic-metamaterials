"""Independent spatial MAC validation at +2 um on the device shell only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
from time import perf_counter
import numpy as np

from .coop_plus import (designs, fp, ORDER, MESHES, DATA, function, write_table, masks,
                        geometry, geometry_id, archived_workflow, location)
from .fab_mac import validate, fingerprint, persist, SAMPLES, GEOMETRY
from .limit_wall import tile
from .tol_direct import _connected, _hash, solve
from .tol_extra import pattern

STATE = "plus2_shell"
BG = "background"


def assemble(walls, pair, mesh, shift):
    """Apply the local wall of each source pillar before merging tile halos."""
    sid, params = pair
    n = len(sid)
    if (sid.shape != (n, n) or params.shape != (n, n, 9) or shift.shape != sid.shape
            or not np.isin(shift, [0, 1]).all()):
        raise ValueError("Inconsistent spatial geometry")
    size = n*mesh+2
    grids = [np.full(s, np.inf) for s in ((size, size), (size+1, size), (size, size+1))]
    cache = {}
    for i, j in np.ndindex(n, n):
        param, kind, z = params[i, j], int(sid[i, j]), int(shift[i, j])
        key = z, kind, param.tobytes()
        if key not in cache:
            cache[key] = tile(walls[z], mesh, kind, param)
        for grid, sdf in zip(grids, cache[key], strict=True):
            view = grid[i*mesh:i*mesh+sdf.shape[0], j*mesh:j*mesh+sdf.shape[1]]
            np.minimum(view, sdf, out=view)
    return tuple(grid[1:-1, 1:-1] for grid in grids)


def identity():
    h = hashlib.sha256(fingerprint().encode())
    for file in (__file__, Path(__file__).with_name("tol_extra.py")):
        h.update(Path(file).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def shift_for(d):
    shift = pattern("shell", d)
    if not np.array_equal(shift, masks(geometry, d)[1]):
        raise ValueError("Disagreement on shell map")
    return shift


def map_digest(shift):
    return hashlib.sha256(np.asarray(shift, dtype="i1").tobytes()).hexdigest()


def cases(base):
    root = base.with_name(base.name+"_shell")
    digest = identity()
    for d in ("circ_conc", *(d for d in ORDER if d != "circ_conc")):
        key = map_digest(shift_for(d))
        pairs = {(d, BG): fp.uniform(), **designs(base, d)}
        for (_, tag), pair in pairs.items():
            for m in reversed(MESHES):
                meta = dict(device=d, tag=tag, key=geometry_id(*pair), mesh=m, state=STATE, identity=digest,
                            map_sha256=key, height_um=1600, gap_um=0, drag=3., samples=SAMPLES)
                yield location(root, m, STATE, (d, tag)), pair, meta


def work(args):
    from .tol_geometry import ProcessWall
    file, pair, meta = args
    micro = archived_workflow(file.parent)[0]
    t = perf_counter()
    walls = {j: ProcessWall(micro, *GEOMETRY[name], samples=SAMPLES)
             for j, name in enumerate(("nominal", "plus2"))}
    shift = shift_for(meta["device"])
    grids = assemble(walls, pair, meta["mesh"], shift)
    sealed = _connected(grids)
    result = solve(grids, meta["mesh"], meta["drag"])
    if identity() != meta["identity"] or map_digest(shift) != meta["map_sha256"] or geometry_id(*pair) != meta["key"]:
        raise ValueError("Inputs changed")
    result.update(meta, sealed=sealed, seconds=perf_counter()-t, field_sha256=_hash(result["fields"]))
    validate(result, meta)
    persist(file, **result)
    print("done", file.name, round(result["seconds"], 2), flush=True)


def compute(base, workers):
    root = base.with_name(base.name+"_shell")
    archived_workflow(root)
    jobs = []
    for task in cases(base):
        if not task[0].is_file():
            jobs.append(task)
        else:
            with np.load(task[0]) as f:
                validate(f, task[2])
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(work, jobs))


def publish(base, dest=DATA):
    obs, calls, controls = [], [], {}
    nominal = {m: fp.control(base.parent, m, "nominal") for m in MESHES}
    with np.load(dest/"coop_observations.npz") as z:
        goals = {d: z[d+"__goal"] for d in ORDER}
    for file, pair, meta in cases(base):
        d, tag, m = (meta[k] for k in ("device", "tag", "mesh"))
        with np.load(file) as f:
            validate(f, meta)
            calls.append(dict(device=d, variant=tag, mesh=m, key=meta["key"], state=STATE,
                              residual=max(f["residuals"]), **{k: f[k].item() for k in
                              ("seconds", "sealed", "ndof", "nnz", "peak_mib", "field_sha256", "identity", "map_sha256")}))
            u = 2*f["fields"]
        if tag == BG:
            controls[d, m] = u
            continue
        core, _, ext = masks(geometry, d)
        row = fp.metrics(u, controls[d, m], 2*nominal[m], core, ext, goals[d])
        obs.append(dict(device=d, variant=tag, mesh=m, key=meta["key"], scenario=STATE,
                        F=function(d, row["E"], row["angle_deg"], row["gain"]),
                        **{k: row[k] for k in (*fp.MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")}))
    if len(calls) != 120 or len(obs) != 108:
        raise ValueError("Incomplete spatial validation")
    write_table(dest/"coop_shell.csv", obs)
    write_table(dest/"coop_shell_mac.csv", calls)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--phase", choices=("solve", "publish", "all"), default="all")
    args = p.parse_args()
    if args.phase != "publish":
        compute(args.base.resolve(), args.workers)
    if args.phase != "solve":
        publish(args.base.resolve())
