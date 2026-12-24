"""Post hoc falsification test at -2 um in the core and exterior, after pool freeze."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import time
from pathlib import Path
from time import perf_counter
import numpy as np

from .bridge_holdout import (designs, fp, ORDER, MESHES, DATA, function, write_table, masks,
                        geometry, geometry_id, archived_workflow, location)
from .fab_mac import validate, fingerprint, persist, SAMPLES, GEOMETRY
from .bridge_model import ARMS, folder
from .coop_shell import assemble, map_digest
from .tol_direct import _connected, _hash, solve
from .tol_extra import pattern

STATE = "minus2_background"
BG = "background"


def identity():
    h = hashlib.sha256(fingerprint().encode())
    for file in (__file__, Path(__file__).with_name("tol_extra.py"), Path(__file__).with_name("coop_shell.py")):
        h.update(Path(file).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def shift_for(d):
    shift = pattern("background", d)
    if not np.array_equal(shift, ~masks(geometry, d)[1]):
        raise ValueError("Incorrect core and exterior map")
    return shift


def cases(base, wait=False):
    root = base.with_name(base.name+"_outside")
    digest = identity()
    for d in ORDER:
        while not all((folder(base, a)/f"selected_{d}").is_file() for a in ARMS):
            if not wait:
                raise FileNotFoundError(d)
            time.sleep(8)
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
             for j, name in enumerate(("nominal", "minus2"))}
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


def compute(base, workers, wait):
    root = base.with_name(base.name+"_outside")
    archived_workflow(root)
    with ProcessPoolExecutor(workers) as pool:
        current = []
        for task in cases(base, wait):
            if not task[0].is_file():
                current.append(pool.submit(work, task))
            else:
                with np.load(task[0]) as f:
                    validate(f, task[2])
            for job in current:
                if job.done():
                    job.result()
        for job in current:
            job.result()
    (root/"done").write_text("checked", encoding="ascii")


def publish(base, dest=DATA):
    obs, calls, controls = [], [], {}
    nominal = {m: fp.control(base.parent, m, "nominal") for m in MESHES}
    with np.load(dest/"bridge_observations.npz") as z:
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
                        b=.5*np.hypot(row["Cxx"]-row["Cyy"], row["Cxy"]+row["Cyx"]),
                        F=function(d, row["E"], row["angle_deg"], row["gain"]),
                        **{k: row[k] for k in (*fp.MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")}))
    if len(calls) != 120 or len(obs) != 108:
        raise ValueError("Incomplete spatial validation")
    write_table(dest/"bridge_outside.csv", obs)
    write_table(dest/"bridge_outside_mac.csv", calls)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--phase", choices=("solve", "publish", "all"), default="all")
    args = p.parse_args()
    if args.phase != "publish":
        compute(args.base.resolve(), args.workers, args.wait)
    if args.phase != "solve":
        publish(args.base.resolve())
