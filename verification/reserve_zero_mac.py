"""Post-selection MAC falsification of the nine historical screen reversals.

Only immutable Bridge layouts are used. Reuse matched background and historical
geometry fields from the critical controls by digest, never the new candidates.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import time
import numpy as np

from reproduction import geometry
from . import reserve_critical as crit
from .bridge_model import ARMS, DATA, MESHES, SLOTS, frozen, load, masks, function, write_table
from .coop_shell import assemble, map_digest
from .fab_mac import archived_workflow, geometry_id, location, validate, persist
from .reserve_model import STARTS as CONTROLS, origin
from .tol_direct import _connected, _hash, solve
from .tol_extra import pattern

RANDOM = "plus2_random3"
PLAN = dict(comp_cloak=(RANDOM, "plus2"), circ_conc=("mix_outer", "mix_outer"),
            comp_rot=("minus2_gradient", "minus2_gradient"))
BG = crit.BG


def routes():
    """Map each historical design to a disjoint direct solve or a prior control."""
    for d, states in PLAN.items():
        prior = {origin(d, v): v for v in CONTROLS}
        prior[BG] = BG
        for s in dict.fromkeys(states):
            if s != RANDOM and crit.LOCK[d] != s:
                raise ValueError("Critical wall definition changed")
            slots = [a+"_"+t for a in ARMS for t, w in zip(SLOTS, states, strict=True) if s == w]
            for v in (BG, "inc", *slots):
                yield d, s, v, "" if s == RANDOM else prior.get(v, "")


def random_offsets(d):
    shift = 2*pattern("random3", d)
    if (shift.shape != (50, 50) or not np.all(abs(shift) == 2) or shift.sum() != 0):
        raise ValueError("Spatial map mismatch")
    return shift


def random_meta(d, tag, m, pair):
    h = hashlib.sha256(crit.spatial_digest().encode())
    h.update(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    if (d != "comp_cloak" or crit.fp.SCENARIOS[RANDOM][2:] != (1600, 0, 1.)
            or (crit.GEOMETRY["minus2"], crit.GEOMETRY["plus2"]) != ((-2., 0., 0.), (2., 0., 0.))):
        raise ValueError("Unexpected spatial profile")
    return dict(device=d, tag=tag, mesh=m, state=RANDOM, key=geometry_id(*pair),
                map_sha256=map_digest(random_offsets(d)), identity=h.hexdigest(),
                height_um=1600, gap_um=0, samples=crit.SAMPLES, drag=3.)


def cases(base):
    bank = {**frozen(), **load(DATA/"bridge_shortlist.npz")}
    for d, s, v, control in routes():
        root = base.with_name(base.name+("_critical" if control else "_zero"))
        pair = crit.fp.uniform() if v == BG else bank[d, v]
        tag = control or v
        for m in reversed(MESHES):
            fn = random_meta if s == RANDOM else crit.meta_for
            meta = fn(d, tag, m, pair)
            path = location(root, m, s, (d, tag))
            yield (v, control), (path, pair, meta)


def random_field(job):
    from .tol_geometry import ProcessWall
    path, pair, meta = job
    micro = archived_workflow(path.parent)[0]
    start = time.perf_counter()
    walls = {i: ProcessWall(micro, *crit.GEOMETRY[name], samples=crit.SAMPLES)
             for i, name in enumerate(("minus2", "plus2"))}
    shift = random_offsets(meta["device"])
    grids = assemble(walls, pair, meta["mesh"], (shift == 2).astype(int))
    sealed = _connected(grids)
    result = solve(grids, meta["mesh"], meta["drag"])
    if meta != random_meta(meta["device"], meta["tag"], meta["mesh"], pair):
        raise ValueError("Changed MAC inputs")
    result.update(meta, seconds=time.perf_counter()-start, sealed=sealed, field_sha256=_hash(result["fields"]))
    validate(result, meta)
    persist(path, **result)
    print("done", path.name, round(result["seconds"], 2), result["ndof"], flush=True)


def compute(base, workers):
    root = base.with_name(base.name+"_zero")
    root.mkdir(parents=True, exist_ok=True)
    archived_workflow(root)
    tasks = [job for (_, control), job in cases(base) if not control]
    if len(tasks) != 32:
        raise ValueError("Unexpected diagnostic budget")
    with ProcessPoolExecutor(workers) as pool:
        futures = []
        for job in tasks:
            path, _, meta = job
            if path.is_file():
                with np.load(path) as f:
                    validate(f, meta)
            else:
                worker = {RANDOM: random_field, crit.SPATIAL: crit.gradient}.get(meta["state"], crit.task)
                futures.append(pool.submit(worker, job))
        for f in futures:
            f.result()


def publish(base, wait, dest=DATA):
    rows, costs, backgrounds = [], [], {}
    nominal = {m: crit.fp.control(base.parent, m, "nominal") for m in MESHES}
    with np.load(DATA/"bridge_observations.npz") as z:
        goals = {d: z[d+"__goal"] for d in PLAN}
    for (v, control), (path, _, meta) in cases(base):
        d, m, s = (meta[k] for k in ("device", "mesh", "state"))
        while control and wait and not path.is_file():
            time.sleep(8.)
        with np.load(path) as f:
            validate(f, meta)
            costs.append(dict(device=d, variant=v, mesh=m, key=meta["key"], state=s, reused=control,
                              residual=max(f["residuals"]), **{k: f[k].item() for k in
                              ("seconds", "sealed", "ndof", "nnz", "peak_mib", "field_sha256",
                               "identity", "map_sha256", "height_um", "gap_um", "drag", "samples")}))
            if meta["height_um"] != 1600 or meta["gap_um"] != 0:
                raise ValueError("Expected fixed depth and no gap")
            u = 2*f["fields"]
        if v == BG:
            backgrounds[d, m, s] = u
            continue
        core, _, ext = masks(geometry, d)
        q = crit.fp.metrics(u, backgrounds[d, m, s], 2*nominal[m], core, ext, goals[d])
        rows.append(dict(device=d, variant=v, mesh=m, key=meta["key"], scenario=s,
                         F=function(d, q["E"], q["angle_deg"], q["gain"]),
                         **{k: q[k] for k in (*crit.fp.MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")}))
    if len(costs) != 52 or len(rows) != 44 or sum(bool(q["reused"]) for q in costs) != 20:
        raise ValueError("Incomplete historical diagnostic")
    write_table(dest/"reserve_zero_direct.csv", rows)
    write_table(dest/"reserve_zero_mac.csv", costs)
    print("verified nominal controls and", len(costs), "MAC fields, of which 32 new", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--wait", action="store_true", help="Wait for missing historical control caches")
    p.add_argument("--phase", choices=("all", "solve", "publish"), default="all")
    a = p.parse_args()
    if a.workers not in (1, 2):
        p.error("Use one or two MAC workers")
    if a.phase != "publish":
        compute(a.base.resolve(), a.workers)
    if a.phase != "solve":
        publish(a.base.resolve(), a.wait)
