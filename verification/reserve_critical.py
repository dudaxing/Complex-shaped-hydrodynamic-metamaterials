"""Independent staggered-grid checks on one locked challenge per device."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import time
import numpy as np

from reproduction import geometry
from .balance_model import function, write_table, masks
from .floor_panel import fp
from .fab_mac import (validate, fingerprint, persist, SAMPLES, GEOMETRY, specification,
                      task, archived_workflow, geometry_id, location)
from .coop_shell import assemble, map_digest
from .tol_direct import _connected, _hash, solve
from .tol_extra import pattern
from .reserve_model import ARMS, ORDER, STARTS, SLOTS, MESHES, DATA, folder, frozen, load

BG = "background"
LOCK = dict(comp_conc="height1720", circ_cloak="mix_minus", comp_cloak="plus2",
            circ_conc="mix_outer", circ_rot="mix_minus_1640_80", comp_rot="minus2_gradient")
SPATIAL = "minus2_gradient"
# (pillar height, lid gap, uniform offset, opening radius, fractional shrinkage)
PROFILES = dict(height1720=(1720, 0, 0, 0, 0), mix_minus=(1600, 0, -5, 20, .005),
                plus2=(1600, 0, 2, 0, 0), mix_outer=(1600, 0, 2, 10, .0025),
                mix_minus_1640_80=(1640, 80, -5, 20, .005), minus2_gradient=(1600, 0, None, 0, 0))


def designs(base, device, controls):
    if controls:
        return {(device, BG): fp.uniform(), **{(device, v): frozen()[device, v] for v in STARTS}}
    return {(device, a+"_"+t): load(folder(base, a)/f"{t}_{device}.npz")[device, t]
            for a in ARMS for t in SLOTS}


def offsets(device):
    s = LOCK[device]
    if s != SPATIAL:
        return np.full((50, 50), PROFILES[s][2], dtype=int)
    # Follow fab_replay.indices: minus2_gradient multiplies the signed pattern by -2.
    shift = -2*pattern("gradient", device)
    if not (np.all(shift[:25] == 2) and np.all(shift[25:] == -2)):
        raise ValueError("Changed gradient orientation")
    return shift


def spatial_digest():
    h = hashlib.sha256(fingerprint().encode())
    for file in (__file__, Path(__file__).with_name("tol_extra.py"), Path(__file__).with_name("coop_shell.py")):
        h.update(Path(file).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def meta_for(d, tag, m, pair):
    s = LOCK[d]
    h, g, *geo = PROFILES[s]
    if fp.SCENARIOS[s][2:] != (h, g, 1.):
        raise ValueError("Challenge depth mismatch")
    if s == SPATIAL:
        if (GEOMETRY["minus2"], GEOMETRY["plus2"]) != ((-2., 0., 0.), (2., 0., 0.)):
            raise ValueError("Spatial profile mismatch")
        spec = dict(height_um=h, gap_um=g, samples=SAMPLES, drag=12/((h+g)/800.)**2)
        digest = spatial_digest()
    else:
        spec = specification(s)
        if tuple(geo) != spec["geometry"]:
            raise ValueError("Uniform wall mismatch")
        digest = fingerprint()
    return dict(device=d, tag=tag, mesh=m, key=geometry_id(*pair), state=s,
                identity=digest, map_sha256=map_digest(offsets(d)), **spec)


def cases(base, controls, wait=False):
    directory = base.with_name(base.name+"_critical")
    for d in ORDER:
        while not controls and not all((folder(base, a)/f"selected_{d}").is_file() for a in ARMS):
            if not wait:
                raise FileNotFoundError(f"Unfrozen nomination pool: {d}")
            time.sleep(8.)
        pairs = designs(base, d, controls)
        for (_, tag), pair in pairs.items():
            for m in reversed(MESHES):
                meta = meta_for(d, tag, m, pair)
                yield location(directory, m, LOCK[d], (d, tag)), pair, meta


def gradient(job):
    from .tol_geometry import ProcessWall
    path, pair, meta = job
    micro = archived_workflow(path.parent)[0]
    start = time.perf_counter()
    walls = {i: ProcessWall(micro, *GEOMETRY[name], samples=SAMPLES)
             for i, name in enumerate(("minus2", "plus2"))}
    raw = offsets(meta["device"])
    grids = assemble(walls, pair, meta["mesh"], (raw == 2).astype(int))
    sealed = _connected(grids)
    result = solve(grids, meta["mesh"], meta["drag"])
    if meta != meta_for(meta["device"], meta["tag"], meta["mesh"], pair):
        raise ValueError("Challenge inputs changed during solve")
    result.update(meta, seconds=time.perf_counter()-start, sealed=sealed, field_sha256=_hash(result["fields"]))
    validate(result, meta)
    persist(path, **result)
    print("done", path.name, round(result["seconds"], 2), result["ndof"], flush=True)


def compute(base, workers, wait):
    directory = base.with_name(base.name+"_critical")
    archived_workflow(directory)
    with ProcessPoolExecutor(workers) as pool:
        for controls in (True, False):
            current = []
            for job in cases(base, controls, wait):
                path, _, meta = job
                if path.is_file():
                    with np.load(path) as f:
                        validate(f, meta)
                else:
                    worker = gradient if meta["state"] == SPATIAL else task
                    current.append(pool.submit(worker, job))
                for future in current:
                    if future.done():
                        future.result()
            for future in current:
                future.result()
            print("checked", "controls" if controls else "nominations", flush=True)
    (directory/"done").write_text("checked", encoding="ascii")


def publish(base, dest=DATA):
    obs, calls, backgrounds = [], [], {}
    nominal = {m: fp.control(base.parent, m, "nominal") for m in MESHES}
    with np.load(DATA/"bridge_observations.npz") as z:
        goals = {d: z[d+"__goal"] for d in ORDER}
    for controls in (True, False):
        for path, _, meta in cases(base, controls):
            d, tag, m, s = (meta[k] for k in ("device", "tag", "mesh", "state"))
            h, g = meta["height_um"], meta["gap_um"]
            with np.load(path) as f:
                validate(f, meta)
                calls.append(dict(device=d, variant=tag, mesh=m, key=meta["key"], state=s,
                                  residual=max(f["residuals"]), **{k: f[k].item() for k in
                                  ("seconds", "sealed", "ndof", "nnz", "peak_mib", "field_sha256",
                                   "identity", "map_sha256", "height_um", "gap_um", "drag", "samples")}))
                u = fp.couple(f["fields"], (h+g)/800., g/800.)
            if tag == BG:
                backgrounds[d, m] = u
                continue
            core, _, ext = masks(geometry, d)
            row = fp.metrics(u, backgrounds[d, m], 2*nominal[m], core, ext, goals[d])
            obs.append(dict(device=d, variant=tag, mesh=m, key=meta["key"], scenario=s,
                            b=.5*np.hypot(row["Cxx"]-row["Cyy"], row["Cxy"]+row["Cyx"]),
                            F=function(d, row["E"], row["angle_deg"], row["gain"]),
                            **{k: row[k] for k in (*fp.MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")}))
    if len(calls) != 120 or len(obs) != 108 or len(backgrounds) != 12:
        raise ValueError("Incomplete critical validation")
    dest.mkdir(exist_ok=True, parents=True)
    write_table(dest/"reserve_critical.csv", obs)
    write_table(dest/"reserve_critical_mac.csv", calls)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--phase", choices=("solve", "publish", "all"), default="all")
    args = p.parse_args()
    if args.workers <= 0:
        p.error("A positive worker count is required")
    if args.phase != "publish":
        compute(args.base.resolve(), args.workers, args.wait)
    if args.phase != "solve":
        publish(args.base.resolve())
