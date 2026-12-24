"""Run the same two additional MAC channels on every frozen nomination."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from reproduction import geometry
from .reserve_model import (ORDER, MESHES, FULL, OUT, SLOTS, ARMS, DATA, load, read,
                            write_table, masks, function, folder)
from .bridge_holdout import directory as full_dir, fp
from . import bridge_outside as space
from .fab_mac import (location, specification, validate, fingerprint, geometry_id,
                      archived_workflow, task)


def directory(base):
    return base.with_name(base.name+"_extra")


def cases(base, wait=False):
    root = directory(base)
    ids = {FULL: fingerprint(), OUT: space.identity()}
    for d in ORDER:
        while not all((folder(base, a)/f"selected_{d}").is_file() for a in ARMS):
            if not wait:
                raise FileNotFoundError(d)
            time.sleep(6)
        for a in ARMS:
            for tag in SLOTS:
                v = a+"_"+tag
                pair = load(folder(base, a)/f"{tag}_{d}.npz")[d, tag]
                for m in reversed(MESHES):
                    for s in (FULL, OUT):
                        meta = dict(device=d, tag=v, key=geometry_id(*pair), mesh=m, state=s, identity=ids[s])
                        if s == FULL:
                            meta.update(specification(s))
                        else:
                            meta.update(map_sha256=space.map_digest(space.shift_for(d)), height_um=1600,
                                        gap_um=0, drag=3., samples=space.SAMPLES)
                        yield location(root, m, s, (d, v)), pair, meta


def compute(base, workers, wait):
    root = directory(base)
    archived_workflow(root)
    with ProcessPoolExecutor(workers) as pool:
        fs = []
        for job in cases(base, wait):
            path, _, meta = job
            if not path.exists():
                fs.append(pool.submit(task if meta["state"] == FULL else space.work, job))
            else:
                with np.load(path) as f:
                    validate(f, meta)
            for future in fs:
                if future.done():
                    future.result()
        for future in fs:
            future.result()
    (root/"done").write_text("validated", encoding="ascii")


def controls(parent):
    groups = {}
    for s, role in ((FULL, "holdout"), (OUT, "outside")):
        root = full_dir(parent/"Bridge1") if s == FULL else parent/"Bridge1_outside"
        for q in read(DATA/f"bridge_{role}_mac.csv"):
            case = (q["device"], q["variant"])
            if (case != fp.BG if s == FULL else case[1] != space.BG):
                continue
            m = int(q["mesh"])
            with np.load(location(root, m, s, case)) as f:
                x = f["fields"]
                if (space._hash(x) != q["field_sha256"] or f["key"] != geometry_id(*fp.uniform())
                        or f["identity"] != q["identity"]):
                    raise ValueError("Unverified background")
                for d in (ORDER if s == FULL else (case[0],)):
                    groups[d, m, s] = x
    return groups


def publish(base, dest=DATA):
    obs, costs, bg = [], [], controls(base.parent)
    nominal = {m: fp.control(base.parent, m, "nominal") for m in MESHES}
    with np.load(DATA/"bridge_observations.npz") as f:
        goals = {d: f[d+"__goal"] for d in ORDER}
    for file, pair, meta in cases(base):
        d, v, m, s = (meta[k] for k in ("device", "tag", "mesh", "state"))
        with np.load(file) as f:
            validate(f, meta)
            costs.append(dict(device=d, variant=v, mesh=m, key=meta["key"], state=s,
                              residual=max(f["residuals"]), map_sha256=meta.get("map_sha256", ""),
                              **{k: f[k].item() for k in ("seconds", "sealed", "ndof", "nnz", "peak_mib",
                                                           "field_sha256", "identity")}))
            u = 2*f["fields"]
        core, _, ext = masks(geometry, d)
        row = fp.metrics(u, 2*bg[d, m, s], 2*nominal[m], core, ext, goals[d])
        obs.append(dict(device=d, variant=v, mesh=m, key=meta["key"], scenario=s,
                        b=.5*np.hypot(row["Cxx"]-row["Cyy"], row["Cxy"]+row["Cyx"]),
                        F=function(d, row["E"], row["angle_deg"], row["gain"]),
                        **{k: row[k] for k in (*fp.MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")}))
    if len(costs) != 144 or len(obs) != 144:
        raise ValueError("Incomplete validation")
    write_table(dest/"reserve_extra.csv", obs)
    write_table(dest/"reserve_extra_mac.csv", costs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--phase", choices=("solve", "publish", "all"), default="all")
    args = p.parse_args()
    if args.phase != "publish":
        compute(args.base.resolve(), args.workers, args.wait)
    if args.phase != "solve":
        publish(args.base.resolve())
