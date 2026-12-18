"""Matched three-start conservative MF-DCO with optional robust candidate generation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .band_conserve import proposed
from .grid_policy import losses
from .limit_ports import Responses
from .limit_wall import MESH, init, measure
from .neighbor_fields import archived_workflow, geometry_id, masks
from .neighbor_search import prepare, rebuild
from .port_search import ARMS, catalog, label, search
from .study_lattice_mfdco import dump

# Fixed offline square-cell calibration, independent of all device responses.
K = np.array([.00829809363295123, .008141831320777827, .008944865370782137])
REF = .008620743707167627
STAGES = ("plain", "early")


def weights(k=K, ref=REF):
    q = np.asarray(k, float)
    t = q-q.mean()
    w = np.ones(len(q))/len(q)+t*((ref-q.mean())/(t@t))
    if not (np.all(w >= 0) and np.isfinite(w).all()):
        raise ValueError("calibration requires a convex combination")
    return w


def extend(fields):
    return np.concatenate((fields, np.tensordot(weights(), fields, axes=1)[None]), axis=0)


def factory(h0, goal, anchor, first, z):
    """Freeze scenario benchmarks before the first simplex call of stage two."""
    drift = extend(z-z[0])
    y = h0+(first-anchor)
    base = losses(y[None]+drift[:, None], goal).min(axis=1)

    def score(f):
        costs = losses((f+drift)[:, None], goal)[:, 0]
        return float(np.max(costs-base))

    return score, base


def source_signature(work):
    init(work)
    names = ["port_search", "port_maps", "band_rule", "band_conserve", "limit_search", "limit_ports"]
    record = {n: hashlib.sha256(Path(__file__).with_name(n+".py").read_bytes()).hexdigest() for n in names}
    if not (work/"catalog"/"deployed.npy").is_file():
        prepare(work)
    for name in ("deployed.npy", "geometry.npz"):
        record[name] = hashlib.sha256((work/"catalog"/name).read_bytes()).hexdigest()
    file = work/"limit_sources.json"
    if file.is_file():
        if json.loads(file.read_text()) != record:
            raise ValueError("search source or catalog changed")
    else:
        dump(file, record)


def generate(task):
    work, dev, matched, stage = task
    name = label(dev, matched)
    root = stage+"_"+name
    if (work/(root+"_menu.json")).is_file():
        return
    z = Responses(work, dev)
    info = {}

    def observe(folder, device, sid, p, m):
        if info or m != 20:
            raise RuntimeError("only one M20 anchor allowed in search")
        key = geometry_id(sid, p)
        hit = (folder/f"snap_20_{key}.npz").is_file()
        h, met = measure(folder, device, (sid, p), m)
        info.update(anchor=key)
        if stage == "early":
            t = perf_counter()
            info["z"] = np.stack([z.at((sid, p), m) for m in MESH])
            info["elapsed"] = perf_counter()-t
        return h, met, hit

    def refine(h0, goal, anchor, first):
        score, base = factory(h0, goal, anchor, first, info["z"])
        info["benchmarks"] = base.tolist()
        return score

    search((work, dev, matched), design=proposed, prefix=stage+"_", observation=observe,
           refine=refine if stage == "early" else None)
    folder = work/(root+"_menu.json")
    meta = json.loads(folder.read_text())
    if info.pop("anchor") != meta["rows"][0]["key"]:
        raise ValueError("inconsistent anchor")
    info.pop("z", None)
    meta["generation"] = dict(stage=stage, **info)
    dump(folder, meta)


def menu(work, dev, matched, stage):
    root = stage+"_"+label(dev, matched)
    data = json.loads((work/(root+"_menu.json")).read_text())
    if data["generation"]["stage"] != stage:
        raise ValueError("incomplete search")
    with np.load(work/(root+"_menu.npz")) as f:
        arrays = dict(f)
    shell = masks(archived_workflow(work)[2], dev)[1]
    db = catalog(work)[0]
    layouts = [rebuild(db, shell, ids) for ids in arrays["idx"]]
    if [geometry_id(*l) for l in layouts] != [a["key"] for a in data["rows"]]:
        raise ValueError("incorrect layout")
    return data, arrays, layouts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    root = args.work.resolve()
    source_signature(root)
    tasks = [(root, d, b, s) for d, b in ARMS for s in STAGES]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(generate, tasks))
