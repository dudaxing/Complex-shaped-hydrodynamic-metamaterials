"""Independent MAC audit for the frozen three-start conservative MF-DCO menus.

This producer sees geometry only. It never ranks or reports candidate losses.
The decision code does not read these observations.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from .neighbor_fields import (DATA, archived_workflow, bind, cache_path, geometry_id,
                              mac_observation, reference)
from .port_search import ARMS, label
from .replay_neighbors import recover
from .study_lattice_mfdco import dump

STEM = "band_extra"
NAMES = tuple(label(*arm) for arm in ARMS)
GRIDS = (20, 25, 30)


@lru_cache(maxsize=1)
def geometries():
    with np.load(DATA/(STEM+"_layouts.npz"), allow_pickle=False) as a:
        return dict(a)


@lru_cache(maxsize=12)
def panel(name):
    if name not in NAMES:
        raise ValueError("unknown arm")
    return [recover(geometries(), name, j) for j in range(7)]


def keys(name):
    return [geometry_id(*row) for row in panel(name)]


def copy_raw(work, source, mesh, key):
    dest = cache_path(work, mesh, key)
    if source and not dest.exists():
        old = cache_path(source, mesh, key)
        if old.is_file():
            temp = dest.with_suffix(".partial")
            shutil.copyfile(old, temp)
            temp.replace(dest)


def prepare(work, source, meshes):
    bind(work)
    archived_workflow(work)
    if source:
        if not (source/"mac_manifest.json").is_file() or (
                json.loads((source/"mac_manifest.json").read_text()) !=
                json.loads((work/"mac_manifest.json").read_text())):
            raise ValueError("incompatible MAC source")
    for m in meshes:
        copy_raw(work, source, m, "background")
        reference(work, m)
        for name in NAMES:
            for key in keys(name):
                copy_raw(work, source, m, key)


def audit(task):
    work, name, j, m = task
    path = work/f"audit_{name}_{m}_{j}.json"
    layout = panel(name)[j]
    key = geometry_id(*layout)
    if path.is_file():
        val = json.loads(path.read_text())
        if not (val["key"] == key and val["mesh"] == m and cache_path(work, m, key).is_file()):
            raise ValueError("stale audit")
        return val
    cached = cache_path(work, m, key).is_file()
    t = perf_counter()
    _, met = mac_observation(work, name.rsplit("_", 1)[0], *layout, m)
    sec = perf_counter()-t
    val = dict(key=key, mesh=m, metrics=met, cached=cached, seconds=sec)
    dump(path, val)
    print("MAC", name, m, j, round(sec, 1), "cache" if cached else "solved", flush=True)
    return val


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--source", type=Path, help="compatible read-only raw MAC cache")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mesh", nargs="+", type=int, choices=GRIDS, default=[25, 30])
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    meshes = list(dict.fromkeys(args.mesh))
    prepare(work, args.source, meshes)
    if not args.prepare_only:
        jobs = [(work, name, i, m) for i in range(7) for name in NAMES for m in meshes]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(audit, jobs))


if __name__ == "__main__":
    main()
