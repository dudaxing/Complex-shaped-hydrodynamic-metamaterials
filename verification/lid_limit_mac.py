"""Pinned four-grid study extension. Run with one PARDISO worker, one MKL thread."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import fab_mac as fm
from . import restore_mac as rm
from .stop_model import load, DATA

D = "comp_rot"
TAGS = (rm.BG, "fab", "coupled0", "guard", "inc")
FINE = (70, 80)


@lru_cache(None)
def geometries():
    fresh = load(DATA / "restore_designs.npz")
    designs = {tag: (fresh[D, tag] if tag in ("coupled0", "guard", "inc")
                     else rm.layout(None, D, tag)) for tag in TAGS}
    if fm.geometry_id(*designs["coupled0"]) != (
            "0aee2dad4de26ad64850b064a4ce9469356fc2582a7ede831b0acaa0f2b6bd8b"):
        raise ValueError("Layout U0 changed")
    return designs


def request(root, tag, mesh, depth):
    pair = geometries()[tag]
    if depth not in (1600, 1680):
        raise ValueError("Unexpected board spacing")
    state = "nominal" if depth == 1600 else "d1680"
    meta = dict(device=D, tag=tag, mesh=mesh, state=state, key=fm.geometry_id(*pair),
                identity=fm.fingerprint(), **fm.specification("nominal"))
    meta.update(height_um=depth, gap_um=0, drag=12./(depth/800.)**2)
    return fm.location(root, mesh, state, (D, tag)), pair, meta


def read(root, tag, mesh, depth):
    path, _, meta = request(root, tag, mesh, depth)
    with np.load(path, allow_pickle=False) as f:
        x = dict(f)
    fm.validate(x, meta)
    return x


def compute(root, meshes, tags, depth):
    root.mkdir(exist_ok=True, parents=True)
    for mesh in meshes:
        for tag in tags:
            job = request(root, tag, mesh, depth)
            if not job[0].is_file():
                fm.task(job)
            x = read(root, tag, mesh, depth)
            print("checked", mesh, tag, int(x["ndof"]), round(float(x["peak_mib"])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--meshes", type=int, nargs="+", default=FINE)
    p.add_argument("--tags", choices=TAGS, nargs="+", default=TAGS)
    p.add_argument("--depths", type=int, nargs="+", choices=(1600, 1680), default=(1600, 1680))
    a = p.parse_args()
    for depth in a.depths:
        compute(a.root.resolve(), a.meshes, a.tags, depth)

