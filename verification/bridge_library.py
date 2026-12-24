"""Precompute the two additional R6 libraries in an isolated cache."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .joint_catalog import domain, blocks, archived_workflow, persist
from .fab_catalog import condense, library, signature
from .fab_search import loadlib
from .coop_model import ORDER, MESHES

ADDED = ("mix_plus_1640", "plus2")
MIX, SHELL = "mix_plus_1640_0", "plus2_shell"


def system(base, dev, m, s, sig, key):
    if s not in ADDED:
        return blocks(base.parent/"Joint1", dev, m, s, sig)
    return loadlib(base, dev, m, s, key)


def build(base, workers):
    archived_workflow(base)
    jobs = []
    for d in ORDER:
        sid, params = domain(base.parent/"Joint1", d)[:2]
        path = library(base, d)
        if not path.is_file():
            persist(path, sid=sid, params=params)
        with np.load(path) as f:
            if signature(f["sid"], f["params"]) != signature(sid, params):
                raise ValueError("Stale domain")
        jobs.extend((base, d, m, s) for s in ADDED for m in reversed(MESHES))
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(condense, jobs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    build(a.base.resolve(), a.workers)
