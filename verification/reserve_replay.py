"""Matched three-way replay with identical microblock assembly at each process state."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
from . import fab_replay as fr
from .reserve_model import ORDER, ARMS, SLOTS, MESHES, folder, read, load


def layouts(base, d):
    result = {}
    for a in ARMS:
        root = folder(base, a)
        for t in SLOTS:
            tag, = [r for r in read(root/f"front_{d}.csv") if r["tag"] == t]
            pair = load(root/f"{t}_{d}.npz")[d, t]
            if tag["key"] != fr.geometry_id(*pair):
                raise ValueError("Frozen slot mismatch")
            result[d, a+"_"+t] = pair
    return result


def run(base, d, workers):
    group = layouts(base, d)
    directory = base/("replay_"+d)
    directory.mkdir(exist_ok=True, parents=True)
    digest = fr.fingerprint()
    with ProcessPoolExecutor(workers) as pool:
        pool.submit(initialize, directory).result()
        for group_states in (fr.UNIFORM, fr.SPATIAL):
            jobs = [(directory, m, s, group, digest) for s in group_states for m in reversed(MESHES)]
            list(pool.map(fr.run, jobs))
    (base/f"replayed_{d}").write_text("verified", encoding="ascii")


def initialize(root):
    fr.archived_workflow(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--devices", choices=ORDER, nargs="+", default=ORDER)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    base = args.base.resolve()
    if args.workers < 1 or len(set(args.devices)) != len(args.devices):
        p.error("Distinct devices and a positive worker count required")
    for d in args.devices:
        while not all((folder(base, a)/f"selected_{d}").is_file() for a in ARMS):
            if not args.wait:
                raise FileNotFoundError(d)
            time.sleep(8)
        print("replaying", d, flush=True)
        run(base, d, args.workers)
        print("replayed", d, flush=True)
