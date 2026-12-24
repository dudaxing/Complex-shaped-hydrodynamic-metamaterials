"""A fourth proposal per device with fresh field corrections at a measured point."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
from .balance_select import (measure, predictions, rank, load, save, PRIORITY, SLOTS,
                             MESHES, SOURCES, pending, archived_workflow)
from .balance_search import run


def seed(d, front):
    return min((q for q in front if q["tag"] in SLOTS), key=lambda q: rank(d, q, "balanced"))


def refine(args):
    root, d, wait = args
    start = time.monotonic()
    path = root/f"short_{d}.npz"
    while not path.exists() or pending(root/"trials", load(path), MESHES, SOURCES):
        if not wait or time.monotonic()-start > 5400:
            raise FileNotFoundError(d)
        time.sleep(8)
    archived_workflow(root/"trials")
    pairs, samples, rows = measure(root, d, False)
    tag = seed(d, rows)["tag"]
    print(d, [(r["tag"], r["N"], r["W"], r["max_ratio"]) for r in rows if r["tag"] in SLOTS],
          "feedback", tag, flush=True)
    run((root, d, "local"), (tag, pairs[d, tag], [q for q in samples if q["tag"] == tag]))
    layouts, records, *_ = predictions(root, d, True)
    q, = [q for q in records if q["slot"]]
    print("local", d, q["label"], q["N"], q["W"], q["max_ratio"], flush=True)
    save(root/f"update_{d}.npz", {(d, "local"): layouts[d, q["label"]]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--devices", nargs="+", choices=PRIORITY, default=PRIORITY)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(refine, [(args.root.resolve(), d, args.wait) for d in args.devices]))
