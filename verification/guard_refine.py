"""One equal-budget direct-feedback step per device, with a frozen fourth proposal."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import time
from .guard_select import (measure, decide, predictions, load, save, read, DATA, archived_workflow,
                           SLOTS, MESHES, SOURCES, pending, geometry_id, TOL)
from .guard_model import PRIORITY
from .guard_search import run
from .fab_mac import task
from .joint_select import EXTRA


def seed(front):
    return min((q for q in front if q["tag"] in SLOTS),
               key=lambda q: (max(0., float(q["max_ratio"])-1.-TOL), float(q["W"]), float(q["N"])))


def reserve(rows, excluded):
    ids = [i for i, q in enumerate(rows) if q["key"] not in excluded]
    if not ids:
        raise ValueError("No distinct local proposal")
    # If several layouts have sufficient margin, optimize W. Otherwise minimize the violation.
    return min(ids, key=lambda i: (max(0., float(rows[i]["max_ratio"])-.997),
                                   float(rows[i]["W"]), float(rows[i]["N"]), i))


def proposal(root, d):
    pairs, rows, *_ = predictions(root, d, True)
    excluded = {r["key"] for r in read(DATA/"joint_shortlist.csv") if r["device"] == d}
    excluded.update(geometry_id(*p) for p in load(root/f"short_{d}.npz").values())
    row = rows[reserve(rows, excluded)]
    return pairs[d, row["label"]], row


def search(root, d):
    # Recompute the first six rows from full fields, without reading extended evaluation data.
    short, samples, front = measure(root, d)
    tag = seed(front)["tag"]
    print("seed", d, tag, flush=True)
    # run() imports the frozen modules from the same folder used for the first six direct rows.
    run((root, d, "local"), (tag, short[d, tag], [q for q in samples if q["tag"] == tag]))
    pair, row = proposal(root, d)
    save(root/f"update_{d}.npz", {(d, "update"): pair})
    print("update", d, row["label"], row["max_ratio"], row["W"], flush=True)


def solve(pool, root, designs, sources):
    jobs = pending(root, designs, MESHES, sources)
    jobs.sort(key=lambda j: -j[-1]["mesh"])
    list(pool.map(task, jobs))
    if pending(root, designs, MESHES, sources):
        raise ArithmeticError("Incomplete direct runs")


def init_checks(path):
    archived_workflow(path)


def verify(root, d, pool, count):
    updated = load(root/f"update_{d}.npz")
    extra = proposal(root, d)
    if geometry_id(*updated[d, "update"]) != extra[1]["key"]:
        raise ValueError("Local proposal mismatch")
    solve(pool, root/"trials", updated, SOURCES)
    decide(root, d, extra)
    (root/f"picked_{d}").write_text(extra[1]["key"], encoding="ascii")
    # Separate process pool because the pinned V6 modules track their import directory.
    with ProcessPoolExecutor(count, mp_context=get_context("spawn")) as check:
        check.submit(init_checks, root/"checks").result()
        solve(check, root/"checks", load(root/f"best_{d}.npz"), EXTRA)
    (root/f"checked_{d}").write_text("done", encoding="ascii")
    print("verified", d, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=("search", "verify"))
    p.add_argument("--devices", nargs="+", choices=PRIORITY, default=PRIORITY)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    folder = a.root.resolve()
    archived_workflow(folder/"trials")
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as workers:
        for dev in a.devices:
            signal = folder/(f"best_{dev}.npz" if a.phase == "search" else f"update_{dev}.npz")
            begin = time.monotonic()
            while not signal.exists():
                if not a.wait or time.monotonic()-begin > 3600:
                    raise FileNotFoundError(signal)
                time.sleep(5)
            if a.phase == "search":
                search(folder, dev)
            else:
                verify(folder, dev, workers, a.workers)
