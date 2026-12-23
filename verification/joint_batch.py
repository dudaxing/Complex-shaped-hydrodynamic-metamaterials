"""Execute the same direct-solve and replay budgets for every device (after R6 search)."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import time
from .fab_generate import load, ORDER
from .fab_mac import pending, task
from .neighbor_fields import archived_workflow
from .joint_select import pack, rank, EXTRA, SOURCES, MESHES, VARIANTS


def ready(path, wait):
    if not path.is_file():
        if not wait:
            raise FileNotFoundError(path)
        start = time.monotonic()
        while not path.is_file():
            time.sleep(3)
            if time.monotonic()-start > 2400:
                raise TimeoutError(path)


def solve(root, devices, workers, mode, wait):
    folder = root/("trials" if mode == "front" else "checks")
    folder.mkdir(exist_ok=True)
    archived_workflow(folder)
    with ProcessPoolExecutor(workers) as pool:
        for dev in devices:
            if mode == "front":
                for v in VARIANTS:
                    ready(root/f"run_{dev}_{v}.json", wait)
                pack(root, dev)
                designs = load(root/f"short_{dev}.npz")
                states = SOURCES
            else:
                ready(root/f"best_{dev}.npz", wait)
                designs = load(root/f"best_{dev}.npz")
                states = EXTRA
            jobs = pending(folder, designs, MESHES, states)
            jobs.sort(key=lambda j: -j[-1]["mesh"])
            print(mode, dev, len(jobs), "pending", flush=True)
            list(pool.map(task, jobs))
            if pending(folder, designs, MESHES, states):
                raise RuntimeError(f"Incomplete {dev} direct records")
            if mode == "front":
                rank(root, dev)
            print(mode, dev, "complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("front", "checks"))
    p.add_argument("--devices", nargs="+", choices=ORDER, default=ORDER)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    solve(args.root.resolve(), args.devices, args.workers, args.mode, args.wait)
