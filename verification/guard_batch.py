"""Run the same direct experiments per device. Parent and child imports stay isolated."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
from .guard_model import PRIORITY, STARTS
from .guard_select import pack, decide, MESHES, SOURCES, load
from .fab_mac import pending, task
from .joint_select import EXTRA
from .neighbor_fields import archived_workflow


def run(root, workers, phase, devices, wait):
    folder = root/("trials" if phase == "front" else "checks")
    folder.mkdir(exist_ok=True, parents=True)
    archived_workflow(root/"trials")
    with ProcessPoolExecutor(workers) as pool:
        for d in devices:
            paths = ([root/f"run_{d}_{v}.json" for v in STARTS] if phase == "front"
                     else [root/f"best_{d}.npz"])
            start = time.monotonic()
            while not all(p.is_file() for p in paths):
                if not wait or time.monotonic()-start > 3600:
                    raise FileNotFoundError(paths)
                time.sleep(5)
            designs = pack(root, d) if phase == "front" else load(paths[0])
            sources = SOURCES if phase == "front" else EXTRA
            jobs = pending(folder, designs, MESHES, sources)
            jobs.sort(key=lambda x: -x[-1]["mesh"])
            print(phase, d, len(jobs), "pending", flush=True)
            list(pool.map(task, jobs))
            if pending(folder, designs, MESHES, sources):
                raise RuntimeError("Incomplete direct outputs")
            if phase == "front":
                decide(root, d)
            print(phase, d, "complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=("front", "checks"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--devices", choices=PRIORITY, nargs="+", default=PRIORITY)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    run(a.root.resolve(), a.workers, a.phase, a.devices, a.wait)
