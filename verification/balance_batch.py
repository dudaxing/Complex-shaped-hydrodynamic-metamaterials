"""Whole-array job batches. Each phase uses one directory for the pinned V6 import."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
from .balance_select import pack, decide, MESHES, SOURCES, load, PRIORITY, STARTS
from .fab_mac import pending, task
from .joint_select import EXTRA
from .neighbor_fields import archived_workflow


def run(root, workers, phase, devices, wait):
    folder = root/("checks" if phase == "checks" else "trials")
    folder.mkdir(exist_ok=True, parents=True)
    archived_workflow(folder)
    work = []
    with ProcessPoolExecutor(workers) as pool:
        for d in devices:
            paths = ([root/f"run_{d}_{v}.json" for v in STARTS] if phase == "front"
                     else [root/(("update_" if phase == "local" else "best_")+d+".npz")])
            start = time.monotonic()
            while not all(p.is_file() for p in paths):
                if not wait or time.monotonic()-start > 5400:
                    raise FileNotFoundError(paths)
                time.sleep(3)
            designs = pack(root, d) if phase == "front" else load(paths[0])
            sources = EXTRA if phase == "checks" else SOURCES
            jobs = pending(folder, designs, MESHES, sources)
            jobs.sort(key=lambda j: (j[-1]["tag"], j[-1]["state"], -j[-1]["mesh"]))
            print(phase, d, len(jobs), "pending", flush=True)
            work.append((d, designs, [pool.submit(task, job) for job in jobs]))
        for d, designs, futures in work:
            for f in futures:
                f.result()
            if pending(folder, designs, MESHES, sources):
                raise RuntimeError("Incomplete direct outputs")
            if phase == "local":
                decide(root, d)
            (root/f"{phase}_done_{d}").write_text("done", encoding="ascii")
            print(phase, d, "complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=("front", "local", "checks"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--devices", choices=PRIORITY, nargs="+", default=PRIORITY)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    if len(set(a.devices)) != len(a.devices):
        p.error("Repeated devices")
    run(a.root.resolve(), a.workers, a.phase, a.devices, a.wait)
