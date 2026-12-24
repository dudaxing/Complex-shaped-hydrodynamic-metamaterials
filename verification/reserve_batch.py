"""Bounded scheduler. Each arm has private caches and a private R6 worker."""
import argparse
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import time
from .reserve_model import STARTS, ARMS, ORDER, MESHES, folder
from .reserve_search import run
from .reserve_select import freeze, decide, load, archived_workflow, target, direct, SOURCES
from .joint_select import EXTRA
from .fab_mac import task
from .reserve_fields import jobs as pending, spatial, SHELL


def feedback(root, d, arm):
    pair = load(root/f"trial_{d}.npz")[d, "trial"]
    goal = target(archived_workflow(root/"trials")[2], d)
    shots = direct(root, d, "trial", pair, goal)
    if not (root/f"run_{d}_feedback.json").exists():
        run((root, d, arm, "feedback"), ("trial", pair, shots))
    freeze(root, d, arm, True)


def compute(scratch, arm, job):
    # Give all children one immutable V6 module location. Only publish validated files.
    path, pair, meta = job
    tmp = scratch/(arm+"_"+path.name)
    if path.exists():
        raise ValueError("Concurrent writer")
    worker = spatial.work if meta['state'] == SHELL else task
    worker((tmp, pair, meta))
    tmp.replace(path)


def pipeline(base, arms, devices, workers, poll):
    scratch = base.with_name(base.name+"_mac")
    archived_workflow(scratch)
    cases = [(d, a) for d in devices for a in arms]
    stages = dict.fromkeys(cases, 0)
    waiting = {}
    queue = []
    # A fork would inherit the MAC workers' pinned V6 location.
    singles = {arm: ProcessPoolExecutor(1, mp_context=get_context("spawn")) for arm in arms}
    for arm in arms:
        for sub in ("trials", "checks"):
            (folder(base, arm)/sub).mkdir(parents=True, exist_ok=True)

    def submit_jobs(case, root, second, check):
        d, arm = case
        role, states = ("checks", EXTRA) if check else ("trials", SOURCES)
        if check:
            designs = {**load(root/f"trial_{d}.npz"), **load(root/f"refine_{d}.npz")}
        elif second:
            designs = load(root/f"refine_{d}.npz")
        else:
            designs = freeze(root, d, arm, False)
        jobs = pending(root/role, designs, states)
        jobs.sort(key=lambda j: (-j[-1]["mesh"], j[-1]["state"]))
        waiting[case] = [len(jobs), (root/role, designs, states)]
        queue.extend((case, job) for job in jobs)

    try:
        with ProcessPoolExecutor(workers) as pool:
            busy = {}
            while any(k < 6 for k in stages.values()):
                for case in cases:
                    d, arm = case
                    root = folder(base, arm)
                    i = stages[case]
                    if i == 6:
                        continue
                    if i == 0:
                        if not all((root/f"run_{d}_{v}.json").exists() for v in STARTS):
                            if poll:
                                continue
                            raise FileNotFoundError(case)
                        submit_jobs(case, root, False, False)
                    elif i in (1, 3, 5):
                        if waiting[case][0]:
                            continue
                        if pending(*waiting.pop(case)[1]):
                            raise ValueError("Incomplete phase")
                        if i == 5:
                            (root/f"done_{d}").write_text("verified", encoding="ascii")
                        else:
                            waiting[case] = singles[arm].submit(feedback if i == 1 else decide, root, d, arm)
                    else:
                        if not waiting[case].done():
                            continue
                        waiting.pop(case).result()
                        if i == 4:
                            (root/f"selected_{d}").write_text("verified", encoding="ascii")
                        submit_jobs(case, root, i == 2, i == 4)
                    stages[case] += 1
                    print("stage", d, arm, i+1, flush=True)
                # Keep refinements and out-of-training checks on pace with the first round.
                queue.sort(key=lambda r: (devices.index(r[0][0]), -stages[r[0]], arms.index(r[0][1])))
                while queue and len(busy) < workers:
                    case, job = queue.pop(0)
                    future = pool.submit(compute, scratch, case[1], job)
                    busy[future] = case
                if busy:
                    for job in wait(busy, timeout=4, return_when=FIRST_COMPLETED).done:
                        job.result()
                        waiting[busy.pop(job)][0] -= 1
                else:
                    time.sleep(1.)
    finally:
        for executor in singles.values():
            executor.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--devices", nargs="+", choices=ORDER, default=ORDER)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    if a.workers < 1 or any(len(x) != len(set(x)) for x in (a.arms, a.devices)):
        p.error("Require distinct devices, arms and a positive worker count")
    pipeline(a.base.resolve(), a.arms, a.devices, a.workers, a.wait)
