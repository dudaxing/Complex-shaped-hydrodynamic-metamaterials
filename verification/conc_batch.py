"""Whole-concentrator batch. Task fields are d, v, M, plate spacing, gap, Z."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
import time

CASES = (("circ_conc", "cad"), ("comp_conc", "cad"),
         ("uniform", "bg"), ("circ_conc", "fab"), ("comp_conc", "fab"))
SUPPORT = ((8, 1), (10, 1), (12, 1), (16, 1), (8, 2))


def label(d, v, m, t, g, z):
    p = "bg" if v == "bg" else d+"_"+v
    return f"{p}_M{m}_H{t}_G{g}_Z{z}"


def campaign(support=SUPPORT):
    for m, z in support:
        for t, g in ((1600, 0), (1600, 160), (1760, 160)):
            if z == 1 and (not g or t == 1760):
                for d, v in CASES:
                    yield d, v, m, t, 0, 0
            for d, v in CASES:
                yield d, v, m, t, g, z


def archived(job):
    d, v, m, t, g, z = job
    return (v != "cad" and (t == 1600 and g in (0, 160) or
                            (t == 1680 and g == 0 and m in (10, 12))) and
            ((m, z) in SUPPORT or z == 0 and (m, 1) in SUPPORT))


def extended():
    """Full matrix, including the checks between the endpoints and finer nominal pairs."""
    yield from campaign()
    for t, g, z in ((1680, 0, 0), (1600, 80, 1), (1680, 80, 1)):
        for d, v in CASES:
            yield d, v, 10, t, g, z
    for m in (20, 30):
        for z in (0, 1):
            for d, v in CASES:
                yield d, v, m, 1600, 0, z
    for m, z in ((12, 2), (8, 3)):
        for d, v in CASES:
            yield d, v, m, 1600, 0, z


def independent_blank(job):
    return job[:5] == ("uniform", "bg", 8, 1600, 0) and job[-1] in (0, 1)


def cost(job):
    m, g, z = job[2], job[4], job[5]
    mb = 0.8 if not z else ((6 if z == 1 else 14) if g else 1.5*z)
    return 0.65+mb*(m/8)**2.28


def run(out, jobs, workers, threads, budget):
    out = out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    queue = [(job, False) for job in jobs if not (out/(label(*job)+".npz")).exists()]
    if len(set(queue)) != len(queue) or any(cost(j) > budget for j, _ in queue):
        raise ValueError("Duplicate job or insufficient memory budget")
    active = {}
    failures = []
    env = dict(os.environ, MKL_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS="1", MKL_DYNAMIC="FALSE")
    while queue or active:
        for p in list(active):
            if p.poll() is None:
                continue
            j, rev = active.pop(p)
            print("exit", p.returncode, label(*j), rev, flush=True)
            if p.returncode:
                if j[-1] and not rev:
                    queue.append((j, True))
                else:
                    failures.append(j)
        available = budget-sum(cost(j) for j, _ in active.values())
        while len(active) < workers:
            idx = next((i for i, (j, _) in enumerate(queue) if cost(j) <= available), None)
            if idx is None:
                break
            job, rev = queue.pop(idx)
            cmd = [sys.executable, "-u", "-B", "-m", "verification.conc_solve",
                   str(out), *map(str, job)] + (["--reverse"] if rev else [])
            name = label(*job)
            with (out/(name+".log")).open("a") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            active[proc] = (job, rev)
            available -= cost(job)
            print("started", proc.pid, name, rev, flush=True)
        time.sleep(.5)
    if failures:
        raise RuntimeError(f"Failed jobs {failures}")
    print("complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--memory", type=float, default=36)
    p.add_argument("--redo-controls", action="store_true")
    p.add_argument("--extended", action="store_true",
                   help="Include intermediate gaps, nominal M20/M30 and two duplicate blanks")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    jobs = [j for j in (extended() if a.extended else campaign())
            if a.redo_controls or not archived(j) or a.extended and independent_blank(j)]
    if a.list:
        for j in jobs:
            print(label(*j), round(cost(j), 2))
    else:
        if min(a.workers, a.threads) < 1:
            p.error("need a positive number of workers and threads")
        run(a.output, jobs, a.workers, a.threads, a.memory)
