"""M35 external validation restricted to the legacy and robust winners."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from .grid_panel import NAMES, audit, keys
from .neighbor_fields import DATA, archived_workflow, bind, reference

HOLD = 35


def winners(work, method):
    if method == "legacy":
        cases = json.loads((DATA/"band_extra_results.json").read_text())["cases"]
    found = {}
    for name in NAMES:
        if method == "legacy":
            v = cases[name]["validation"]
        elif method == "robust":
            v = json.loads((work/(name+"_aligned_grid_choices.json")).read_text())["methods"][method]
        else:
            raise ValueError(method)
        i = v["selected"]
        if keys(name)[i] != v["key"]:
            raise ValueError("winner identity differs from the archived menu")
        found[name] = i
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--method", choices=("legacy", "robust", "both"), default="both")
    args = p.parse_args()
    work = args.work.resolve()
    bind(work)
    archived_workflow(work)
    reference(work, HOLD)
    jobs = {}
    for method in (("legacy", "robust") if args.method == "both" else [args.method]):
        for arm, idx in winners(work, method).items():
            jobs[work, arm, idx, HOLD] = None
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(audit, jobs))


if __name__ == "__main__":
    main()
