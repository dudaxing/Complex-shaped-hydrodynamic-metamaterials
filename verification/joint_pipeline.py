"""Serial reference order for the manufacturing-constrained joint study.

The recorded run overlapped independent device jobs. Directory names of
the predecessor caches are fixed by the archived input contracts.
"""
from pathlib import Path
import argparse
import os
import subprocess
import sys

from .fab_generate import ORDER
from .neighbor_fields import DATA


def plan(root, other, workers, large):
    yield "joint_catalog", root, "--workers", workers
    yield "joint_search", root, "--workers", workers
    yield "joint_archive", root, "--phase", "menu"
    yield "fab_qa", DATA/"joint_candidates.npz", DATA/"joint_candidates_qa.csv", "--workers", min(workers, 2)
    yield "joint_batch", root, "front", "--workers", large
    yield "joint_batch", root, "checks", "--workers", large
    yield "joint_archive", root, "--phase", "checks"
    yield "fab_qa", DATA/"joint_winners.npz", DATA/"joint_winner_qa.csv", "--workers", min(workers, 2)
    yield "joint_secondary", root, other, "prepare"
    yield "joint_secondary", root, other, "checks", "--workers", large
    for run in (root, other):
        for d in ORDER:
            yield ("joint_replay", run/f"best_{d}.npz", run/f"replay_{d}", "--devices", d,
                   "--workers", workers, "--fab", root.parent/"Fab1", "--tol", root.parent/"Tol_v1")
    yield "joint_panel", root
    yield "joint_secondary", root, other, "archive"
    yield "joint_analysis",
    yield "plot_joint",


def run(root, other, workers, large, dry):
    if root == other or root.parent != other.parent or min(workers, large) < 1:
        raise ValueError("Choose two distinct sibling folders and positive worker counts")
    if not dry:
        if any(p.exists() and any(p.iterdir()) for p in (root, other)):
            raise ValueError("Use fresh result folders. Individual commands also support partial reruns.")
        for name in ("Fab1", "Tol_v1", "Tol_direct", "Tol_cloak40", "Tol_joint"):
            if not (root.parent/name).is_dir():
                raise FileNotFoundError(root.parent/name)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    for module, *args in plan(root, other, workers, large):
        command = [sys.executable, "-B", "-m", "verification."+module, *map(str, args)]
        print(subprocess.list2cmdline(command), flush=True)
        if not dry:
            subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("other", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--mac-workers", type=int, default=2)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    run(a.root.resolve(), a.other.resolve(), a.workers, a.mac_workers, a.dry_run)
