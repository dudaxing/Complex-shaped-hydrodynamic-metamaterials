"""Serial reproduction of the competing-failure study. Distinct processes isolate the pinned V6 modules."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from .balance_model import DATA


def plan(root, workers, large):
    yield "balance_model", root
    yield "balance_comp", "--root", root
    yield "balance_comp_plot",
    diagnostics = root.with_name(root.name+"_nom")
    yield "balance_nom_fields", "--root", diagnostics, "--workers", min(workers, 2)
    yield "balance_nom", "--root", diagnostics, "--qa"
    yield "balance_nom_plot",
    yield "balance_search", root, "--workers", workers
    yield "balance_probe", root, "--workers", min(workers, 2)
    yield "balance_probe", root, "--workers", min(workers, 2), "--fine"
    yield "balance_batch", root, "front", "--workers", large
    yield "balance_feedback", root, "--workers", min(workers, 3)
    yield "balance_archive", root, "menu"
    yield "fab_qa", DATA/"balance_candidates.npz", root/"qa.csv", "--workers", workers
    yield "balance_archive", root, "quality"
    for phase in ("local", "checks"):
        yield "balance_batch", root, phase, "--workers", large
    yield "balance_archive", root, "direct"
    yield "balance_comp", "--root", root, "--winner"
    yield "balance_continuous", root
    yield "fab_qa", DATA/"balance_winners.npz", DATA/"balance_winner_qa.csv", "--workers", workers
    yield "balance_replay", root, "--workers", workers
    yield "balance_replay", root, "--phase", "archive"
    yield "balance_weights",
    yield "balance_analysis",
    yield "plot_balance",


def execute(root, workers, large, dry=False):
    if min(workers, large) < 1:
        raise ValueError("Positive worker counts required")
    if not dry:
        for path in (root, root.with_name(root.name+"_nom")):
            if path.exists() and (not path.is_dir() or any(path.iterdir())):
                raise ValueError(f"Reproduce into an empty directory or resume individual steps: {path}")
        for name in ("Guard1", "Joint1", "JointB", "Fab1", "Tol_v1", "Tol_direct", "Tol_cloak40", "Tol_joint"):
            if not (root.parent/name).is_dir():
                raise FileNotFoundError(root.parent/name)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    for name, *args in plan(root, workers, large):
        command = [sys.executable, "-B", "-m", "verification."+name, *map(str, args)]
        print(subprocess.list2cmdline(command), flush=True)
        if not dry:
            subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--mac-workers", type=int, default=2)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    execute(a.root.resolve(), a.workers, a.mac_workers, a.dry_run)
