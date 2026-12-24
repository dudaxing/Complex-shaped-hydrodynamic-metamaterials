"""Reproduce the fixed-budget pointwise experiment with fresh, isolated caches."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from .coop_model import ARMS, folder


def plan(root, workers, large):
    cloak = root.with_name(root.name+"_cloak")
    yield "coop_gain",
    yield "coop_gain_plot",
    yield "coop_cloak_fields", "--root", cloak, "--workers", min(workers, 2)
    yield "coop_cloak", "--root", cloak, "--qa"
    yield "coop_cloak_sampling",
    yield "coop_cloak_plot",
    for arm in ARMS:
        yield "coop_search", root, "--arms", arm, "--workers", workers
    yield "coop_batch", root, "--workers", large
    yield "coop_probe", root, "--workers", min(workers, 3)
    yield "coop_archive", root, "--workers", workers
    yield "coop_replay", root, "--workers", workers
    yield "coop_panel", root
    yield "coop_analysis",
    yield "coop_gap",
    yield "coop_plus", root, "--workers", large
    yield "coop_interaction", root, "--workers", large
    yield "coop_shell", root, "--workers", large
    yield "coop_challenge",
    yield "plot_coop",


def execute(root, workers, large, dry=False):
    if min(workers, large) < 1:
        raise ValueError("Positive worker counts required")
    if not dry:
        paths = [root, root.with_name(root.name+"_cloak"), root.with_name(root.name+"_mac"),
                 root.with_name(root.name+"_plus"), root.with_name(root.name+"_second"),
                 root.with_name(root.name+"_shell"),
                 *(folder(root, a) for a in ARMS)]
        for path in paths:
            if path.exists() and (not path.is_dir() or any(path.iterdir())):
                raise ValueError(f"Nonempty path {path}. Use a new name or resume individual steps.")
        for name in ("Floor1_full", "Floor1_free", "Floor1_five", "Balance1", "Guard1", "Joint1", "JointB", "Fab1", "Tol_v1", "Tol_direct", "Tol_cloak40", "Tol_joint"):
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
