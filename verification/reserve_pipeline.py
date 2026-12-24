"""Reproduce the fixed-budget pointwise experiment with fresh, isolated caches."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from .reserve_model import ARMS, folder


def plan(root, workers, large):
    small = min(workers, 2)
    yield "reserve_block_study", "--base", root.parent/"Bridge1", "--workers", small
    for arm in ARMS:
        yield "reserve_search", root, "--arms", arm, "--workers", workers
    yield "reserve_block_menu", "--base", root, "--workers", small
    yield "reserve_batch", root, "--workers", large
    yield "reserve_critical", root, "--workers", large
    yield "reserve_critical_moments", root
    yield "reserve_zero_mac", root, "--workers", min(2, large)
    yield "reserve_zero_plus", root, "--workers", min(2, large)
    yield "reserve_zero",
    yield "reserve_zero_plot",
    yield "reserve_archive", root, "--workers", workers
    yield "reserve_block_trace", root
    yield "reserve_extra", root, "--workers", large
    yield "reserve_replay", root, "--workers", workers
    yield "reserve_panel", root
    yield "reserve_gap",
    yield "reserve_analysis",
    yield "reserve_policy",
    yield "reserve_critical_compare",
    yield "reserve_stress", root, "--workers", large
    yield "reserve_recheck",
    yield "reserve_followup", root, "--workers", large
    yield "reserve_duel",
    yield "plot_reserve",
    yield "reserve_analysis", "--manifest"


def execute(root, workers, large, dry=False):
    if min(workers, large) < 1:
        raise ValueError("Positive worker counts required")
    if not dry:
        paths = [root, *(root.with_name(root.name+"_"+s) for s in ("mac","extra","critical","zero","stress","followup")),
                 *(folder(root, a) for a in ARMS)]
        for path in paths:
            if path.exists() and (not path.is_dir() or any(path.iterdir())):
                raise ValueError(f"Nonempty path {path}. Use a new name or resume individual steps.")
        for name in ("Bridge1", "Bridge1_holdout", "Bridge1_outside", "Bridge1_bridge", "Bridge1_zero",
                     "Bridge1_plain", "Coop1", "Coop1_fixed", "Coop1_coop", "Coop1_peak", "Coop1_second",
                     "Coop1_shell", "Coop1_plus", "Floor1_full", "Floor1_free", "Floor1_five", "Balance1", "Guard1", "Joint1", "JointB", "Fab1", "Tol_v1", "Tol_direct", "Tol_cloak40", "Tol_joint"):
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
