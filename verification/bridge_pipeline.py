"""Reproduce the fixed-budget pointwise experiment with fresh, isolated caches."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from .bridge_model import ARMS, folder


def plan(root, workers, large):
    cloak = root.with_name(root.name+"_cloak")
    gain = root.with_name(root.name+"_gain")
    small = min(workers, 2)
    for task in ("bridge_gain_fields", "bridge_gain_regions"):
        yield task, "--root", gain, "--workers", small
    yield "bridge_gain", "--root", gain
    yield "bridge_gain_plot",
    yield "bridge_cloak_fields", "--root", cloak, "--workers", small
    yield "bridge_cloak", "--root", cloak, "--qa"
    yield "bridge_cloak_segment",
    yield "bridge_cloak_plot",
    yield "bridge_tol",
    yield "bridge_tol_plot",
    yield "bridge_library", root, "--workers", workers
    for arm in ARMS:
        yield "bridge_search", root, "--arms", arm, "--workers", workers
    yield "bridge_local", "--base", root, "--root", cloak, "--workers", small
    yield "bridge_batch", root, "--workers", large
    yield "bridge_probe", root, "--workers", small
    yield "bridge_archive", root, "--workers", workers
    yield "bridge_holdout", root, "--workers", large
    yield "bridge_replay", root, "--workers", workers
    yield "bridge_panel", root
    yield "bridge_comp",
    yield "bridge_gap",
    yield "bridge_analysis",
    yield "bridge_outside", root, "--workers", large
    yield "bridge_scrutiny",
    yield "plot_bridge",


def execute(root, workers, large, dry=False):
    if min(workers, large) < 1:
        raise ValueError("Positive worker counts required")
    if not dry:
        paths = [root, root.with_name(root.name+"_cloak"), root.with_name(root.name+"_mac"),
                 root.with_name(root.name+"_local"), root.with_name(root.name+"_outside"),
                 root.with_name(root.name+"_gain"), root.with_name(root.name+"_holdout"),
                 *(folder(root, a) for a in ARMS)]
        for path in paths:
            if path.exists() and (not path.is_dir() or any(path.iterdir())):
                raise ValueError(f"Nonempty path {path}. Use a new name or resume individual steps.")
        for name in ("Coop1", "Coop1_fixed", "Coop1_coop", "Coop1_peak", "Coop1_second",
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
