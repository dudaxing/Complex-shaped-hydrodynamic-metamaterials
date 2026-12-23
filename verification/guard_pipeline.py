"""Serial reproduction of the guarded study. Distinct processes isolate the pinned V6 modules."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from .fab_archive import write_npz
from .guard_model import PRIORITY
from .guard_select import predictions, DATA


def split(root, index):
    pairs = {k: pair for d in PRIORITY for k, pair in predictions(root, d, index == 2)[0].items()}
    if len(pairs) != (252 if index == 1 else 78):
        raise ValueError("Missing candidates")
    write_npz(root/f"phase{index}.npz", pairs)


def plan(root, workers, large):
    def qa(i):
        yield "guard_pipeline", root, "--split", i
        yield "fab_qa", root/f"phase{i}.npz", root/f"qa{i}.csv", "--workers", min(workers, 3)
    yield "guard_search", root, "--workers", workers
    yield from qa(1)
    yield "guard_batch", root, "front", "--workers", large
    yield "guard_refine", root, "search"
    yield "guard_archive", root, "menu"
    yield from qa(2)
    yield "guard_archive", root, "quality"
    yield "guard_refine", root, "verify", "--workers", large
    yield "guard_archive", root, "direct"
    yield "fab_qa", DATA/"guard_winners.npz", DATA/"guard_winner_qa.csv", "--workers", min(workers, 2)
    for d in PRIORITY:
        yield "guard_replay", root, "--devices", d, "--workers", workers
    yield "guard_replay", root, "--phase", "archive", "--devices", *PRIORITY
    yield ("fab_mac", DATA/"guard_winners.npz", root/"repeat", "--meshes", 40,
           "--states", "mix_minus_1560_0", "--workers", large)
    yield "guard_repeat", root
    yield "guard_analysis",
    yield "plot_guard",


def execute(root, workers, large, dry=False):
    if min(workers, large) < 1:
        raise ValueError("Positive worker counts required")
    if not dry:
        if root.exists() and any(root.iterdir()):
            raise ValueError("Reproduce into a new directory or resume with individual commands")
        for name in ("Joint1", "JointB", "Fab1", "Tol_v1", "Tol_direct", "Tol_cloak40", "Tol_joint"):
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
    p.add_argument("--split", type=int, choices=(1, 2))
    a = p.parse_args()
    if a.split and not a.dry_run:
        split(a.root.resolve(), a.split)
    else:
        execute(a.root.resolve(), a.workers, a.mac_workers, a.dry_run)
