"""Reproduce the manufacturing stage from the prior full tolerance controls."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from .fab_generate import P0, ORDER, load, save
from .fab_panel import DIRECT
from .tol_response import DATA


def run(root, workers, large, dry=False):
    def call(module, *args):
        command = [sys.executable, "-B", "-m", "verification.fab_"+module, *map(str, args)]
        print(subprocess.list2cmdline(command), flush=True)
        if not dry:
            subprocess.run(command, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                                         "OPENBLAS_NUM_THREADS": "1"}, check=True)

    if not dry:
        if any(not (root.parent/d).is_dir() for d in ("Tol_v1", "Tol_direct", "Tol_cloak40", "Tol_joint")):
            raise FileNotFoundError("Recreate the sibling tolerance control folders before optimizing")
        if root.exists() and any(root.iterdir()):
            raise ValueError("Use an empty run directory to avoid mixing catalogues")
        root.mkdir(parents=True, exist_ok=True)
    rest = tuple(d for d in ORDER if d not in P0)
    for work, devices in ((root, P0), (root/"others", rest)):
        call("generate", work, "--devices", *devices, "--workers", workers)
        call("mac", work/"project.npz", root/"anchors", "--workers", large, "--states", "nominal")
        call("catalog", work, "--devices", *devices, "--workers", workers)
        call("search", root, "--devices", *devices, "--workers", workers)
        call("select", root, "pack", "--devices", *devices)
        for dev in devices:
            call("mac", root/f"trial_{dev}.npz", root/"trials", "--states", "nominal", "--workers", large)
            call("select", root, "rank", "--devices", dev)
            best = root/f"best_{dev}.npz"
            call("mac", best, root/"checks", "--workers", large, "--states", *DIRECT[1:])
            call("replay", best, root/f"replay_{dev}", "--devices", dev, "--workers", workers)
    if not dry:
        save(root/"all.npz", {**load(root/"project.npz"), **load(root/"others"/"project.npz")})
    call("kernel", root)
    call("archive", root, "--phase", "full")
    for path, name in ((root/"all.npz", "project"), (DATA/"fab_candidates.npz", "candidates"),
                       (DATA/"fab_winners.npz", "winner")):
        call("qa", path, DATA/f"fab_{name}_qa.csv", "--workers", min(2, workers))
    call("panel", root)
    call("compare")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--mac-workers", type=int, default=2)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if min(args.workers, args.mac_workers) < 1:
        p.error("Worker counts must be positive")
    run(args.root, args.workers, args.mac_workers, args.dry_run)
