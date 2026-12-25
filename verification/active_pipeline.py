"""Rebuild the active validation study with separate, empty caches."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def plan(root, workers, large):
    yield "active_mech_fields",root.parent
    yield "active_mech",
    yield "active_mech_plot",
    yield "active_bench",
    yield "active_bench_plot",
    yield "active_generate",root,"--workers",workers
    yield "active_batch",root,"--workers",large
    yield "active_replay",root,"--workers",workers
    yield "active_archive",root,"--workers",workers
    yield "active_panel",root
    yield "active_campaign",root,"--workers",large
    yield "active_hold",root,"--workers",large
    yield "active_hold",root,"--publish"
    yield "active_review",
    yield "plot_active",
    yield "active_review","--manifest"


def execute(root, workers, large, dry=False):
    if min(workers, large) < 1:
        raise ValueError("Positive worker counts required")
    if not dry:
        paths = [root, *(root.with_name(root.name+"_"+s) for s in ("mac","audit","training"))]
        for path in paths:
            if path.exists() and (not path.is_dir() or any(path.iterdir())):
                raise ValueError(f"Nonempty path {path}. Use a new name or resume individual steps.")
        for name in ("Reserve1","Reserve1_critical","Reserve1_followup","Reserve1_stress","Reserve1_extra",
                     "Reserve1_adaptive","Reserve1_strict","Reserve1_tangent","Bridge1", "Bridge1_holdout", "Bridge1_outside", "Bridge1_bridge", "Bridge1_zero",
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
