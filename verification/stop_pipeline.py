"""Serial stage ordering, optional process-level parallelism inside the expensive stages."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def plan(base,workers,large):
    high=base.with_name(base.name+"_high")
    yield "stop_history",
    yield "stop_history_plot",
    yield "stop_spatial_fields",base.parent
    yield "stop_spatial_report",
    yield "stop_spatial_plot",
    yield "stop_generate",base,"--workers",workers
    yield "stop_batch",base,"--workers",large
    yield "stop_archive",base,"--workers",workers
    yield "stop_replay",base,"--workers",workers
    yield "stop_panel",base
    yield "stop_study","--stage","lock"
    yield "stop_truth",base,"--workers",large
    yield "stop_truth",base,"--mode","publish"
    for stage in ("lower","extended_50","extended_60"):
        yield "stop_high_campaign",high,"--stage",stage,"--workers",1
    yield "stop_high","--root",high
    yield "stop_high_plot",
    yield "stop_study",
    yield "stop_certify",
    yield "stop_diagnostics",
    extra=base.with_name(base.name+"_extra")
    yield "stop_extra_mac",extra,"--workers",1
    yield "stop_peak_mac",extra,"--workers",1
    yield "stop_rotator",extra,"--workers",1
    yield "stop_extra","--root",extra
    yield "plot_stop",
    yield "stop_study","--stage","manifest"


def execute(base,workers,large,dry):
    if min(workers,large)<1:
        raise ValueError("Positive worker counts required")
    if not dry:
        for tail in ("","_training","_vault","_high","_extra"):
            path=base.with_name(base.name+tail)
            if path.exists() and (not path.is_dir() or any(path.iterdir())):
                raise ValueError(f"Select an empty root or resume modules individually: {path}")
        for name in ("Active1","Active1_mac","Active1_audit","Bridge1","Joint1","Reserve1"):
            if not (base.parent/name).is_dir():
                raise FileNotFoundError(base.parent/name)
    env={**os.environ,"OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
    for name,*args in plan(base,workers,large):
        command=[sys.executable,"-B","-m","verification."+name,*map(str,args)]
        print(subprocess.list2cmdline(command),flush=True)
        if not dry:
            subprocess.run(command,env=env,check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--mac-workers",type=int,default=2)
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    execute(a.base.resolve(),a.workers,a.mac_workers,a.dry_run)
