"""Run the independent whole-device campaign, one factorization per process.

python -B -m verification.lid_full_batch --list
python -B -m verification.lid_full_batch --threads 3
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from . import lid_full_audit as audit


def commands(root,meshes=None,live=None):
    # A gap=0 process also materializes the same-grid planar control.
    for d,v,m,g,l,h,k in audit.series():
        if not l or (meshes and m not in meshes):
            continue
        role="lid_full_reverse" if (d,v,m,g,l,h) in audit.REVERSE else "lid_full"
        cmd=[sys.executable,"-B","-u","-m","verification."+role,
             "--root",str(root),"--device",d,"--tag",v,"--mesh",str(m),
             "--gap",str(g),"--level",str(l),"--depth",str(h)]
        if v=="adaptive" and live is not None:
            cmd+=["--live",str(live)]
        yield k,cmd


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("output/LidFull"))
    p.add_argument("--meshes",type=int,nargs="+")
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--list",action="store_true")
    p.add_argument("--live",type=Path)
    args=p.parse_args()
    if args.threads<1 or (args.meshes and set(args.meshes)-{x[0] for x in audit.SAMPLE}):
        p.error("Invalid thread count or grid")
    env=dict(os.environ,MKL_NUM_THREADS=str(args.threads),OMP_NUM_THREADS=str(args.threads),
             OPENBLAS_NUM_THREADS="1")
    for k,z in commands(args.root,args.meshes,args.live):
        print(k,flush=True)
        if not args.list:
            args.root.mkdir(parents=True,exist_ok=True)
            subprocess.run(z,env=env,check=True)
