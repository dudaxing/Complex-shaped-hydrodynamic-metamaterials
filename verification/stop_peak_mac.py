"""Complete the two-source peak check for the rotator after the gate decomposition."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
from time import perf_counter
import numpy as np
from . import active_mac as mac
from .stop_model import DATA, frozen, load


def requests(root):
    d,s="comp_rot","plus5"
    pool={**frozen(),**load(DATA/"stop_shortlist.npz")}
    digest=hashlib.sha256(mac.identity().encode())
    digest.update(Path(__file__).read_bytes().replace(b"\r\n",b"\n"))
    for v in (mac.BG,"inc","best","seek","guard","refine"):
        pair=mac.fp.uniform() if v==mac.BG else pool[d,v]
        _,_,meta=mac.job(root,d,v,pair,40,s)
        for m in (50,60):
            yield mac.location(root,m,s,(d,v)),pair,dict(meta,mesh=m,case=s,identity=digest.hexdigest())


def check(item):
    path,pair,q=item
    target,=[x for x in requests(path.parent) if path==x[0]]
    if q!=target[2] or mac.geometry_id(*pair)!=q["key"]:
        raise ValueError("Wrong peak control")
    with np.load(path,allow_pickle=False) as f:
        mac.validate(f,q)
        return f["fields"],dict(device=q["device"],variant=q["tag"],
            **{k:f[k].item() for k in ("mesh","source","case","key","identity","field_sha256","map_sha256",
                          "ndof","nnz","sealed","seconds","peak_mib","samples","depth_um","drag","pardiso")},
            residual=float(max(f["residuals"])))


def run(item):
    from .tol_geometry import ProcessWall
    path,pair,q=item
    if not path.exists():
        micro=mac.archived_workflow(path.parent)[0]
        start=perf_counter()
        wall=ProcessWall(micro,*q["geometry"],samples=mac.SAMPLES)
        result=mac.direct(wall,pair,q["mesh"],q["drag"])
        result.update(q,seconds=perf_counter()-start,field_sha256=mac._hash(result["fields"]))
        mac.validate(result,q)
        mac.persist(path,**result)
        print("done",path.name,round(result["seconds"],2),result["ndof"],flush=True)
    return check(item)[1]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    root=a.root.resolve()
    mac.initialize(root)
    with ProcessPoolExecutor(a.workers) as executor:
        list(executor.map(run,requests(root)))
