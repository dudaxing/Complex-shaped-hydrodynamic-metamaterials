"""Post-census confirmation of secondary failures and the two cloak controls."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import argparse
import hashlib
from pathlib import Path
from time import perf_counter
import numpy as np
from . import active_mac as mac
from .balance_model import historic
from .stop_model import DATA, ALL, frozen, load, geometry_id
from .tol_geometry import ProcessWall

# Matched controls are part of the cost. The nominal rotator cap itself must
# be re-solved on the higher mesh, not extrapolated from the old threshold.
TESTS={
    "comp_conc":(("height1680","height1720"),("inc","best","hedge","guard","refine")),
    "comp_rot":(("nominal",),("inc","best","seek","guard","refine","fab")),
    "circ_conc":(("nominal","plus5"),("inc","best","seek","lead")),
    "circ_cloak":(("minus2","minus2_random2"),ALL)
}
GRIDS=(50,60)


@lru_cache(None)
def pool():
    return {**frozen(),**load(DATA/"stop_shortlist.npz"),("comp_rot","fab"):historic()["comp_rot","fab"]}


def requests(root):
    for d,(cases,variants) in TESTS.items():
        for case in cases:
            for v in (mac.BG,*variants):
                pair=mac.fp.uniform() if v==mac.BG else pool()[d,v]
                for m in GRIDS:
                    yield spec(root,d,v,m,case,pair)


def spec(root,d,v,m,case,pair):
    if d not in TESTS or v not in (mac.BG,*TESTS[d][1]) or m not in GRIDS or case not in TESTS[d][0]:
        raise ValueError("Outside the follow-up panel")
    _,_,meta=mac.job(root,d,v,pair,40,case)
    path=mac.location(root,m,meta["source"],(d,v))
    digest=hashlib.sha256(mac.identity().encode())
    digest.update(Path(__file__).read_bytes().replace(b"\r\n",b"\n"))
    return path,pair,dict(meta,identity=digest.hexdigest(),mesh=m,case=case)


def check(item):
    path,pair,q=item
    expected,_,meta=spec(path.parent,q["device"],q["tag"],q["mesh"],q["case"],pair)
    if path!=expected or q!=meta:
        raise ValueError("Inconsistent follow-up")
    with np.load(path,allow_pickle=False) as f:
        mac.validate(f,meta)
        return f["fields"],dict(device=q["device"],variant=q["tag"],
            **{k:f[k].item() for k in ("mesh","source","case","key","identity","field_sha256","map_sha256",
                          "ndof","nnz","sealed","seconds","peak_mib","samples","depth_um","drag","pardiso")},
            residual=float(max(f["residuals"])))


def run(item):
    path,pair,q=item
    if path.exists():
        return check(item)[1]
    micro=mac.archived_workflow(path.parent)[0]
    start=perf_counter()
    m=q["mesh"]
    t=q["source"]
    if t in mac.SPATIAL:
        shift=mac.offsets(q["device"],t)
        a,b=np.unique(shift)
        phases={i:ProcessWall(micro,float(dx),0.,0.,samples=mac.SAMPLES) for i,dx in enumerate((a,b))}
        grids=mac.assemble(phases,pair,m,(shift==b).astype(int))
        result=dict(sealed=mac._connected(grids),**mac.solve(grids,m,q["drag"]))
    else:
        wall=ProcessWall(micro,*q["geometry"],samples=mac.SAMPLES)
        result=mac.direct(wall,pair,m,q["drag"])
    result.update(q,seconds=perf_counter()-start,field_sha256=mac._hash(result["fields"]))
    mac.validate(result,q)
    mac.persist(path,**result)
    print("done",path.name,round(result["seconds"],2),result["ndof"],flush=True)
    return check(item)[1]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    root=a.root.resolve()
    mac.initialize(root)
    jobs=list(requests(root))
    if len({r[0] for r in jobs})!=len(jobs):
        raise ValueError("Repeated follow-up job")
    print("jobs",len(jobs),flush=True)
    with ProcessPoolExecutor(a.workers) as workers:
        list(workers.map(run,jobs))
