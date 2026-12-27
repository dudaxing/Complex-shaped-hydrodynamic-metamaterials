"""Fallback factorization: reverse the unknowns, preserving all equations.

The solution and residual are checked in the original ordering before
admission. This module is used only for a specified set of solves; the
original solver's acceptance thresholds are unchanged.
"""
from pathlib import Path
from time import perf_counter
import argparse
import numpy as np
from . import lid_full as f


REVERSE={
    ("circ_conc","fab",10,160,1,1600),
    ("circ_conc","coupled1",12,160,1,1600),
    ("comp_conc","bg",10,160,1,1680),
    ("comp_conc","inc",10,160,1,1680),
    ("comp_conc","fab",10,160,1,1680),
    ("comp_conc","fab",12,160,1,1680),
    ("comp_conc","adaptive",12,160,1,1680),
    ("comp_conc","hedge",10,160,1,1680),
    ("circ_conc","coupled1",10,160,1,1680),
    ("circ_conc","inc",12,160,1,1680),
    ("circ_conc","coupled1",12,160,1,1680),
    ("circ_conc","adaptive",12,160,1,1680),
}


def ordered(upper):
    a=upper[::-1,::-1].T.tocsr()
    a.sort_indices()
    return a


def device(root,d,v,m,g,l,h,live):
    from .tol_geometry import ProcessWall
    path=f.name(root,d,v,m,g,l,h)
    pair=f.case(d,v,live)
    init=dict(key=f.geometry_id(*pair),mesh=m,gap_um=g,depth_um=h,level=l,
              signature=f.signature(),ordering="reverse")
    if path.exists():
        with np.load(path,allow_pickle=False) as a:
            if any(a[k].item()!=value for k,value in init.items()):
                raise ValueError("Unexpected existing factorization")
            return
    wall=ProcessWall(f.archived_workflow(root)[0],0.,samples=2880)
    start=perf_counter()
    grids=f.assemble(wall,*pair,m)
    sealed=f._connected(grids)
    tab=f.forms(grids,m,g/800,l,h/800)
    upper=ordered(f.assembly(tab))
    ndof=upper.shape[0];nnz=upper.nnz
    print("reverse",path,ndof,nnz,flush=True)
    y,_,peak,r=f.solve(upper,tab["rhs"][::-1].copy())
    del upper
    y=y[::-1].copy()
    upper=f.assembly(tab)
    rhs=tab["rhs"]
    residual=upper@y+upper.T@y-upper.diagonal()[:,None]*y-rhs
    rel=np.linalg.norm(residual,axis=0)/np.linalg.norm(rhs,axis=0)
    del upper
    if not np.all(rel<1.e-7):
        raise ArithmeticError("Unacceptable unpermuted residual")
    result=f.outputs(tab,y)
    del tab
    sec=perf_counter()-start
    path2=f.name(root,d,v,m,0,0,h)
    if not path2.exists():
        t=perf_counter()
        z=f.planar(grids,m,12./(h/800)**2)
        f.persist(path2,**dict(init,gap_um=0,level=0,ordering="native"),**z,
                  seconds=perf_counter()-t)
    f.persist(path,**result,**init,seconds=sec,peak=peak,ndof=ndof,nnz=nnz,
              sealed=sealed,residuals=rel,refinements=r)
    print("done",path,rel,round(sec,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("output/LidFull"))
    p.add_argument("--device",required=True)
    p.add_argument("--tag",required=True)
    p.add_argument("--mesh",type=int,required=True)
    p.add_argument("--gap",type=int,required=True)
    p.add_argument("--level",type=int,required=True)
    p.add_argument("--depth",type=int,required=True)
    p.add_argument("--live",type=Path)
    a=p.parse_args()
    device(a.root.resolve(),a.device,a.tag,a.mesh,a.gap,a.level,a.depth,a.live)
