"""Independent small-array R6 verification with exact rotated-rectangle distances."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import diags

from . import neighbor_schur as ns
from . import restore_operator as ro
from .fab_adjoint import evaluate


def sample():
    sid=np.zeros((2,2),dtype=np.int32)
    p=np.zeros((2,2,9))
    p[0,0,:3]=p[1,1,:3]=(.53,.36,.27)
    p[0,1,:3]=(.47,.43,-.42)
    p[1,0,:3]=(.57,.33,.61)
    return sid,p


def comparison(m,lib):
    _,p=sample()
    tiles=[[(0,*p[i,j,:3]) for j in range(2)] for i in range(2)]
    whole=ns.mac(ns.assembled_distances(tiles,m),1./m,False)
    a=whole.A+diags(3.*whole.F.sum(axis=1))
    x=ns._solve(a.tocsc(),whole.F)
    mac=ns._means(whole.fields(x),m)
    r6,d=ro.op._global(list(zip(*lib,strict=True)),2,ro.ORDER)
    i=np.array([True,False,False,True])
    u,*_=evaluate(lib,np.arange(4),[(2.,0.,mac)],(i,~i,np.eye(2)),n=2)
    drop=(mac-r6).mean(axis=(0,1))
    lo,hi=np.linalg.eigvalsh(.5*(drop+drop.T))
    return dict(mesh=m,dof_mac=len(x),dof_r6=d["ndof"],rel_r6=d["rel_res"],
                rel_mac=ns.relative(a@x,whole.F),error=ns.relative(r6,mac),
                lower=float(lo),upper=float(hi),adjoint_diff=ns.relative(u,r6.reshape(4,2,2)))


if __name__=="__main__":
    # Use the production polygon adapter in an isolated, disposable catalogue.
    with TemporaryDirectory() as work:
        root=Path(work)
        for mesh in ro.MESHES:
            blocks=ro.library(root,mesh,"nominal",*sample())
            print(comparison(mesh,blocks),flush=True)
