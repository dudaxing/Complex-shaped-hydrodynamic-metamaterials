"""Periodic square reference for the depth-Galerkin space.

Use the same in-plane stencil as the whole-domain code, with periodic
boundaries. A separate three-direction MAC reference is in lid_local_raw.
"""
from argparse import ArgumentParser
import numpy as np
from scipy import sparse as sp
from . import lid_full as full
from .neighbor_schur import distances
from .stop_model import DATA,read,write_table

MESHES=(20,30,40,60,80)
GAPS=(0,80,160)
LEVELS=(1,2,3)


def periodic(grids,h):
    s=full.mac(grids,h,True)
    n=int(s.pressure[s.pressure>=0].min())
    return s,s.A[:n,:n].tocsr(),s.A[n:,:n].tocsr(),s.F[:n]


def cyclic_scalar(d,mask):
    L=full.scalar_laplace(d,mask)
    idx=np.full(mask.shape,-1,dtype=int)
    idx[mask]=np.arange(mask.sum())
    for k in (0,1):
        x=np.moveaxis(idx,k,0)
        if (x[[0,-1]]<0).any():
            raise ValueError("The square must not touch the boundary")
        L+=full._springs(x[0],x[-1],np.ones(len(x[0])),int(mask.sum()))
    return L


def cell(m,g,level):
    grids=distances((0,.56,.56,0),m)
    tab=full.forms(grids,m,g/800,level)
    p=grids[0]
    low,V,D,f=periodic(grids,1./m)
    high,U,E,F=periodic(tuple(np.ones_like(a) for a in grids),1./m)
    fj=np.flatnonzero(np.concatenate([(ix>=0).ravel() for ix in low.faces]))
    pi=np.flatnonzero(p>0)
    B=cyclic_scalar(p,p>0)
    J=cyclic_scalar(np.ones_like(p),np.ones_like(p,dtype=bool))
    reg,c=tab["reg"],tab["c"]
    wd=[D]*reg
    pr=[D]*reg
    if g:
        w=E[:,fj]
        if (w[pi,:]-D).nnz or w.nnz!=D.nnz:
            raise ValueError("Periodic flux restriction")
        pr=[w]*reg+[E]*(len(c)-reg)
        wd+=[E[pi,:]]+[E]*(len(c)-1-reg)
    rhs=np.vstack([ci*(f if i<reg else F) for i,ci in enumerate(c)]+
                  [np.zeros((pr[0].shape[0],2))])
    tab.update(fj=fj,V=V,D=D,f=f,g=F,U=U,E=E,M=sp.diags(f.sum(axis=1)),B=B,J=J,
               Vh=U[fj,:][:,fj].tocsr(),Vc=U[fj,:].tocsr(),Bh=J[pi,:][:,pi].tocsr(),
               wdiv=wd,pressure=pr,rhs=rhs)
    return full.assembly(tab),rhs


def flux(m,g,level,backend="scipy"):
    # Constant pressure gauge. Prescribe the final column multiplier to zero.
    upper,rhs=cell(m,g,level)
    u=upper[:-1,:-1]
    if backend=="pardiso":
        import pypardiso
        solver=pypardiso.PyPardisoSolver(mtype=-2)
        try:
            # Symmetric equilibration limits absolute pivot perturbations.
            d=np.sqrt(1/np.maximum(abs(u).max(axis=0).toarray().ravel(),
                                   abs(u).max(axis=1).toarray().ravel()))
            a=(sp.diags(d)@u@sp.diags(d)).tocsr()
            a.setdiag(a.diagonal())
            a.sort_indices()
            solver.factorize(a)
            def linear(b):
                return d[:,None]*solver.solve(a,np.asfortranarray(d[:,None]*b))
            x=linear(rhs[:-1])
            for _ in range(7):
                r=rhs[:-1]-u@x-u.T@x+u.diagonal()[:,None]*x
                if np.linalg.norm(r)<1.e-10*np.linalg.norm(rhs):
                    break
                x+=linear(r)
        finally:
            solver.free_memory(everything=True)
    else:
        A=(u+u.T-sp.diags(u.diagonal())).tocsc()
        x=sp.linalg.spsolve(A,rhs[:-1])
    x=np.vstack((x,np.zeros((1,2))))
    res=upper@x+upper.T@x-upper.diagonal()[:,None]*x-rhs
    rel=np.linalg.norm(res,axis=0)/np.linalg.norm(rhs,axis=0)
    Q=rhs.T@x
    np.testing.assert_allclose(Q,np.eye(2)*Q[0,0],rtol=1.e-8,atol=1.e-10)
    scale=np.abs(upper)@np.abs(x)+np.abs(upper.T)@np.abs(x)-np.abs(upper.diagonal()[:,None]*x)
    berr=np.linalg.norm(res,axis=0)/np.linalg.norm(scale+np.abs(rhs),axis=0)
    if np.max(rel)>1.e-7 or max(berr)>1.e-11:
        raise ArithmeticError("Reference solve diagnostic")
    return Q[0,0],float(max(rel)),float(max(berr))


def collect(backend="pardiso"):
    for m in MESHES:
        for g in GAPS:
            for l in LEVELS:
                q,r,b=flux(m,g,l,backend)
                print(m,g,l,q,r,b,flush=True)
                yield dict(mesh=m,gap_um=g,level=l,flux=q,residual=r,backward=b)


def compare(dest=DATA):
    mac={(int(q["m"]),int(q["g"])):float(q["Qxx"]) for q in read(dest/"lid_local_raw.csv")
         if q["label"]=="bg" and int(q["g"])>=0}
    gal={(int(q["mesh"]),int(q["gap_um"]),int(q["level"])):float(q["flux"])
         for q in read(dest/"lid_full_periodic.csv")}
    for m in MESHES:
        for g in GAPS:
            for l in LEVELS:
                a,b=gal[m,g,l],mac[m,g]
                yield dict(mesh=m,gap_um=g,level=l,Q_gal=a,Q_mac=b,rel=(a-b)/b,
                           del_gal=(a-gal[m,0,l])/gal[m,0,l],del_mac=(b-mac[m,0])/mac[m,0])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--solve",action="store_true")
    args=p.parse_args()
    if args.solve:
        write_table(DATA/"lid_full_periodic.csv",list(collect()))
    else:
        write_table(DATA/"lid_full_cell.csv",list(compare()))
