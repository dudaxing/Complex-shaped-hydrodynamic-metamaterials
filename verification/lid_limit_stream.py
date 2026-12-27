"""Exact null-space solution of the open MAC equations with one PARDISO worker."""
import argparse
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse

from . import lid_limit_mac as lm
from .lid_limit_mac import fm,TAGS
from .tol_direct import _peak_mb, _means, mac


def stream(system):
    """Map vertex stream functions to active fluxes on an open square grid."""
    n=len(system.pressure)
    if system.periodic or system.pressure.shape!=(n,n):
        raise ValueError("Expected an open square MAC system")
    ids=np.arange((n+1)**2,dtype=np.int32).reshape(n+1,n+1)
    u,v=system.faces
    edges=((ids[:,:-1],ids[:,1:]), (ids[1:,:],ids[:-1,:]))
    pairs=np.vstack([np.column_stack((x[f<0],y[f<0]))
                     for f,(x,y) in zip((u,v),edges,strict=True)])
    graph=sparse.coo_matrix((np.ones(len(pairs),np.uint8),pairs.T),shape=(ids.size,ids.size))
    ncomp,labels=sparse.csgraph.connected_components(graph,directed=False)
    del pairs,graph
    nv=int(np.count_nonzero(u>=0)+np.count_nonzero(v>=0))
    npres=int(np.count_nonzero(system.pressure>=0))
    if ncomp-1!=nv-npres:
        raise ArithmeticError(("Unexpected stream dimension",ncomp-1,nv-npres))
    cols=np.empty((nv,2),dtype=np.int32)
    for idx,(x,y) in zip((u,v),edges,strict=True):
        mask=idx>=0
        for j,z in enumerate((x,y)):
            cols[idx[mask],j]=labels[z[mask]]
    R=sparse.csr_matrix((np.tile([-1.,1.],nv),cols.ravel(),np.arange(0,2*nv+1,2,dtype=np.int32)),
                        shape=(nv,ncomp))
    # Equal labels on an active face are allowed: a bridge can carry no flux.
    R.sum_duplicates()
    R.eliminate_zeros()
    return R[:,1:]   # one gauge for the whole graph, not one per inclusion


def solve_spd(upper,apply):
    import pypardiso
    upper.sort_indices()
    solver=pypardiso.PyPardisoSolver(mtype=2)
    try:
        solver.factorize(upper)
        return apply(lambda rhs:solver.solve(upper,np.asfortranarray(rhs)))
    finally:
        solver.free_memory(everything=True)


def mapped(array,folder,label):
    """Back read-only arrays by ordinary .npy files during factorization."""
    path=folder/(label+".npy")
    np.save(path,array)
    return np.load(path,mmap_mode="r",allow_pickle=False)


def projected(system,solve=solve_spd,folder=None):
    """Factor independent SPD blocks and recover the original mixed residual."""
    R=stream(system)
    nv,rank=R.shape
    n,nnz=system.A.shape[0],system.A.nnz
    K=system.A[:nv,:nv].tocsr()
    B=system.A[nv:,:nv].tocsr()
    system.A=None
    f=system.F[:nv]
    if system.F[nv:].any():
        raise ValueError("Nonhomogeneous divergence data")
    T=R.T@(K@R)
    T=(T+T.T)*.5
    upper=sparse.triu(T,format="csr")
    del T
    if folder is not None:
        # Leave factorization and all arithmetic unchanged. No PARDISO OOC mode.
        for j,A in enumerate((R,B,K,upper)):
            A.sort_indices()
            for attr in ("data","indices","indptr"):
                setattr(A,attr,mapped(getattr(A,attr),folder,str(j)+attr))
        del A
        f=mapped(f,folder,"rhs")
        system.F=None
    print("stream",n,nv,rank,upper.nnz,round(_peak_mb()),flush=True)
    def velocity(action):
        # Form defects with K and R, never with their rounded triple product.
        # Add velocity corrections directly, avoiding large-potential subtraction.
        u=R@action(R.T@f)
        for _ in range(2):
            u+=R@action(R.T@(f-K@u))
        return u

    u=solve(upper,velocity)
    del R,upper
    r=f-K@u
    del K
    P=sparse.triu(B@B.T,format="csr")
    print("pressure",B.shape[0],P.nnz,round(_peak_mb()),flush=True)
    def pressure(action):
        p=action(B@r)
        p+=action(B@(r-B.T@p))
        return p

    p=solve(P,pressure)
    del P
    residual=np.hypot(np.linalg.norm(B.T@p-r,axis=0),np.linalg.norm(B@u,axis=0))
    residual/=np.linalg.norm(f,axis=0)
    return np.vstack((u,p)),dict(ndof=n,nnz=nnz,residuals=residual,rank=rank,pressure=n-nv)


@lru_cache(None)
def identity():
    h=sha256(fm.fingerprint().encode())
    h.update(Path(__file__).read_bytes().replace(b"\r\n",b"\n"))
    return h.hexdigest()


def request(root,v,m,d):
    path,pair,meta=lm.request(root,v,m,d)
    return path.with_name("stream_map_"+path.name),pair,dict(meta,identity=identity())


def run(root,v,m,d):
    import pypardiso
    from .tol_geometry import ProcessWall
    path,pair,meta=request(root,v,m,d)
    start=perf_counter()
    wall=ProcessWall(fm.archived_workflow(root)[0],*meta["geometry"],samples=fm.SAMPLES)
    grids=fm.assemble(wall,*pair,m)
    sealed=fm._connected(grids)
    system=mac(grids,1./m,False)
    del grids
    system.A+=sparse.diags(meta["drag"]*system.F.sum(axis=1),format="csc")
    print("assembled",m,v,d,round(_peak_mb()),flush=True)
    with TemporaryDirectory(dir=root) as work:
        x,diagnostics=projected(system,folder=Path(work))
    fields=_means(system.fields(x),m)
    data=dict(meta,**diagnostics,sealed=sealed,fields=fields,field_sha256=fm._hash(fields),
              peak_mib=_peak_mb(),seconds=perf_counter()-start,pardiso=pypardiso.__version__)
    print("stream result",v,m,d,data["residuals"],round(data["seconds"],2),
          round(data["peak_mib"]),flush=True)
    fm.validate(data,meta)
    fm.persist(path,**data)


def read(root,v,m,d):
    path,_,meta=request(root,v,m,d)
    with np.load(path,allow_pickle=False) as f:
        data=dict(f)
    fm.validate(data,meta)
    if int(data["rank"])+2*int(data["pressure"])!=int(data["ndof"]):
        raise ValueError("Invalid null-space size")
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--meshes",type=int,nargs="+",default=(80,))
    p.add_argument("--tags",choices=TAGS,nargs="+",required=True)
    p.add_argument("--depths",type=int,nargs="+",choices=(1600,1680),default=(1600,))
    args=p.parse_args()
    root=args.root.resolve()
    for m in args.meshes:
        for d in args.depths:
            for v in args.tags:
                if not request(root,v,m,d)[0].exists():
                    run(root,v,m,d)
                data=read(root,v,m,d)
                if lm.request(root,v,m,d)[0].exists():
                    other=lm.read(root,v,m,d)
                    diff=np.max(abs(data["fields"]-other["fields"]))
                    print("max direct deviation",v,m,d,diff,flush=True)
