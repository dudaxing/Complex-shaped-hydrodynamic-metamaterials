"""Tensor-product cross-check, with independent lateral and vertical grid sizes."""
import numpy as np
from scipy import sparse as sp
from scipy.sparse.csgraph import connected_components
from . import lid_local as flow
from .neighbor_schur import mac, _solve


def _slice_graph(active,sdf):
    """2D Laplacian at one level via positive edge energies."""
    where=np.full(active.shape,-1,np.int32)
    where[active]=np.arange(int(active.sum()))
    n=int(active.sum())
    a=sp.csr_matrix((n,n))
    cost=np.zeros(n)
    for axis in range(2):
        moved=np.roll(where,-1,axis)
        x,y=where.ravel(),moved.ravel()
        both=(x>=0)&(y>=0)
        nedge=int(both.sum())
        grad=sp.csr_matrix((np.tile([1.,-1.],nedge),
                            np.column_stack((x[both],y[both])).ravel(),
                            np.arange(0,2*nedge+1,2)),(nedge,n))
        a+=grad.T@grad
        if sdf is not None:
            for sign in (1,-1):
                miss=active&(np.roll(where,sign,axis)<0)
                inside=sdf[miss]
                if np.any(inside<=0.):
                    raise ArithmeticError("Inconsistent wall")
                other=np.roll(sdf,sign,axis)[miss]
                cost[where[miss]]+=np.clip(1.-other/inside,1.,20.)
    return a+sp.diags(cost,format="csr")


def _stack(lower,sdf,start,tip,n,r,half):
    """Extrude velocity slices, then impose edge and boundary energies in z."""
    tag=np.arange(n)
    active=((tag>=start)&((tag>=tip)|lower[...,None]))
    count=int(active.sum())
    mat=sp.csr_matrix((count,count))
    idx=np.full(active.shape,-1,np.int32)
    idx[active]=np.arange(count)
    for mask,phi,lo,hi in ((lower,sdf,start,tip),(np.ones_like(lower),None,tip,n)):
        if hi==lo:
            continue
        graph=_slice_graph(mask,phi).tocoo()
        locations=idx[mask,lo:hi]
        ii,jj=(locations[x].ravel() for x in (graph.row,graph.col))
        mat+=sp.csr_matrix((np.repeat(graph.data,hi-lo),(ii,jj)),shape=(count,count))
    pair=active[:,:,1:]&active[:,:,:-1]
    i,j=idx[:,:,1:][pair],idx[:,:,:-1][pair]
    k=len(i)
    edges=sp.csr_matrix((np.tile([r,-r],k),np.column_stack((i,j)).ravel(),
                         np.arange(0,2*k+1,2)),shape=(k,count))
    coeff=np.zeros(count)
    coeff[idx[:,:,start][lower]]+=1+int(half)
    top=idx[:,:,-1]
    coeff[top[top>=0]]+=1+int(half)
    if tip<n:
        exposed=~lower
        if np.any(exposed):
            ids=idx[:,:,tip][exposed]
            coeff[ids]+=1+half*(sdf[exposed]<=0)
    mat+=edges.T@edges+sp.diags((r*r)*coeff)
    return active,mat.tocsr()


def assemble(d,mz,depth_um,gap_um):
    m=d.shape[1]
    if (d.shape!=(3,m,m) or not np.isfinite(d).all() or m<4 or int(mz)!=mz or mz<m
            or not 0<=gap_um<depth_um or depth_um*mz%800 or gap_um*mz%800):
        raise ValueError("Use exact plate and pillar levels with mz>=m")
    n=depth_um*mz//800
    tip=n-gap_um*mz//800
    ratio=mz/m
    base=d[0]>0
    pfree=base[...,None]|(np.arange(n)>=tip)
    cells=np.argwhere(pfree).astype(np.int32)
    pid=np.full(pfree.shape,-1,np.int32)
    pid[pfree]=np.arange(len(cells))
    masks=[];mats=[];grads=[];rhs=[]
    for a in range(3):
        if a==2:
            start,end,half,phi,mask=1,min(tip+1,n),False,d[0],base
        else:
            start,end,half,phi=0,tip,True,d[a+1]
            mask=base&np.roll(base,1,a)&(phi>0)
        active,v=_stack(mask,phi,start,end,n,ratio,half)
        left,right=pid[active],np.roll(pid,1,a)[active]
        if min(left.min(),right.min())<0:
            raise ArithmeticError("Bad pressure link")
        k=len(left)
        scale=ratio if a==2 else 1.
        g=sp.csr_matrix((np.tile([scale,-scale],k),
                         np.column_stack((left,right)).ravel(),
                         np.arange(0,2*k+1,2)),shape=(k,len(cells)))
        b=np.zeros((k,2))
        if a!=2:
            b[:,a]=1./m**2
        masks.append(active);mats.append(v);grads.append(g);rhs.append(b)
    G=sp.vstack(grads,format="csr")
    if connected_components(G.T@G,directed=False,return_labels=False)!=1:
        raise ArithmeticError("Disconnected pressure domain")
    A=sp.bmat([[sp.block_diag(mats),G],[G.T,None]],format="csr")
    return flow.System(m,n,tip,masks,cells,mats,grads,np.vstack([*rhs,np.zeros((len(cells),2))]),A)


def planar(d,depth_um):
    m=d.shape[1]
    legacy=mac(d,1./m,True)
    drag=12./(depth_um/800.)**2
    mat=legacy.A+sp.diags(drag*legacy.F.sum(1))
    pin=legacy.pressure[0,0]
    if pin<0:
        raise ArithmeticError("Gauge unavailable")
    x=_solve(mat,legacy.F,pin=pin)
    if np.linalg.norm(mat@x-legacy.F)>1.e-8*np.linalg.norm(legacy.F):
        raise ArithmeticError("Planar solve failed")
    return legacy.F.T@x


def run_case(d,mz,depth_um,gap_um):
    sys=assemble(d,mz,depth_um,gap_um)
    x,n,r=flow.solve(sys)
    raw,top,stat=flow.metrics(sys,x)
    scale=sys.m/mz
    return raw*scale,top*scale,dict(iterations=n,residual=r,**stat)
