"""Three-component pressure-driven Stokes flow in a periodic cell with a resolved top gap.

Use the same in-plane CAD wall at every height below the pillar tip. No depth
closure, permeability library or planar drag enters the 3D solve. Uniform MAC
grid, no-slip top, bottom and post. The 2D branch exists only for comparison.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import LinearOperator, minres, splu
from scipy.sparse.csgraph import connected_components


def distances(wall,kind,params,m):
    """Nearest periodic image at pressure, x-face and y-face locations."""
    i,j=np.indices((m,m))
    values=[]
    for a,b in ((.5,.5),(0.,.5),(.5,0.)):
        x=(i+a)/m-.5
        y=(j+b)/m-.5
        values.append(np.minimum.reduce([
            wall.eval_shape_sdf_world(x,y,u,v,kind,params)
            for u in (-1,0,1) for v in (-1,0,1)]))
    return np.stack(values)


@dataclass
class System:
    m: int
    n: int
    tip: int
    active: list
    cells: np.ndarray
    vec: list
    grad: list
    rhs: np.ndarray
    saddle: sp.csr_matrix

    @property
    def nv(self):
        return len(self.rhs)-len(self.cells)

    def lift(self,x):
        """Zero extension. First two entries are the horizontal face velocities."""
        out=[]
        for a in self.active:
            y=np.zeros((*a.shape,2))
            y[a]=x[:int(a.sum())]
            out.append(y)
            x=x[int(a.sum()):]
        return out


def system(dist,gap_layers=0,planar=False):
    _,m,l=dist.shape
    n=1 if planar else 2*m
    if (l!=m or dist.shape!=(3,m,m) or m<4 or not np.isfinite(dist).all()
            or int(gap_layers)!=gap_layers or not 0<=gap_layers<n):
        raise ValueError("Bad wall or gap resolution")
    tip=n-int(gap_layers)
    nd=2 if planar else 3
    below=(np.arange(n)<tip)[None,None,:]
    fluid=(dist[0,...,None]>0)|~below
    pid=np.full(fluid.shape,-1,np.int32)
    cells=np.argwhere(fluid).astype(np.int32)
    pid[fluid]=np.arange(len(cells))
    vec=[]; grad=[];active=[];rhs_blocks=[]
    for a in range(nd):
        sdf=dist[(a+1)%3]
        mask=fluid & np.roll(fluid,1,a) & ((sdf[...,None]>0)|~below)
        if a==2:
            mask[:,:,0]=False
        active.append(mask)
        nv=int(mask.sum())
        ids=np.full(mask.shape,-1,np.int32)
        ids[mask]=np.arange(nv)
        f=np.arange(nv,dtype=np.int32)
        ia=pid[mask];ib=np.roll(pid,1,a)[mask]
        vals=np.tile([1.,-1.],nv)
        grad.append(sp.csr_matrix((vals,np.column_stack((ia,ib)).ravel(),
                                  np.arange(0,2*nv+1,2)),(nv,len(cells))))
        rhs=np.zeros((nv,2))
        if a<2:
            rhs[:,a]=1./m**2
        rhs_blocks.append(rhs)
        diag=np.full(nv,2.*nd+(3./m**2 if planar else 0.))
        I=[];J=[]
        i,j,k=np.nonzero(mask)
        for axis in range(nd):
            for step in (-1,1):
                neighbor=np.roll(ids,step,axis)
                if axis==2:
                    neighbor[:,:,0 if step==1 else -1]=-1
                col=neighbor[mask]
                free=col>=0
                I.append(f[free]);J.append(col[free])
                if axis==2:
                    # Normal components: physical wall at a velocity node.
                    # Tangential components: half-step to plate or pillar top.
                    if a<2:
                        diag[(~free)&((k-step<0)|(k-step>=n)|(sdf[i,j]<=0))]+=1.
                else:
                    cut=(~free)&(k<tip if a!=2 else k<=tip)
                    if np.any(cut):
                        inside=sdf[i[cut],j[cut]]
                        far=np.roll(sdf,step,axis)[i[cut],j[cut]]
                        if np.any(inside<=0):
                            raise ArithmeticError("Velocity node inside solid")
                        alpha=inside/(inside-np.minimum(far,0.))
                        diag[cut]+=1./np.maximum(alpha,.05)-1.
        I=np.concatenate(I);J=np.concatenate(J)
        axy=sp.csr_matrix((-np.ones(len(I)),(I,J)),shape=(nv,nv))
        vec.append(axy+sp.diags(diag,format="csr"))
    grad_a=sp.vstack(grad,format="csr")
    if connected_components(grad_a.T@grad_a,directed=False,return_labels=False)!=1:
        raise ArithmeticError("Disconnected pressure domain")
    rhs=np.vstack([*rhs_blocks,np.zeros((len(cells),2))])
    op=sp.bmat([[sp.block_diag(vec),grad_a],[grad_a.T,None]],format="csr")
    return System(m,n,tip,active,cells,vec,grad,rhs,op)


def prolong(coord,shape):
    """Trilinear interpolation on occupied aggregates. Wrapped x,y, clamped z."""
    shape=(np.array(shape,dtype=int)+1)//2
    parent=coord//2
    idx=np.full(shape,-1,np.int32)
    idx[tuple(parent.T)]=0
    coarse=np.argwhere(idx==0).astype(np.int32)
    idx[tuple(coarse.T)]=np.arange(len(coarse))
    count=len(coord)
    ii=np.arange(count,dtype=np.int32)
    direction=2*(coord%2)-1
    rows=[];cols=[];weights=[]
    for offset in np.ndindex(2,2,2):
        q=parent+direction*np.array(offset,dtype=np.int32)
        q[:,:2]%=shape[:2]
        q[:,2]=np.clip(q[:,2],0,shape[2]-1)
        dest=idx[tuple(q.T)]
        ok=dest>=0
        rows.append(ii[ok]);cols.append(dest[ok])
        weights.append(np.full(int(ok.sum()),.75**(3-sum(offset))*.25**sum(offset)))
    P=sp.csr_matrix((np.concatenate(weights),(np.concatenate(rows),np.concatenate(cols))),
                    shape=(count,len(coarse)))
    return P,coarse,shape


class VCycle:
    def __init__(self,A,coord,shape):
        self.A=A
        self.end=len(coord)<530
        if self.end:
            self.lu=splu(A.tocsc())
        else:
            p,c,s=prolong(coord,shape)
            r=p.T.tocsr()
            self.p,self.r=p,r
            self.coarse=VCycle((r@A@p).tocsr(),c,s)
            self.d=.8/np.asarray(abs(A).sum(axis=1)).ravel()*2

    def __call__(self,b):
        if self.end:
            return self.lu.solve(b)
        y=self.d*b
        y+=self.d*(b-self.A@y)
        y+=self.p@self.coarse(self.r@(b-self.A@y))
        y+=self.d*(b-self.A@y)
        y+=self.d*(b-self.A@y)
        return y


def preconditioner(sys):
    mg=[VCycle(a,np.argwhere(mask).astype(np.int32),mask.shape)
        for mask,a in zip(sys.active,sys.vec,strict=True)]
    splits=np.cumsum([x.A.shape[0] for x in mg])
    def apply(x):
        y=x.copy()
        i=0
        for j,t in zip(splits,mg,strict=True):
            y[i:j]=t(x[i:j])
            i=j
        return y
    return LinearOperator(sys.saddle.shape,matvec=apply,dtype=float)


def solve(sys,direct=False,rtol=5.e-9):
    A=sys.saddle
    counts=[]
    if direct:
        x=np.vstack([splu(A[:-1,:-1].tocsc()).solve(sys.rhs[:-1]),np.zeros((1,2))])
        counts=[0,0]
    else:
        M=preconditioner(sys)
        x=np.zeros_like(sys.rhs)
        for j,b in enumerate(sys.rhs.T):
            counts.append(0)
            def tick(y):
                counts[-1]+=1
            for _ in range(3):
                r=b-A@x[:,j]
                if np.linalg.norm(r)<=rtol*np.linalg.norm(b):
                    break
                y,info=minres(A,r,M=M,rtol=2.e-12,maxiter=1500,callback=tick)
                if info:
                    raise ArithmeticError(f"MINRES failed {info}")
                x[:,j]+=y
    res=np.linalg.norm(A@x-sys.rhs,axis=0)/np.linalg.norm(sys.rhs,axis=0)
    if max(res)>rtol or not np.isfinite(x).all():
        raise ArithmeticError(f"Residual {res}")
    return x,max(counts),float(max(res))


def metrics(sys,x):
    uv=sys.lift(x)
    m=sys.m
    gap=sys.n-sys.tip
    planar=len(uv)==2
    h=1. if planar else 1./m
    Q=sys.rhs.T@x*h
    qtop=np.stack([a[:,:,sys.tip:].sum(axis=(0,1,2)) for a in uv[:2]])*h/m**2
    energy=h*sum(a.T@(b@a) for a,b in zip(
        [u[mask] for mask,u in zip(sys.active,uv,strict=True)],sys.vec,strict=True))
    norm=np.linalg.norm(Q)
    rec=np.linalg.norm(Q-Q.T)/norm
    err=np.linalg.norm(Q-energy)/norm
    if min(np.linalg.eigvalsh(Q))<=0 or max(rec,err)>1.e-6:
        raise ArithmeticError("Nonreciprocal or nonpositive work")
    divergence=sys.saddle[sys.nv:]@x
    stat=dict(rec=rec,power=err,div=m*np.max(abs(divergence)),dof=len(x))
    if not planar:
        speed=sum((v*v).sum() for v in uv)
        stat.update(w_fraction=float(np.sqrt((uv[2]**2).sum()/speed)),
                    w_max=float(np.max(abs(uv[2]))),gap_nodes=gap)
    return Q,qtop,stat
