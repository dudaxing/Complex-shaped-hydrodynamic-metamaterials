"""Full trace elimination for body-fitted Taylor-Hood patches (no R6 basis)."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.linalg.blas import dgemm

from .lid_limit_fem import ring


def labels(n,q):
    # Local node indices, followed by y-velocity and vertex pressure.
    width=2*q*n+1
    x=ring(q)*2
    both=np.vstack((x,(x+np.roll(x,-1,axis=0))//2))
    ids=both[:,0]*width+both[:,1]
    return np.r_[ids,ids+width**2,ids[:4*q]+2*width**2]


def exterior(ids,n,q,h,w,borders):
    """Which patch trace DOFs still belong to a tile outside the patch?"""
    width=2*q*n+1
    i,j=np.divmod(ids%(width*width),width)
    left,right,bottom,top=borders
    return (((i==0)&(not left))|((i==2*q*h)&(not right))
            |((j==0)&(not bottom))|((j==2*q*w)&(not top)))


def lift(S,indices):
    """Read one upper triangle into full storage."""
    k=indices[1][-1]+1
    x=np.empty((k,k))
    x[indices]=S
    x[indices[::-1]]=S
    return x


class Node:
    def __init__(self,number,h,w,borders):
        self.number=number
        self.h,self.w,self.borders=h,w,borders
        self.children=None
        self.uses=0
        self.K=None
        self.rhs=None
        self.X=None

    def form(self,tree,folder,ram):
        """Condense once per distinct subtree. Keep elimination maps for recovery."""
        if self.children is None:
            self.maps=None
            ids=tree.labels
            K=lift(tree.S[self.tile],tree.ix)
            b=tree.d[self.tile]
        else:
            first,last=self.children
            ids,inv=np.unique(np.r_[first.ids,last.ids+self.shift],return_inverse=True)
            k=len(ids)
            K=np.zeros((k,k),order="F")
            b=np.zeros((k,2))
            self.maps=np.split(inv,[len(first.ids)])
            for child,ix in zip(self.children,self.maps,strict=True):
                if child.K is None:
                    A=lift(tree.S[child.tile],tree.ix)
                elif isinstance(child.K,Path):
                    A=np.load(child.K,mmap_mode="r")
                else:
                    A=child.K
                K[np.ix_(ix,ix)]+=A
                b[ix]+=child.rhs
                del A
                child.uses-=1
                if not child.uses:
                    if isinstance(child.K,Path):
                        child.K.unlink()
                    elif child.K is not None:
                        tree.stored-=child.K.nbytes
                    child.K=None
        keep=exterior(ids,tree.n,tree.q,self.h,self.w,self.borders)
        self.ids=ids[keep]
        self.ii=np.flatnonzero(~keep)
        self.bb=np.flatnonzero(keep)
        self.size=len(ids)
        if not len(self.ii):
            # Interior leaf. Its complete matrix is already available.
            if self.children:
                raise ValueError("Nothing to eliminate in an interior merge")
            self.rhs=b
            return
        A=np.asfortranarray(K[np.ix_(self.ii,self.ii)])
        G=np.asfortranarray(K[np.ix_(self.ii,self.bb)])
        T=np.asfortranarray(K[np.ix_(self.bb,self.bb)])
        del K
        factors=lu_factor(A,overwrite_a=True,check_finite=False)
        if len(self.bb):
            X=lu_solve(factors,G,check_finite=False)
            T=dgemm(-1.,G,X,beta=1.,c=T,trans_a=True,overwrite_c=True)
            if tree.stored+X.nbytes > ram:
                self.X=folder/f"x{self.number}.npy"
                np.save(self.X,X)
            else:
                self.X=X
                tree.stored+=X.nbytes
        self.y=lu_solve(factors,b[self.ii],check_finite=False)
        self.rhs=b[self.bb]-G.T@self.y
        if tree.stored+T.nbytes > ram:
            self.K=folder/f"S{self.number}.npy"
            np.save(self.K,T)
        else:
            self.K=T
            tree.stored+=T.nbytes

    def recover(self,tree,z,i,j,x,check):
        """Recover all original interface DOFs. Add each assembled residual row once."""
        y=np.empty((self.size,2))
        y[self.bb]=z
        if len(self.ii):
            y[self.ii]=self.y
            if self.X is not None:
                X=np.load(self.X,mmap_mode="r") if isinstance(self.X,Path) else self.X
                y[self.ii]-=X@z
        if self.children is None:
            K=lift(tree.S[self.tile],tree.ix)
            f=tree.d[self.tile]
            x[i,j]=tree.B[self.tile]+f.T@y
            residual=np.c_[K@y-f,f]
        else:
            residual=np.zeros((self.size,4))
            for child,mapping,offset in zip(self.children,self.maps,[(0,0),self.offset],strict=True):
                residual[mapping]+=child.recover(tree,y[mapping],i+offset[0],j+offset[1],x,check)
        check[:4]+=np.sum(residual[self.ii]**2,axis=0)
        check[4]+=len(self.ii)
        if tree.trace is not None:
            loc=self.ids_with_offset(i,j,tree)
            tree.trace[loc[self.ii]]=y[self.ii]
        return residual[self.bb]

    def ids_with_offset(self,i,j,tree):
        if self.children is None:
            z=tree.labels
        else:
            a,b=self.children
            z=np.unique(np.r_[a.ids,b.ids+self.shift])
        return z+i*2*tree.q*tree.width+j*2*tree.q


class Tree:
    def __init__(self,n,q,S,d,B,verify=False):
        self.S,self.d,self.B=S,d,B
        self.n,self.q=n,q
        self.width=2*q*n+1
        self.labels=labels(n,q)
        self.ix=np.triu_indices(20*q)
        self.nodes={}
        self.trace=np.zeros((3*self.width**2,2)) if verify else None
        self.stored=0

    def node(self,layout,i=0,j=0):
        n,m=layout.shape
        edges=(i==0,i+n==self.n,j==0,j+m==self.n)
        key=(n,m,edges,layout.tobytes())
        if key in self.nodes:
            return self.nodes[key]
        node=Node(-1,n,m,edges)
        if n==m==1:
            node.tile=int(layout[0,0])
        else:
            if n>=m:
                top,bottom=layout[:n//2],layout[n//2:]
                a,b=node.offset=(n//2,0)
            else:
                top,bottom=layout[:,:m//2],layout[:,m//2:]
                a,b=node.offset=(0,m//2)
            node.shift=2*self.q*(a*self.width+b)
            node.children=(self.node(top,i,j),self.node(bottom,i+a,j+b))
            for child in node.children:
                child.uses+=1
        node.number=len(self.nodes)
        self.nodes[key]=node
        return node

    def factor(self,folder,budget=4):
        for node in self.nodes.values():
            node.form(self,folder,budget*1024**3)

    def solve(self,root):
        n,q=self.n,self.q
        if len(root.ids):
            raise ArithmeticError("Exterior traces were constrained")
        x=np.full((n,n,2,2),np.nan)
        checks=np.zeros(5)
        root.recover(self,np.empty((0,2)),0,0,x,checks)
        dof=2*((n+1)*(4*q*n+2)-(n+1)**2)+((n+1)*(2*q*n+2)-(n+1)**2)
        if dof!=int(checks[4]) or not np.all(np.isfinite(x)) or min(checks[2:4])<=0.:
            raise ArithmeticError(("Missing interface DOFs",dof,checks))
        rel=np.sqrt(checks[:2]/checks[2:4])
        avg=x.mean(axis=(0,1))
        sym=np.linalg.norm(avg-avg.T)/np.linalg.norm(avg)
        if not (max(*rel,sym)<1.e-7 and np.linalg.eigvalsh(avg)[0]>0.
                and np.linalg.eigvalsh(avg)[1]<1./3.):
            raise ArithmeticError((rel,sym,avg))
        return x,dict(ndof=dof,residuals=rel,reciprocity=sym)


def solve_batch(root,layouts,q,S,d,B,budget=4):
    n=len(next(iter(layouts.values())))
    tree=Tree(n,q,S,d,B)
    roots={v:tree.node(arr) for v,arr in layouts.items()}
    with TemporaryDirectory(dir=root) as temp:
        tree.factor(Path(temp),budget=budget)
        for v,node in roots.items():
            yield v,tree.solve(node)
