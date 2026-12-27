"""Checks against independent integration and an uncondensed global solve."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from . import lid_limit_fem as th
from . import lid_limit_nested as nest


def basis(r,s):
    return [1.,r,s,r*r,r*s,s*s]


def integrated(xyz,drag):
    """Tensor Gauss-Legendre quadrature with a monomial Vandermonde basis."""
    nodes=np.vstack([xyz,.5*(xyz+np.roll(xyz,-1,axis=0))])
    va=np.linalg.inv(np.array([basis(*k) for k in nodes]))
    pa=np.linalg.inv(np.c_[np.ones(3),xyz])
    z,w=np.polynomial.legendre.leggauss(5)
    A=np.zeros((15,15))
    F=np.zeros((15,2))
    for i,u in enumerate((z+1.)/2):
        for j,t in enumerate((z+1.)/2):
            v=t*(1.-u)
            r,s=np.array([1.-u-v,u,v])@xyz
            dv=w[i]*w[j]*(1.-u)*np.linalg.det(xyz[1:]-xyz[0])/4.
            n=np.array(basis(r,s))@va
            p=np.array([1.,r,s])@pa
            grad=np.array([[0,1,0,2*r,s,0],[0,0,1,0,r,2*s]])@va
            for c in range(2):
                sl=slice(6*c,6*c+6)
                A[sl,sl]+=dv*(grad.T@grad+drag*np.outer(n,n))
                A[12:,sl]-=dv*np.outer(p,grad[c])
                F[sl,c]+=dv*n
    A[:12,12:]=A[12:,:12].T
    return A,F


def annulus(q,inner):
    """A manufactured, sheared inner square with all no-slip labels explicit."""
    s=4*q
    outer=th.ring(q)/q-.5
    hole=inner*outer@np.array([[1.,.09],[0.,1.]])+[.04,-.017]
    pts=np.vstack((outer,hole))
    triangles=[]
    vel=[]
    for k in range(s):
        j=(k+1)%s
        triangles.extend([(k,j,j+s),(k,j+s,k+s)])
        # vertices, then midpoint BC, CD, DB for a triangle B,C,D
        vel.extend([(k,j,-1,k+s,2*s+j,3*s+k),(k,-1,-1,3*s+k,-1,2*s+k)])
    tri=np.array(triangles)
    A,F=th.mixed(pts[tri],np.array(vel),tri,q,drag=12./2.1**2)
    K,d,B,_=th.condense(A,F,q)
    return A,F,K[np.triu_indices(20*q)],d,B


def assemble(q,grid,library):
    """Map every FE node to Cartesian coordinates without using tree labels."""
    n=len(grid)
    out=th.ring(q)*2
    nodes=np.vstack((out,(out+np.roll(out,-1,axis=0))//2))
    ids={}
    triplets=[]
    rhs=[]
    for (i,j),t in np.ndenumerate(grid):
        A,F,*_=library[t]
        raw=[]
        for component,pos in ((0,nodes),(1,nodes),(2,out)):
            raw.extend((component,2*q*i+x,2*q*j+y) for x,y in pos)
        raw.extend((3,i,j,k) for k in range(len(F)-len(raw)))
        labels=np.array([ids.setdefault(key,len(ids)) for key in raw])
        z=A.tocoo()
        triplets.append((z.data,labels[z.row],labels[z.col]))
        rhs.append((i,j,labels,F))
    v,r,c=(np.concatenate(k) for k in zip(*triplets))
    f=np.zeros((len(ids),2))
    for i,j,idx,R in rhs:
        f[idx]+=R
    x=splu(coo_matrix((v,(r,c)),shape=(len(ids),len(ids))).tocsc()).solve(f)
    result=np.empty((n,n,2,2))
    for i,j,idx,R in rhs:
        result[i,j]=R.T@x[idx]
    return result


class Algebra(unittest.TestCase):
    def test_quadrature(self):
        xyz=np.array([[.12,-.3],[.7,.13],[.24,.61],[-.17,.02]])
        tri=np.array([[0,1,2],[0,2,3]])
        vel=np.array([[0,1,2,4,5,6],[0,2,3,6,7,-1]])
        for drag in (3.,12./2.1**2):
            A,F=th.mixed(xyz[tri],vel,tri,1,drag)
            K=np.zeros(A.shape)
            d=np.zeros_like(F)
            for i,T in enumerate(tri):
                k,z=integrated(xyz[T],drag)
                labels=np.r_[vel[i],vel[i]+8,T+16]
                keep=np.r_[vel[i]>=0,vel[i]>=0,[True]*3]
                a=labels[keep]
                K[np.ix_(a,a)]+=k[np.ix_(keep,keep)]
                d[a]+=z[keep]
            np.testing.assert_allclose(A.toarray(),K,rtol=0.,atol=3.e-13)
            np.testing.assert_allclose(F,d,rtol=0.,atol=1.e-14)

    def test_uncondensed(self):
        q=3
        lib=[annulus(q,r) for r in (.28,.60)]
        S,d,B=(np.stack([r[j] for r in lib]) for j in (2,3,4))
        with TemporaryDirectory() as t:
            for n in (1,2,3,4,5):
                a=np.arange(n*n).reshape(n,n)
                layouts={"a":(a%3==1).astype(int),"b":(a%2==0).astype(int)}
                direct={v:assemble(q,x,lib) for v,x in layouts.items()}
                for budget in (0.,1.):
                    batch=dict(nest.solve_batch(Path(t),layouts,q,S,d,B,budget=budget))
                    for v,(x,r) in batch.items():
                        np.testing.assert_allclose(x,direct[v],rtol=0.,atol=2.e-13)
                        self.assertLess(max(r["residuals"]),1.e-11)


class StreamFunction(unittest.TestCase):
    def test_kernels(self):
        from scipy import sparse
        from . import lid_limit_stream as st

        def factor(upper,apply):
            A=(upper+upper.T-sparse.diags(upper.diagonal())).tocsc()
            return apply(splu(A).solve)

        for n in (8,13,27):
            p=np.ones((n,n))
            p[2:5,2:4]=-1.
            p[-3:-2,-4:-2]=-1.
            u=np.ones((n+1,n))
            v=np.ones((n,n+1))
            # A closed cut between two open pressure sites exercises vertex ties.
            v[1,n-3]=-1.
            system=st.mac((p,u,v),1./n,False)
            system.A+=sparse.diags(system.F.sum(axis=1)*3.)
            R=st.stream(system)
            nv=R.shape[0]
            B=system.A[nv:,:nv]
            self.assertEqual((B@R).nnz,0)
            self.assertEqual(R.shape[1],nv-B.shape[0])
            direct=splu(system.A).solve(system.F)
            mapped,r=st.projected(system,solve=factor)
            self.assertLess(max(r["residuals"]),1.e-11)
            np.testing.assert_allclose(mapped,direct,rtol=0.,atol=3.e-12)
