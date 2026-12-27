"""Body-fitted Taylor-Hood discretization of the open two-load Brinkman problem.

Only the pillar polygons and macroscopic observation domains are shared with
the MAC path. No cut-link stencil or trace truncation enters this solver.
"""
import math
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay

DRAG = 3.
WALL_CHORD = .012
# P2 mass, nodes 0,1,2 then edge midpoints 01,12,20. Scale by area.
MASS = np.array([
    [ 6, -1, -1,  0, -4,  0],
    [-1,  6, -1,  0,  0, -4],
    [-1, -1,  6, -4,  0,  0],
    [ 0,  0, -4, 32, 16, 16],
    [-4,  0,  0, 16, 32, 16],
    [ 0, -4,  0, 16, 16, 32]], float) / 180.


def ring(q):
    """Counter-clockwise square perimeter in grid units, starting lower left."""
    t = np.arange(q)
    b = np.zeros(q, int)
    return np.vstack([np.c_[t,b], np.c_[b+q,t], np.c_[q-t,b+q], np.c_[b,q-t]])


def profile(coords, q, chord=WALL_CHORD):
    import shapely as sh
    cad = sh.Polygon(coords)
    if not cad.is_valid or np.max(np.abs(coords)) >= .5 or chord <= 0:
        raise ValueError("Invalid CAD profile")
    pillar = sh.simplify(cad, chord/q**2, preserve_topology=True)
    w = sh.get_coordinates(pillar)[:-1]
    # Split long chords, grading towards sharp vertices, leaving the wall fixed.
    p = []
    for x,y in zip(w, np.roll(w,-1,axis=0), strict=True):
        n = int(np.ceil(3*q*np.linalg.norm(y-x)))
        t = np.arange(n)/n
        if n >= 4:
            t = .5-.5*np.cos(np.pi*t)
        p.append(x+(y-x)*t[:,None])
    return np.vstack(p), float(cad.symmetric_difference(pillar).area), float(cad.area)


def triangulate(wall, q, phase=0):
    """Delaunay with prescribed outer subdivisions and explicit chord recovery."""
    import shapely as sh
    if not isinstance(q, int) or q < 3 or phase not in (-1,0,1):
        raise ValueError("Invalid mesh controls")
    outer = ring(q)/q-.5
    n = len(outer)
    region = sh.Polygon(wall)
    # Smooth interior lattice perturbation keeps the boundary trace unchanged.
    pos = np.arange(1,q)/q-.5
    x,y = np.array(np.meshgrid(pos, pos)).reshape(2,-1)
    seeds = np.c_[x+.13*phase*np.cos(12*y)/q, y+.13*phase*np.sin(12*x)/q]
    u = sh.points(seeds)
    seeds = seeds[(~sh.contains(region,u)) & (sh.distance(region,u)>.33/q)]
    # Two graded rings close to the pillar. Their nodes are interior DOFs.
    for s in (1,2):
        a = wall[::s]
        b = np.roll(a,-1,axis=0)
        c = np.roll(a,1,axis=0)
        spacing = np.minimum.reduce([np.linalg.norm(a-b,axis=1), np.linalg.norm(a-c,axis=1),
                                     np.full(len(a),.36/q*s)])
        h = np.minimum(s*spacing, (.16 if s==1 else .43)/q)
        v = a+(h/np.linalg.norm(a,axis=1))[:,None]*a
        mask = (np.max(abs(v),axis=1)<.5-.10/q) & (sh.distance(region,sh.points(v))>.18*h)
        v = v[mask]
        # Do not duplicate an existing bulk/first-ring seed.
        if len(seeds):
            from scipy.spatial import cKDTree
            v = v[cKDTree(seeds).query(v)[0]>.10/q]
        seeds = np.vstack((seeds,v))
    for _ in range(10):
        nodes = np.vstack((outer,wall,seeds))
        tri = Delaunay(nodes).simplices
        z = nodes[tri].mean(axis=1)
        tri = tri[~sh.contains_xy(region,z[:,0],z[:,1])]
        pairs = np.sort(np.stack((tri,np.roll(tri,-1,axis=1)),axis=2).reshape(-1,2),axis=1)
        keys = pairs[:,0]*np.int64(len(nodes))+pairs[:,1]
        edges,inv,count = np.unique(keys,return_inverse=True,return_counts=True)
        if np.max(count)>2:
            raise ArithmeticError("Non-manifold triangulation")
        boundary = edges[count==1]
        def chain(start,size):
            i = np.arange(start,start+size)
            j = np.roll(i,-1)
            return np.minimum(i,j)*np.int64(len(nodes))+np.maximum(i,j)
        outside = chain(0,n)
        hole = chain(n,len(wall))
        if not np.isin(outside,boundary).all():
            raise ArithmeticError("Exterior trace lost")
        lost = ~np.isin(hole,boundary)
        if not lost.any():
            if len(boundary)!=n+len(wall):
                raise ArithmeticError("Spurious wall")
            break
        refined = np.stack((wall,.5*(wall+np.roll(wall,-1,axis=0))),axis=1)
        wall = refined.reshape(-1,2)[np.column_stack((np.ones(len(wall),bool),lost)).ravel()]
    else:
        raise ArithmeticError("Failed edge recovery")
    # IDs first on perimeter vertices, then its consecutive midpoints.
    idv = np.full(len(nodes)+len(edges),-1,int)
    idv[:n] = np.arange(n)
    idv[len(nodes)+np.searchsorted(edges,outside)] = np.arange(n,2*n)
    free = np.r_[np.arange(len(nodes))>=n+len(wall),count==2]
    idv[free] = 2*n+np.arange(free.sum())
    vel = idv[np.c_[tri,len(nodes)+inv.reshape(-1,3)]]
    if len(np.unique(tri))!=len(nodes):
        raise ArithmeticError("Unused pressure node")
    coords = nodes[tri]
    area = .5*np.linalg.det(coords[:,1:]-coords[:,:1])
    if min(area)<=0. or abs(area.sum()+region.area-1.)>2.e-12:
        raise ArithmeticError("Folded or incomplete element complex")
    d2 = np.sum((coords-np.roll(coords,1,axis=1))**2,axis=2)
    stats = dict(triangles=len(tri),wall_nodes=len(wall),fluid=float(sum(area)),
                 hmax=float(np.sqrt(d2.max())),quality=float(min(4*np.sqrt(3)*area/d2.sum(axis=1))))
    return coords,vel,tri,stats


def mixed(coords,vel,pres,q,drag=DRAG):
    """Exact P2/P1 bilinear forms. Pressure bases rescaled by q throughout."""
    d=coords[:,1:]-coords[:,:1]
    area=.5*np.linalg.det(d)
    grad=np.array([[-1.,-1.],[1.,0.],[0.,1.]])@np.linalg.inv(d).transpose(0,2,1)
    stiff=drag*area[:,None,None]*MASS
    div=np.zeros((len(area),3,6,2))
    for lam in ((.5,.5,0.),(0.,.5,.5),(.5,0.,.5)):
        l=np.array(lam)[None,:,None]
        g=np.concatenate(((4*l-1)*grad,
                          4*(l*np.roll(grad,-1,axis=1)+np.roll(l,-1,axis=1)*grad)),axis=1)
        stiff+=(area/3)[:,None,None]*(g@g.transpose(0,2,1))
        div-=(area*q/3)[:,None,None,None]*l[:,:,None,:]*g[:,None,:,:]
    nv,npr=int(vel.max()+1),int(pres.max()+1)

    def form(idx,mat,n):
        i=np.broadcast_to(idx[:,:,None],mat.shape)
        j=np.broadcast_to(vel[:,None,:],mat.shape)
        mask=(i>=0)&(j>=0)
        return sparse.coo_matrix((mat[mask],(i[mask],j[mask])),shape=(n,nv)).tocsc()

    v=form(vel,stiff,nv)
    bx,by=(form(pres,div[:,:,:,k],npr) for k in range(2))
    A=sparse.bmat([[v,None,bx.T],[None,v,by.T],[bx,by,None]],format="csc")
    f=np.zeros((len(vel),3))
    f[:]=area[:,None]/3.
    mid=vel[:,3:].ravel()
    keep=mid>=0
    r=np.bincount(mid[keep],f.ravel()[keep],minlength=nv)
    F=np.zeros((A.shape[0],2))
    F[:nv,0]=r
    F[nv:2*nv,1]=r
    b=np.r_[np.arange(8*q),nv+np.arange(8*q),2*nv+np.arange(4*q)]
    ids=np.r_[b,np.setdiff1d(np.arange(len(F)),b)]
    return A[ids,:][:,ids],F[ids]


def condense(A,F,q):
    """Eliminate all interior velocities and pressures, retaining the full trace."""
    k=20*q
    inv=splu(A[k:,k:],diag_pivot_thresh=.01)
    G=A[k:,:k]
    B=np.column_stack((G.toarray(),F[k:]))
    X=inv.solve(B)
    delta=A[k:,k:]@X-B
    residual=max(np.linalg.norm(delta,axis=0)/np.maximum(np.linalg.norm(B,axis=0),1.e-14))
    S=A[:k,:k].toarray()-G.T@X[:,:k]
    f=F[:k]-G.T@X[:,k:]
    base=F[k:].T@X[:,k:]
    diff=max(np.linalg.norm(S-S.T)/np.linalg.norm(S),
             np.linalg.norm(base-base.T)/np.linalg.norm(base),
             np.linalg.norm(f-F[:k]+X[:,:k].T@F[k:])/np.linalg.norm(f))
    if not max(residual,diff)<1.e-7:
        raise ArithmeticError((residual,diff))
    return (S+S.T)*.5,f,(base+base.T)*.5,dict(dof=len(F),local_res=float(residual),asym=float(diff))

