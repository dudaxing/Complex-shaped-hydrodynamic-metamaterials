"""Depth-Galerkin, laterally staggered, three-component Stokes solver.

No drag closure. The vertical velocity is the antiderivative of minus the
horizontal divergence. One pressure constraint per column enforces the lid.
"""
import hashlib
from time import perf_counter
from pathlib import Path
import argparse
import numpy as np
from scipy import sparse as sp
from .neighbor_schur import mac, _means, _springs
from .tol_direct import _connected, _peak_mb, solve as planar
from .neighbor_fields import geometry_id, persist
from .limit_wall import assemble, uniform
from .study_lattice_mfdco import archived_workflow
from .restore_mac import historical, prior
from reproduction.em_solver import _cutcell_alpha


def profile(gap=.2, level=1, n=48, depth=2.):
    """Weighted samples of values, derivatives and primitives restricted to each slab."""
    if level not in (1,2,3) or gap<0 or gap>=depth:
        raise ValueError("Invalid depth approximation")
    H=depth-gap
    x,w=np.polynomial.legendre.leggauss(n)
    blocks=[]
    for a,b in ((0,H),(H,depth)):
        if a==b:
            continue
        z=a+.5*(x+1)*(b-a)
        y=z/depth
        F=[4*y*(1-y)]
        G=[4*(1-2*y)/depth]
        J=[depth*(2*y**2-4*y**3/3)]
        c=[2*depth/3]
        for r in (8.,24.,50.)[:level]:
            r1=np.exp(-r*z);r2=np.exp(-r*(depth-z));r0=np.exp(-r*depth)
            F.append((1-r1)*(1-r2))
            G.append(r*(r1-r2))
            J.append((1+r0)*z-(1-r1+r2-r0)/r)
            c.append((1+r0)*depth-2*(1-r0)/r)
        if gap:
            u=(z-H)/gap
            for r in (10.,35.)[:1+(level>2)]:
                d=1-np.exp(-r*H)
                j0=1/r-H*np.exp(-r*H)/d
                if not a:
                    F.append((np.exp(r*(z-H))-np.exp(-r*H))/d)
                    G.append(r*np.exp(r*(z-H))/d)
                    J.append((np.exp(r*(z-H))-np.exp(-r*H))/(r*d)-z*np.exp(-r*H)/d)
                else:
                    F.append(1-u)
                    G.append(np.full_like(u,-1/gap))
                    J.append(j0+gap*(u-u*u/2))
                c.append(j0+gap/2)
            F.append(4*u*(1-u) if a else np.zeros(n))
            G.append(4*(1-2*u)/gap if a else np.zeros(n))
            J.append(gap*(2*u**2-4*u**3/3) if a else np.zeros(n))
            c.append(2*gap/3)
            if level>=2:
                F.append(4*u*(1-u)*(2*u-1) if a else np.zeros(n))
                G.append((24*u*(1-u)-4)/gap if a else np.zeros(n))
                J.append(-2*gap*u**2*(1-u)**2 if a else np.zeros(n))
                c.append(0.)
        c=np.array(c)
        r=np.eye(len(c))
        # On regular columns the total flux row removes the parabolic primitive.
        r[0,:]-=c/c[0]
        blocks.append((.5*(b-a)*w,np.array(F),np.array(G),np.array(J),r))
    return c,blocks


def scalar_laplace(phi,mask):
    """Lateral energy for vertical velocity at the pressure columns."""
    n=mask.sum()
    idx=np.full(mask.shape,-1,dtype=np.int32)
    idx[mask]=np.arange(n,dtype=np.int32)
    L=sp.csr_matrix((n,n))
    diag=np.zeros(n)
    for axis in range(2):
        z=np.moveaxis(idx,axis,0)
        d=np.moveaxis(phi,axis,0)
        a,b=z[:-1],z[1:]
        both=(a>=0)&(b>=0)
        L+=_springs(a[both],b[both],np.ones(both.sum()),n)
        for u,v,x,y in ((a,b,d[:-1],d[1:]),(b,a,d[1:],d[:-1])):
            cut=(u>=0)&(v<0)
            diag[u[cut]]+=1/_cutcell_alpha(x[cut],y[cut],.05)
    return (L+sp.diags(diag)).tocsr()


def horizontal(grids,h):
    s=mac(grids,h,False)
    nf=(s.pressure[s.pressure>=0]).min()
    v=s.A[:nf,:nf].tocsr()
    b=s.A[nf:,:nf].tocsr()
    return s,v,b,s.F[:nf]


def gram(x,y,w):
    return (x*w)@y.T


def forms(grids,m,gap,level,depth=2.):
    h=1./m
    c,z=profile(gap,level,depth=depth)
    low,V,D,f=horizontal(grids,h)
    open_grids=tuple(np.ones_like(g) for g in grids)
    high,U,E,g=horizontal(open_grids,h)
    valid=grids[0]>0
    pi=np.flatnonzero(valid)
    fi=np.concatenate([(ix>=0).ravel() for ix in low.faces])
    fj=np.flatnonzero(fi)
    reg=len(c)-(1+int(level>=2))*int(gap>0)
    mus=[gram(x,x,w) for w,x,y,j,r in z]
    dz=sum(gram(y,y,w) for w,x,y,j,r in z)
    M=sp.diags(f.sum(axis=1))
    B=scalar_laplace(grids[0],valid)
    J=scalar_laplace(open_grids[0],np.ones_like(valid,dtype=bool))
    I=sp.eye(len(pi),format="csr")
    pressure=[D]*reg
    # For the first gap-only profile, solid columns use the gap bubble
    # as their flux reference. The odd gap mode spans all upper columns.
    wdiv=[D]*reg
    if gap:
        Vh=U[fj,:][:,fj].tocsr()
        Vc=U[fj,:].tocsr()
        Bh=J[pi,:][:,pi].tocsr()
        Dc=E[pi,:].tocsr()
        Df=E[:,fj]
        if (Df[pi,:]-D).nnz or Df.nnz!=D.nnz:
            raise ArithmeticError("Inconsistent restriction")
        pressure=[Df]*reg+[E]*(len(c)-reg)
        wdiv.append(Dc)
        if level>=2:
            wdiv.append(E)
    yw=sum(gram(r.T@x,r.T@x,w) for w,x,y,j,r in z)
    wx=[gram(r.T@j,r.T@j,w) for w,x,y,j,r in z]
    rhs=np.vstack([ci*(f if i<reg else g) for i,ci in enumerate(c)]+
                  [np.zeros((pressure[0].shape[0],2))])
    return locals()


def wblock(tab,i,j):
    # Energy matrix between vertical primitives i and j on their own supports.
    h,gap,reg,B,I,wx,yw=(
        tab[k] for k in ("h","gap","reg","B","I","wx","yw"))
    if j<=reg:
        T=B*(wx[0][i,j]/h**2)+I*yw[i,j]
        if gap:
            T+=tab["Bh"]*(wx[1][i,j]/h**2)
    else:
        J=tab["J"]
        T=J*(wx[1][i,j]/h**2)+sp.eye(J.shape[0],format="csr")*yw[i,j]
        if i<=reg:
            T=T[tab["pi"],:]
    return T


def assembly(tab):
    c,V,D,f,mus,dz,M,wd,pr,reg,gap=(
        tab[k] for k in ("c","V","D","f","mus","dz","M","wdiv","pressure","reg","gap"))
    n=len(c)
    mat=[[None]*(n+1) for i in range(n+1)]
    for i in range(n):
        for j in range(i,n):
            if j<reg:
                A=V*mus[0][i,j]+M*dz[i,j]
                if gap:
                    A+=tab["Vh"]*mus[1][i,j]
            elif i<reg:
                A=tab["Vc"]*mus[1][i,j]
                A+=sp.csr_matrix((f.sum(axis=1)*dz[i,j],(np.arange(len(f)),tab["fj"])),shape=A.shape)
            else:
                A=tab["U"]*mus[1][i,j]+sp.diags(tab["g"].sum(axis=1)*dz[i,j])
            if i>0:
                A+=wd[i].T@wblock(tab,i,j)@wd[j]
            mat[i][j]=sp.triu(A,format="csr") if i==j else A
        mat[i][n]=c[i]*pr[i].T
    mat[n][n]=sp.csr_matrix((mat[0][n].shape[1],)*2)
    upper=sp.bmat(mat,format="csr")
    upper.eliminate_zeros()
    upper.setdiag(upper.diagonal())
    upper.sort_indices()
    return upper


def solve(upper,rhs):
    """Scale velocity and pressure together; refine against the original equations."""
    import pypardiso
    start=perf_counter()
    d=np.sqrt(1/np.maximum(abs(upper).max(axis=0).toarray().ravel(),
                           abs(upper).max(axis=1).toarray().ravel()))
    scale=sp.diags(d)
    a=(scale@upper@scale).tocsr()
    a.setdiag(a.diagonal())
    a.sort_indices()
    del scale
    s=pypardiso.PyPardisoSolver(mtype=-2)
    nrm=np.linalg.norm(rhs,axis=0)
    def linear(b):
        return d[:,None]*s.solve(a,np.asfortranarray(d[:,None]*b))
    try:
        s.factorize(a)
        y=linear(rhs)
        for repeat in range(9):
            residual=upper@y+upper.T@y-upper.diagonal()[:,None]*y-rhs
            rel=np.linalg.norm(residual,axis=0)/nrm
            if max(rel)<5.e-10 or repeat==8:
                break
            y-=linear(residual)
        peak=_peak_mb()
    finally:
        s.free_memory(everything=True)
    print("solved",rel,round(peak),round(perf_counter()-start,2),repeat,flush=True)
    if not 0<=max(rel)<1.e-7:
        raise ArithmeticError("Inadequate residual")
    return y,rel,peak,repeat


def case(d,v,live=None):
    if v=="adaptive":
        if live is None:
            return prior.load(prior.DATA/"lid_designs.npz")[d,v]
        slot=(live/f"select_{d}.txt").read_text(encoding="ascii").strip()
        if slot not in {f"slot{i}" for i in range(4)}:
            raise ValueError("Unexpected slot")
        return prior.load(live/f"lock_{d}.npz")[d,slot]
    if v=="bg":
        return uniform()
    if v=="fab":
        return historical()[d,v]
    return prior.load(prior.DATA/"restore_designs.npz")[d,v]


def outputs(tab,y):
    c,r,h,m,U,low,f,g,pr,wd,reg,pi,gap,valid,depth=(
        tab[k] for k in ("c","z","h","m","high","low","f","g","pressure","wdiv","reg",
                         "pi","gap","valid","depth"))
    vals=np.split(y,np.cumsum([op.shape[1] for op in pr]))
    X,scaled_pressure=vals[:-1],vals[-1]
    vel=np.zeros((len(c),len(g),2))
    for i,x in enumerate(X):
        if i<reg:
            vel[i,tab["fj"]]=x
        else:
            vel[i]=x
    def average(a):
        xy=[a[ix] for ix in U.faces]
        return _means((*xy,None),m)
    field=average(np.tensordot(c,vel,axes=1))
    target=tab["rhs"].T@y/(len(valid)*h)**2
    np.testing.assert_allclose(field.mean(axis=(0,1)),target,rtol=1.e-8,atol=2.e-12)
    if not np.allclose(target.T,target,rtol=1.e-8,atol=1.e-10):
        raise ArithmeticError("Non-reciprocal mean mobility")
    # Minus the divergence is D/h, just as in the open MAC saddle matrix.
    div=[op@x for op,x in zip(pr,X,strict=True)]
    sum_div=np.tensordot(c,np.stack(div),axes=1)/h
    flux=np.max(np.abs(sum_div),axis=0)
    if np.max(flux)>1.e-8:
        raise ArithmeticError("Integrated mass balance failure")
    wcoef=[op@x for op,x in zip(wd,X,strict=True)]
    w2=np.zeros(2)
    total=0.
    p=np.zeros((valid.size,2))
    p[pi if not gap else slice(None)]=scaled_pressure/h
    # The flux multiplier is pressure projected onto the parabolic reference
    # in regular columns, and onto the gap bubble in post-only columns.
    n=len(valid)//m
    pressure=p.reshape(n,m,n,m,2).mean(axis=(1,3))
    nxy=len(valid)**2
    en=np.zeros(2)
    for w,x,q,j,t in r:
        K=gram(t.T@j,t.T@j,w)
        av=np.zeros((len(c),nxy,2))
        for i,v in enumerate(wcoef):
            av[i,pi if i<=reg else slice(None)]=v/h
        w2+=np.einsum("ij,ikb,jkb->b",K,av,av,optimize=True)
        for i in range(1,len(c)):
            for l in range(i,len(c)):
                if total==0:
                    en+=(1 if l==i else 2)*np.sum(wcoef[i]*(wblock(tab,i,l)@wcoef[l]),axis=0)
        total+=w.sum()
    if (np.min(w2)<-1.e-12 or np.min(en)<-1.e-10 or
            np.max(en/np.diag(tab["rhs"].T@y))>1+1.e-8):
        raise ArithmeticError("Inconsistent vertical energy")
    layer=np.zeros_like(field)
    top=np.zeros_like(field)
    if gap:
        weight,F,*_=r[-1]
        mat=np.tensordot(F@weight,vel,axes=1)
        layer=average(mat)
        mat[tab["fj"]]=0.
        top=average(mat)
    return dict(fields=field,pressure=pressure,upper=layer,over_tip=top,
                flux=flux,vertical_rms=np.sqrt(np.maximum(0.,w2)/(total*nxy)),
                vertical_energy=en/np.diag(tab["rhs"].T@y))


def name(root,d,v,m,gap_um,level,depth_um):
    prefix="bg" if v=="bg" else d+"_"+v
    return root/f"{prefix}_M{m}_H{depth_um}_G{gap_um}_Z{level}.npz"


def signature():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def device(root,d,v,m,gap_um,level,depth_um,live=None):
    from .tol_geometry import ProcessWall
    micro=archived_workflow(root)[0]
    path=name(root,d,v,m,gap_um,level,depth_um)
    pair=case(d,v,live)
    key=geometry_id(*pair)
    init=dict(key=key,mesh=m,gap_um=gap_um,depth_um=depth_um,level=level,signature=signature())
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            if any(f[k].item()!=value for k,value in init.items()):
                raise ValueError("Stale experiment")
            return
    start=perf_counter()
    grids=assemble(ProcessWall(micro,0.,samples=2880),*pair,m)
    sealed=_connected(grids)
    tab=forms(grids,m,gap_um/800,level,depth_um/800)
    upper=assembly(tab)
    print("matrix",d,v,m,gap_um,level,upper.shape[0],upper.nnz,round(_peak_mb()),round(perf_counter()-start,2),flush=True)
    y,rel,peak,refinements=solve(upper,tab["rhs"])
    ndof=upper.shape[0];nnz=upper.nnz
    del upper
    result=outputs(tab,y)
    del tab
    sec=perf_counter()-start
    path2=name(root,d,v,m,0,0,depth_um)
    if not path2.exists():
        start2=perf_counter()
        z=planar(grids,m,12./(depth_um/800)**2)
        persist(path2,**dict(init,gap_um=0,level=0),**z,seconds=perf_counter()-start2)
    persist(path,**result,**init,seconds=sec,peak=peak,ndof=ndof,nnz=nnz,
            sealed=sealed,residuals=rel,refinements=refinements)
    print("done",path.name,round(sec,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("output/LidFull"))
    p.add_argument("--device",default="comp_conc")
    p.add_argument("--tag",default="bg")
    p.add_argument("--mesh",default=8,type=int)
    p.add_argument("--gap",default=160,type=int)
    p.add_argument("--depth",default=1600,type=int)
    p.add_argument("--level",default=1,type=int)
    p.add_argument("--live",type=Path,help="read the already locked adaptive slot from output/Lid1")
    a=p.parse_args()
    device(a.root.resolve(),a.device,a.tag,a.mesh,a.gap,a.level,a.depth,a.live)
