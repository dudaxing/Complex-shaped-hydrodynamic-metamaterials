"""A continuum witness against the universal cubic bound, plus independent MAC solves.

No closure, velocity sample or floating-point integration is used in the proof.
The additional rectangle is a mathematical control, not an archived design.
"""
from fractions import Fraction as F
from math import isqrt

PITCH=800
POST_X=704
POST_Y=320
MESHES=(20,40,60,80)
DEPTHS=(1600,1680)
GAPS=(20,40,80,160)


def derivative(p):
    return tuple(j*x for j,x in enumerate(p) if j)


def inner(p,q):
    """Exact integral of two polynomials on [0,1] in ascending powers."""
    return sum(F(x*y,i+j+1) for i,x in enumerate(p) for j,y in enumerate(q))


def norms(p,length):
    out=[]
    for j in range(3):
        out.append(inner(p,p)*length**(1-2*j))
        p=derivative(p)
    return out


def proof(depth_um,gap_um):
    """Fractional lower bound on the change of Qyy, in pitch units."""
    D=F(depth_um,PITCH)
    g=F(gap_um,PITCH)
    b=F(POST_Y,PITCH)
    eps=1-F(POST_X,PITCH)
    L=1-b
    if not 0<2*g<D:
        raise ValueError("Trial fields require height above two gaps")
    f=(0,0,16,-32,16)
    # First two clamped Hermite functions on the upper half of the trial band.
    # Extend evenly/oddly across the tip. The second function has unit slope there.
    H=(1,0,-3,2)
    S=(0,g,-2*g,g)
    fy=norms(f,L)

    def energy(v):
        vz=norms(v,g)
        return 2*(fy[2]*vz[0]+2*fy[1]*vz[1]+fy[0]*vz[2])
    A=energy(H)
    C=energy(S)
    line=L*inner(f,(1,))
    boost=line**2/A+(g*line/2)**2/C
    qmax=D*eps**3/(12*b)
    r=1-2*g/D
    # Round sqrt(r^3) down, so the subtracted loss is rounded up.
    den=10**15
    lower=F(isqrt((r**3*den**2)//1),den)
    if not lower**2<=r**3<(lower+F(1,den))**2:
        raise ArithmeticError("Square-root bracket failed")
    loss=qmax*(1-lower)**2/(1-r**2)
    roof=g**3/12
    return dict(qmax=qmax,energy_even=A,energy_odd=C,boost=boost,loss_upper=loss,
                margin_lower=boost-loss,roof=roof,ratio_lower=1+(boost-loss)/roof)


def certificate():
    for h in DEPTHS:
        for gap in GAPS:
            bound=proof(h,gap)
            exact=bound["ratio_lower"]
            yield dict(depth_um=h,gap_um=gap,width_um=POST_X,span_um=POST_Y,
                       **{k:float(v) for k,v in bound.items()},
                       numerator=exact.numerator,denominator=exact.denominator,
                       refutes=int(exact>1))


def rectangle(m):
    """Exact integer comparison at pressure centres and the two face lattices."""
    import numpy as np
    i,j=np.indices((m,m))
    arrays=[]
    for a,b in ((1,1),(0,1),(1,0)):
        x=np.abs(2*i+a-m)*PITCH-POST_X*m
        y=np.abs(2*j+b-m)*PITCH-POST_Y*m
        d=np.hypot(x.clip(min=0),y.clip(min=0))+np.maximum(x,y).clip(max=0)
        arrays.append(d/(2.*PITCH*m))
    return np.stack(arrays)


def compute(m):
    import numpy as np
    from time import perf_counter
    from . import lid_local as flow
    from .lid_local_audit import cap
    d=rectangle(m)
    info={"mesh":m}
    for g in (0,160):
        start=perf_counter()
        s=flow.system(d,m*g//PITCH)
        x,n,r=flow.solve(s)
        y,_,stats=flow.metrics(s,x)
        del s,x
        err=cap(dict(m=m,g=g,residual=r,**stats,
                     **dict(zip(("Qxx","Qxy","Qyx","Qyy"),y.ravel(),strict=True))))
        info.update({k+str(g):v for k,v in dict(Qxx=y[0,0],Qyy=y[1,1],Qxy=y[0,1],cap=err,
                     residual=r,rec=stats["rec"],power=stats["power"],dof=stats["dof"],
                     iterations=n,seconds=perf_counter()-start).items()})
        print("witness",m,g,y[1,1],n,r,flush=True)
    dy=info["Qyy160"]-info["Qyy0"]
    exact=proof(1600,160)
    limit=float(exact["roof"])
    safe=(dy-info["cap0"]-info["cap160"])/limit
    if not np.isfinite(safe):
        raise ArithmeticError("Bad ratio")
    return dict(info,increment=dy,discrete_ratio=dy/limit,discrete_lower=safe,
                continuum_lower=float(exact["ratio_lower"]))


if __name__=="__main__":
    from argparse import ArgumentParser
    from concurrent.futures import ProcessPoolExecutor
    from .stop_model import DATA,write_table
    p=ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--only-proof",action="store_true")
    args=p.parse_args()
    write_table(DATA/"lid_local_witness.csv",list(certificate()))
    if not args.only_proof:
        if args.workers==1:
            rows=list(map(compute,MESHES))
        else:
            with ProcessPoolExecutor(args.workers) as pool:
                rows=list(pool.map(compute,MESHES))
        write_table(DATA/"lid_local_rectangle.csv",rows)
