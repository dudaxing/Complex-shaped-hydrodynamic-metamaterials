"""Two-state necessary conditions for the scalar transfer family. No 3D certification."""
from fractions import Fraction as Q
import numpy as np
from . import restore_gain_gap as gg, restore_circular as rc
from . import lid_states as st, lid_model as md, lid_mac as lm

DEV=("comp_conc","circ_conc")
STRESS=(1.,1.5,2.)
ETA=Q("2e-9")


def exact(x):
    return np.array([Q(float(t)) for t in x.flat]).reshape(2,2)


def close(x,k,drag,a):
    I=np.eye(2,dtype=int)
    T=I-a*drag*k
    if gg.det(T)<=0:
        raise ArithmeticError("Singular shear transfer")
    return ((1-a)*x+(a/drag)*I-a*k)@gg.adj(T)/gg.det(T)


def controls(d,m,raw,kappa):
    # Always re-evaluate H at the same stress, original spacer and original gaps.
    y=st.evaluate(d,raw,1600,np.array([0.,160.]),kappa)
    fab=md.reference(d)[1][gg.MESHES.index(m)]
    return [Q(float(x))+gg.OBS for x in (y[0,2],y[0,3],y[1,3],fab)]


def limit(d,m,r,g,kappa,raw,ref,protect=True):
    if d not in DEV or m not in gg.MESHES or (r,g) not in md.VERTICAL:
        raise ValueError("Invalid proof support")
    lo,hi=(gg.GLO,gg.GHI) if d==DEV[0] else (rc.GOAL,rc.GOAL)
    k=rc.KAPPA if d==DEV[1] and protect else Q(0)
    if k and rc.trial(m)[2]<k:
        raise ArithmeticError("Unproven frame bound")
    D=1600+r
    q=Q(12*800**2,D**2)
    a,b=(Q(str(kappa))*Q(x,D)**3 for x in (g,g+160))
    if not 0<=a<b<1 or q>3:
        raise ValueError("Invalid closure")
    _,kb,_,y,_=st.decode(raw)
    kb,y=exact(kb),exact(y)
    B,S=(gg.background(close(y,kb,q,t)) for t in (a,b))
    l0,f0,fs,fab=ref
    slack=(gg.EPSILON+10*gg.TOLERANCE)/gg.SPEED
    radius=l0+slack
    # X=A_a and Y=q^{-1}X^{-1}-I.
    low=lo*B.lower-radius*B.norm
    u=(hi+radius)*B.norm
    if min(low-q*u*u,B.det_lo,S.det_lo)<=0:
        raise ArithmeticError("Monotonicity failure")
    U=hi+min(f0+slack,(1+gg.TOLERANCE)*fab)
    V=lo-fs-slack
    w=hi*B.w+radius*B.norm
    x=U**2*B.det_hi
    rho=(b-a)/(1-a)
    z=rho*(1-q*k)/(1-b*q*k)
    # Exact resolvent comparison with a symmetric passive K0.
    dz=rho*q*ETA/(1-b-b*q*ETA)
    e=(1/q+u)*dz
    guard=(2*(u+(1/q+u)*z)+e)*e
    upper=(1-z)**2*x+2*z*(1-z)/q*gg.sqrt_hi(x+w*w)+(z/q)**2+guard
    if V<=0:
        raise ValueError("Trivial short requirement")
    gs=gg.sqrt_hi(upper/S.det_lo)
    return dict(device=d,mesh=m,rise=r,gap=g,kappa=kappa,frame=float(k),q=float(q),
                alpha=float(a),beta=float(b),z=float(z),guard=float(guard),pd=float(low-q*u*u),
                G0_max=float(U),G160_required=float(V),G160_upper=float(gs),
                excess_um_s=float(gg.SPEED*(V-gs)),excluded=int(gs<V))


def compute(bank):
    for d in DEV:
        for m in gg.MESHES:
            i=st.INDEX[m,"nominal"]
            old=bank[st.bank_tag(d,"inc",0)][i]
            for kappa in STRESS:
                ref=controls(d,m,old,kappa)
                for r,g in md.VERTICAL:
                    raw=bank[st.bank_tag(d,"generic",r)][i]
                    for flag in ([True,False] if d==DEV[1] else [False]):
                        yield limit(d,m,r,g,kappa,raw,ref,flag)


if __name__=="__main__":
    rows=list(compute(st.load_bank()))
    lm.save("bounds",rows)
    for q in rows:
        if q["kappa"]==1 and q["gap"]==0:
            print(q)
