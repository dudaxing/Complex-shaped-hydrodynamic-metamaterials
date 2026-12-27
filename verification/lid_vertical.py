"""Differential and off-anchor checks of the height and gap model."""
import numpy as np
from . import lid_states as st, lid_mac as lm

PATHS=((1.,-1.),(1.,0.),(0.,1.))


def derivative(A,K,U,V,H,g,dh,dg):
    """Return integrated core and derivative for an arbitrary full-column tangent."""
    I=np.eye(2)
    D=H+g
    p=dg+dh
    q=12*(800./D)**2
    dq=-2*q*p/D
    a=(g/D)**3
    da=3*(g/D)**2*(dg-g*p/D)/D
    R=np.linalg.inv(I-a*q*K)
    dR=R@((da*q+a*dq)*K+a*q*V)@R
    B=I/q-A
    C=I/q-(1-a)*B@R
    T=-dq/q**2*I
    dC=T+da*B@R-(1-a)*((T-U)@R+B@dR)
    return D*C/800.,(p*C+D*dC)/800.


def drag(d):
    return 12*(800./d)**2


def core(bank,d,v,m,r,t="nominal"):
    k,kb,x,y,_=st.decode(bank[st.bank_tag(d,v,r)][st.INDEX[m,t]])
    return np.stack([x,k,y,kb])


def slopes(bank):
    for d in lm.DEVICES:
        for v in ("generic","adaptive","flat"):
            for m in lm.GRIDS:
                base=core(bank,d,v,m,0)
                slope=(core(bank,d,v,m,80)-base)/(drag(1680)-drag(1600))
                for gap in (0.,40.,160.):
                    for dh,dg in PATHS:
                        # Zero-gap validation uses only one-sided physical perturbations.
                        if not gap and dh+dg==0:
                            continue
                        D=1640.
                        def value(t,device=True):
                            depth=D+t*(dh+dg)
                            x,k,y,b=base+slope*(drag(depth)-drag(1600))
                            alpha=((gap+t*dg)/depth)**3
                            P,c=st.dual(np.stack([k,b]),np.asarray(drag(depth)),np.asarray(alpha))
                            a,h=depth/800.*(np.stack([x,y])@P+c)
                            return a@np.linalg.inv(h)
                        x,k,y,b=base+slope*(drag(D)-drag(1600))
                        u,z,w,l=slope*(-2*drag(D)*(dh+dg)/D)
                        a,da=derivative(x,k,u,z,D-gap,gap,dh,dg)
                        c,dc=derivative(y,b,w,l,D-gap,gap,dh,dg)
                        C=a@np.linalg.inv(c)
                        delta=(da-C@dc)@np.linalg.inv(c)
                        def fd(h):
                            if gap:
                                return (value(h)-value(-h))/(2*h)
                            return (-3*value(0)+4*value(h)-value(2*h))/(2*h)
                        errors=[np.linalg.norm(delta-fd(h),2) for h in (1.,.5,.25,.125)]
                        yield dict(device=d,variant=v,mesh=m,gap=gap,dh=dh,dg=dg,norm=np.linalg.norm(delta,2),
                                   err1=errors[0],err_half=errors[1],err_quarter=errors[2],err_eighth=errors[3])


def response(u,H,g):
    x,k,y,b=u
    P,c=st.dual(np.stack([k,b]),np.asarray(drag(H)),np.asarray((g/H)**3))
    A,B=np.stack([x,y])@P+c
    C=A@np.linalg.inv(B)
    return C,np.sqrt(np.linalg.det(C)),np.rad2deg(np.arctan2(C[1,0]-C[0,1],np.trace(C)))


def interpolation(bank):
    # This comparison isolates drag transport from R6 reconstruction and lateral editing.
    for d in lm.DEVICES:
        for v in ("generic","adaptive","flat"):
            for m in lm.GRIDS:
                x=core(bank,d,v,m,0)
                slope=(core(bank,d,v,m,80)-x)/(drag(1680)-drag(1600))
                for t in lm.sources(m):
                    D=lm.physical(t)[1]
                    y=core(bank,d,v,m,0,t)
                    truth=core(bank,d,v,m,80,t)
                    estimate=y+slope*(drag(D+80)-drag(D))
                    for g in (0.,160.):
                        a,b,c=response(truth,D+80,g)
                        e,f,h=response(estimate,D+80,g)
                        yield dict(device=d,variant=v,mesh=m,source=t,gap=g,error=np.linalg.norm(a-e,2),
                                   gain_error=f-b,angle_error=h-c,unchanged=np.linalg.norm(a-response(y,D+80,g)[0],2))


if __name__=="__main__":
    bank=st.load_bank()
    lm.save("differential",slopes(bank))
    lm.save("secant",interpolation(bank))
