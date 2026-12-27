"""Exact sign audit of angular margins over the continuous 0 to 240 um gap.

Only the supplied binary64 *mean matrices* and the algebraic gap closure are
certified. Numerical PDE errors and uncertainty in the closure are separate.
"""
from fractions import Fraction as R
from math import comb

import numpy as np

GMAX=240
BITS=36


def rational(x):
    return np.array([[R.from_float(float(t)) for t in row] for row in x],dtype=object)


def bernstein(c):
    """Ascending power coefficients -> Bernstein coefficients on [0,1]."""
    n=len(c)-1
    return [sum(c[j]*R(comb(k,j),comb(n,j)) for j in range(k+1)) for k in range(n+1)]


def isolate(c, bits=BITS):
    """Return dyadic brackets with one open-interval zero, or fail closed.

    Interior zeros must be simple, separated and not on subdivision points.
    """
    roots=[]

    def visit(b,k,i):
        if not b[0] or not b[-1]:
            raise ValueError("Unexpected dyadic tie")
        signs=[v>0 for v in b if v]
        v=sum(x!=y for x,y in zip(signs,signs[1:]))
        if not v:
            return
        if k==bits:
            if v!=1:
                raise ValueError("Unresolved crossing")
            roots.append(i)
            return
        left,right=[b[0]],[b[-1]]
        while len(b)>1:
            b=[(x+y)/2 for x,y in zip(b,b[1:])]
            left.append(b[0])
            right.append(b[-1])
        visit(left,k+1,2*i)
        visit(right[::-1],k+1,2*i+1)

    visit(bernstein(c),0,0)
    return roots


def adj(a):
    d=a[:,::-1,::-1].transpose(0,2,1).copy()
    d[:,0,1]*=-1
    d[:,1,0]*=-1
    return d


def det(a):
    return np.convolve(a[:,0,0],a[:,1,1])-np.convolve(a[:,0,1],a[:,1,0])


def product(a,b):
    c=np.zeros((len(a)+len(b)-1,2,2),dtype=object)
    for i,u in enumerate(a):
        for j,v in enumerate(b):
            c[i+j]+=u@v
    return c


def pair(core_mean,mean,depth):
    """Dimensionless depth and gap are scaled by pitch 800 um."""
    a,k=rational(core_mean),rational(mean)
    r=R(GMAX,depth)**3
    lam=R(12)*R(800,depth)**2
    eye=rational(np.eye(2))
    n=np.stack((a,r*(eye/lam-k-a)))
    d=np.stack((eye,-r*lam*k))
    for m in (n,d):
        if min(bernstein(det(m)))<=0:
            raise ValueError("Insufficient determinant margin")
    return n,d


def phasor(x,bg):
    """Real, imaginary parts of the numerator for the conformal component."""
    n,d=x
    ref,base=bg
    p=product(product(n,adj(d)),product(base,adj(ref)))
    a,b=p[:,0,0]+p[:,1,1], p[:,1,0]-p[:,0,1]
    if min(bernstein(a)+bernstein(b))<=0:
        raise ValueError("Angles must lie in the first quadrant")
    return a,b


def factors(x,y):
    """The product has the sign of F_x minus F_y with target pi/8."""
    a,b=x
    c,d=y
    bc,ad=np.convolve(b,c),np.convolve(a,d)
    return bc-ad, bc+ad+np.convolve(b,d)-np.convolve(a,c)


def compare(x,y):
    """Integer bin i brackets a tie in t=(gap/GMAX)^3 at i/2^BITS."""
    c,d=factors(x,y)
    crossings=sorted((i,label) for f,label in ((c,"equal"),(d,"opposite")) for i in isolate(f))
    if len(crossings)!=len({i for i,label in crossings}):
        raise ValueError("Overlapping crossings")
    sign=1 if c[0]*d[0]>0 else -1
    out=[]
    if not crossings:
        return [dict(factor="none",bin=-1,bits=BITS,gap_um="",left=sign,right=sign)]
    for i,label in crossings:
        approx=GMAX*((i+.5)/2**BITS)**(1/3)
        out.append(dict(factor=label,bin=i,bits=BITS,gap_um=approx,left=sign,right=-sign))
        sign*=-1
    if sign!=(1 if sum(c)*sum(d)>0 else -1):
        raise ArithmeticError("Unaccounted transition")
    return out


def phasor_at(z,gap):
    """Evaluate with integer-micrometre gap and rational coefficients."""
    return tuple(np.polynomial.polynomial.polyval(R(gap,GMAX)**3,q) for q in z)


def sqrt_floor(x,n):
    """A rigorous lower bound on the nonnegative square root, in steps 1/n."""
    from math import isqrt
    return R(isqrt(x.numerator*n*n//x.denominator),n)


def decreasing_rate(z):
    a,b=z
    da,db=([i*c for i,c in enumerate(p) if i] for p in z)
    # -d theta/dt = (a' b - a b')/(a^2 + b^2).
    num=np.convolve(da,b)-np.convolve(a,db)
    den=np.convolve(a,a)+np.convolve(b,b)
    lower=min(bernstein(num))/max(bernstein(den))
    if lower<=0:
        raise ArithmeticError("Angular monotonicity not certified")
    return lower


def above_cap(x,y):
    a,b=x
    c,d=y
    minus=b*c-a*d
    plus=b*c+a*d+b*d-a*c
    if min(minus,plus)<=0:
        return R(0)
    squared=min(minus**2,plus**2/2)/((a*a+b*b)*(c*c+d*d))
    return sqrt_floor(squared,10**12)


def short_excess(x,h):
    """Lower bound on velocity penalty using the fixed 1600 um speed."""
    a,b=x
    c,d=h
    if (d*d+2*c*d-c*c>=0 or a*d-b*c<=0):
        return R(0)
    sq=(a*d-b*c)**2/((a*a+b*b)*(c*c+d*d))
    speed=R(1624000,60*64)
    return sqrt_floor(sq*(speed*R(49,50))**2,10**6)


def incompatible(z,fab,h):
    """Sufficient certificate for *all continuous* nominal offsets 0..80.

    Inputs are the candidate phasor and the two historical (1600) phasors.
    The split is restricted to integers. The rejected set need not be.
    """
    rate=decreasing_rate(z)
    cap=phasor_at(fab,0)
    limit=phasor_at(h,160)
    for split in range(80,-1,-1):
        lower=above_cap(phasor_at(z,split),cap)
        if split and lower<=R(2,10**10):
            continue
        penalty=short_excess(phasor_at(z,160+split),limit)
        return dict(rate_rad=float(rate),split_um=split,nominal_lower_rad=float(lower),
                    short_lower_um_s=float(penalty),excluded=int(penalty>R(1,10)+R(1,10**10)))
    raise AssertionError("Missing zero split")
