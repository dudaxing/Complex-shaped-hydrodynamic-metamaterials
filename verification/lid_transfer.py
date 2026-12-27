"""Diagnostic transport of independent periodic background measurements, no tuning of the search."""
import numpy as np
from . import lid_bounds as bd, lid_states as st, lid_mac as lm, lid_study as study


def fit(depth,flux0,flux160):
    # Depth-integrated mean mobility. The dimensionless empty-channel value is 1.
    x,y=12*np.array([flux0,flux160])/(depth/800.)**3
    if not 0<x<y<1:
        raise ValueError("Nonpassive background")
    alpha=(y-x)/(1-2*x+x*y)
    if abs(x+alpha*(1-x)**2/(1-alpha*x)-y)>1.e-12:
        raise ArithmeticError("Failed inverse")
    return alpha*(depth/160)**3


def calibrate():
    rows=lm.rows("local_height")
    def flux(a):
        return .5*(float(a["Qxx"])+float(a["Qyy"]))
    return {r:fit(1600+r,*(flux(next(q for q in rows if q["label"]=="bg" and
                int(q["mesh"])==int(q["mz"])==80 and int(q["depth_um"])==1600+r
                and int(q["gap_um"])==g)) for g in (0,160))) for r in lm.RISES}


def bracket(d,old):
    def value(k):
        return bd.limit(d,60,0,0,k,old,bd.controls(d,60,old,k))["excess_um_s"]
    a,b=1.,5.
    if value(a)<=0 or value(b)>=0:
        raise ValueError("No sign bracket")
    for _ in range(25):
        c=(a+b)/2
        if value(c)>0:
            a=c
        else:
            b=c
    return a,b


def compute(bank,pairs):
    fitmap=calibrate()
    for d in bd.DEV:
        low,hi=bracket(d,bank[st.bank_tag(d,"inc",0)][st.INDEX[60,"nominal"]])
        for m in (50,60):
            i=st.INDEX[m,"nominal"]
            old=bank[st.bank_tag(d,"inc",0)][i]
            ctrl=bd.controls(d,m,old,fitmap[0])
            h=st.evaluate(d,old,1600,np.array([0,160]),fitmap[0])
            fab=bd.md.reference(d)[1][(50,60).index(m)]
            for r,k in fitmap.items():
                for arm in bd.md.ARMS:
                    raw=bank[st.bank_tag(d,arm,r)][i]
                    z=bd.limit(d,m,r,0,k,raw,ctrl)
                    y=st.evaluate(d,raw,1600+r,np.array([0,160]),k)
                    dl0,df0,dl1,df1=((y-h)[:,2:4]*float(bd.gg.SPEED)).ravel()
                    passing=(max(dl0,df0,dl1,df1)<=study.EPS+10*study.TOL
                             and y[0,3]<=fab*(1+study.TOL))
                    if z["excluded"] and passing:
                        raise ArithmeticError("Contradictory witness")
                    yield dict(**z,arm=arm,key=lm.geometry_id(*pairs[d,arm]),k_H=fitmap[0],
                               root60_left=low,root60_right=hi,DL0=dl0,DF0=df0,DL160=dl1,DF160=df1,
                               cap=fab,F0=y[0,3],short=y[1,3],pass_two=int(passing))


if __name__=="__main__":
    lm.save("transfer",compute(st.load_bank(),study.layouts()))
