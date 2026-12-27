"""Offline comparison and algebraic error envelope for the periodic short-column study."""
from collections import defaultdict
from math import sqrt
from pathlib import Path
import numpy as np

from .lid_local_run import MARKS, MESHES, GAPS, DATA, REQUESTS
from .stop_model import read, write_table
from .tol_response import couple


def matrix(row,key="Q"):
    return np.array([float(row[key+i]) for i in MARKS]).reshape(2,2)


def sym(a):
    return .5*(a+a.T)


def cap(x,paths=False):
    """Absolute mobility error from a dual and a tree-corrected primal test.

    Uses exact-arithmetic inequalities and assumes residual summaries upper bound
    the true residuals with the stated numerical guard. Not an interval PDE bound.
    """
    if int(x.get("g",x.get("gap_um")))<0:
        raise ValueError("3D fields required")
    m=int(x.get("m",x.get("mesh")))
    mz=int(x.get("mz",m))
    n=int(x.get("depth_um",1600))*mz//800
    r=mz/m
    qnorm=np.linalg.norm(matrix(x))
    lam=2.*r*r/(n*(n+1))
    rho=(float(x["residual"])+1.e-10)*sqrt(2*n)/m
    mass=float(x["power"])+1.e-10
    # Squared energy norm of the velocity estimate controls its Euclidean norm.
    unorm=sqrt(mz*(1.+mass)*qnorm/lam)
    node_max=n*m*m
    if paths:
        # Vertical to the top layer, then a path in the top pressure graph.
        # No gap: any connected 2D path suffices. Gap: full periodic grid.
        gap=int(x.get("g",x.get("gap_um")))
        distance=n-1+(2*(m//2) if gap else m*m-1)
        eta=sqrt(node_max*distance)*rho
    else:
        eta=.5*sqrt(node_max*(node_max-1))*rho
    error=max(rho**2/lam,2*rho*eta+120*r*r*eta**2)
    return qnorm*mass+(2*unorm*rho+error)/mz


def projected(zero,g):
    """Old closure fed either by the planar solution or a 3D nominal anchor."""
    return couple((.5*zero)[None,None],2.,g/800.)[0,0]


def gain(q,b):
    return sqrt(float(np.linalg.det(q)/np.linalg.det(b)))


def ratio(a,b):
    return np.linalg.norm(a)/np.linalg.norm(b)


def report(raw):
    index={(q["label"],int(q["m"]),int(q["g"])):q for q in raw}
    for (label,m,g),q in index.items():
        if g<=0:
            continue
        nominal=index[label,m,0]
        k=sym(matrix(q));k0=sym(matrix(nominal));bg=sym(matrix(index["bg",m,g]))
        bg0=sym(matrix(index["bg",m,0]))
        kp=2.*sym(matrix(index[label,m,-1]));bp=2.*sym(matrix(index["bg",m,-1]))
        direct=projected(kp,g);base=projected(k0,g)
        old_bg=projected(bp,g);anchor_bg=projected(bg0,g)
        delta=k-k0; old=direct-kp; anchor=base-k0
        e0,e1=cap(nominal),cap(q)
        low,high=np.linalg.eigvalsh(delta)
        roof=(g/800.)**3/12
        tip=sym(matrix(q,"T"))
        # The explicit term of the old closure is reported only for scale.
        alpha=(g/1600.)**3
        B=np.linalg.solve(np.eye(2)-1.5*alpha*k0,(1-alpha)*np.eye(2))
        explicit=roof*(np.eye(2)-1.5*k0@B)
        _,v=np.linalg.eigh(k0)
        turn=float(abs(v[:,0]@delta@v[:,1])/np.linalg.norm(delta))
        if np.linalg.norm(k0-.5*np.trace(k0)*np.eye(2))<1.e-8*np.linalg.norm(k0):
            turn=""
        a=gain(k,bg);a0=gain(k0,bg0);old_a=gain(direct,old_bg);old_a0=gain(kp,bp)
        yield dict(label=label,key=q["key"],mesh=m,gap_um=g,
                   error_nominal=ratio(kp-k0,k0),error_total=ratio(direct-k,k),
                   error_increment=ratio(old-delta,delta),error_anchor=ratio(anchor-delta,delta),
                   error_anchored_total=ratio(base-k,k),
                   cap0=e0,cap_gap=e1,roof=roof,delta_min=low,delta_max=high,
                   lower_ratio=(low-e0-e1)/roof,upper_ratio=(high+e0+e1)/roof,
                   over_min=int(low-e0-e1>roof),over_max=int(high-e0-e1>roof),
                   top_share=np.trace(tip)/np.trace(k),explicit_share=np.trace(explicit)/np.trace(base),
                   w_fraction=q["w_fraction"],off_axis=turn,
                   gain0=a0,gain=a,delta_gain=a-a0,old_gain0=old_a0,old_gain=old_a,
                   old_delta_gain=old_a-old_a0,anchored_gain=gain(base,anchor_bg),
                   anchored_delta_gain=gain(base,anchor_bg)-a0)


def transitions(data,names):
    idx={(r["label"],int(r["mesh"]),int(r["gap_um"])):r for r in data}
    cells={(q["device"],int(q["i"]),int(q["j"]),q["variant"]):q["label"] for q in names}
    for d,i,j,seq in REQUESTS[1:]:
        # Every group starts with H. Include H to fab, plus each changed layout pair.
        for u,v in dict.fromkeys([("inc","fab"),(seq[-2],seq[-1]),("inc",seq[-1]),
                                  ("best","hedge") if "hedge" in seq else ("inc",seq[1])]):
            a,b=cells[d,i,j,u],cells[d,i,j,v]
            if a==b:
                continue
            for m in MESHES:
                for g in GAPS[1:]:
                    x,y=idx[a,m,g],idx[b,m,g]
                    def diff(k):
                        return float(y[k])-float(x[k])
                    p=diff("delta_gain")
                    q=diff("old_delta_gain")
                    r=diff("anchored_delta_gain")
                    yield dict(device=d,i=i,j=j,before=u,after=v,src=a,dst=b,mesh=m,gap_um=g,
                               gain0=diff("gain0"),gain=diff("gain"),old_gain=diff("old_gain"),
                               anchored_gain=diff("anchored_gain"),interaction=p,old_interaction=q,
                               anchor_interaction=r,opposite=int(p*q<0),opposite_anchor=int(p*r<0))


def summary(items):
    bins=defaultdict(list)
    for r in items:
        bins[int(r["mesh"]),int(r["gap_um"])].append(r)
    for (m,g),group in sorted(bins.items()):
        def vec(key):
            return np.array([float(q[key]) for q in group])
        off=[float(q["off_axis"]) for q in group if q["off_axis"]!=""]
        yield dict(mesh=m,gap_um=g,n=len(group),
                   nominal_median=np.median(vec("error_nominal")),
                   total_median=np.median(vec("error_total")),
                   anchor_total_median=np.median(vec("error_anchored_total")),
                   increment_median=np.median(vec("error_increment")),
                   anchor_min=min(vec("error_anchor")),anchor_median=np.median(vec("error_anchor")),
                   anchor_max=max(vec("error_anchor")),
                   lower=min(vec("lower_ratio")),upper=max(vec("upper_ratio")),
                   strong=int(sum(vec("over_min"))),weak=int(sum(vec("over_max"))),
                   vertical_min=min(vec("w_fraction")),vertical_max=max(vec("w_fraction")),
                   off_axis_max=max(off),top_median=np.median(vec("top_share")),
                   explicit_median=np.median(vec("explicit_share")),
                   gain_mae=np.mean(abs(vec("delta_gain")-vec("old_delta_gain"))),
                   anchor_gain_mae=np.mean(abs(vec("delta_gain")-vec("anchored_delta_gain"))))


def varied(data):
    """Compare plate heights and slopes in g, always holding D,mesh and shape fixed."""
    series=defaultdict(list)
    for q in data:
        series[q["label"],int(q["mesh"]),int(q["mz"]),int(q["depth_um"])].append(q)
    for (label,m,z,d),rows in sorted(series.items()):
        states={int(q["gap_um"]):q for q in rows}
        d0=d/800.
        nom=states[0]
        H=sym(matrix(nom))
        K=sym(matrix(nom,"K"))
        budget=cap(nom)
        b0=prev_error=None
        for g,q in sorted(states.items()):
            if g==0:
                continue
            y=sym(matrix(q))
            direct=couple(K[None,None],d0,g/800.)[0,0]
            fixed=couple((H/d0)[None,None],d0,g/800.)[0,0]
            delta=y-H
            anchor=fixed-H
            planar=direct-d0*K
            eig=np.linalg.eigvalsh(delta)
            size=np.linalg.norm(delta)
            slope=np.log2(size/b0) if b0 is not None else ""
            path=cap(nom,paths=True)+cap(q,paths=True)
            err=sqrt(2.)*path
            if not size>err:
                raise ArithmeticError("Increment too small to bracket slope")
            low=high=""
            if b0 is not None:
                low=np.log2((size-err)/(b0+prev_error))
                high=np.log2((size+err)/(b0-prev_error))
            b0,prev_error=size,err
            roof=(g/800.)**3/12.
            yield dict(label=label,mesh=m,mz=z,depth_um=d,gap_um=g,layers=int(q["gap_nodes"]),
                       size=size,exponent=slope,exponent_lower=low,exponent_upper=high,
                       path_error=err,path_min_lower=(eig[0]-path)/roof,
                       path_min_upper=(eig[0]+path)/roof,path_max_lower=(eig[1]-path)/roof,
                       roof=roof,
                       trace_scale=np.trace(delta)/(2*roof),
                       lower_ratio=(eig[0]-budget-cap(q))/roof,
                       upper_ratio=(eig[1]+budget+cap(q))/roof,
                       nominal=np.trace(H)/2,mean=np.trace(y)/2,
                       rel_increment=size/np.linalg.norm(H),error_planar=ratio(planar-delta,delta),
                       error_anchor=ratio(anchor-delta,delta),error_total=ratio(fixed-y,y))


def edit_bounds(edits,raw):
    """Propagate positive-definite brackets through normalized determinant ratios."""
    samples={}
    for q in raw:
        m,g=int(q["m"]),int(q["g"])
        if g<0:
            continue
        a=sym(matrix(q))
        for sign in (-1,1):
            y=a+sign*cap(q)*np.eye(2)
            if np.linalg.eigvalsh(y)[0]<=0:
                raise ValueError("Cannot bound gain with a singular lower matrix")
            samples[q["label"],m,g,sign]=y

    for edit in edits:
        m,g=edit["mesh"],edit["gap_um"]
        def interval(label,sign,anchor):
            if label=="bg":
                return 0.
            def response(k,s):
                z=samples[k,m,0 if anchor else g,s]
                return projected(z,g) if anchor else z
            new=gain(response(label,sign),response("bg",-sign))
            old=gain(samples[label,m,0,-sign],samples["bg",m,0,sign])
            return new-old

        def bound(sign,anchor):
            return interval(edit["dst"],sign,anchor)-interval(edit["src"],-sign,anchor)
        yield dict(edit,interaction_lower=bound(-1,False),interaction_upper=bound(1,False),
                   anchor_lower=bound(-1,True),anchor_upper=bound(1,True))


def redistribute(items,path):
    """Integrate the difference between paired velocity profiles on each side of the tip."""
    with np.load(path,allow_pickle=False) as f:
        for r in items:
            m,g=r["mesh"],r["gap_um"]
            prefix=f"{r['label']}__{m}__"
            s0=f[prefix+"0"]
            sg=f[prefix+str(g)]
            k=2*m-g*m//800
            diff=(sg[:,:4]-s0[:,:4])/m
            lower=sym(diff[:k].sum(0).reshape(2,2))
            top=sym(diff[k:].sum(0).reshape(2,2))
            delta=lower+top
            np.testing.assert_allclose(np.linalg.eigvalsh(delta),[r["delta_min"],r["delta_max"]],
                                       rtol=0.,atol=2.e-12)
            yield dict(label=r["label"],mesh=m,gap_um=g,below_trace=np.trace(lower),
                       above_trace=np.trace(top),below_fraction=np.trace(lower)/np.trace(delta),
                       below_min=np.linalg.eigvalsh(lower)[0],above_min=np.linalg.eigvalsh(top)[0],
                       w_ratio=ratio(sg[:,4:],s0[:,4:]))


def tables(dest=DATA):
    raw=read(dest/"lid_local_raw.csv")
    source=read(dest/"lid_local_sources.csv")
    rel=list(report(raw))
    return {"comparison":rel,"edits":list(edit_bounds(transitions(rel,source),raw)),"summary":list(summary(rel)),
            "redistribution":list(redistribute(rel,dest/"lid_local_profiles.npz")),
            "slopes":list(varied(read(dest/"lid_local_height.csv")))}


if __name__=="__main__":
    for name,records in tables().items():
        write_table(DATA/("lid_local_"+name+".csv"),records)
        print(name,len(records))
