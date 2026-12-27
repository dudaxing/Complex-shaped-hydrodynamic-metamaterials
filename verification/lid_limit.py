"""Replay the paired rotor limit test. Add --write or --plot to export results."""
import argparse
import math
from pathlib import Path

import numpy as np

from . import lid_limit_archive as ar
from . import lid_limit_gaps as gg
from .lid_limit_archive import D,TAGS,FINE,DEPTHS,DATA,rm,fm
from .restore_angle import observations as cap_observations
from .stop_high import observe
from .stop_model import EPS,TOL,equiv,read,write_table
from .tol_response import Q,couple

OFFSETS=(0,5,10,20,40,60,80)
GAPS=(*OFFSETS,120,*(g+160 for g in OFFSETS))
BG,FAB,U,G,H=TAGS
METRICS=("E","J","L","F","b","gain","angle_deg","dP_Pa","Cxx","Cxy","Cyx","Cyy")
TARGET=22.5


def positive(k,drag):
    return (np.linalg.norm(k-k.T)<1.e-9 and np.linalg.eigvalsh(k)[0]>0 and
            np.linalg.eigvalsh(k)[1]*drag<=1.+1.e-9)


def validate(bank,rows):
    """Reject missing, relabelled or stale solves before measuring the rotor."""
    keys=ar.lib.catalogue()[0]
    digest,all_names=fm.fingerprint(),set()
    for (method,m,depth,v),r in zip(
            ((*s,v) for s in ar.systems() for v in TAGS),rows,strict=True):
        label=ar.name(method,m,depth,v)
        all_names.add(label)
        field=bank[label]
        phase,chord=ar.controls(method)
        meta=dict(device=D,method=method,mesh=m,depth_um=depth,variant=v,key=ar.key(v),
                  field_sha256=fm._hash(field),samples=fm.SAMPLES,drag=12./(depth/800.)**2,
                  phase=phase if method!="M" else "",chord=chord if method!="M" else "")
        if any(str(r[j])!=str(k) for j,k in meta.items()):
            raise ValueError("Changed layout or field: "+label)
        if (field.shape!=(50,50,2,2) or not np.isfinite(field).all()
                or not positive(field.mean(axis=(0,1)),meta["drag"])):
            raise ValueError("Invalid response: "+label)
        if method=="M" and m not in FINE and r["source"] not in ("MAC","stream"):
            if (depth==1680 and v==FAB) or not (
                    r["source"] in ("Balance1","upstream") or r["source"].startswith("prior_")):
                raise ValueError("Unexpected source: "+label)
            continue
        if (not 0<=float(r["residual"])<1.e-7 or not 0<float(r["peak_mib"])<np.inf
                or not 0<int(r["ndof"])):
            raise ValueError("Missing diagnostics: "+label)
        if method=="M":
            from . import lid_limit_stream as stream
            expected=stream.identity() if r["source"]=="stream" else digest
            if (r["source"] not in ("MAC","stream") or r["identity"]!=expected
                    or (r["source"]=="stream" and (int(r["rank"])<1 or int(r["pressure"])<1
                        or int(r["rank"])+2*int(r["pressure"])!=int(r["ndof"])))
                    or int(r["ndof"])>=int(r["nnz"]) or not 0<float(r["seconds"])<np.inf):
                raise ValueError("Changed MAC control")
        else:
            sig=ar.fit.identity(ar.lib.stamp(keys,m,phase,chord,depth))
            dof=2*(51*(200*m+2)-51**2)+(51*(100*m+2)-51**2)
            if (r["source"]!="FEM" or r["identity"]!=sig or int(r["trace"])!=dof
                    or not 0<int(r["trace"])<int(r["ndof"]) or not int(r["triangles"])>0
                    or not 0<float(r["min_quality"])<=1. or len(r["mesh_sha256"])!=64
                    or not all(0<=float(r[c])<1.e-7 for c in ("max_local_res","max_local_asym"))
                    or not 0<=float(r["mean_delta_area"])<=float(r["max_delta_area"])+1.e-14
                    or (v==BG and not 0<float(r["library_s"])+float(r["seconds"])<np.inf)
                    or (v!=BG and (r["library_s"]!="" or r["seconds"]!=""))):
                raise ValueError("Changed fitted control: "+label)
    if set(bank)!=all_names:
        raise ValueError("Unbilled fields")
    for method,meshes in ar.FAMILIES.items():
        if method=="M":
            continue
        for m in meshes:
            digests={r["mesh_sha256"] for r in rows if r["method"]==method and int(r["mesh"])==m}
            if len(digests)!=1:
                raise ValueError("The two depths must use the same fitted mesh")


def check_lift(ledger,rows):
    jobs=[q for q in ledger if q["method"]=="P" and int(q["mesh"])==16]
    for meta,r in zip(jobs,rows,strict=True):
        if (any(str(meta[k])!=str(r[k]) for k in ("variant","mesh","depth_um","key",
                "field_sha256","mesh_sha256","ndof")) or not 0<=float(r["field_max_abs"])<1.e-11
                or not all(0<=float(r[k])<1.e-7 for k in ("residual_x","residual_y"))
                or not 0<float(r["peak_mib"])<np.inf
                or (meta["variant"]==BG)!=(r["seconds"]!="")):
            raise ValueError("Bad P16 mixed-equation check")


def external_checks(table):
    """Reconstruct all previously observed angle and matrix components."""
    caps=cap_observations()
    count=0
    for m in ar.BASE:
        old=caps[FAB,m]
        val=table["M",m,1600,0,FAB]
        np.testing.assert_allclose([val[k] for k in METRICS],[float(old[k]) for k in METRICS],
                                   rtol=1.e-11,atol=5.e-12)
        count+=1
    for row in read(DATA/"restore_direct.csv"):
        v=row["variant"]
        if row["device"]!=D or v not in (U,G,H) or row["source"] not in ("nominal","d1680"):
            continue
        m,s=int(row["mesh"]),row["scenario"]
        height,gap=rm.mac.process(s)[2:4]
        val=table["M",m,height+gap,gap,v]
        if row["key"]!=ar.key(v):
            raise ValueError("Changed historical layout")
        np.testing.assert_allclose([val[k] for k in METRICS],[float(row[k]) for k in METRICS],
                                   rtol=1.e-11,atol=5.e-12)
        count+=1
    if count!=4+4*7*3:
        raise ValueError("Missing historical comparison")


def observe_gap(x,b,depth,g):
    z,w=(couple(a,depth/800.,g/800.) for a in (x,b))
    val=observe(D,z,w)
    val["signed_deg"]=val["angle_deg"]-TARGET
    if abs(abs(val["signed_deg"])-val["F"])>1.e-12:
        raise ArithmeticError("Angle branch changed")
    return val


def measure(bank,systems,primary=U):
    tags=(BG,FAB,primary,G,H)
    table={}
    roots=[]
    nominal={}
    core=rm.mac.masks(rm.mac.geometry,D)[0]
    for method,m,depth in systems:
        common=dict(method=method,mesh=m,depth_um=depth)
        x={v:bank[ar.name(method,m,depth,v)] for v in tags}
        pairs={v:gg.pair(a[core].mean(axis=0),a.mean(axis=(0,1)),depth) for v,a in x.items()}
        z={v:gg.phasor(pairs[v],pairs[BG]) for v in tags[1:]}
        if depth==1600:
            nominal[method,m]=tuple(p[:1] for p in z[FAB])
        refs={**{v:z[v] for v in (FAB,G,H)},"fab_nominal":nominal[method,m]}
        for v,a in refs.items():
            for w in gg.compare(z[primary],a):
                roots.append(dict(common,variant=primary,reference=v,**w))
        for g in GAPS:
            for v in tags[1:]:
                y=observe_gap(x[v],x[BG],depth,g)
                a,b=(float(np.polynomial.polynomial.polyval(gg.R(g,gg.GMAX)**3,p)) for p in z[v])
                if abs(y["angle_deg"]-math.degrees(math.atan2(b,a)))>2.e-11:
                    raise ArithmeticError("Gap polynomial disagrees with the full-field measurement")
                table[method,m,depth,g,v]=dict(common,gap_um=g,height_um=depth-g,variant=v,**y)
    return table,roots



def windows(roots):
    """Intersect unrounded, process-matched angular caps on t=(g/GMAX)^3.

    This reports the diagnostic bound F_U0(D,g) <= F_fab(1600,0). The interior
    dyadic bins provide an inner interval, the two adjacent edges an outer one.
    """
    bins=2**gg.BITS
    out=[]
    for d in DEPTHS:
        ranges={}
        for method,meshes in ar.FAMILIES.items():
            for m in meshes:
                q=[r for r in roots if r["reference"]=="fab_nominal" and
                   (r["method"],r["mesh"],r["depth_um"])==(method,m,d)]
                if len(q)==1 and q[0]["factor"]=="none":
                    lo,hi=(0,bins) if q[0]["left"]<0 else (bins+1,-1)
                elif len(q)==1 and q[0]["left"]<0:
                    lo,hi=0,q[0]["bin"]
                elif len(q)==1:
                    lo,hi=q[0]["bin"]+1,bins
                elif len(q)==2 and q[0]["left"]>0 and q[0]["right"]==q[1]["left"]:
                    lo,hi=q[0]["bin"]+1,q[1]["bin"]
                else:
                    raise ArithmeticError("Unexpected union of feasible intervals")
                ranges[method+str(m)]=lo,hi
        for family in ("M","P","all"):
            section={k:v for k,v in ranges.items() if family=="all" or k.startswith(family)}
            low=max(section,key=lambda k:section[k][0])
            high=min(section,key=lambda k:section[k][1])
            lo,hi=section[low][0],section[high][1]
            if lo>hi:
                if lo<=hi+2:
                    raise ArithmeticError("Unresolved common window")
                a=b=""
            else:
                a,b=(gg.GMAX*(j/bins)**(1/3) for j in (lo,hi))
            out.append(dict(depth_um=d,family=family,lower_mesh=low,upper_mesh=high,
                            bits=gg.BITS,lo_bin=lo,hi_bin=hi,lo_um=a,hi_um=b))
    return out

def conflicts(bank,systems,primary=U):
    core=rm.mac.masks(rm.mac.geometry,D)[0]
    out=[]
    cache={}
    for method,m,depth in systems:
        x={v:bank[ar.name(method,m,depth,v)] for v in (primary,FAB,H,BG)}
        p={v:gg.pair(a[core].mean(axis=0),a.mean(axis=(0,1)),depth) for v,a in x.items()}
        if depth==1600:
            cache[method,m]=tuple(gg.phasor(p[v],p[BG]) for v in (FAB,H))
        result=gg.incompatible(gg.phasor(p[primary],p[BG]),*cache[method,m])
        out.append(dict(method=method,mesh=m,depth_um=depth,variant=primary,**result))
    return out


def metrics(table):
    results=[]
    for (method,m,depth,g,v),p in table.items():
        fab_nom=table[method,m,1600,0,FAB]
        fab=table[method,m,depth,g,FAB]
        guard=table[method,m,depth,g,G]
        hist=table[method,m,depth,g,H]
        speed=1.e12*Q/(.04*depth)
        dl=speed*(p["L"]-hist["L"])
        df=speed*(equiv(D,p["F"])-equiv(D,hist["F"]))
        r=dict(p,margin_deg=p["F"]-fab_nom["F"],matched_deg=p["F"]-fab["F"],
               guard_deg=p["F"]-guard["F"],guard_signed_deg=p["signed_deg"]-guard["signed_deg"],
               DL_um_s=dl,DF_um_s=df,pair_ok=int(max(dl,df)<=EPS+TOL),
               nominal_ok=int(p["F"]<=fab_nom["F"]*(1.+TOL)) if g==0 else "")
        results.append(r)
    return results



def vertical(table,variant=U):
    """The study's fourteen height choices against fixed original hardware.

    Two operating states only. These checks cannot replace the complete panel.
    """
    out=[]
    speed=1.e12*Q/(.04*1600)
    systems=list(dict.fromkeys(k[:3] for k in table))
    for method,m,depth in systems:
        cap=table[method,m,1600,0,FAB]["F"]
        for g in OFFSETS:
            row=dict(method=method,mesh=m,depth_um=depth,offset_um=g,variant=variant)
            worst=-math.inf
            for suffix,s in (("nom",0),("short",160)):
                a=table[method,m,depth,g+s,variant]
                h=table[method,m,1600,s,H]
                dl=speed*(a["L"]-h["L"])
                df=speed*(equiv(D,a["F"])-equiv(D,h["F"]))
                for c in ("F","L","E","J","b","signed_deg"):
                    row[c+"_"+suffix]=a[c]
                row["DL_"+suffix]=dl
                row["DF_"+suffix]=df
                worst=max(worst,dl,df)
            row.update(cap=cap,margin_deg=row["F_nom"]-cap,
                       pair_max_um_s=worst,pass_cap=int(row["F_nom"]<=cap*(1.+TOL)),
                       pass_pair=int(worst<=EPS+TOL))
            out.append(row)
    return out

def depth_checks(bank,methods):
    """Bounds on depth-induced changes in raw directional compliance."""
    out=[]
    for method,m in methods:
        for v in TAGS:
            k,j=[bank[ar.name(method,m,d,v)].mean(axis=(0,1)) for d in DEPTHS]
            lo,hi=[float(np.linalg.eigvalsh(a)[0]) for a in (j-k,(1680./1600.)**2*k-j)]
            if min(lo,hi)<-1.e-10:
                raise ArithmeticError("Mobility bounds incompatible with a pure drag change")
            out.append(dict(method=method,mesh=m,variant=v,K1600=np.trace(k)/2.,K1680=np.trace(j)/2.,
                            min_delta=lo,min_upper=hi))
    return out


def resolve(bank,table,systems):
    """Exact signed-angle decomposition along a complex line segment."""
    from .restore_angle import regions
    core,bands=regions()
    if not np.array_equal(core,rm.mac.masks(rm.mac.geometry,D)[0]):
        raise ValueError("Unmatched core masks")
    out=[]
    for method,m,depth in systems:
        for g in (0,160):
            x={v:couple(bank[ar.name(method,m,depth,v)],depth/800.,g/800.)[core] for v in TAGS}
            inv=np.linalg.inv(x[BG].mean(axis=0))
            def z(a):
                c=a@inv
                return c[:,0,0]+c[:,1,1]+1j*(c[:,1,0]-c[:,0,1])
            for v,w in ((U,FAB),(G,FAB),(U,G)):
                delta=z(x[v]-x[w])
                ref=z(x[w]).mean()
                change=delta.mean()
                if not abs(change/ref)<.1:
                    raise ArithmeticError("Phase branch not resolved")
                coef=np.log1p(change/ref)/change if change else 1./ref
                parts=np.rad2deg((delta*coef).imag)/len(delta)
                total=table[method,m,depth,g,v]["angle_deg"]-table[method,m,depth,g,w]["angle_deg"]
                if abs(parts.sum()-total)>5.e-12:
                    raise ArithmeticError("Signed contributions do not sum to measured angle")
                out.append(dict(method=method,mesh=m,depth_um=depth,gap_um=g,variant=v,reference=w,
                                signed_deg=total,edge_deg=sum(parts[bands==0]),
                                middle_deg=sum(parts[bands==1]),deep_deg=sum(parts[bands==2]),
                                abs_sum_deg=sum(abs(parts))))
    return out


def envelope(n,y,p):
    """Smallest constant compatible with |y_i-y*| <= C n_i^(-p)."""
    z=np.asarray(y,float)
    h=np.asarray(n,float)**(-p)
    if len(z)<2 or len(z)!=len(h) or min(h)<=0 or np.any(np.diff(h)>=0):
        raise ValueError("Expected increasing mesh resolutions")
    return float(np.max(np.abs(z[:,None]-z[None,:])/(h[:,None]+h[None,:])))


def interval(n,y,p,c):
    r=c*np.asarray(n,float)**(-p)
    return float(max(y-r)),float(min(y+r))


def extrapolate(n,y,p):
    """Conditional consistency, sensitivity, and two unused-grid checks."""
    n,y=np.asarray(n,float),np.asarray(y,float)
    c=envelope(n,y,p)
    train=envelope(n[:-2],y[:-2],p)
    lo,hi=interval(n,y,p,2.*c)
    r=y[-1]+(y[-1]-y[-2])/((n[-1]/n[-2])**p-1.)
    a=y[-3]+(y[-3]-y[-4])/((n[-3]/n[-4])**p-1.)
    forecast=a+(y[-3]-a)*(n[-3]/n[-2:])**p
    return dict(power=p,train_min=train,all_min=c,train2_ok=int(c<=2.*train),
                lo2=lo,hi2=hi,min_zero=float(np.max(abs(y)*n**p)),
                richardson=float(r),richardson_holdout_max=float(max(abs(y[-2:]-forecast))),
                last=y[-1],last_change=y[-1]-y[-2])


def trend(points):
    out=[]
    for method in ("M","P"):
        n=ar.FAMILIES[method]
        for depth in DEPTHS:
            for g in (0,160):
                batch=[p for p in points if p["method"]==method and p["variant"]==U and
                       p["depth_um"]==depth and p["gap_um"]==g]
                if [p["mesh"] for p in batch]!=list(n):
                    raise ValueError("Incomplete sequence")
                for field in ("signed_deg","matched_deg","margin_deg","guard_signed_deg",
                              "L","DL_um_s","DF_um_s","b"):
                    for power in (1,2):
                        out.append(dict(method=method,depth_um=depth,gap_um=g,field=field,
                                        **extrapolate(n,[p[field] for p in batch],power)))
    return out


def joint(points,families):
    """Necessary inflation for the two discretizations to have a common limit.

    The family scales are the empirical minima on each unperturbed sequence.
    Under stress, phase and chord variants use the unperturbed fitted scale.
    """
    out=[]
    for r in families:
        if r["method"]!="M":
            continue
        d,g,k,p=r["depth_um"],r["gap_um"],r["field"],r["power"]
        scale={q["method"]:q["all_min"] for q in families if
               (q["depth_um"],q["gap_um"],q["field"],q["power"])==(d,g,k,p)}
        if min(scale.values())<=0:
            raise ArithmeticError("Zero family scale")
        for include in (0,1):
            values=[q for q in points if (q["variant"],q["depth_um"],q["gap_um"])==(U,d,g)
                    and (include or q["method"] in scale)]
            labels=[q["method"]+str(q["mesh"]) for q in values]
            y=np.array([q[k] for q in values])
            h=np.array([scale[q["method"][0]]*q["mesh"]**(-p) for q in values])
            ratios=np.abs(y[:,None]-y[None,:])/(h[:,None]+h[None,:])
            alpha=np.max(ratios)
            # Report the lexicographically first numerical co-maximizer.
            i,j=np.argwhere(ratios>=alpha*(1.-1.e-8))[0]
            lo,hi=max(y-2*h),min(y+2*h)
            out.append(dict(depth_um=d,gap_um=g,field=k,power=p,stress=include,
                            scale_M=scale["M"],scale_P=scale["P"],inflation=alpha,
                            active_a=labels[i],active_b=labels[j],zero_inflation=max(abs(y)/h),
                            lo2=lo,hi2=hi,overlap2=int(lo<=hi)))
    return out


def replay(dest=DATA):
    with np.load(dest/"lid_limit_fields.npz",allow_pickle=False) as f:
        bank=dict(f)
    ledger=read(dest/"lid_limit_ledger.csv")
    validate(bank,ledger)
    check_lift(ledger,read(dest/"lid_limit_lift.csv"))
    methods=[(method,m) for method,n in ar.FAMILIES.items() for m in n]
    depth=depth_checks(bank,methods)
    table,roots=measure(bank,ar.systems())
    external_checks(table)
    panel=metrics(table)
    families=trend(panel)
    return dict(panel=panel,depth=depth,roots=roots,regions=resolve(bank,table,ar.systems()),
                trend=families,joint=joint(panel,families),windows=windows(roots),vertical=vertical(table),
                conflict=conflicts(bank,ar.systems()))


def compare(rows,expected):
    if len(rows)!=len(expected):
        raise ValueError("Invalid row count")
    for z,r in zip(rows,expected,strict=True):
        if list(z)!=list(r):
            raise ValueError("Changed columns")
        for k,v in z.items():
            if isinstance(v,(float,np.floating)):
                if not math.isclose(v,float(r[k]),rel_tol=3.e-9,abs_tol=2.e-10):
                    raise ValueError((k,v,r[k]))
            elif str(v)!=str(r[k]):
                raise ValueError((k,v,r[k]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest",type=Path,default=DATA)
    p.add_argument("--write",action="store_true")
    p.add_argument("--plot",action="store_true")
    a=p.parse_args()
    evidence=replay(a.dest)
    for k,rows in evidence.items():
        file=a.dest/f"lid_limit_{k}.csv"
        if a.write:
            write_table(file,rows)
        compare(rows,read(file))
        print(k,len(rows))
    if a.plot:
        from .lid_limit_plot import plot
        plot(evidence)


if __name__=="__main__":
    main()
