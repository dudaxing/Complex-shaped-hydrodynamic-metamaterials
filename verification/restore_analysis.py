"""Matched drift diagnostics, Pareto transitions and physical versus logical work."""
from collections import defaultdict
import math
import numpy as np
from . import restore_study as st, restore_forecast as fc, restore_mac as rm
from . import restore_measure as me, restore_search as se, restore_batch as batch
from .restore_archive import save
from .stop_model import DATA, ORDER, EPS, TOL, DIMS, scale, equiv
from .active_decision import number
from .stop_forecast import lookup

GRIDS=batch.GRIDS


def angle_test(z,w,goal):
    """Independent finite-increment identity and first-order remainder on a local chart."""
    def phasor(y):
        a,b,c,d=y[3:]+goal.ravel()
        return complex(a+d,c-b)
    u,v=phasor(z),phasor(w)
    h=(v-u)/u
    t=abs(h)
    if not t<1.:
        raise ArithmeticError("Chart loss")
    actual=math.atan2((v*u.conjugate()).imag,(v*u.conjugate()).real)
    rem=abs(actual-h.imag)
    bound=t*t/(2*(1-t))
    if rem>bound+2.e-15:
        raise ArithmeticError("Incorrect angle remainder")
    return dict(modulus=abs(u),rho=t,rotation=math.degrees(actual),linear=math.degrees(h.imag),
                remainder=math.degrees(rem),bound=math.degrees(bound))


def drift(dest=DATA):
    nominations=fc.rows("screen",dest)
    with np.load(dest/"restore_features.npz",allow_pickle=False) as raw:
        bank=dict(raw)
    for q in nominations:
        d,v,k=q["device"],q["tag"],int(q["index"])
        p=d+"__"+q["anchor"]+"__"
        g=bank[p+"goal"]
        z=bank[p+"base"]
        truth=bank[d+"__"+v+"__checked"]
        tangent=bank[p+"tangent"][k]
        reasm=bank[p+"predicted"][:,k]
        b,a,t,r=[se.signed(d,y,g) for y in (z,truth,tangent,reasm)]
        for j,(grid,s) in enumerate(se.rb.TRAIN):
            if s not in ("nominal","short160"):
                continue
            i=se.rb.TRAIN.index((40,s))
            test=angle_test(z[j],truth[j],g) if d.endswith("rot") else dict.fromkeys(
                ("modulus","rho","rotation","linear","remainder","bound"),"")
            if d.endswith("rot") and abs(test["rotation"]-(a[j]-b[j]))>1.e-10:
                raise ArithmeticError("Angle branch error")
            yield dict(device=d,arm=q["arm"],variant=v,anchor=q["anchor"],key=q["key"],mesh=grid,
                       scenario=s,full=q["full"],base=b[j],actual=a[j],tangent=t[j],r6=r[j],
                       copy=a[i],offset40=b[j]+a[i]-b[i],drift=a[j]-a[i],
                       correction=(a[j]-b[j])-(a[i]-b[i]),**test)


def detail(direct):
    for d in ORDER:
        for v in dict.fromkeys(w for dev,w,g,s in direct if dev==d):
            for g in GRIDS:
                keys=[s for m,s in me.PANEL if m==g]
                x=[direct[d,v,g,s] for s in keys]
                h=[direct[d,me.H,g,s] for s in keys]
                def column(r,j):
                    return np.array([float(q[j]) for q in r])
                pair=np.array([me.pair_point(d,s,float(q["L"]),float(q["F"]),float(b["L"]),float(b["F"]))
                               for s,q,b in zip(keys,x,h,strict=True)])
                l,f=column(x,"L"),column(x,"F")
                header=dict(device=d,variant=v,mesh=g,n=len(keys),key=x[0]["key"])
                z={s:fc.fields(d,q) for s,q in zip(keys,x,strict=True)}
                yield dict(**header,N=z["nominal"][0],signed=z["nominal"][1],short=z["short160"][1],
                           extreme=z["plus5_short160"][0],W=max(l),peak=keys[int(l.argmax())],
                           A=float(np.mean(l/column(h,"L"))),Fmax=max(f),peak_F=keys[int(f.argmax())],
                           DL=max(pair[:,0]),DF=max(pair[:,1]),peak_DL=keys[int(pair[:,0].argmax())],
                           peak_DF=keys[int(pair[:,1].argmax())],dP=float(x[keys.index("nominal")]["dP_Pa"]))


def errors(direct,fore):
    groups=defaultdict(list)
    for k,z in fore.items():
        if int(z["direct"]):
            continue
        d,v,g,s=k
        h=direct[d,me.H,g,s]
        a=direct[k]
        for j in ("L","F"):
            modes={"signed":j,"raw":"raw_"+j}
            if j=="F" and g in rm.FINE:
                modes.update(unsigned="unsigned_F",copy="copy_F")
            truth=number(d,s,j,a[j])-number(d,s,j,h[j])
            for method,col in modes.items():
                p=number(d,s,j,z[col])-number(d,s,j,h[j])
                p0=EPS+10*TOL
                r=abs(p-truth)
                key=(d,"old" if v in rm.OLD else "new",g,j,method)
                groups[key].append((r,r**2,int(p<=p0<truth),int(truth<=p0<p),
                                   int(p-float(z["lo"+j])<=truth<=p+float(z["hi"+j]))))
    for (d,f,g,j,a),vals in groups.items():
        z=np.array(vals)
        yield dict(device=d,group=f,mesh=g,metric=j,method=a,count=len(vals),mae=z[:,0].mean(),
                   rmse=np.sqrt(z[:,1].mean()),worst=max(z[:,0]),false_pass=int(z[:,2].sum()),
                   false_reject=int(z[:,3].sum()),inside=int(z[:,4].sum()) if a=="signed" else "")


def summary(table):
    for d in ORDER:
        for arm in se.ARMS:
            for mode in me.MODES:
                p=[r for r in table if r["device"]==d and r["arm"]==arm and r["mode"]==mode]
                if len(p)!=9:
                    raise ValueError("Partial panel")
                def labels(j):
                    return " ".join(q["variant"] for q in p if int(q[j]))
                v=next((q for q in p if int(q["chosen"])),None)
                old=sorted((q for q in p if q["variant"] in rm.OLD and int(q["feasible"])),
                           key=lambda r:(float(r["score"]),*(float(r[j]) for j in DIMS),r["key"]))
                margins=[float(q["min_relax"]) for q in p if q["min_relax"]!=""]
                yield dict(device=d,arm=arm,mode=mode,passing=labels("feasible"),pareto=labels("front"),
                           nw=labels("nw"),trade=labels("trade"),n=sum(int(q["feasible"]) for q in p),
                           relative_unlock=min(margins,default=""),nominal_pass=labels("fine_pass"),
                           old=old[0]["variant"] if old else "",choice=labels("chosen"),
                           difference=float(v["score"])-float(old[0]["score"]) if old else "",
                           **{j:v[j] if v else "" for j in (*DIMS,"score","peak_DL","peak_DF")})


def physical(costs):
    seen={};billed={}
    for q in costs:
        key=rm.token(q)
        x=seen.setdefault(key,q)
        local=q["role"]=="new" and (q["variant"]!=rm.BG or q["source"] in rm.mac.SPATIAL)
        owner=(q["device"],q["variant"]) if local else ()
        billed.setdefault((key,owner),q)
        if x["field_sha256"]!=q["field_sha256"] or float(q["residual"])>=1.e-7:
            raise ArithmeticError("Conflicting MAC observations")
    grouped=defaultdict(list)
    for r in billed.values():
        grouped[int(r["mesh"]),r["role"]].append(r)
    for (g,role),rows in sorted(grouped.items()):
        seconds=[float(q["seconds"]) for q in rows]
        yield dict(mesh=g,role=role,distinct=len({rm.token(r) for r in rows}),
                   systems=len(rows),seconds=sum(seconds),mean=np.mean(seconds),
                   peak_mb=max(float(q["peak_mib"]) for q in rows),
                   residual=max(float(q["residual"]) for q in rows),
                   dof=max(int(q["ndof"]) for q in rows))


def report(dest=DATA):
    direct=lookup(fc.rows("direct",dest))
    forecast=lookup(fc.rows("forecast",dest))
    return dict(drift=list(drift(dest)),grids=list(detail(direct)),accuracy=list(errors(direct,forecast)),
                summary=list(summary(fc.rows("truth",dest))),work=list(physical(fc.rows("costs",dest))))


if __name__=="__main__":
    for j,a in report().items():
        save(DATA,j,a)
