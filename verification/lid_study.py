"""Full finite-menu audit. A selected layout must pass all measured constraints."""
import hashlib
from functools import lru_cache
import numpy as np
from . import lid_mac as lm, lid_states as st, lid_model as md, lid_bounds as bd
from . import restore_measure as me, restore_forecast as fc
from .stop_model import DIMS,EPS,TOL,scale,equiv

LEGACY=lm.rm.OLD
SPACES=("locked","gap","tall","joint")
MODES=("strict","coupled","uncapped")
OBS=[st.BIT.index(k) for k in ("L","F","b")]
FINE=[me.PANEL.index((m,"nominal")) for m in lm.rm.FINE]


def key(k,r,g):
    return k if r==g==0 else hashlib.sha256(f"{k}|{1600+r-g}|{g}".encode("ascii")).hexdigest()


def name(r,g):
    return f"r{r}g{g}"


@lru_cache(None)
def old():
    return fc.lookup(fc.rows("direct"))


@lru_cache(None)
def data(d,v):
    return np.array([[float(old()[d,v,m,s][j]) for j in st.BIT] for m,s in me.PANEL])


def layouts():
    return {**lm.load(lm.DATA/"lid_designs.npz"),
            **{(d,"flat"):pair for (d,v),pair in lm.load(lm.DATA/"lid_flat_designs.npz").items()
               if v=="adaptive"}}


def menu(d,arm,bank,pairs,kappa=1.,stress=False):
    result={}
    for v in (("inc",) if stress else LEGACY):
        a=st.scenarios(d,bank[st.bank_tag(d,"inc",0)],0,[0],kappa)[0] if stress else data(d,v)
        result[v]=old()[d,v,30,"nominal"]["key"],0,0,a
    k=lm.geometry_id(*pairs[d,arm])
    for r in lm.RISES:
        y=st.scenarios(d,bank[st.bank_tag(d,arm,r)],r,kappa=kappa)
        for g,a in zip(lm.GAPS,y,strict=True):
            result[name(r,g)]=(k,r,g,a)
    if len(set(key(k,r,g) for k,r,g,a in result.values()))!=len(result):
        raise ArithmeticError("Repeated 3D configuration")
    return result


def direct(d,arm,items):
    for v,(k,r,g,x) in items.items():
        if v in LEGACY:
            continue
        for (m,s),z in zip(me.PANEL,x,strict=True):
            h,gap=md.dimensions(s,r,g)
            yield dict(device=d,arm=arm,variant=v,key=key(k,r,g),lateral=k,rise=r,gap=g,mesh=m,
                       scenario=s,source=lm.MAC.source(s),height_um=h,clearance_um=gap,depth_um=h+gap,
                       **dict(zip(st.BIT,z,strict=True)))


def observe(d,arm,items,mode="strict"):
    h=items["inc"][-1][:,OBS]
    caps=md.reference(d)[1]
    select=me.support(mode)[1]
    for v,(k,r,g,x) in items.items():
        ident=key(k,r,g)
        z=x[:,OBS]
        q=me.complete(d,v,ident,z,h,caps,mode)
        dl,df=np.array([me.pair_point(d,s,*a[:2],*b[:2]) for (_,s),a,b in zip(me.PANEL,z,h,strict=True)]).T
        for n,t in (("DL",dl),("DF",df)):
            index=np.argmax(np.where(select,t,-np.inf))
            if abs(t[index]-q[n])>1.e-10:
                raise ArithmeticError("Wrong violation witness")
            m,s=me.PANEL[index]
            q[n+"_peak"]=str(m)+"/"+s
        fine=(equiv(d,z[FINE,1])-equiv(d,caps))*scale("nominal")
        q.update(arm=arm,rise=r,gap=g,height=1600+r-g,lateral=k,F50=z[FINE[0],1],F60=z[FINE[1],1],
                 fab_excess=fine.max(),pressure=x[:,7].max(),P60=x[FINE[1],7],P60_ratio=x[FINE[1],7]/items["inc"][-1][FINE[1],7],
                 bmax=x[:,4].max(),Emax=x[:,0].max(),Jmax=x[:,1].max(),
                 margin=max(0.,q["hard"]-1.,(max(q["DL"],q["DF"])-EPS)/10.))
        yield q


def study(rows,domain):
    pool=[dict(q) for q in rows if (domain in ("tall","joint") or not q["rise"])
          and (domain in ("gap","joint") or not q["gap"])]
    first=me.fronts(pool)
    for q in pool:
        q["space"]=domain
        q["energy_front"]=int(q["feasible"] and not any(x["feasible"] and me.dominates(x,q,(*DIMS,"pressure")) for x in pool))
        q["trade"]=int(not any(me.dominates(x,q,("margin","score","pressure")) for x in pool))
    nearest=min(pool,key=lambda q:(q["margin"],q["score"],q["key"]))
    s=dict(device=nearest["device"],arm=nearest["arm"],mode=nearest["mode"],space=domain,n=len(pool),
           passed=sum(q["feasible"] for q in pool),front=sum(q["front"] for q in pool),
           nw=sum(q["nw"] for q in pool),energy_front=sum(q["energy_front"] for q in pool),
           new=sum(q["feasible"] for q in pool if q["variant"] not in LEGACY),
           near=nearest["variant"],shortfall=nearest["margin"],
           picked="" if first is None else first["variant"])
    for k in ("score",*DIMS,"pressure","P60_ratio","fab_excess","DL_peak","DF_peak"):
        s[k]="" if first is None else first[k]
    s["front_list"]="|".join(q["variant"] for q in pool if q["front"])
    return pool,s


def predict(d,arm,items):
    if arm=="generic":
        return
    prefix="lid_flat" if arm=="flat" else "lid"
    scores=lm.rows(prefix[4:]+"_screen" if arm=="flat" else "screen")
    q=next(q for q in scores if q["device"]==d and int(q["winner"]))
    label=q["label"];v,i=label.rsplit("_",1)
    if q["key"]!=items[name(0,0)][0]:
        raise ValueError("Inconsistent promotion")
    with np.load(lm.DATA/(prefix+"_features.npz")) as bank:
        a=bank[d+"__"+v+"__predicted"][int(i)]
        b=bank[d+"__"+q["slot"]+"__updated"]
        tangent=bank[d+"__"+v+"__tangent"][int(i)]
    for method,y in (("r6",a),("screen",b),("tangent",tangent[None,:22])):
        for (r,g),z in zip(md.VERTICAL,y):
            x=items[name(r,g)][-1]
            p=md.rs.prev.observed(d,z,md.region(d)[2])
            sig=md.rs.signed(d,z,md.region(d)[2])
            for j,(m,s) in enumerate(md.TRAIN):
                val=x[me.PANEL.index((m,s))]
                F=val[3]
                goal=md.region(d)[2]
                true=F
                if d.endswith("rot"):
                    true=(val[6]-np.rad2deg(np.arctan2(goal[1,0],goal[0,0]))+180.)%360.-180.
                if d.endswith("conc"):
                    true=val[5]-goal[0,0]
                if abs(abs(true)-F)>1.e-10:
                    raise ArithmeticError("Signed channel mismatch")
                yield dict(device=d,arm=arm,method=method,label=label,mesh=m,scenario=s,rise=r,gap=g,
                           L=val[2],F=F,signed=true,pL=p[0][j],pF=p[1][j],p_signed=sig[j],
                           err_L=scale(s)*(p[0][j]-val[2]),err_signed=scale(s)*(equiv(d,sig[j])-equiv(d,true)))


def replay(bank,pairs):
    out={s:[] for s in ("direct","truth","summary","forecast","sensitivity")}
    for d in lm.DEVICES:
        for arm in md.ARMS:
            items=menu(d,arm,bank,pairs)
            out["direct"].extend(direct(d,arm,items))
            out["forecast"].extend(predict(d,arm,items))
            for mode in MODES:
                q=list(observe(d,arm,items,mode))
                for space in SPACES:
                    pool,z=study(q,space)
                    out["truth"].extend(pool)
                    out["summary"].append(z)
            if d in bd.DEV:
                for kappa in bd.STRESS:
                    stp=menu(d,arm,bank,pairs,kappa,True)
                    a=list(observe(d,arm,stp))
                    me.fronts(a)
                    out["sensitivity"].extend(dict(q,kappa=kappa) for q in a)
    return out


if __name__=="__main__":
    out=replay(st.load_bank(),layouts())
    for k,v in out.items():
        lm.save(k,v)
    for q in out["summary"]:
        if q["mode"]=="strict" and q["space"]=="joint":
            print(q)
