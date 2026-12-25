"""Pack and replay post-selection high-resolution challenges at fixed geometry."""
from pathlib import Path
import argparse
import hashlib
import numpy as np
from . import active_mac as mac
from .balance_model import historic
from .stop_high import observe
from .stop_model import DATA,rows,write_table,scale,equiv,EPS,TOL,frozen,load,ALL
from .floor_model import constants


# Independent support for the offline audit. No geometry or solver imports.
TESTS={
    "comp_conc":(("height1680","height1720"),("inc","best","hedge","guard","refine")),
    "comp_rot":(("nominal",),("inc","best","seek","guard","refine","fab")),
    "circ_conc":(("nominal","plus5"),("inc","best","seek","lead")),
    "circ_cloak":(("minus2","minus2_random2"),ALL)
}
GRIDS=(50,60)
PEAK=("comp_rot",(("plus5",),("inc","best","seek","guard","refine")))
ROT=("comp_rot",(("nominal","plus5"),("hedge","lead")))
PANELS=(*TESTS.items(),PEAK,ROT)


def expected():
    pool={**frozen(),**load(DATA/"stop_shortlist.npz"),("comp_rot","fab"):historic()["comp_rot","fab"]}
    for d,(cases,variants) in PANELS:
        src="stop_extra_mac.py"
        if d=="comp_rot" and "plus5" in cases:
            src="stop_rotator.py" if "nominal" in cases else "stop_peak_mac.py"
        digest=hashlib.sha256(mac.identity().encode())
        digest.update(Path(__file__).with_name(src).read_bytes().replace(b"\r\n",b"\n"))
        for s in cases:
            t=mac.source(s)
            h,g=mac.process(s)[2:4]
            # C and L share the background already solved in the initial and peak panels.
            for v in (variants if (d,(cases,variants))==ROT else (mac.BG,*variants)):
                pair=mac.fp.uniform() if v==mac.BG else pool[d,v]
                for m in GRIDS:
                    yield dict(device=d,mesh=m,source=t,case=s,tag=v,key=mac.geometry_id(*pair),
                               depth_um=h+g,drag=12./((h+g)/800.)**2,samples=2880,
                               map_sha256=mac.map_digest(mac.offsets(d,t)),identity=digest.hexdigest())


def label(meta):
    return "__".join((meta["device"],meta["source"],meta["tag"],str(meta["mesh"])))


def pack(root,dest=DATA,peak=None):
    from . import stop_extra_mac,stop_peak_mac,stop_rotator
    costs,fields=[],{}
    for module,path in ((stop_extra_mac,root),(stop_peak_mac,peak or root),(stop_rotator,peak or root)):
        for req in module.requests(path):
            x,q=module.check(req)
            with np.load(req[0],allow_pickle=False) as f:
                q.update(residual_x=float(f["residuals"][0]),residual_y=float(f["residuals"][1]))
            costs.append(q)
            fields[label(req[2])]=x
    if len(fields)!=110:
        raise ValueError("Incomplete high-resolution panel")
    np.savez_compressed(dest/"stop_extra_fields.npz",**fields)
    write_table(dest/"stop_extra_costs.csv",costs)


def observations(dest=DATA):
    with np.load(dest/"stop_extra_fields.npz") as f:
        archive=dict(f)
    costs=rows("extra_costs",dest)
    bank={}
    for q,meta in zip(costs,expected(),strict=True):
        x=archive[label(meta)]
        for k in ("key","map_sha256","mesh","source","case","identity","samples","depth_um","drag","device"):
            if str(meta[k])!=q[k]:
                raise ValueError("Inconsistent high-resolution setting")
        res=np.array([float(q["residual_"+k]) for k in "xy"])
        if q["variant"]!=meta["tag"] or max(res)!=float(q["residual"]):
            raise ValueError("Incorrect field")
        info={k:float(q[k]) for k in ("seconds","peak_mib","sealed","ndof","nnz")}
        mac.validate(dict(**meta,**info,residuals=res,fields=x,field_sha256=q["field_sha256"]),meta)
        bank[q["device"],q["variant"],q["case"],int(q["mesh"])]=(x,q["key"])
    if len(archive)!=len(bank) or len(bank)!=110:
        raise ValueError("Missing or duplicate field")
    for d,(cases,variants) in PANELS:
        for case in cases:
            group=mac.siblings(case) if d in ("circ_conc","comp_rot") else (case,)
            for m in GRIDS:
                for s in group:
                    h,g=mac.process(s)[2:4]
                    def close(v):
                        return mac.fp.couple(bank[d,v,case,m][0],(h+g)/800.,g/800.)
                    bg=close(mac.BG)
                    ref=observe(d,close("inc"),bg)
                    for v in variants:
                        if v=="fab" and s!="nominal":
                            continue
                        x=observe(d,close(v),bg)
                        dl=scale(s)*(x["L"]-ref["L"])
                        df=scale(s)*(equiv(d,x["F"])-equiv(d,ref["F"]))
                        yield dict(device=d,variant=v,mesh=m,scenario=s,source=mac.source(s),
                                   key=bank[d,v,case,m][1],**x,DL=dl,DF=df,
                                   passed=int(max(dl,df)<=EPS+10*TOL))


def combine(extra,dest=DATA):
    data=rows("points",dest)+extra
    for d,(cases,variants) in TESTS.items():
        if d=="comp_rot":
            variants=ALL
        for m in (30,40,*GRIDS):
            def group(v):
                return [x for x in data if x["device"]==d and x["variant"]==v and int(x["mesh"])==m]
            for v in variants:
                if v=="fab":
                    continue
                if d in ("circ_conc","comp_rot"):
                    ss={s for case in ("nominal","plus5") for s in mac.siblings(case)}
                    def peak(tag):
                        affected=[float(x["L"]) for x in group(tag) if x["scenario"] in ss]
                        if len(affected)!=10:
                            raise ValueError("Incomplete two-source comparison")
                        return max(affected)
                    y,base=peak(v),peak("inc")
                    yield dict(device=d,mesh=m,variant=v,metric="W10",case="nominal+plus5",
                               value=y,reference=base,ratio=y/base,passed=int(y/base<=1+TOL))
                    if d=="circ_conc":
                        continue
                if d=="comp_rot":
                    z,=[x for x in group(v) if x["scenario"]=="nominal"]
                    base=(float(constants(d,"full")[0][2+(m==40)]) if m<=40
                          else float(next(x for x in group("fab") if x["scenario"]=="nominal")["F"]))
                    y=float(z["F"])
                    yield dict(device=d,mesh=m,variant=v,metric="nominal_angle",case="nominal",
                               value=y,reference=base,ratio=y/base,passed=int(y/base<=1+TOL))
                else:
                    for s in cases:
                        z,=[x for x in group(v) if x["scenario"]==s]
                        y=max(float(z[j]) for j in ("DL","DF"))
                        yield dict(device=d,mesh=m,variant=v,metric="max_delta",case=s,
                                   value=y,reference=EPS,ratio=y/EPS,passed=int(y<=EPS+10*TOL))


def rotation(extra,dest=DATA):
    """Compare signed polar angles, independent of the archived absolute errors."""
    from .balance_model import history
    d="comp_rot"
    records=rows("training",dest)+history(d,"fab")+extra
    low={}
    for q in records:
        if q["device"]!=d or q["scenario"]!="nominal":
            continue
        key=(q.get("variant",q.get("tag")),int(q["mesh"]))
        if key in low:
            raise ValueError("Duplicate rotator angle")
        low[key]=q
    target=np.exp(1j*np.pi/8)
    def polar(v,m):
        a=low[v,m]
        z=complex(float(a["Cxx"])+float(a["Cyy"]),float(a["Cyx"])-float(a["Cxy"]))
        if abs(z)<1.e-10:
            raise ArithmeticError("Indeterminate rotation")
        return z/abs(z)
    for v in ALL:
        for m in (30,40,*GRIDS):
            z,b=polar(v,m),polar("fab",m)
            e=float(np.angle(z/target,deg=True))
            a=float(np.angle(b/target,deg=True))
            inc=float(np.angle(z/b,deg=True))
            if (max(abs(e-a-inc),abs(abs(e)-float(low[v,m]["F"])),
                    abs(abs(a)-float(low["fab",m]["F"])))>1.e-10 or abs(a)<1.e-10
                    or low[v,m]["key"]!=low[v,30]["key"]
                    or low["fab",m]["key"]!=low["fab",30]["key"]):
                raise ArithmeticError("Polar discrepancy or layout mismatch")
            yield dict(device=d,variant=v,mesh=m,key=low[v,m]["key"],fab_key=low["fab",m]["key"],
                       signed_deg=e,fab_deg=a,increment_deg=inc,excess_deg=abs(e)-abs(a),
                       ratio=abs(e/a),passed=int(abs(e/a)<=1+TOL))


def bands(grid):
    """Retain the peak over a grid pair before forming its ratio to H."""
    groups={}
    for q in grid:
        key=(q["device"],q["variant"],q["metric"],q["case"],"coarse" if q["mesh"]<=40 else "fine")
        groups.setdefault(key,[]).append(q)
    for (d,v,j,s,band),part in groups.items():
        if len(part)!=2 or part[1]["mesh"]-part[0]["mesh"]!=10:
            raise ValueError("Unpaired meshes")
        if j=="W10":
            y=max(x["value"] for x in part)
            base=max(x["reference"] for x in part)
        else:
            # Nominal angle is constrained separately against fab on each mesh.
            worst=max(part,key=lambda x:x["ratio"])
            y,base=worst["value"],worst["reference"]
        yield dict(device=d,variant=v,metric=j,case=s,band=band,value=y,reference=base,
                   ratio=y/base,passed=int(y<=(EPS+10*TOL if j=="max_delta" else base*(1+TOL))))


def paired_failures(extra,dest=DATA):
    """Match every failed low-grid pair by geometry and scenario, never by alias."""
    support=rows("points",dest)
    matches={}
    for q in support+rows("high_points",dest)+extra:
        k=q["device"],q["key"],q["scenario"],int(q["mesh"])
        if k in matches and max(abs(float(q[j])-float(matches[k][j])) for j in ("DL","DF"))>1.e-9:
            raise ValueError("Duplicate observations disagree")
        matches[k]=q
    visited=set()
    for q in support:
        key=q["device"],q["key"],q["scenario"]
        if int(q["passed"]) or key in visited:
            continue
        visited.add(key)
        for m in (30,40,*GRIDS):
            a=matches[*key,m]
            yield dict(device=q["device"],variant=q["variant"],key=q["key"],scenario=q["scenario"],
                       mesh=m,DL=float(a["DL"]),DF=float(a["DF"]),passed=int(a["passed"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path)
    p.add_argument("--peak",type=Path,help="Optional separate peak cache")
    a=p.parse_args()
    if a.root:
        pack(a.root.resolve(),peak=a.peak.resolve() if a.peak else None)
    extra=list(observations())
    combined=list(combine(extra))
    print(len(extra),len(combined))
    for name,items in (("extra_points",extra),("extra_grid",combined),
                       ("extra_bands",list(bands(combined))),("failure_grids",list(paired_failures(extra))),
                       ("rotation",list(rotation(extra)))):
        if a.root:
            write_table(DATA/("stop_"+name+".csv"),items)
        else:
            for x,y in zip(items,rows(name),strict=True):
                for k,v in x.items():
                    if not (abs(float(v)-float(y[k]))<1.e-9 if isinstance(v,(float,np.floating)) else str(v)==y[k]):
                        raise ArithmeticError((name,k))
