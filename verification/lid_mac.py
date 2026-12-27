"""Exact full-panel 2D MAC sources for two plate spacings, with cross-design caching."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import restore_archive as ra, restore_mac as rm, restore_batch as batch
from . import restore_forecast as fc
from .stop_model import ORDER, DATA, geometry_id, load, read, write_table

BG=rm.BG
MAC=rm.mac
GRIDS=batch.GRIDS
RISES=(0,80)
GAPS=(0,5,10,20,40,60,80)
DEVICES=("comp_conc","circ_conc","comp_rot","circ_rot","comp_cloak","circ_cloak")


def save(label,rows,dest=DATA):
    write_table(dest/f"lid_{label}.csv",list(rows))


def rows(label,dest=DATA):
    return read(dest/f"lid_{label}.csv")


@lru_cache(None)
def upstream():
    return load(DATA/"restore_designs.npz")


@lru_cache(None)
def baseline():
    picks={q["device"]:q["tag"] for q in fc.rows("screen")
           if q["arm"]=="coupled" and int(q["rank"])==1}
    if set(picks)!=set(ORDER):
        raise ValueError("Historical anchors missing")
    return picks


@lru_cache(None)
def pair(root,d,v):
    if v==BG:
        return MAC.fp.uniform()
    if v=="generic":
        return upstream()[d,baseline()[d]]
    if (d,v) in upstream():
        return upstream()[d,v]
    return load(root/f"lock_{d}.npz")[d,v]


def sources(m):
    return rm.HIGH if m in rm.FINE else MAC.SOURCES


def physical(t):
    if t in MAC.SPATIAL:
        return t,1600
    return MAC.ALL_STATES[t][:2]


def legacy_source(m,t,rise):
    a,b=physical(t)
    return next((s for s in sources(m) if physical(s)==(a,b+rise)),None)


@lru_cache(None)
def aliases(d,root):
    # Repeated high-grid nominees in the earlier two arms share one field.
    return batch.owner(root.parent/"Restore1",d)


def old_field(root,d,v,m,t):
    base=root.parent/"Restore1"
    if v=="generic":
        v=baseline()[d]
    if m in rm.FINE or v not in (*rm.OLD,BG):
        name=aliases(d,root).get(v,v)
        return rm.get(base,d,name,m,t)[0]
    if v==BG:
        return ra.low_bg(base,d,m,t)
    for s in (*rm.prior.CHANNELS,*rm.prior.CHECKS):
        if MAC.source(s)==t:
            return rm.prior.field(root.parent/"Stop1",d,v,pair(root,d,v),m,s)
    q=ra.old_costs()[d,v,m,t]
    if q["key"]!=geometry_id(*pair(root,d,v)):
        raise ValueError("Old layout mismatch")
    for folder in ("Stop1_vault","Active1_mac","Active1_audit"):
        path=MAC.location(root.parent/folder,m,t,(q["original_device"],q["original_tag"]))
        if not path.exists():
            continue
        with np.load(path,allow_pickle=False) as f:
            if (str(f["map_sha256"])==q["map_sha256"] and str(f["key"])==q["key"]
                    and MAC._hash(f["fields"])==q["field_sha256"]):
                return f["fields"]
    raise FileNotFoundError((d,v,m,t))


def common(root):
    return root.parent/"Lid1" if root.name=="LidFlat" else root


def task(root,d,v,m,t,rise):
    if d not in ORDER or m not in GRIDS or t not in sources(m) or rise not in RISES:
        raise ValueError("Unbudgeted run")
    sid,p=pair(root,d,v)
    _,_,q=MAC.job(root,d,v,(sid,p),40,t)
    a,h=physical(t)
    if q["depth_um"]!=h:
        raise ArithmeticError("Source definition changed")
    depth=h+rise
    # Canonical physical data independent of decision arm or manufacturing label.
    code=f"{q['key']}_{q['map_sha256']}_{a}_{depth}_{m}"
    path=common(root)/"mac"/(code+".npz")
    return path,(sid,p),dict(q,mesh=m,depth_um=depth,drag=12./(depth/800.)**2,identity=rm.signature())


def normalized(job):
    # The owner metadata can differ on identical maps. Check the physical problem first.
    path,pair0,q=job
    if not path.exists():
        return job
    with np.load(path,allow_pickle=False) as f:
        t=str(f["source"])
        if physical(t)[0]!=physical(q["source"])[0]:
            raise ValueError("Unrelated geometry")
        return path,pair0,dict(q,tag=str(f["tag"]),source=t,state=t,device=str(f["device"]))


def read_field(root,d,v,m,t,rise):
    alt=legacy_source(m,t,rise)
    if alt is not None and v in (BG,"generic",*rm.OLD):
        return old_field(root,d,v,m,alt)
    return rm.verify(normalized(task(root,d,v,m,t,rise)))[0]


def sweep(root,devices,variants,levels,meshes,workers,nominal=False):
    (common(root)/"mac").mkdir(exist_ok=True,parents=True)
    jobs={};billed=0
    for m in meshes:
        for d in devices:
            for v in variants:
                for rise in levels:
                    for t in (("nominal",) if nominal else sources(m)):
                        billed+=1
                        if v in (BG,"generic",*rm.OLD) and legacy_source(m,t,rise) is not None:
                            continue
                        job=task(root,d,v,m,t,rise)
                        jobs.setdefault(job[0],job)
    pending=[q for q in jobs.values() if not q[0].is_file()]
    print("requested",billed,"physical",len(jobs),"todo",len(pending),flush=True)
    if pending:
        from .lid_capacity import solve
        with ProcessPoolExecutor(workers) as p:
            for _ in p.map(solve,pending):
                pass
    for q in jobs.values():
        rm.verify(normalized(q))
    print("finished",len(jobs),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--devices",nargs="+",default=DEVICES,choices=ORDER)
    p.add_argument("--meshes",nargs="+",type=int,default=GRIDS,choices=GRIDS)
    p.add_argument("--variants",nargs="+",default=(BG,"generic"))
    p.add_argument("--levels",nargs="+",type=int,default=RISES,choices=RISES)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--nominal",action="store_true")
    a=p.parse_args()
    sweep(a.root.resolve(),a.devices,a.variants,a.levels,a.meshes,a.workers,a.nominal)
