"""Time-separated generation, four-grid nominal checks and direct validation batches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import sleep
import numpy as np
from . import restore_search as search, restore_mac as rm, restore_basis as rb
from . import fab_replay as fr
from .fab_adjoint import describe
from .neighbor_fields import geometry_id

ORDER=("comp_rot","comp_conc","circ_cloak","comp_cloak","circ_conc","circ_rot")
NOMS=tuple(f"{a}{i}" for a in search.ARMS for i in range(4))
GRIDS=(*rm.mac.MESHES,*rm.FINE)


def owner(root,d):
    owners={};out={}
    for v in NOMS:
        key=geometry_id(*rm.layout(root,d,v))
        out[v]=owners.setdefault(key,v)
    return out


def exact_features(root,d,v,goal):
    core,out,_=rb.region(d)
    controls={}
    for m in GRIDS:
        x=rm.get(root,d,v,m,"nominal")[0]
        bg=(rm.get(root,d,rm.BG,m,"nominal")[0] if m in rm.FINE
            else rb.rf.background(root.parent,d,m,"nominal"))
        for s,(depth,gap,u) in zip(("nominal","short160"),rb.rf.refs(bg,"nominal"),strict=True):
            z=describe(x.reshape(-1,2,2),u,depth,gap,core.ravel(),out.ravel(),goal,False)[0]
            controls[m,s]=z
    return controls


def select(root,d):
    p,selected=search.nominate(root,d)
    owners=owner(root,d)
    limits=search.fine_limits(root,d)
    results=[]
    direct={}
    for name,k in selected.items():
        r,pair,z,_,_,goal,_=p[k]
        if geometry_id(*rm.layout(root,d,name))!=r["key"]:
            raise ValueError("Changed preliminary candidate")
        truth=exact_features(root,d,owners[name],goal)
        trial=z.copy()
        for i,x in enumerate(rb.TRAIN):
            if x in truth:
                trial[i]=truth[x]
        direct[name]=trial
        values={arm:search.grade(d,trial[:,None],goal,limits,arm) for arm in search.ARMS}
        results.append(dict(**r,tag=name,owner=owners[name],
                            **{arm+"_checked_"+key:float(values[arm][i][0])
                               for arm in search.ARMS for i,key in enumerate(("gate","price"))}))
    for arm in search.ARMS:
        group=[r for r in results if r["arm"]==arm]
        for i,r in enumerate(sorted(group,key=lambda q:(max(0.,q[arm+"_checked_gate"]-1.-rm.prior.TOL),
                                                          q[arm+"_checked_price"],q["key"]))):
            r["rank"]=i+1
            r["full"]=int(i<2)
    return results,direct


def freeze(root,d):
    results,_=select(root,d)
    file=root/f"chosen_{d}.txt"
    labels=" ".join(q["tag"] for q in results if q["full"])
    if file.exists() and file.read_text(encoding="ascii")!=labels:
        raise ValueError("Changed selection")
    tmp=file.with_suffix(".part")
    tmp.write_text(labels,encoding="ascii")
    tmp.replace(file)
    print("full",d,labels,[(q["tag"],round(q["coupled_checked_gate"],6)) for q in results],flush=True)


def chosen(root,d):
    names=(root/f"chosen_{d}.txt").read_text(encoding="ascii").split()
    if (not set(names)<=set(NOMS) or len(set(names))!=4 or
            any(sum(v.startswith(arm) for v in names)!=2 for arm in search.ARMS)):
        raise ValueError("Incomplete selection")
    return tuple(names)


def canonical(root,d):
    owners=owner(root,d)
    return tuple(dict.fromkeys(owners[v] for v in chosen(root,d)))


def indices(root,d,phase):
    if phase=="screen":
        return [(d,v,m,"nominal") for m in GRIDS for v in dict.fromkeys(owner(root,d).values())]
    meshes=rm.mac.MESHES if phase=="low" else rm.FINE
    sources=rm.mac.SOURCES if phase=="low" else rm.HIGH
    return [(d,v,m,t) for t in sources if t!="nominal" for v in canonical(root,d) for m in meshes]


def layouts(root,d):
    return {(d,v):rm.layout(root,d,v) for v in chosen(root,d)}


def replay(root,d,pool):
    pairs=layouts(root,d)
    out=root/("replay_"+d)
    out.mkdir(exist_ok=True)
    fr.archived_workflow(out)
    for group in (fr.UNIFORM,fr.SPATIAL):
        jobs=[(out,m,s,pairs,fr.fingerprint()) for s in group for m in reversed(rm.mac.MESHES)]
        list(pool.map(fr.run,jobs))


def wait(check,enabled):
    while not check():
        if not enabled:
            raise FileNotFoundError("Run prerequisite first")
        sleep(15)


def ready(root,d):
    if any(not (root/f"basis_{d}_{v}_low.npz").exists() for v in rb.CENTERS[d]):
        return False
    return not rm.pending(root,rm.old_jobs(["nominal"],[d]))


def batch(root,devices,phase,workers,poll):
    if phase=="replay" and len(devices)>1:
        # Each replay directory owns its own import of the pinned V6 sources.
        import subprocess
        import sys
        for d in devices:
            subprocess.run([sys.executable,"-B","-u","-m","verification.restore_batch",str(root),
                            "--phase",phase,"--workers",str(workers),"--devices",d,
                            *(["--wait"] if poll else [])],check=True)
        return
    if phase in ("low","fine","screen"):
        rm.mac.initialize(root/"direct")
    with ProcessPoolExecutor(workers) as pool:
        for d in devices:
            print("phase",phase,d,flush=True)
            if phase=="search":
                wait(lambda:ready(root,d),poll)
                list(pool.map(rb.fit,[(root,d,v,"fine") for v in rb.CENTERS[d]]))
                list(pool.map(search.solve,[(root,d,v) for v in rb.CENTERS[d]]))
                search.freeze(root,d)
            else:
                path=root/(f"frozen_{d}" if phase=="screen" else f"chosen_{d}.txt")
                wait(path.is_file,poll)
                if phase=="replay":
                    replay(root,d,pool)
                else:
                    jobs=indices(root,d,phase)
                    todo=rm.pending(root,jobs)
                    print("count",len(jobs),len(todo),flush=True)
                    list(pool.map(rm.run,todo))
                    if rm.pending(root,jobs):
                        raise ValueError("Unfinished batch")
                    if phase=="screen":
                        freeze(root,d)
            print("completed",phase,d,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--phase",choices=["search","screen","low","fine","replay"],required=True)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--devices",choices=rm.ORDER,nargs="+",default=ORDER)
    p.add_argument("--wait",action="store_true")
    a=p.parse_args()
    batch(a.root.resolve(),a.devices,a.phase,a.workers,a.wait)
