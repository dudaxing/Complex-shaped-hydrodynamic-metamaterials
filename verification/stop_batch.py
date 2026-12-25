"""Shared MF-DCO generation, frozen nominations and exact training runs."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from reproduction import geometry
from .stop_model import (ORDER, DATA, EPS, STARTS, NEW, ALL, TRAIN, CHANNELS, CHECKS, TOL, masks, function,
                           grade, order, read, load, field, frozen, history, values, criterion, report, geometry_id)
from .reserve_fields import (SYSTEMS, GROUPS, background, refs, couple, metrics, MODEL_DATA, jobs)
from .stop_generate import run, archived_workflow, target, domain, unpack
from .reserve_batch import compute
from .balance_select import save
from .reserve_select import fronts, pick

def direct(root, d, tag, pair, goal):
    core, _, ext = masks(geometry, d)
    rows = []
    for m, s in SYSTEMS:
        a = field(root, d, tag, pair, m, s)
        nominal = background(root.parent, d, m, "nominal")
        for t, (h, g, bg) in zip(GROUPS[s], refs(background(root.parent, d, m, s), s), strict=True):
            u, b = (couple(x, h, g) for x in (a, bg))
            r = metrics(u, b, 2*nominal, core, ext, goal)
            rows.append(dict(device=d, tag=tag, key=geometry_id(*pair), mesh=m, scenario=t, source=s,
                             **{k: r[k] for k in (*MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")},
                             F=function(d, r["E"], r["angle_deg"], r["gain"]),
                             b=.5*np.hypot(r["Cxx"]-r["Cyy"], r["Cxy"]+r["Cyx"])))
    return rows



def records(root,d,center):
    key = root/f"run_{d}_{center}"
    a = json.loads(key.with_suffix(".json").read_text(encoding="utf8"))
    sid,params,_,_,sig = domain(root.parent/"Joint1",d)
    if (a["device"]!=d or a["variant"]!=center or tuple(a["signatures"])!=sig
            or len(a["rows"])!=10 or len(a["factors"])!=120):
        raise ValueError("Invalid R6 trace")
    goal = np.array(a["goal"])
    with np.load(key.with_suffix(".npz")) as f:
        pairs = [unpack(ids,sid,params) for ids in f["indices"]]
    for q,pair in zip(a["rows"],pairs,strict=True):
        if q["key"]!=geometry_id(*pair) or any(v!=q[k] for k,v in grade(d,np.array(q["z"]),goal).items()):
            raise ValueError("Changed candidate")
    return a,pairs


def nominate(root,d,feedback=False):
    # One new design from each start. Disallow direct layouts used in earlier studies.
    known = {q["key"] for name in ("floor_front","coop_front","bridge_front","reserve_checked","active_train_front")
             for q in read(DATA/(name+".csv")) if q["device"]==d}
    tags = NEW if feedback else NEW[:3]
    pool, choices = {}, {}
    for tag,center in zip(tags,(*STARTS,"feedback")[:len(tags)],strict=True):
        rec,pairs = records(root,d,center)
        anchor = rec["anchor"]
        expected = pool[d,anchor] if center=="feedback" else frozen()[d,center]
        if rec["rows"][0]["key"]!=geometry_id(*expected):
            raise ValueError("Unexpected center")
        options = [i for i,row in enumerate(rec["rows"]) if row["key"] not in known]
        if not options:
            raise ValueError(("No new proposal",d,center))
        i = min(options,key=lambda j:order(rec["rows"][j]))
        choices[tag] = (center,i)
        known.add(rec["rows"][i]["key"])
        pool[d,tag] = pairs[i]
    return pool,choices


def freeze(root,d,feedback=False):
    pool,choices = nominate(root,d,feedback)
    for (dev,v),pair in pool.items():
        path = root/f"{d}_{v}.npz"
        if not path.exists():
            save(path,{(d,v):pair})
        if geometry_id(*load(path)[d,v])!=geometry_id(*pair):
            raise ValueError("Frozen nomination changed")
    print("nominate",d,choices,flush=True)
    return pool


def layouts(root,d):
    return {(d,t):load(root/f"{d}_{t}.npz")[d,t] for t in NEW}


def assess(root,d,designs):
    with np.load(DATA/"reserve_observations.npz") as f:
        goal = f[d+"__goal"]
    obs,table = {},[]
    for (_,v),pair in designs.items():
        shots = obs[v] = direct(root,d,v,pair,goal)
        key = geometry_id(*pair)
        if v in STARTS:
            for a,b in zip(shots,history(d,v),strict=True):
                if b["key"]!=key or max(abs(float(b[k])-a[k]) for k in ("E","J","L","F","b"))>1.e-10:
                    raise ValueError("Historical response changed")
        table.append(dict(device=d,variant=v,key=key,**report(criterion(d,*values(d,shots)))))
    fronts(table)
    # Measured recentering must use a new layout even if all three initially miss.
    first = min((q for q in table if q["variant"] in NEW[:3]),
                key=lambda q:(max(0.,q["gate"]-1.-TOL), q["score"],q["key"]))
    win = pick(table)
    for q in table:
        q.update(recenter=int(q is first),chosen=int(q is win))
    return table,obs,first["variant"]


def recenter(root,d):
    pool,_ = nominate(root,d)
    table,obs,tag = assess(root,d,pool)
    anchor = pool[d,tag]
    if not (root/f"run_{d}_feedback.json").exists():
        run((root,d,"feedback"),(tag,anchor,obs[tag]))
    rec,_ = records(root,d,"feedback")
    if rec["anchor"]!=tag:
        raise ValueError("Feedback changed")
    freeze(root,d,True)
    (root/f"frozen_{d}").write_text(tag,encoding="ascii")


def schedule(base,devices,workers,poll):
    scratch = base.with_name(base.name+"_training")
    archived_workflow(scratch)
    for sub in ("trials","checks"):
        (base/sub).mkdir(exist_ok=True,parents=True)
    stages = dict.fromkeys(devices,0)
    busy,pending,feedback,queue = {},{}, {},[]
    with (ProcessPoolExecutor(workers) as pool,
          ProcessPoolExecutor(2,mp_context=get_context("spawn")) as single):
        while pending or any(s<4 for s in stages.values()):
            for d,i in stages.items():
                if i==4 or d in pending and pending[d][0]:
                    continue
                if d in pending and jobs(*pending.pop(d)[1]):
                    raise ValueError("Missing MAC fields")
                if i==0:
                    if not all((base/f"run_{d}_{v}.json").exists() for v in STARTS):
                        if poll:
                            continue
                        raise FileNotFoundError(d)
                    batches=[("trials",freeze(base,d),CHANNELS)]
                elif i==1:
                    feedback[d] = single.submit(recenter,base,d)
                    batches=[]
                elif i==2:
                    if not feedback[d].done():
                        continue
                    feedback[d].result()
                    batches=[("trials",{k:v for k,v in layouts(base,d).items() if k[1]=="refine"},CHANNELS)]
                else:
                    batches=[("checks",layouts(base,d),CHECKS)]
                for role,designs,channels in batches:
                    spec = base/role,designs,channels
                    todo = sorted(jobs(*spec),key=lambda j:-j[2]["mesh"])
                    pending[d]=[len(todo),spec]
                    queue.extend((d,job) for job in todo)
                stages[d]+=1
                print("stage",d,i+1,flush=True)
            queue.sort(key=lambda t:devices.index(t[0]))
            while queue and len(busy)<workers:
                d,job=queue.pop(0)
                busy[pool.submit(compute,scratch,"stop",job)]=d
            if busy:
                for f in wait(busy,return_when=FIRST_COMPLETED,timeout=4).done:
                    f.result()
                    pending[busy.pop(f)][0]-=1
            else:
                time.sleep(1.)
            for d in devices:
                if stages[d]==4 and d in pending and not pending[d][0]:
                    if jobs(*pending.pop(d)[1]):
                        raise ValueError("Checks missing")
                    (base/f"done_{d}").write_text("checked",encoding="ascii")
                    print("verified",d,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("--devices",choices=ORDER,nargs="+",default=ORDER)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--wait",action="store_true")
    a=p.parse_args()
    schedule(a.base.resolve(),list(a.devices),a.workers,a.wait)
