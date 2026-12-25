"""Synchronous acquisition waves. A strategy may only read jobs already billed to it."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .active_model import DATA, ORDER, MESHES, ALL, write_table, geometry_id
from .active_mac import fp, BG, initialize, job, run, read, observe, siblings
from .active_protocol import TAGS, AVAILABLE, SIZE
from .active_replay import group
from .active_panel import paired_fields, KEYS
from .active_decision import MODES, base_panel, radii, indexes, results, choose, rounds, pick


def requests(base,actions):
    keys={}
    for q in actions:
        d,m,t=q["device"],q["mesh"],q["source"]
        if t not in AVAILABLE[d]:
            raise ValueError("Attempt to inspect an excluded channel")
        pairs={**group(base,d),(d,BG):fp.uniform()}
        for v in q["buy"].split():
            r=job(base.with_name(base.name+"_mac"),d,v,pairs[d,v],m,t)
            keys[d,m,t,v]=r
    return keys


def acquire(base,actions,pool):
    jobs=requests(base,actions)
    todo=[r for r in jobs.values() if not r[0].exists()]
    if len(todo)!=len({j[0] for j in todo}):
        raise ValueError("Duplicate jobs")
    # Interleave large and small tasks without altering decision history.
    stride={m:[] for m in MESHES}
    for r in todo:
        stride[r[2]["mesh"]].append(r)
    jobs=[]
    while any(stride.values()):
        for m in MESHES:
            if stride[m]:
                jobs.append(stride[m].pop())
    print("buy",len(jobs),flush=True)
    for _ in pool.map(run,jobs):
        pass


def reveal(base,actions):
    # Always load the two reference fields, including on the second half of a split.
    ops=[dict(q,buy=" ".join(dict.fromkeys((BG,"inc",*q["buy"].split())))) for q in actions]
    jobs=requests(base,ops)
    result,costs={},{}
    for (d,m,t,v),r in jobs.items():
        costs[d,m,t,v]=read(r)[1]
        if v==BG:
            continue
        for s in siblings(t):
            q=observe(r,jobs[d,m,t,BG],s)
            result[d,m,t,v,s]=dict(q,source=t,method="direct")
    return result,costs


def corrected(base,actions):
    result={}
    # Only use the H and background measurements, never layout measurements.
    refs=requests(base,[dict(q,buy=BG+" inc") for q in actions])
    for d,m,t in sorted({i[:3] for i in refs}):
        h=read(refs[d,m,t,"inc"])[0]
        b=read(refs[d,m,t,BG])[0]
        with np.load(base/f"forecast_{d}_{m}_{t}.npz") as f:
            model={v:f[v] for v in ALL}
            nom=f["nominal_bg"]
        for s in siblings(t):
            for v,y in paired_fields(d,s,model,h,b,nom).items():
                result[d,m,t,v,s]=y
    return result


def apply(states,q,exact,partial):
    d,m,t=q["device"],q["mesh"],q["source"]
    buy=q["buy"].split()
    before=states[d]
    if len(set(buy))!=int(q["cost"]):
        raise ValueError("Incorrect charge")
    for s in siblings(t):
        for v in ALL:
            current=before[v,m,s]
            if v in buy:
                if current["method"]=="direct":
                    raise ValueError("Already paid")
                r=exact[d,m,t,v,s]
                if current["key"]!=r["key"]:
                    raise ValueError("Layout changed during observation")
                before[v,m,s]=dict(current,method="direct",**{k:float(r[k]) for k in KEYS})
            elif BG in buy:
                if current["method"]!="prediction":
                    raise ValueError("Inconsistent previous state")
                before[v,m,s]=dict(current,method="anchor",**{k:float(partial[d,m,t,v,s][k]) for k in KEYS})
            elif current["method"]!="direct":
                raise ValueError("Incomplete follow-up")


def unlock(base,states,actions):
    # Restrict all reads to the request and the two controls it has already acquired.
    observations,_=reveal(base,actions)
    prediction=corrected(base,[q for q in actions if q["kind"]=="anchor"])
    for q in actions:
        apply(states,q,observations,prediction)


def plan(base,pool,dest=DATA):
    initial=base_panel(dest)
    rad=radii(dest)
    write_table(dest/"active_radii.csv",rad)
    states={}
    spent={}
    for a in MODES:
        states[a],index=indexes(initial,rad)
        spent[a]={(d,m):0 for d in ORDER for m in MESHES}
    actions=[]
    for wave in range(max(map(rounds,MODES))):
        current={}
        for a in MODES:
            if wave>=rounds(a):
                continue
            qs=choose(states[a],index,a,wave,spent[a])
            current[a]=[dict(strategy=a,wave=wave,**q) for q in qs]
            actions.extend(current[a])
        # Freeze the whole wave before issuing any requests.
        file=base/f"wave_{wave}.json"
        frozen=json.dumps(current,indent=2,allow_nan=False)
        if file.exists() and json.loads(file.read_text(encoding="utf8"))!=json.loads(frozen):
            raise ValueError("Changed acquisition path. Use a clean root.")
        file.write_text(frozen,encoding="utf8")
        print("wave",wave,"logical",sum(q["cost"] for items in current.values() for q in items),flush=True)
        acquire(base,[q for items in current.values() for q in items],pool)
        for a,items in current.items():
            unlock(base,states[a],items)
            for q in items:
                spent[a][q["device"],q["mesh"]]+=q["cost"]
    winners={}
    for a in MODES:
        winners[a]={d:pick(results(d,states[a][d],index)[0])["key"] for d in ORDER}
        for m in MESHES:
            if sum(spent[a][d,m] for d in ORDER)!=len(ORDER)*SIZE:
                raise ValueError("Unmatched costs")
    write_table(dest/"active_actions.csv",actions)
    digest=hashlib.sha256((dest/"active_actions.csv").read_bytes()).hexdigest()
    lock=dict(actions_sha256=digest,winners=winners)
    for path in (dest/"active_lock.json",base/"locked.json"):
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(lock,indent=2)+"\n",encoding="utf8")
        tmp.replace(path)
    print("locked",digest,flush=True)
    return actions


def complete(base,actions,pool,dest=DATA):
    union=sorted({(q["device"],int(q["mesh"]),q["source"]) for q in actions})
    bought={(q["device"],int(q["mesh"]),q["source"],v) for q in actions for v in q["buy"].split()}
    ops=[dict(device=d,mesh=m,source=t,buy=" ".join(TAGS)) for d,m,t in union]
    acquire(base,ops,pool)
    exact,costs=reveal(base,ops)
    anchors=corrected(base,ops)
    ledger=[dict(**x,role="search" if k in bought else "closure") for k,x in costs.items()]
    measurements=[dict(**q,**{"anchor_"+n:anchors[k][n] for n in KEYS}) for k,q in exact.items()]
    for k,rs in (("acquired",measurements),("costs",ledger)):
        write_table(dest/f"active_{k}.csv",rs)
    print("channels",len(union),"acquired",len(bought),"total",len(ledger),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    root=a.base.resolve()
    initialize(root.with_name(root.name+"_mac"))
    with ProcessPoolExecutor(a.workers) as pool:
        path=plan(root,pool)
        complete(root,path,pool)
