"""Reconstruct all candidate actions and audit the shared search and MAC cost."""
import argparse
from pathlib import Path
import numpy as np
from .active_model import (ORDER,STARTS,NEW,DATA,CHANNELS,CHECKS,TRAIN,frozen,geometry_id,
                           grade,shocks,write_table,observed,values)
from .active_batch import records,nominate,assess,layouts
from .reserve_archive import mac_controls
from .fab_archive import write_npz
from .fab_qa import evaluate,STATES
from .guard_error import compare


def publish(base,devices,dest,workers):
    dest.mkdir(exist_ok=True,parents=True)
    bank,fields,short,modes = {},{},{},{}
    logs = {k:[] for k in ("search","steps","factors","training","train_front","mac","errors","updates","shocks")}
    for d in devices:
        designs,chosen = nominate(base,d,True)
        for k,v in layouts(base,d).items():
            if geometry_id(*designs[k])!=geometry_id(*v):
                raise ArithmeticError("Changed design")
        control = {(d,v):frozen()[d,v] for v in STARTS}
        table,obs,tag = assess(base,d,{**control,**designs})
        if tag!=(base/f"frozen_{d}").read_text(encoding="ascii"):
            raise ValueError("Wrong feedback")
        logs["train_front"].extend(table)
        for items in obs.values():
            logs["training"].extend(items)
        short.update(designs)
        for role,states in (("trials",CHANNELS),("checks",CHECKS)):
            logs["mac"].extend(mac_controls(base,role,designs,states))
        for j,(x,y) in enumerate(shocks(d)):
            logs["shocks"].append(dict(device=d,example=j,DL=x,DF=y))
        for anchor in (*STARTS,"feedback"):
            rec,pairs = records(base,d,anchor)
            goal = np.array(rec["goal"])
            fields[d+"__goal"] = goal
            if anchor=="feedback" and rec["anchor"]!=tag:
                raise ValueError("Invalid anchor")
            for i,rule,m,s,res,t in rec["factors"]:
                logs["factors"].append(dict(device=d,center=anchor,index=i,rule=rule,mesh=m,state=s,
                                             residual=res,seconds=t))
                if not (0.<=res<1.e-7 and t>0.):
                    raise ArithmeticError("Bad R6 residual")
            data=rec["batch"]
            for k in ("edits","picked","admissible","linear","finite"):
                modes[f"{d}__{anchor}__{k}"]=np.array(data[k])
            for m,s,err,cols in data["ledger"]:
                logs["updates"].append(dict(device=d,center=anchor,mesh=m,state=s,residual=err,columns=cols))
            for i,(pair,q) in enumerate(zip(pairs,rec["rows"],strict=True)):
                case=f"{anchor}_{i:02d}"
                bank[d,case]=pair
                slot=next((k for k,u in chosen.items() if u==(anchor,i)),"")
                row=dict(device=d,variant=case,key=q["key"],center=anchor,anchor=rec["anchor"],index=i,
                         slot=slot,seconds=rec["seconds"] if not i else 0.,
                         **{k:q[k] for k in ("radius","rule","rejected")})
                for mode in ("z","tangent","legacy"):
                    z=fields[f"{d}__{case}__{mode}"]=np.array(q[mode])
                    row.update({("" if mode=="z" else mode+"_")+k:v for k,v in grade(d,z,goal).items()})
                    if slot:
                        for (m,s),zz,t in zip(TRAIN,z,obs[slot],strict=True):
                            logs["errors"].append(dict(device=d,variant=slot,mesh=m,scenario=s,
                                                  key=q["key"],method=mode,**compare(d,zz,goal,t)))
                logs["search"].append(row)
                for j,edits in enumerate(q["history"]):
                    for cell,idx in edits:
                        logs["steps"].append(dict(device=d,variant=case,atom=j,cell=cell,dest=idx))
    for name,mult in (("search",40),("factors",480),("mac",56),("training",126),
                      ("train_front",7),("updates",40),("errors",216)):
        if len(logs[name])!=mult*len(devices):
            raise ArithmeticError(name)
    for name,rows in logs.items():
        write_table(dest/f"active_{name}.csv",rows)
    for name,layout in (("candidates",bank),("shortlist",short)):
        write_npz(dest/f"active_{name}.npz",layout)
    np.savez_compressed(dest/"active_observations.npz",**fields)
    np.savez_compressed(dest/"active_finite.npz",**modes)
    print({k:len(v) for k,v in logs.items()},flush=True)
    qa=evaluate(bank,workers=workers)
    if len(qa)!=len(bank)*len(STATES):
        raise ValueError("Incomplete geometry")
    for q in qa:
        case=q["device"],q["variant"]
        if (int(q["strict_ok"])!=1 or int(q["qa_ok"])!=1 or q["layout_sha256"]!=geometry_id(*bank[case])
                or min(float(q["g_min_um"]),float(q["h_min_um"]))<80.-1.e-8):
            raise ValueError(q)
    write_table(dest/"active_qa.csv",qa)
    print("QA",len(qa),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("--devices",nargs="+",choices=ORDER,default=ORDER)
    p.add_argument("--out",type=Path,default=DATA)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    if list(a.devices)!=list(ORDER) and a.out.resolve()==DATA.resolve():
        p.error("Partial audit needs a scratch path")
    publish(a.base.resolve(),a.devices,a.out,a.workers)
