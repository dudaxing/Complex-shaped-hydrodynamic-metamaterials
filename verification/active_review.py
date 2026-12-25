"""Blind-checked evaluation of every policy path on common and changing supports."""
from pathlib import Path
import json
import hashlib
import numpy as np
from .active_model import (BASE, DATA, ORDER, MESHES, STARTS, ALL, NEW, EPS, TOL, TRAIN, LEVELS, DIMS,
                           rows, write_table, frozen, load, geometry_id)
from .active_mac import siblings, BG
from .active_protocol import TAGS, HIDDEN
from .active_decision import (MODES, JOBS, SIZE, radii, indexes, base_panel, choose, rounds, pick,
                              results, number, width, POINTS)
from .active_campaign import apply, KEYS
from .fab_archive import write_npz


def audits(dest):
    exact,partial={},{}
    for q in rows("acquired",dest):
        idx=q["device"],int(q["mesh"]),q["source"],q["variant"],q["scenario"]
        if idx in exact or idx[2] in HIDDEN[idx[0]]:
            raise ValueError("Non-blind path")
        exact[idx]=q
        partial[idx]={k:float(q["anchor_"+k]) for k in KEYS}
    return exact,partial


def replace(states,source):
    for q in source:
        d,v,m,s=q["device"],q["variant"],int(q["mesh"]),q["scenario"]
        prev=states[d][v,m,s]
        if prev["key"]!=q["key"]:
            raise ArithmeticError("Mismatch at common validation")
        states[d][v,m,s]=dict(prev,method="direct",**{k:float(q[k]) for k in KEYS})


def block_summary(d,policy,wave,stage,all_states,index,mode="grid",direct=False):
    profile,points=results(d,all_states[d],index,mode=mode,supported=direct)
    front=[q for q in profile if q["front"]]
    winner=pick(profile)
    group=dict(strategy=policy,wave=wave,stage=stage)
    details=[dict(**group,**x) for x in profile]
    out=dict(**group,**winner,feasible_n=sum(q["feasible"] for q in profile),front_n=len(front),
             nw_n=sum(q["nw"] for q in profile),possible_n=sum(q["possible"] for q in profile),
             new_n=sum(q["feasible"] for q in profile if q["variant"] in NEW))
    return details,out,points


def replay(dest=DATA):
    init=base_panel(dest)
    estimates=radii(dest)
    exact,partial=audits(dest)
    lock=json.loads((dest/"active_lock.json").read_text(encoding="utf8"))
    if hashlib.sha256((dest/"active_actions.csv").read_bytes()).hexdigest()!=lock["actions_sha256"]:
        raise ValueError("Acquisition log changed")
    actions=rows("actions",dest)
    paths,ledger,profiles,winners,detail=[],[],[],[],[]
    u,index=indexes(init,estimates)
    blind=rows("audit",dest)
    if len(blind)!=182:
        raise ValueError("Missing held-out solutions")
    for stage in ("start","direct17","blind","common","updated"):
        if stage=="blind":
            replace(u,blind)
        if stage=="common":
            replace(u,exact.values())
        for d in ORDER:
            profile,best,points=block_summary(d,"shared",-1,stage,u,index,direct=stage in ("direct17","blind","common"))
            profiles.extend(profile)
            winners.append(best)
            if stage=="updated":
                detail.extend(dict(strategy="shared",**q) for q in points)
    for policy in MODES:
        spent={(d,m):0 for d in ORDER for m in MESHES}
        states,index=indexes(init,estimates)
        plain,_=indexes(init,estimates,"nominal")
        no_anchor,_=indexes(init,estimates)
        seen=set()
        for wave in range(rounds(policy)):
            plan=choose(states,index,policy,wave,spent)
            saved=[r for r in actions if r["strategy"]==policy and int(r["wave"])==wave]
            for q,t in zip(plan,saved,strict=True):
                for k in ("device","mesh","source","cost","buy","kind","before"):
                    if str(q[k])!=t[k]:
                        raise ValueError(("Non-reproducible path",policy,wave,q,t))
                if abs(q["weight"]-float(t["weight"]))>1.e-9:
                    raise ValueError("Acquisition score changed")
                d,m,s=q["device"],q["mesh"],q["source"]
                for v in q["buy"].split():
                    key=d,m,s,v
                    if key in seen:
                        raise ArithmeticError("A policy was charged twice")
                    seen.add(key)
                    ledger.append(dict(strategy=policy,wave=wave,device=d,mesh=m,source=s,variant=v))
                spent[d,m]+=q["cost"]
                apply(states,q,exact,partial)
                # Two frozen-action diagnostics. Nominal retains identical control updates.
                apply(plain,q,exact,partial)
                # A pure control ablation keeps unmeasured paired changes, translated
                # into the physical units of the newly observed reference.
                translate(no_anchor,q,exact)
            for d in ORDER:
                table,best,_=block_summary(d,policy,wave,"path",states,index)
                paths.append(dict(**best,n30=spent[d,30],n40=spent[d,40]))
        for m in MESHES:
            if sum(spent[d,m] for d in ORDER)!=SIZE*len(ORDER):
                raise ValueError("Unequal mesh budgets")
        for stage,model,rule in (("locked",states,"grid"),("point",states,"point"),
                                 ("pooled",states,"pooled"),("wide",states,"wide"),
                                 ("nominal",plain,"grid"),("no_anchor",no_anchor,"wide")):
            for d in ORDER:
                profile,best,points=block_summary(d,policy,rounds(policy),stage,model,index,mode=rule)
                profiles.extend(profile)
                winners.append(best)
                if stage=="locked":
                    if best["key"]!=lock["winners"][policy][d]:
                        raise ArithmeticError("Mismatch in frozen choice")
                    detail.extend(dict(strategy=policy,**r) for r in points)
    return dict(profiles=profiles,outcomes=winners,sequence=paths,charges=ledger,points=detail)


def translate(states,q,exact):
    # Remove the field-based correction at identical purchased points, holding the
    # measured H fixed. Preserve the original signed paired forecast where physical.
    d,m,t=q["device"],q["mesh"],q["source"]
    keys=q["buy"].split()
    for s in siblings(t):
        h=states[d]["inc",m,s]
        ref=exact[d,m,t,"inc",s]
        for v in ALL:
            a=states[d][v,m,s]
            if v in keys:
                b=exact[d,m,t,v,s]
                states[d][v,m,s]=dict(a,method="direct",**{k:float(b[k]) for k in KEYS})
            elif BG in keys:
                vals={}
                for k in JOBS:
                    def phi(x):
                        return number(d,s,k,x[k])
                    z=max(1.e-12,(phi(a)-phi(h)+phi(ref)))
                    from .active_model import scale
                    y=z/scale(s)
                    if d.endswith("rot") and k=="F":
                        y=360/np.pi*np.arcsin(min(y/2.,1.))
                    vals[k]=y
                states[d][v,m,s]=dict(a,method="anchor",**vals)


def compare(tables):
    cols={}
    for q in tables["profiles"]:
        cols.setdefault((q["strategy"],q["stage"],q["device"]),{})[q["variant"]]=q
    def chosen(pool):
        x,=[r for r in pool.values() if r["chosen"]]
        return x
    output=[]
    for (a,s,d),cur in cols.items():
        if a=="shared" and s!="start":
            continue
        win=chosen(cur)
        for ref in ("blind","common","updated"):
            truth=cols["shared",ref,d]
            opt=chosen(truth)
            locked=truth[win["variant"]]
            change=dict(strategy=a,stage=s,device=d,reference=ref,policy=win["variant"],
                        key=win["key"],optimum=opt["variant"],hit=int(opt["key"]==locked["key"]),
                        admitted=locked["feasible"],robust=locked["front"],oracle=opt["score"],
                        score=locked["score"],N=locked["N"],W=locked["W"],S=locked["S"],X=locked["X"],
                        K=locked["K"],DL=locked["DL"],DF=locked["DF"],
                        regret=locked["score"]-opt["score"] if locked["feasible"] else "")
            for name,field in (("accept","feasible"),("pareto","front"),("nw","nw")):
                for k,sign in (("fp",1),("fn",-1)):
                    change[name+"_"+k]=sum(x[field]-truth[v][field]==sign for v,x in cur.items())
            output.append(change)
    return output


def evaluate_errors(tables,dest):
    panel=base_panel(dest)
    known,partial=audits(dest)
    targets=[("audit",q) for q in rows("audit",dest)]+[("union",q) for q in known.values()]
    direct={(q["device"],q["variant"],int(q["mesh"]),q["scenario"]):q for _,q in targets}
    estimates=[]
    _,index=indexes(panel,radii(dest))
    for kind,x in targets:
        d,v,m,s=x["device"],x["variant"],int(x["mesh"]),x["scenario"]
        if v=="inc":
            continue
        h=direct[d,"inc",m,s]
        p=panel[d,v,m,s]
        ref=panel[d,"inc",m,s]
        for k in JOBS:
            def unit(y):
                return number(d,s,k,y)
            y=unit(x[k])-unit(h[k])
            for key in (("prior","depth") if kind=="audit" else ("prior","depth","anchor")):
                method="anchor" if key=="anchor" else "prediction"
                lo,hi=width(d,v,m,k,method,index,"grid")
                if key=="anchor":
                    z=unit(x["anchor_"+k])-unit(h[k])
                else:
                    field="prior_"+k if key=="prior" else k
                    z=unit(p[field])-unit(ref[field])
                estimates.append(dict(group=kind,device=d,variant=v,key=x["key"],mesh=m,scenario=s,
                                      source=p["source"],anchor=p["anchor"],metric=k,model=key,predicted=z,
                                      direct=y,error=y-z,absolute=abs(y-z),low=z-lo,high=z+hi,
                                      covered=int(z-lo-10*TOL<=y<=z+hi+10*TOL),upper_ok=int(y<=z+hi+10*TOL),
                                      passed=int(y<=EPS+10*TOL),accepted=int(z+hi<=EPS+10*TOL)))
    return estimates


def budgets(tables,dest):
    measured={(q["device"],int(q["mesh"]),q["source"],q["variant"]):q for q in rows("costs",dest)}
    ledger=[]
    for a in MODES:
        for d in ORDER:
            tags=[q for q in tables["charges"] if q["strategy"]==a and q["device"]==d]
            ids=[(d,q["mesh"],q["source"],q["variant"]) for q in tags]
            visits={(m,s) for _,m,s,v in ids}
            per_m={f"mac{m}":sum(k[1]==m for k in ids) for m in MESHES}
            layout=[k for k in ids if k[3] not in (BG,"inc")]
            if len(layout)+2*len(visits)!=len(ids):
                raise ValueError("Unpaid anchors")
            ledger.append(dict(strategy=a,device=d,**per_m,total=len(ids),channels=len(visits),
                               completed=sum(sum(k[1:3]==(m,s) for k in ids)==8 for m,s in visits),
                               layout=len(layout),shared=len(ids)-len(layout),
                               seconds=sum(float(measured[k]["seconds"]) for k in ids)))
    return ledger


def generate(dest=DATA):
    tables=replay(dest)
    tables["comparison"]=compare(tables)
    tables["errors_transfer"]=evaluate_errors(tables,dest)
    tables["budget"]=budgets(tables,dest)
    from .active_metrics import metrics
    tables.update(metrics(tables,dest))
    return tables


def release(tables,dest=DATA):
    pool={**frozen(),**load(dest/"active_shortlist.npz")}
    for stage in ("locked","updated","common","blind"):
        data={}
        for q in tables["outcomes"]:
            if q["stage"]!=stage:
                continue
            d=q["device"]
            pair=pool[d,q["variant"]]
            if q["key"]!=geometry_id(*pair):
                raise ValueError("Incorrect release")
            data[d,q["strategy"]]=pair
        write_npz(dest/f"active_{stage}.npz",data)


def evidence(dest=DATA):
    def digest(p):
        b=p.read_bytes()
        if p.suffix in (".py",".json"):
            b=b.replace(b"\r\n",b"\n")
        return hashlib.sha256(b).hexdigest()
    older=json.loads((dest/"reserve_evidence.json").read_text(encoding="utf8"))
    if any(digest(dest/p)!=sha for p,sha in older["data"].items()):
        raise ValueError("Upstream data drift")
    files=sorted(f for f in dest.glob("active_*") if f.suffix in (".csv",".npz"))
    return dict(base=BASE,data={p.name:digest(p) for p in [*files,dest/"active_lock.json",dest/"reserve_evidence.json"]},
                code={p.name:digest(p) for p in sorted(dest.parent.glob("*active*.py"))})


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",action="store_true")
    if not p.parse_args().manifest:
        tables=generate()
        for k,v in tables.items():
            write_table(DATA/f"active_{k}.csv",v)
        release(tables)
        print({k:len(v) for k,v in tables.items()})
    (DATA/"active_evidence.json").write_text(json.dumps(evidence(),indent=2)+"\n",encoding="utf8")
