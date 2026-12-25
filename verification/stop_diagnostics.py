"""Hydraulic losses and measured task cost by family and mesh, after selection."""
from collections import defaultdict
from math import fsum
from .active_mac import SPATIAL
from .stop_model import DATA, rows, write_table, ORDER, MESHES
from .stop_forecast import lookup


def family(s):
    if s in SPATIAL:
        return "spatial"
    if s.startswith("plus5_short"):
        return "plus_short"
    for k in ("height","short","raised","round","mix"):
        if s.startswith(k):
            return k
    if s.startswith(("expand","shrink")):
        return "scale"
    return "nominal" if s=="nominal" else "offset"


def diagnostics(dest=DATA):
    src=lookup([q for q in rows("panel",dest) if q["method"]=="direct"]+rows("census",dest))
    if len(src)!=4788:
        raise ValueError("Direct data required")
    winner={q["device"]:q["variant"] for q in rows("truth",dest) if int(q["chosen"])}
    buckets=defaultdict(list)
    nominal=[]
    for q in rows("points",dest):
        d,v,m,s=q["device"],q["variant"],int(q["mesh"]),q["scenario"]
        a=src[d,v,m,s]
        if q["key"]!=a["key"] or any(abs(float(a[k])-float(q[k]))>1.e-12 for k in ("L","F","b")):
            raise ValueError("Incorrect direct entry")
        item=dict(q,**{k:float(a[k]) for k in ("E","J","gain","angle_deg","dP_Pa")})
        buckets[d,v,m,family(s)].append(item)
        if s in ("nominal","short160","plus5_short160"):
            nominal.append(dict(item,chosen=int(v==winner[d])))
    families=[]
    for (d,v,m,k),group in buckets.items():
        record=dict(device=d,variant=v,key=group[0]["key"],mesh=m,family=k,n=len(group),chosen=int(v==winner[d]),
                    failures=sum(1-int(x["passed"]) for x in group))
        for j in ("L","F","DL","DF","E","J","b","dP_Pa"):
            x=max(group,key=lambda q:float(q[j]))
            record.update({j:float(x[j]),j+"_case":x["scenario"]})
        families.append(record)
    ledger={(q["device"],q["variant"],int(q["mesh"]),q["source"]):q for q in rows("costs",dest)}
    usage=defaultdict(list)
    for q in rows("charges",dest):
        for m in MESHES:
            usage[q["policy"],q["device"],m].append(ledger[q["device"],q["variant"],m,q["source"]])
    times=[]
    for (p,d,m),tasks in usage.items():
        times.append(dict(policy=p,device=d,mesh=m,count=len(tasks),
                          seconds=fsum(float(z["seconds"]) for z in tasks),
                          ndof=sum(int(z["ndof"]) for z in tasks)))
    return dict(families=families,hydraulics=nominal,times=times)


if __name__=="__main__":
    for name,items in diagnostics().items():
        write_table(DATA/("stop_"+name+".csv"),items)
