"""Recover the paired MAC and fitted full-device fields for the rotor limit test.

The compact .npz bank and ledger suffice for all subsequent numerical audits.
Use --fresh-low to read newly generated MAC controls instead of prior caches.
"""
import argparse
from pathlib import Path

import numpy as np

from . import lid_limit_build as lib
from . import lid_limit_fit as fit
from . import lid_limit_mac as lm
from .lid_limit_mac import D,FINE,TAGS,geometries,rm,fm
from .stop_model import DATA,write_table

BASE=(30,40,50,60)
DEPTHS=(1600,1680)
# Phase moves only interior seeds. The tighter wall tolerance also changes
# adjacent triangles and thus measures sensitivity to the combined operation.
FAMILIES={"M":(*BASE,*FINE), "P":lib.FITTED, "Pplus":(16,), "Pminus":(16,), "Pwall":(16,)}


def controls(method):
    return {"Pplus":1,"Pminus":-1}.get(method,0),(.003 if method=="Pwall" else .012)


def systems():
    for method,meshes in FAMILIES.items():
        for m in meshes:
            for depth in DEPTHS:
                yield method,m,depth


def name(method,m,depth,v):
    return f"{method}_{m}_{depth}_{v}"


def key(v):
    return fm.geometry_id(*geometries()[v])


def field_data(data):
    return {k:data[k].item() for k in ("ndof","peak_mib","seconds","identity")}|dict(
        residual=max(data["residuals"]),sealed=int(data["sealed"]),nnz=int(data["nnz"]))


def old(root,v,m,depth):
    from . import restore_archive as ar
    from .balance_model import field as historic
    t="nominal" if depth==1600 else "d1680"
    if m in rm.FINE or v=="coupled0":
        x,q,role=rm.get(root.parent/"Restore1",D,v,m,t)
    elif depth==1680:
        q=ar.old_costs()[D,v,m,t]
        for role in ("Stop1_vault","Active1_mac","Active1_audit"):
            path=rm.mac.location(root.parent/role,m,t,(q["original_device"],q["original_tag"]))
            if path.exists():
                with np.load(path,allow_pickle=False) as f:
                    if f["map_sha256"]!=q["map_sha256"]:
                        raise ValueError("Changed process map")
                    x=f["fields"]
                break
        else:
            raise FileNotFoundError((m,t,v))
    elif v=="fab":
        f=historic(root.parent/"Balance1",D,v,geometries()[v],m,"nominal")
        return f["fields"],dict(source="Balance1",**field_data(f))
    else:
        if v==rm.BG:
            x=ar.low_bg(root,D,m,t)
        else:
            x=rm.prior.field(root.parent/"Stop1",D,v,geometries()[v],m,t)
        # Earlier stage did not publish a uniform cost ledger for these controls.
        return x,dict(source="upstream")
    if (q["key"]!=key(v) or fm._hash(x)!=q["field_sha256"] or int(q["depth_um"])!=depth
            or float(q["drag"])!=12./(depth/800.)**2 or int(q["samples"])!=fm.SAMPLES):
        raise ValueError("Stale upstream full-field evidence")
    return x,dict(source="prior_"+role,**{k:q[k] for k in (
        "ndof","nnz","peak_mib","seconds","residual","sealed","identity")})


def mac(root,v,m,depth,fresh_low):
    if not fresh_low and m in BASE and not (v=="fab" and depth==1680):
        return old(root,v,m,depth)
    from . import lid_limit_stream as stream
    if lm.request(root,v,m,depth)[0].is_file():
        f=lm.read(root,v,m,depth)
        return f["fields"],dict(source="MAC",**field_data(f))
    f=stream.read(root,v,m,depth)
    return f["fields"],dict(source="stream",rank=int(f["rank"]),pressure=int(f["pressure"]),
                            **field_data(f))


def fitted(data,v):
    f={k.split("__",1)[1]:a for k,a in data.items() if k.startswith(v+"__")}
    stats=dict(zip(lib.TILE_STATS,data["profile_stats"].T,strict=True))
    return f["fields"],dict(
        source="FEM",ndof=int(f["dof"]),trace=int(f["ndof"]),residual=float(max(f["residuals"])),
        peak_mib=float(data["peak_mib"]),seconds=float(data["seconds"]) if v==rm.BG else "",
        library_s=float(data["library_seconds"]) if v==rm.BG else "",identity=str(data["identity"]),
        mesh_sha256=str(data["mesh_sha256"]),triangles=int(f["triangles"]),hmax=float(f["hmax"]),
        min_quality=float(f["min_quality"]),mean_delta_area=float(f["delta_area"]),
        max_delta_area=float(max(stats["delta_area"])),max_local_res=float(max(stats["local_res"])),
        max_local_asym=float(max(stats["asym"])))


def pack(root,grid=None,fresh_low=False):
    fields={}
    ledger=[]
    for method,m,depth in systems() if grid is None else grid:
        phase,chord=controls(method)
        if method!="M":
            f=fit.read(root,m,phase,chord,depth)
        for v in TAGS:
            x,r=mac(root,v,m,depth,fresh_low) if method=="M" else fitted(f,v)
            label=name(method,m,depth,v)
            fields[label]=x
            record=dict(device=D,method=method,mesh=m,depth_um=depth,variant=v,key=key(v),
                        field_sha256=fm._hash(x),samples=fm.SAMPLES,drag=12./(depth/800.)**2,
                        phase=phase if method!="M" else "",chord=chord if method!="M" else "")
            ledger.append(dict(record,**r))
    columns=list(dict.fromkeys(c for r in ledger for c in r))
    return fields,[{c:r.get(c,"") for c in columns} for r in ledger]


def save(root,dest=DATA,fresh_low=False):
    bank,rows=pack(root,fresh_low=fresh_low)
    np.savez_compressed(dest/"lid_limit_fields.npz",**bank)
    write_table(dest/"lid_limit_ledger.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--dest",type=Path,default=DATA)
    p.add_argument("--fresh-low",action="store_true")
    a=p.parse_args()
    save(a.root.resolve(),a.dest,a.fresh_low)
