"""P16 matched-connectivity test separating chord displacement from remeshing."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from . import lid_limit as a
from .lid_limit_archive import D,TAGS,DATA,fm,lib,fit,name,key
from .tol_direct import _peak_mb

Q=16
DEPTH=1600
FINE=.003
COARSE=.012


def signature():
    dig=sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n"))
    for c in (COARSE,FINE):
        dig.update(fit.identity(lib.stamp(lib.catalogue()[0],Q,0,c,DEPTH)).encode())
    return dig.hexdigest()


def projected(xy,mesh):
    import shapely as sh
    th=lib.th
    fine,*_=th.profile(xy,Q,FINE)
    coarse,*_=th.profile(xy,Q,COARSE)
    coords,v,p,stats=th.triangulate(fine,Q,0)
    for array in (coords,v,p):
        mesh.update(np.ascontiguousarray(array).data)
    # Pressure numbers address every triangle vertex even on no-slip boundaries.
    nodes=np.empty((p.max()+1,2))
    nodes[p]=coords
    hole=slice(4*Q,4*Q+stats["wall_nodes"])
    w=nodes[hole]
    wall=sh.Polygon(coarse)
    moved=sh.get_coordinates(sh.line_interpolate_point(
        wall.exterior,sh.line_locate_point(wall.exterior,sh.points(w))))
    # Topology-preserving simplification need not retain nested corner sets.
    # Pin each coarse corner to its closest fine node, then preserve chain order.
    from scipy.spatial import cKDTree
    raw=sh.Polygon(xy)
    corners=sh.get_coordinates(sh.simplify(raw,COARSE/Q**2,preserve_topology=True))[:-1]
    _,ix=cKDTree(w).query(corners)
    if len(np.unique(ix))!=len(ix):
        raise ArithmeticError("Coarse corners competed for a trace node")
    moved[ix]=corners
    distance=np.max(np.linalg.norm(moved-w,axis=1))
    diff=sh.Polygon(moved).symmetric_difference(wall).area
    nodes[hole]=moved
    t=nodes[p]
    area=np.linalg.det(t[:,1:]-t[:,:1])/2.
    if (not sh.Polygon(moved).is_valid or not diff<1.e-12
            or not abs(area.sum()+wall.area-1.)<2.e-12 or not min(area)>0):
        raise ArithmeticError(("Projection did not recover the coarse wall",diff,min(area)))
    ratio=area/(np.linalg.det(coords[:,1:]-coords[:,:1])/2.)
    return t,v,p,(distance,diff,min(ratio),max(ratio))


def build(root):
    from .tol_geometry import ProcessWall
    wall=ProcessWall(fm.archived_workflow(root)[0],samples=fm.SAMPLES)
    keys,grids=lib.catalogue()
    mesh=sha256()
    upper=np.triu_indices(20*Q)
    S=np.empty((len(keys),len(upper[0])))
    d=np.empty((len(keys),20*Q,2))
    B=np.empty((len(keys),2,2))
    stats=np.empty((len(keys),7))
    start=perf_counter()
    for j,(k,raw) in enumerate(keys):
        par=np.frombuffer(raw,dtype=float)
        c,s=np.cos(par[2]),np.sin(par[2])
        xy=wall.shape_local_polygon(k,par)@np.array([[c,s],[-s,c]])
        coords,v,p,g=projected(xy,mesh)
        K,d[j],B[j],r=lib.th.condense(*lib.th.mixed(coords,v,p,Q),Q)
        S[j]=K[upper]
        stats[j]=(*g,r["dof"],r["local_res"],r["asym"])
        if j%100==99:
            print("projection",j+1,round(perf_counter()-start,2),flush=True)
    ref=fit.read(root,Q,0,FINE,DEPTH)
    if mesh.hexdigest()!=ref["mesh_sha256"]:
        raise ValueError("Changed fine wall mesh")
    out=dict(mesh_sha256=mesh.hexdigest(),identity=signature(),stats=stats)
    for v,(x,r) in fit.nest.solve_batch(root,grids,Q,S,d,B,budget=1.):
        n=int(r["ndof"]+sum(stats[grids[v].ravel(),4]-20*Q))
        if n!=ref[v+"__dof"]:
            raise ArithmeticError("Connectivity changed")
        out.update({v:x,v+"_hash":fm._hash(x),v+"_res":max(r["residuals"]),
                    v+"_dof":n,v+"_key":key(v)})
        print("solved",v,n,max(r["residuals"]),flush=True)
    out.update(seconds=perf_counter()-start,peak_mib=_peak_mb())
    np.savez_compressed(root/"projected.npz",**out)


def checks(data,mesh):
    z=data["stats"]
    if (data["identity"]!=signature() or data["mesh_sha256"]!=mesh or
            z.shape!=(len(lib.catalogue()[0]),7) or not np.isfinite(z).all()
            or not np.max(z[:,1])<1.e-12 or min(z[:,2])<=0. or np.max(z[:,5:])>=1.e-7):
        raise ValueError("Invalid matched-connectivity evidence")
    for v in TAGS:
        if (data[v+"_hash"]!=fm._hash(data[v]) or data[v+"_key"]!=key(v)
                or not 0<=data[v+"_res"]<1.e-7 or not a.positive(data[v].mean((0,1)),3.)):
            raise ValueError("Invalid projected field")


def replay(dest=DATA):
    ledger=a.read(dest/"lid_limit_ledger.csv")
    mesh=next(z["mesh_sha256"] for z in ledger if z["method"]=="Pwall" and int(z["depth_um"])==DEPTH)
    with np.load(dest/"lid_limit_wall.npz",allow_pickle=False) as f:
        data=dict(f)
    checks(data,mesh)
    with np.load(dest/"lid_limit_fields.npz",allow_pickle=False) as f:
        b={s:{v:f[name(s,Q,DEPTH,v)] for v in TAGS} for s in ("P","Pwall")}
    b["projected"]=data
    rows=[]
    for s,fields in b.items():
        for g in (0,160):
            points={v:a.observe_gap(fields[v],fields[a.BG],DEPTH,g) for v in TAGS[1:]}
            for v,r in points.items():
                rows.append(dict(method=s,variant=v,depth_um=DEPTH,gap_um=g,**r,
                                 matched_deg=r["F"]-points[a.FAB]["F"]))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solve",type=Path)
    p.add_argument("--pack",type=Path)
    p.add_argument("--dest",type=Path,default=DATA)
    args=p.parse_args()
    if args.solve:
        root=args.solve.resolve()
        build(root)
        if not args.pack:
            raise SystemExit(0)
    if args.pack:
        with np.load(args.pack/"projected.npz",allow_pickle=False) as f:
            data=dict(f)
        np.savez_compressed(args.dest/"lid_limit_wall.npz",**data)
    table=replay(args.dest)
    file=args.dest/"lid_limit_wall.csv"
    if args.pack:
        a.write_table(file,table)
    a.compare(table,a.read(file))
    print("matched-connectivity",len(table))
