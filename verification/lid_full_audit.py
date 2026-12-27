"""Archive and replay 50x50 Galerkin fields. Requires no production solver for replay."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from . import lid_full as flow
from .lid_full_reverse import REVERSE
from .stop_model import DATA, EPS, TOL,read,write_table
from .stop_high import observe
from .tol_response import Q,couple
from .neighbor_fields import masks
from reproduction import geometry

DEVICES={"comp_conc":("inc","fab","hedge"),"circ_conc":("inc","fab","coupled1")}
SAMPLE=((8,1,1600),(10,1,1600),(12,1,1600),(16,1,1600),
        (8,2,1600),(10,1,1680),(12,1,1680))
PICK=((12,1,1600),(12,1,1680))
METHODS=("3D","anchor","planar","bgfit","macro")
GAPS=(0,160)
KEYS=("xx","xy","yx","yy")
FIELDS=DATA/"lid_full_fields.npz"


def array_hash(x):
    a=np.asarray(x,dtype="<f8")
    return hashlib.sha256(a.tobytes()).hexdigest()


def key(d,v,m,g,l,h):
    return flow.name(Path("."),d,v,m,g,l,h).stem


def variants(d,m,l,h):
    vs=DEVICES[d]
    return (*vs,"adaptive") if (m,l,h) in PICK else vs


def ident(d,v,live=None):
    key=flow.geometry_id(*flow.case(d,v,live))
    if live is not None and v=="adaptive" and (DATA/"lid_designs.npz").is_file():
        if key!=flow.geometry_id(*flow.case(d,v)):
            raise ValueError("Mismatch between the locked and published cross-sections")
    return key


def series(support=SAMPLE):
    seen=set()
    for m,l,h in support:
        for d in DEVICES:
            for v in ("bg",*variants(d,m,l,h)):
                for i,g in ((0,0),*( (l,g) for g in GAPS)):
                    k=key(d,v,m,g,i,h)
                    if k in seen:
                        continue
                    seen.add(k)
                    yield d,v,m,g,i,h,k


def collect(root,support=SAMPLE,live=None):
    ledger=[]
    layouts={}
    bank={}
    for d,v,m,g,l,h,k in series(support):
        path=flow.name(root,d,v,m,g,l,h)
        with np.load(path,allow_pickle=False) as f:
            if (d,v) not in layouts:
                layouts[d,v]=ident(d,v,live)
            if any(f[name].item()!=expected for name,expected in
                   dict(signature=flow.signature(),key=layouts[d,v],mesh=m,gap_um=g,level=l,depth_um=h).items()):
                raise ValueError("Unexpected geometry or model")
            a=f["fields"]
            if a.shape!=(50,50,2,2) or not np.isfinite(a).all():
                raise ValueError("Invalid field")
            if not l:
                # Direct planar comparison. This solution never enters the 3D solve.
                p=np.zeros((50,50,2))
                data={k:np.zeros(2) for k in ("flux","vertical_rms","vertical_energy")}
                data.update(upper=np.zeros_like(a),over_tip=np.zeros_like(a))
            else:
                p=f["pressure"]
                data={k:f[k] for k in ("flux","vertical_rms","vertical_energy","upper","over_tip")}
            order=f["ordering"].item() if "ordering" in f else "native"
            bank[k]=a
            if l:
                bank[k+"__p"]=p
            q=dict(device="uniform" if v=="bg" else d,variant=v,mesh=m,gap_um=g,level=l,depth_um=h,
                   label=k,key=layouts[d,v],signature=flow.signature(),ordering=order,sha256=array_hash(a),
                   pressure_sha256=array_hash(p) if l else "",ndof=int(f["ndof"]),
                   stored_nnz=int(f["nnz"]),seconds=float(f["seconds"]),
                   peak_mib=float(f["peak"] if l else f["peak_mib"]),
                   sealed=int(f["sealed"]) if l else "",refinements=int(f["refinements"]) if l else "")
            for j,axis in enumerate("xy"):
                q["residual_"+axis]=float(f["residuals"][j])
                for name in ("flux","vertical_rms","vertical_energy"):
                    q[name+"_"+axis]=float(data[name][j]) if l else ""
                for name in ("upper","over_tip"):
                    q[name+"_"+axis]=float(data[name][:,:,j,j].mean()) if l else ""
            ledger.append(q)
    return bank,ledger


def check(bank,ledger,support=SAMPLE,live=None):
    requested={k:(d,v,m,g,l,h) for d,v,m,g,l,h,k in series(support)}
    if len(ledger)!=len(requested) or {r["label"] for r in ledger}!=set(requested):
        raise ValueError("Ledger mismatch")
    layouts={};found=set()
    for r in ledger:
        k=r["label"]
        d,v,m,g,l,h=requested[k]
        if (d,v) not in layouts:
            layouts[d,v]=ident(d,v,live)
        order="reverse" if (d,v,m,g,l,h) in REVERSE else "native"
        if (r["key"]!=layouts[d,v] or r["signature"]!=flow.signature() or r["ordering"]!=order or
            r["device"]!=("uniform" if v=="bg" else d) or r["variant"]!=v or
            tuple(int(r[j]) for j in ("mesh","gap_um","level","depth_um"))!=(m,g,l,h)):
            raise ValueError("Input mismatch")
        a=bank[k]
        found.add(k)
        if array_hash(a)!=r["sha256"] or a.shape!=(50,50,2,2) or not np.isfinite(a).all():
            raise ValueError("Flux mismatch")
        mean=a.mean(axis=(0,1))
        if np.max(np.abs(mean-mean.T))>1.e-9 or np.linalg.eigvalsh(mean)[0]<=0:
            raise ArithmeticError("Nonphysical global mobility")
        for axis in "xy":
            if not 0<=float(r["residual_"+axis])<1.e-7:
                raise ArithmeticError("Solve accuracy")
            if l and not (0<=float(r["flux_"+axis])<1.e-8 and
                    0<float(r["vertical_rms_"+axis]) and 0<float(r["vertical_energy_"+axis])<1.):
                raise ArithmeticError("Vertical state")
        if l:
            p=bank[k+"__p"]
            found.add(k+"__p")
            if array_hash(p)!=r["pressure_sha256"] or p.shape!=(50,50,2) or not np.isfinite(p).all():
                raise ValueError("Pressure mismatch")
    if found!=set(bank):
        raise ValueError("Unknown field")


def verify_orphans(root,ledger,live=None):
    """Check that each removed lower pressure node has zero active faces.

    A multi-node lower cavity could exchange flow with the upper region.
    For that topology this study's removal rule would require revalidation.
    """
    from .tol_geometry import ProcessWall
    w=ProcessWall(flow.archived_workflow(root)[0],0.,samples=2880)
    seen=set()
    for r in ledger:
        if not int(r["level"]) or not int(r["sealed"]):
            continue
        case=r["device"],r["variant"],int(r["mesh"]),int(r["sealed"])
        if case in seen:
            continue
        seen.add(case)
        d,v,m,n=case
        grids=flow.assemble(w,*flow.case(d,v,live),m)
        p=grids[0]>0
        if flow._connected(grids)!=n:
            raise ValueError("Changed wall topology")
        u,a=grids[1:]
        isolated=np.argwhere(p & (grids[0]==0))
        if len(isolated)!=n:
            raise ValueError("Inconsistent isolated-column count")
        for i,j in isolated:
            if (p[i-1,j] and u[i,j]>0 or p[i+1,j] and u[i+1,j]>0 or
                    p[i,j-1] and a[i,j]>0 or p[i,j+1] and a[i,j+1]>0):
                raise ArithmeticError("A removed column has an active face")
        print(d,v,m,"zero-degree lower nodes",isolated.tolist())


def tensors(y,name):
    return {name+j:float(v) for j,v in zip(KEYS,y.ravel(),strict=True)}


def eig_gap(y):
    k0,kg=[x.mean((0,1)) for x in y]
    return np.linalg.eigvalsh(.5*((kg-k0)+(kg-k0).T))


def effective(a,b,depth):
    """If the scalar closure were exact, both eigen-directions would give alpha."""
    k=a.mean(axis=(0,1))/depth
    delta=b.mean(axis=(0,1))/depth-k
    val,Z=np.linalg.eigh((k+k.T)/2)
    lam=12/depth**2
    diag=np.diag(Z.T@delta@Z)
    return lam*diag/((1-lam*val)**2+lam**2*val*diag)


def macro(a,b,depth):
    """Fit the closure's transfer to BOTH global mobility tensors, without core data."""
    zero=(depth**3/12.)*np.eye(2)
    K=a.mean((0,1))-zero
    G=b.mean((0,1))-zero
    P=np.linalg.solve(K,G)
    out=zero+(a-zero)@P
    np.testing.assert_allclose(out.mean((0,1)),b.mean((0,1)),atol=2.e-12,rtol=1.e-10)
    return out


def incompatibility(a,b,depth,core):
    """A lower bound for any common linear transfer preserving blank mobility."""
    # At P_* the mean error is zero. For any P, R_c(P_*)=R_c(P)-T R_m(P).
    c=(depth**3/12.)*np.eye(2)
    T=(a[core].mean(0)-c)@np.linalg.inv(a.mean((0,1))-c)
    residual=b[core].mean(0)-c-T@(b.mean((0,1))-c)
    norm=float(np.linalg.norm(residual,2))
    normt=float(np.linalg.norm(T,2))
    return dict(fit_core=norm,amplification=normt,common_lb=norm/(1+normt))


def response(bank,support=SAMPLE):
    tables=[];effect=[];classification=[]
    for m,l,h in support:
        t=h/800
        speed=1.e12*Q/(.04*h)
        for d in DEVICES:
            vs=variants(d,m,l,h)
            core=masks(geometry,d)[0]
            base=dict(device=d,mesh=m,level=l,depth_um=h,speed=speed)
            def mat(v,g):
                return bank[key(d,v,m,g,l,h)]
            alpha_bg=effective(mat("bg",0),mat("bg",160),t).mean()
            def model(v,g,method):
                if method=="3D":
                    return mat(v,g)
                if method=="planar":
                    return couple(bank[key(d,v,m,0,0,h)],t,g/800)
                if not g:
                    return mat(v,0)
                if method=="anchor":
                    return couple(mat(v,0)/t,t,g/800)
                if method=="bgfit":
                    return couple(mat(v,0)/t,t,t*np.cbrt(alpha_bg))
                if method=="macro":
                    return macro(mat(v,0),mat(v,g),t)
                raise ValueError(method)
            for method in METHODS:
                obs={}
                for g in GAPS:
                    bg=model("bg",g,method)
                    for v in vs:
                        u=model(v,g,method)
                        q=observe(d,u,bg)
                        obs[v,g]=q
                        ref=obs["inc",g]
                        row=dict(**base,method=method,variant=v,gap_um=g,**q,
                                 **tensors(u[core].mean(0),"A"),**tensors(bg[core].mean(0),"B"),
                                 **tensors(u.mean((0,1)),"K"),**tensors(bg.mean((0,1)),"Kbg"),
                                 DL=speed*(q["L"]-ref["L"]),DF=speed*(q["F"]-ref["F"]))
                        tables.append(row)
                cap=obs["fab",0]["F"]
                for v in vs:
                    nom,end=(obs[v,g] for g in GAPS)
                    def pair(j):
                        return speed*(end[j]-obs["inc",160][j])
                    worst=speed*max(obs[v,g][j]-obs["inc",g][j] for g in GAPS for j in ("L","F"))
                    classification.append(dict(**base,method=method,variant=v,
                        g0=nom["gain"],g160=end["gain"],change=end["gain"]-nom["gain"],
                        F0=nom["F"],cap=cap,margin=cap-nom["F"],
                        DL160=pair("L"),DF160=pair("F"),D=worst,
                        both=int(worst<=EPS+10*TOL and nom["F"]<=cap*(1+TOL))))
            for v in ("bg",*vs):
                a,b=mat(v,0),mat(v,160)
                q=model(v,160,"anchor")
                L=eig_gap((a,b))
                if L[0]<-1.e-10:
                    raise ArithmeticError("A larger gap reduced the mobility")
                eff=effective(a,b,t)
                alpha=(160/h)**3
                ref={"alpha":alpha,"alpha_lo":min(eff),"alpha_hi":max(eff),
                     "alpha_ratio":np.mean(eff)/alpha}
                diff=b-q
                effect.append(dict(**base,variant=v,**ref,**incompatibility(a,b,t,core),
                    eig_lo=L[0],eig_hi=L[1],
                    pred_rel=np.linalg.norm(diff)/np.linalg.norm(b),
                    incr_rel=np.linalg.norm(diff)/np.linalg.norm(b-a),
                    delta_core=np.linalg.norm(diff[core].mean(0),2),
                    delta_macro=np.linalg.norm(diff.mean((0,1)),2)))
    return tables,effect,classification


def margin60(d):
    label="gain_gap" if d=="comp_conc" else "circular"
    cert=read(DATA/f"restore_{label}_bounds.csv")
    return float(next(q for q in cert if int(q["mesh"])==60)["DF160_lo"])-EPS


def logdet(q,label):
    x=np.array([q[label+w] for w in KEYS]).reshape(2,2)
    sign,y=np.linalg.slogdet(x)
    if sign<=0:
        raise ValueError("Unphysical core response")
    return .5*y


def stress(points,support=SAMPLE):
    """Use the original 1600 H/fab controls and speed even when comparing 1680 layouts."""
    pts={(q["device"],q["mesh"],q["level"],q["depth_um"],q["variant"],
          q["gap_um"],q["method"]):q for q in points}
    speed=1.e12*Q/(.04*1600)
    fixed=[]
    for m,l,h in support:
        for d in DEVICES:
            delta=margin60(d)
            for v in variants(d,m,l,h):
                for method in METHODS:
                    def get(tag,g,depth):
                        return pts[d,m,l,depth,tag,g,method]
                    a,b=(get(v,g,h) for g in GAPS)
                    U,V=(get("inc",g,1600) for g in GAPS)
                    cap=get("fab",0,1600)["F"]
                    x=logdet(b,"A")-logdet(a,"A")
                    y=logdet(b,"B")-logdet(a,"B")
                    ratio=np.log(b["gain"]/a["gain"])
                    if abs(x-y-ratio)>1.e-10:
                        raise ArithmeticError("Gain decomposition")
                    q=dict(device=d,mesh=m,level=l,depth_um=h,variant=v,method=method,
                           signed_log_core=x,signed_log_bg=y,log_gain_ratio=ratio,
                           g0=a["gain"],g160=b["gain"],F0=a["F"],F160=b["F"],
                           speed=speed,cap=cap,excess_cap=speed*(a["F"]-cap),
                           DL0=speed*(a["L"]-U["L"]),DF0=speed*(a["F"]-U["F"]),
                           DL160=speed*(b["L"]-V["L"]),DF160=speed*(b["F"]-V["F"]))
                    q["D"]=max(q[k] for k in ("DL0","DF0","DL160","DF160"))
                    q["both"]=int(q["D"]<=EPS+10*TOL and a["F"]<=cap*(1+TOL))
                    if method=="3D":
                        direct=q
                    for k in ("g0","g160","F160","excess_cap","DL0","DF0","DL160","DF160","D"):
                        q["err_"+k]=direct[k]-q[k]
                    q["margin60"]=delta
                    q["over_margin_F"]=int(abs(q["err_DF160"])>delta)
                    q["flip"]=int(q["both"]!=direct["both"])
                    fixed.append(q)
    return fixed


def archived(dest=DATA):
    with np.load(dest/FIELDS.name,allow_pickle=False) as f:
        return dict(f)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect",type=Path)
    p.add_argument("--live",type=Path,help="also audit the locked geometry in output/Lid1")
    p.add_argument("--write",action="store_true")
    p.add_argument("--verify-orphans",type=Path,help="check isolated nodes from the original polygons")
    a=p.parse_args()
    if a.collect:
        bank,ledger=collect(a.collect.resolve(),live=a.live)
    else:
        bank=archived()
        ledger=read(DATA/"lid_full_costs.csv")
    check(bank,ledger,live=a.live)
    if a.verify_orphans:
        verify_orphans(a.verify_orphans.resolve(),ledger,a.live)
    tables=response(bank)
    tables=(*tables,stress(tables[0]))
    for label,rows in zip(("points","effects","gates","fixed"),tables,strict=True):
        if a.write:
            write_table(DATA/f"lid_full_{label}.csv",rows)
        print(label,len(rows))
    if a.write and a.collect:
        write_table(DATA/"lid_full_costs.csv",ledger)
        np.savez_compressed(FIELDS,**bank)
