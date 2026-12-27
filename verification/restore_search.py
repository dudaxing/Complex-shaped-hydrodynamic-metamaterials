"""Signed four-grid MF-DCO. High-fidelity limits enter the expansion of each beam node."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import numpy as np
from . import restore_basis as rb, restore_mac as rm, stop_model as prev
from . import bridge_model as bridge
from .stop_high import observe
from .fab_archive import write_npz
from .fab_search import unpack
from .neighbor_fields import geometry_id,persist

ARMS=("coupled","coarse")
RADII=(1,2,3,4,6,8)
WIDTH=4
NOM=(0,6,18,20)


def signed(d,z,goal):
    """Signed functional residual on the principal arc or gain axis."""
    E,b,t,g=bridge.polar(z,goal)
    if d.endswith("cloak"):
        return E
    if d.endswith("rot"):
        return (np.rad2deg(t)-np.rad2deg(np.arctan2(goal[1,0],goal[0,0]))+180.)%360.-180.
    return g-goal[0,0]


@lru_cache(None)
def fine_limits(root,d):
    h=[];caps=[]
    for m in rm.FINE:
        bg=rm.get(root,d,rm.BG,m,"nominal")[0]
        for v in ("fab","inc"):
            x=rm.get(root,d,v,m,"nominal")[0]
            for gap in ((0.,) if v=="fab" else (0.,.2)):
                q=observe(d,rm.mac.fp.couple(x,2.,gap),rm.mac.fp.couple(bg,2.,gap))
                if v=="fab":
                    caps.append(q["F"])
                else:
                    h.append([q["L"],q["F"]])
    if min(caps)<=1.e-12:
        raise ValueError("Nonpositive fab control")
    return np.array(h),np.array(caps)


def grade(d,z,goal,limits,arm):
    # The coarse arm receives identically evaluated high channels, masked in all its decisions.
    L,F,b=prev.observed(d,z,goal)
    f=bridge.criterion(d,L[:18],F[:18],b)
    (N,W,S,X,A,K,dl,df),hard,gate,score,fab=f
    base=.30*N/bridge.constants(d,"train")[0][[0,6]].max()+.25*S+.10*X
    # Smooth approach to the old constraints, including the inherited short-column gate.
    violation=np.maximum(hard-.9998,(np.maximum(dl,df)-.09)/10.)
    guide=base+score+20*np.maximum(violation,0.)
    if arm=="coarse":
        return gate,guide
    if arm!="coupled":
        raise ValueError("Invalid objective")
    h,caps=limits
    lf,ff=L[18:],F[18:]
    ratios=ff[[0,2]]/bridge.expand(caps,ff)
    high=ratios.max(axis=0)
    dl2=bridge.scale("nominal")*(lf-bridge.expand(h[:,0],lf))
    df2=bridge.scale("nominal")*(bridge.equiv(d,ff)-bridge.expand(bridge.equiv(d,h[:,1]),ff))
    peak=np.maximum(dl2,df2).max(axis=0)
    gate=np.maximum(gate,np.maximum(high,1.+(peak-.10)/10.))
    # A buffered proposal may still fail. Direct measurements decide eligibility.
    merit=(guide+.16*(lf/bridge.expand(h[:,0],lf)).mean(axis=0)
           +.08*high+25*np.maximum(high-.994,0.)+2.*np.maximum(peak-.08,0.))
    return gate,merit


def extend(cur,moves,der,base,safe,objective):
    # Enumerate all single moves from each retained node. Different editing
    # orders of the same set are merged and a cell can only be edited once.
    beam=[((),cur,base)]
    results=[]
    for radius in range(1,max(RADII)+1):
        shortlist={}
        for parent,ids,z in beam:
            cells=moves[list(parent),0]
            mask=~np.isin(moves[:,0],cells)
            ix=np.flatnonzero(mask)
            gate,price=objective(z[:,None]+der[:,ix])
            order=np.argsort(price,kind="stable")
            retained=0
            for pos in order:
                j=int(ix[pos])
                key=tuple(sorted((*parent,j)))
                if key in shortlist:
                    continue
                c,t=moves[j]
                if not safe(ids,c,t):
                    continue
                a=ids.copy();a[c]=t
                shortlist[key]=(float(price[pos]),a,z+der[:,j],float(gate[pos]))
                retained+=1
                if retained>=WIDTH:
                    break
        if not shortlist:
            raise ArithmeticError("Empty search beam")
        best=sorted(shortlist,key=lambda k:(shortlist[k][0],k))[:WIDTH]
        beam=[(k,shortlist[k][1],shortlist[k][2]) for k in best]
        if radius in RADII:
            k=best[0]
            p,x,y,g=shortlist[k]
            results.append((x,y,g,p))
    return results


def solve(job):
    root,d,v=job
    file=root/f"proposals_{d}_{v}.npz"
    if file.exists():
        return
    start=perf_counter()
    a,b,menu,sig,initial,pair=rb.catalog(root,d,v)
    safe=rb.checks(root,a,b)
    cur,moves,goal,z,der=rb.features(root,d,v)
    if not np.array_equal(cur,initial) or z.shape!=(len(rb.TRAIN),7):
        raise ValueError("Invalid feature anchor")
    lim=fine_limits(root,d)
    proposals=[]
    for arm in ARMS:
        proposals.extend(extend(cur,moves,der,z,safe,lambda x:grade(d,x,goal,lim,arm)))
    codes,tangent,gate,price=[np.stack(x) for x in zip(*proposals)]
    vals,ledger=rb.reassemble(root,d,v,codes)
    out=dict(goal=goal,cur=cur,codes=codes,base=z,tangent=tangent,predicted=vals,
             gate=gate,price=price,indices=[i for i,m,t,r,s in ledger],
             mesh=[m for i,m,t,r,s in ledger],state=[t for i,m,t,r,s in ledger],
             residual=[r for i,m,t,r,s in ledger],cost=[s for i,m,t,r,s in ledger])
    for arm in ARMS:
        g,p=grade(d,vals,goal,lim,arm)
        out[arm+"_gate"]=g
        out[arm+"_price"]=p
    # Fixed-budget ablations of cross-mesh increments at the same geometry.
    persist(file,**out,seconds=perf_counter()-start)
    print("search",d,v,np.round(out["coupled_gate"],5),round(perf_counter()-start,2),flush=True)


def proposals(root,d):
    base={}
    for v in rb.CENTERS[d]:
        a,b,_,_,ids,pair=rb.catalog(root,d,v)
        with np.load(root/f"proposals_{d}_{v}.npz") as f:
            z=f["predicted"]
            tangent=f["tangent"]
            goal=f["goal"]
            origin=f["base"]
            if (not np.array_equal(f["cur"],ids) or max(f["residual"])>=1.e-7
                    or z.shape!=(22,len(ARMS)*len(RADII),7)):
                raise ValueError("Invalid proposal archive")
            for i,code in enumerate(f["codes"]):
                arm=ARMS[i//len(RADII)]
                layout=unpack(code,a,b)
                r=dict(device=d,anchor=v,arm=arm,radius=RADII[i%len(RADII)],index=i,key=geometry_id(*layout),
                       tangent_gate=float(f["gate"][i]),tangent_price=float(f["price"][i]),
                       **{p+"_"+k:float(f[p+"_"+k][i]) for p in ARMS for k in ("gate","price")})
                if (ids!=code).sum()!=r["radius"]:
                    raise ArithmeticError("Incorrect number of edits")
                base[v,i]=(r,layout,z[:,i],tangent[:,i],origin,goal,code)
    return base


def nominate(root,d):
    """Pick one new candidate per start and one pooled reserve in each arm."""
    p=proposals(root,d)
    old={geometry_id(*rm.historical()[d,v]) for v in rm.OLD}
    chosen={}
    for arm in ARMS:
        known=old.copy()
        def pick(v):
            options=[i for i,(r,*_) in p.items() if r["arm"]==arm and r["key"] not in known
                     and (v is None or r["anchor"]==v)]
            if not options:
                raise ValueError("No unused candidate")
            def rank(i):
                r=p[i][0]
                return (max(0.,r[arm+"_gate"]-1.-prev.TOL),r[arm+"_price"],r["key"])
            return min(options,key=rank)
        for j,v in enumerate((*rb.CENTERS[d],None)):
            k=pick(v)
            known.add(p[k][0]["key"])
            chosen[f"{arm}{j}"]=k
    return p,chosen


def freeze(root,d):
    p,chosen=nominate(root,d)
    for v,k in chosen.items():
        path=root/f"{d}_{v}.npz"
        if not path.exists():
            write_npz(path,{(d,v):p[k][1]})
        if geometry_id(*rm.layout(root,d,v))!=p[k][0]["key"]:
            raise ValueError("Proposal changed")
    (root/f"frozen_{d}").write_text("ok",encoding="ascii")
    print("nominations",d,chosen,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--devices",nargs="+",choices=rm.ORDER,default=list(rb.CENTERS))
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    root=a.root.resolve()
    with ProcessPoolExecutor(a.workers) as pool:
        for d in a.devices:
            list(pool.map(solve,[(root,d,v) for v in rb.CENTERS[d]]))
            freeze(root,d)
