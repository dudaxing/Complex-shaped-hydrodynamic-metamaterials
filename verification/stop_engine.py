"""Block-randomized audits and deterministic branch-and-bound on a fixed 57-case panel.

Requests are two-mesh, unintegrated source pairs. The oracle is supplied as a
callback, never passed to a predictor or a bound. Full-horizon comparisons and
tolerance sweeps are a separate, post-lock operation.
"""
from collections import defaultdict
import math
import numpy as np
from .stop_forecast import (M,P,POINTS,profiles,score_initial,lookup,physical)
from .stop_model import (EPS,TOL,ORDER,ALL,STARTS,NEW,MESHES,TRAIN,LEVELS,DIMS,
                         values,criterion,report,scale,equiv)
from .active_mac import BG,source
from .active_decision import number, radius
from .reserve_select import fronts, pick

EXTRA=tuple(dict.fromkeys(source(s) for m,s in POINTS[P:]))
GROUP={t:tuple(i for i,(m,s) in enumerate(POINTS) if source(s)==t) for t in EXTRA}
COST=2
CAP=len(EXTRA)*COST*(len(ALL)+1)
ALPHA=.05
SINGLE=ALPHA/(len(ORDER)*(len(ALL)-1))
SLACK=1.e-10
SEED=20261225
TRIALS=256
POLICIES=("census","front","exact","shuffle","risk","relaxed","raw","fixed","peak","cold")
RANDOM=("shuffle","risk","relaxed","raw","fixed","peak","cold")
BET=tuple(p for p in RANDOM if p!="shuffle")
if CAP!=592 or sum(map(len,GROUP.values()))!=M-P:
    raise ValueError("Support changed")


def log_capital(values,count,total):
    """Log wealth for a hypothesized upper bound on the fixed population sum."""
    if len(values)>count or count<0 or not math.isfinite(total):
        raise ValueError("Invalid population")
    z=paid=0.
    for k,x in enumerate(values):
        if x<0 or not math.isfinite(x):
            raise ValueError("Nonnegative series required")
        if paid>total:
            return math.inf
        if x==0.:
            return -math.inf  # zero wealth stays zero
        if paid>=total:
            return math.inf
        z+=math.log((count-k)*x/(total-paid))
        paid+=x
    return z


def risk_pass(values,count,total):
    return log_capital(values,count,total)>-math.log(SINGLE)+SLACK


def threshold(scores):
    return min(scores,key=lambda x:(x["score"],*(x[k] for k in DIMS)))


def dominated(a,b,cols=DIMS):
    return (all(a[k]+(SLACK if k=="A" else 0.)<=b[k] for k in cols)
            and any(a[k]+SLACK<b[k] for k in cols))


def ranking(states,d,mode):
    # Forecast-only order. Prioritize crossing intervals near the physical line;
    # tie-break using the signed peak. Exact warm-up size is fixed before sampling.
    initial=profiles(d,states)
    best=pick(initial)
    target={}
    local={}
    for t,ix in GROUP.items():
        amounts=[]
        for v,q in zip(ALL[1:],initial[1:],strict=True):
            gain=(best["score"]-q["score"])/.01
            w=.02+(1+max(0.,gain))/(1+max(0.,-gain))
            pairs=[(float(r["D"+j]),float(r["lo"+j]),float(r["hi"+j]))
                   for i in ix for r in [states[v,*POINTS[i]]] for j in ("L","F")]
            raw=max(x for x,l,h in pairs)
            risk=max(radius(x-l,x+h) for x,l,h in pairs)
            hi=max(x+h for x,l,h in pairs)
            local[v,t]=(hi,risk)
            amounts.append((w*risk,raw))
        target[t]=(sum(x for x,y in amounts),max(y for x,y in amounts))
    if mode=="fixed":
        order=["mix_plus","minus2_background"]+[t for t in EXTRA if t not in ("mix_plus","minus2_background")]
    elif mode=="peak":
        order=sorted(EXTRA,key=lambda t:(-target[t][1],t))
    else:
        order=sorted(EXTRA,key=lambda t:(-target[t][0],-target[t][1],t))
    return order,local


class Cash:
    """One independent ledger per policy. No access to unpaid direct outcomes."""
    def __init__(self,device,policy,callback,states):
        self.device,self.policy=device,policy
        self.__callback=callback
        self.states=states
        self.bought=set()
        self.log=[]

    def buy(self,v,t,phase):
        if (t,v) in self.bought or t not in EXTRA or v not in (BG,*ALL):
            raise ValueError(("Duplicate or unknown charge",v,t))
        if v!=BG and ((t,BG) not in self.bought or v!="inc" and (t,"inc") not in self.bought):
            raise ValueError("Unpaid control")
        self.bought.add((t,v))
        self.log.append(dict(policy=self.policy,device=self.device,step=len(self.log)+1,
                             phase=phase,variant=v,source=t,cost=COST))
        if v!=BG:
            for i in GROUP[t]:
                m,s=POINTS[i]
                q=self.__callback(self.device,v,m,s)
                if (q["key"]!=self.states[v,m,s]["key"] or q["source"]!=t or
                        (q["device"],q["variant"],int(q["mesh"]),q["scenario"])!=(self.device,v,m,s)
                        or "hiF" in q or "hiL" in q):
                    raise ValueError("Mismatched observation")
                self.states[v,m,s]=q

    def charges(self):
        return COST*len(self.log)


def forecast_summary(d,states,policy,n):
    table=profiles(d,states)
    for q in table:
        v=q["variant"]
        for j in ("L","F"):
            q["upper_"+j]=max(number(d,s,j,states[v,m,s][j])-number(d,s,j,states["inc",m,s][j])
                               +float(states[v,m,s].get("hi"+j,0.)) for m,s in POINTS)
        q.update(policy=policy,blocks=n,cost=16*n,chosen=int(q is pick(table)),
                 guarded=int(q["hard"]<=1+TOL and max(q["upper_L"],q["upper_F"])<=EPS+10*TOL))
    return table


def prepare(d,pred,policy,callback):
    states=score_initial(pred,"raw" if policy=="raw" else "space",d)
    cash=Cash(d,policy,callback,states)
    order,local=ranking(states,d,policy)
    snapshots=forecast_summary(d,states,policy,0)
    warm=order[:0 if policy=="cold" else 2]
    for i,t in enumerate(warm,1):
        for v in (BG,*ALL):
            cash.buy(v,t,"prefix")
        snapshots.extend(forecast_summary(d,states,policy,i))
    # Buy all matched controls to know the denominators and absolute hard peaks.
    # Preserve the signed paired R6 predictions for unobserved designs.
    for t in order[len(warm):]:
        for v in (BG,"inc"):
            cash.buy(v,t,"control")
        for i in GROUP[t]:
            m,s=POINTS[i]
            ref=states["inc",m,s]
            for v in ALL[1:]:
                q=states[v,m,s].copy()
                for j in ("L","F"):
                    q[j]=physical(d,s,j,number(d,s,j,ref[j])+float(q["D"+j]))
                states[v,m,s]=q
    ready=profiles(d,states)
    priorities=[x["variant"] for x in sorted(ready[1:],key=lambda r:(-r["feasible"],r["score"],r["variant"]))]
    return cash,warm,priorities,local,snapshots


def fixed(d,states,v):
    q=[states[v,m,s] for m,s in POINTS[:P]]
    h=[states["inc",m,s] for m,s in POINTS]
    hard=0.
    for p in (len(TRAIN),P):
        l,f,_=values(d,h[:p])
        r=report(criterion(d,*values(d,q[:p]),inherited=hard,reference=(l,f,np.array([scale(s) for m,s in POINTS[:p]]))))
        hard=r["hard"]
    return dict(device=d,variant=v,key=q[0]["key"],hard17=hard,
                N=r["N"],S=r["S"],X=r["X"],n=r["N"]/max(float(h[i]["L"]) for i in (0,6)),
                WH=max(float(x["L"]) for x in h),FH=max(float(x["F"]) for x in h))


def contribution(d,states,v,indices):
    result=[]
    for i in indices:
        m,s=POINTS[i]
        q,h=states[v,m,s],states["inc",m,s]
        L,F,L0,F0=map(float,(q["L"],q["F"],h["L"],h["F"]))
        if not (L>=0 and F>=0 and L0>0):
            raise ValueError("Bad physical loss")
        result.append((L,F,L/L0,scale(s)*(L-L0),scale(s)*(equiv(d,F)-equiv(d,F0))))
    return (max(y[0] for y in result),max(y[1] for y in result),math.fsum(y[2] for y in result),
            max(y[3] for y in result),max(y[4] for y in result))


def combine(a,b):
    return (max(a[0],b[0]),max(a[1],b[1]),a[2]+b[2],max(a[3],b[3]),max(a[4],b[4]))


def bound(c,a):
    W,f,total,DL,DF=a
    n,w,S,X,K=c["n"],W/c["WH"],c["S"],c["X"],f/c["FH"]
    base=max(n,w,S,X,K)+.30*n+.45*w+.50*S+.19*X+.25*K+.012*(DL+DF)
    hard=max(c["hard17"],w,K)
    return dict(**c,W=W,K=K,A=total/M,DL=DL,DF=DF,base=base,score=base+.24*total/M,
                hard=hard,feasible=int(hard<=1+TOL and max(DL,DF)<=EPS+10*TOL))

def decision(policy,c,aggregate,known,champions,paid,left,total,tau):
    q=bound(c,aggregate)
    best=threshold(champions)
    null=(best["score"]-tau-q["base"]+SLACK)*M/.24-known
    # An observation is exact at exhaustion. Distinguish proof of infeasibility
    # from proof that a still-possible design cannot win.
    how="continue"
    if not left:
        how="complete"
    elif policy!="census":
        if not q["feasible"]:
            how="failure"
        elif policy=="front":
            if all(any(dominated(x,q,cols) for x in champions) for cols in (DIMS,DIMS[:2])):
                how="dominated"
        elif q["score"]>best["score"]-tau+SLACK:
            how="score"
        elif policy in BET and paid and risk_pass(paid,total,null):
            how="risk"
    return how,q,best["score"],null


def intervals(partials):
    """Inner and outer approximations to feasible and nondominated sets."""
    sure=[q for q in partials if q["feasible"] and q["reason"]=="complete"]
    for q in partials:
        q["eligible_lo"]=int(q in sure)
        q["eligible_hi"]=q["feasible"]
        for name,cols in (("front",DIMS),("nw",DIMS[:2])):
            q[name+"_hi"]=int(q["feasible"] and not any(dominated(a,q,cols) for a in sure))
            q[name+"_lo"]=int(q in sure and not any(a is not q and a["feasible"] and
                all(a[k]<=q[k]+SLACK for k in cols) for a in partials))


def simulate(d,pred,policy,callback,seed=SEED):
    if policy not in POLICIES:
        raise ValueError(policy)
    cash,warm,priorities,local,snapshots=prepare(d,pred,policy,callback)
    states=cash.states
    header=dict(policy=policy,seed=seed)
    tau=.005 if policy=="relaxed" else 0.
    partials=[]
    log=[]
    winners=[]
    for rank,v in enumerate(["inc",*priorities]):
        c=fixed(d,states,v)
        init=contribution(d,states,v,range(P))
        for t in warm:
            init=combine(init,contribution(d,states,v,GROUP[t]))
        known=init[2]
        if v=="inc":
            q=bound(c,contribution(d,states,v,range(M)))
            partials.append(dict(**header,**q,rank=rank,reason="complete",blocks=len(EXTRA),last=""))
            winners.append(q)
            continue
        remaining=[t for t in EXTRA if t not in warm]
        if policy in RANDOM:
            rng=np.random.default_rng([seed,ORDER.index(d),ALL.index(v)])
            rng.shuffle(remaining)
        else:
            remaining.sort(key=lambda t:(-local[v,t][0],-local[v,t][1],t))
        aggregate=init
        paid=[]
        prev=""
        for k in range(len(remaining)+1):
            how,q,leader,null=decision(policy,c,aggregate,known,winners,paid,len(remaining)-k,len(remaining),tau)
            log.append(dict(**header,device=d,variant=v,step=k,source=prev,spent=cash.charges(),
                            score_lower=q["score"],leader=leader,null=null,sum_seen=aggregate[2]-known,
                            log_capital=log_capital(paid,len(remaining),null) if paid and null>aggregate[2]-known else "",
                            reason=how))
            if how!="continue":
                break
            prev=remaining[k]
            cash.buy(v,prev,"challenge")
            a=contribution(d,states,v,GROUP[prev])
            aggregate=combine(aggregate,a)
            paid.append(a[2])
        if how=="complete" and q["feasible"]:
            winners.append(q)
        partials.append(dict(**header,**q,rank=rank,reason=how,blocks=len(warm)+len(paid),last=prev))
    intervals(partials)
    select=threshold(winners)
    for q in partials:
        q["chosen"]=int(q["variant"]==select["variant"])
    estimates=profiles(d,states)
    for q in estimates:
        q.update(**header,chosen=int(q["variant"]==select["variant"]))
    final=dict(**header,device=d,variant=select["variant"],key=select["key"],score=select["score"],
               tau=tau,mac=cash.charges(),limit=CAP,m30=cash.charges()//2,m40=cash.charges()//2,
               **{z:sum(q["reason"]==z for q in partials[1:]) for z in
                  ("complete","failure","dominated","risk")},
               score_cut=sum(q["reason"]=="score" for q in partials))
    if final["mac"]>CAP or not select["feasible"]:
        raise ArithmeticError("Bad budget or proposal")
    return dict(decisions=[final],proofs=partials,trajectory=log,charges=cash.log,
                estimated=estimates,prefix=snapshots)
