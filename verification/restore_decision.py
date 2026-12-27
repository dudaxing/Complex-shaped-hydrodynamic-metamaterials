"""Audit a fixed finite menu. A reference pays for ratios, but need not be feasible."""
import math
from fractions import Fraction
import numpy as np
from . import restore_measure as m
from . import restore_mac as rm
from .active_decision import radius
from .stop_engine import log_capital, dominated, intervals, SLACK
from .stop_model import DIMS, TOL, EPS, ORDER

N=9
START=342  # H & background + 2 fab + 8 discarded nominee jobs + 16 per challenger
COST=2
CAP=START+(N-1)*len(m.BLOCKS)*COST
LEVEL=20*len(ORDER)*(N-1)
SEED=20261226
TRIALS=256
POLICIES=("census","front","exact","shuffle","risk","relaxed","cold","unsigned","fixed")
RANDOM=POLICIES[3:]
BET=RANDOM[1:]
if CAP!=1030 or LEVEL!=960:
    raise ArithmeticError("Unexpected budget")


def buy_oracle(d,truth,keys,mode,cache):
    """The cache belongs to the oracle. A caller is billed even on a replay."""
    def query(v,t):
        if v==m.H or t not in m.BLOCKS or v not in keys:
            raise ValueError("Outside the frozen menu")
        token=(d,mode,v,t,keys[v],keys[m.H])
        if token not in cache:
            ix=m.GROUPS[t]
            columns={}
            for w in (v,m.H):
                x={}
                for i in ix:
                    g,s=m.PANEL[i]
                    q=truth[d,w,g,s]
                    if ((q["device"],q["variant"],int(q["mesh"]),q["scenario"],q["key"],q["source"])
                            !=(d,w,g,s,keys[w],rm.mac.source(s)) or "loF" in q):
                        raise ValueError("Invalid oracle reply")
                    x[i]=np.array([float(q[j]) for j in ("L","F")])
                columns[w]=x
            cache[token]=m.aggregate(d,columns[v],columns[m.H],ix,mode)
        return cache[token]
    return query


def risk_check(tail,n,null):
    # Floating log is only a screen. Every successful cut must also pass an integer-product check.
    if log_capital(tail,n,null)<=math.log(LEVEL)+SLACK:
        return False
    remain=Fraction(null)
    money=Fraction(1)
    for i,y in enumerate(tail):
        if remain<=0:
            return False
        money*=Fraction(y)*(n-i)/remain
        remain-=Fraction(y)
    return money>LEVEL


def plan(d,variants,forecast,caps,mode,unsigned=False):
    if len(variants)!=N or variants[0]!=m.H or mode not in ("coupled","uncapped","strict"):
        raise ValueError("Incorrect pool")
    h=m.pack(forecast,d,m.H)
    constants={};initial={};priority={};order={};summaries=[];keys={}
    pair=m.support(mode)[1]
    for v in variants:
        states=[forecast[d,v,g,s] for g,s in m.PANEL]
        x=m.pack(forecast,d,v)
        for i,r in enumerate(states):
            if int(r["direct"])!=int(v==m.H or i in m.KNOWN):
                raise ValueError("Bad paid prefix")
            if unsigned and int(r["mesh"]) in rm.FINE and not int(r["direct"]):
                x[i,1]=float(r["unsigned_F"])
        keys[v]=states[0]["key"]
        c=constants[v]=m.fixed(d,v,keys[v],x,h,caps,mode)
        q=m.complete(d,v,keys[v],x,h,caps,mode)
        summaries.append(q)
        initial[v]=m.aggregate(d,x,h,range(m.M) if v==m.H else m.KNOWN,mode)
        priority[v]=(1-q["feasible"],max(q["hard"]-1.,(max(q["DL"],q["DF"])-EPS)/10.,0.),
                     q["score"],keys[v])
        def danger(t):
            z=[]
            for i in m.GROUPS[t]:
                if pair[i]:
                    dl,df=m.pair_point(d,m.PANEL[i][1],*x[i,:2],*h[i,:2])
                    for j,y in (("L",dl),("F",df)):
                        a=y-float(states[i]["lo"+j]);b=y+float(states[i]["hi"+j])
                        z.append((int(a>EPS),radius(a,b),b))
            return max(z,default=(-1,0.,0.))
        order[v]=sorted(m.BLOCKS,key=danger,reverse=True)
    if len(set(keys.values()))!=N:
        raise ArithmeticError("Duplicate menu")
    m.fronts(summaries)
    return constants,initial,sorted(variants[1:],key=priority.get),order,keys,summaries


def stop(policy,c,z,leader,verified,tail,n,tau,done):
    q=m.lower(c,z)
    if done:
        return "complete",q,None
    if policy=="census":
        return "continue",q,None
    if not q["feasible"]:
        return "failure",q,None
    if leader is None:
        return "continue",q,None
    if policy=="front":
        if all(any(dominated(a,q,cols) for a in verified) for cols in (DIMS,DIMS[:2])):
            return "dominated",q,None
        return "continue",q,None
    if q["score"]>leader["score"]-tau+SLACK:
        return "score",q,None
    if policy in BET and tail:
        known=z[2]-math.fsum(tail)
        null=(leader["score"]-tau-q["base"]+SLACK)*c["size"]/.24-known
        if risk_check(tail,n,null):
            return "risk",q,null
        return "continue",q,null
    return "continue",q,None


def run(d,arm,prepared,policy,query,seed=SEED,record=True):
    if policy not in POLICIES:
        raise ValueError(policy)
    constants,initial,priority,order,keys,_=prepared
    mode=constants[m.H]["mode"]
    base=dict(device=d,arm=arm,mode=mode,policy=policy,seed=seed)
    tau=.005 if policy=="relaxed" else 0.
    partial=[];trace=[];bought=set();verified=[];leader=None
    counts={g:(146 if g in rm.mac.MESHES else 25) for g in (30,40,50,60)}
    for rank,v in enumerate([m.H,*priority]):
        c,z=constants[v],initial[v]
        if v==m.H:
            q=m.lower(c,z)
            how="complete";k=0;prev=""
        else:
            seq=list(order[v])
            if policy=="fixed":
                seq=list(m.BLOCKS)
            warm=0 if policy in ("cold","shuffle") else 2
            remain=seq[warm:]
            if policy in RANDOM:
                slot=rm.OLD.index(v) if v in rm.OLD else len(rm.OLD)+int(v[-1])
                np.random.default_rng([seed,ORDER.index(d),slot]).shuffle(remain)
            seq=seq[:warm]+remain
            tail=[];prev=""
            for k in range(len(seq)+1):
                how,q,null=stop(policy,c,z,leader,verified,tail,len(remain),tau,k==len(seq))
                if record:
                    trace.append(dict(**base,rank=rank,variant=v,step=k,source=prev,warm=warm,
                                      spent=START+COST*len(bought),hard=q["hard"],DL=q["DL"],DF=q["DF"],
                                      lower=q["score"],leader="" if leader is None else leader["score"],
                                      null="" if null is None else null,sum_seen=math.fsum(tail),reason=how))
                if how!="continue":
                    break
                prev=seq[k]
                if (v,prev) in bought or START+COST*(1+len(bought))>CAP:
                    raise ArithmeticError("Duplicate charge or budget exhausted")
                bought.add((v,prev))
                for g in (rm.FINE if prev.startswith("F:") else rm.mac.MESHES):
                    counts[g]+=1
                a=query(v,prev)
                z=m.add(z,a)
                if k>=warm:
                    tail.append(a[2])
        if how=="complete" and q["feasible"]:
            verified.append(q)
            leader=m.best(verified)
        partial.append(dict(q,policy=policy,arm=arm,seed=seed,rank=rank,reason=how,blocks=k,last=prev))
    if record:
        intervals(partial)
        for q in partial:
            q["chosen"]=int(leader is not None and q["variant"]==leader["variant"])
    final=dict(**base,variant="" if leader is None else leader["variant"],tau=tau,
               score="" if leader is None else leader["score"],empty=int(leader is None),
               mac=START+COST*len(bought),limit=CAP,**{f"m{g}":w for g,w in counts.items()},
               **{z:sum(q["reason"]==z for q in partial[1:]) for z in
                  ("complete","failure","dominated","risk")},
               score_cut=sum(q["reason"]=="score" for q in partial))
    if sum(counts.values())!=final["mac"]:
        raise ArithmeticError("Incorrect mesh billing")
    return final,partial,trace
