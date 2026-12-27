"""Adaptive stopping with a shared physical purchase for all seven gaps of each spacer."""
from fractions import Fraction
import math
import numpy as np
from . import lid_model as md, lid_states as st, lid_study as study, lid_mac as lm
from . import restore_measure as me
from .stop_engine import log_capital, dominated, SLACK
from .stop_model import DIMS

LEVEL=20*len(lm.DEVICES)*len(md.VERTICAL)
TRIALS=256
SEED=20261227
CAP=1148
POLICIES=("census","front","exact","shuffle","risk","cold","relaxed")
WARM=("F:plus5","L:minus2_gradient")


def bill(arm):
    # Two-load full-array solves, paid by design role regardless of physical cache hits.
    if arm not in md.ARMS:
        raise ValueError(arm)
    g=arm=="generic"
    start=7*102+2*102+2+3*(4 if g else 8)+2*16
    full=start+2*2*len(me.BLOCKS)
    if full>CAP:
        raise ArithmeticError("Budget changed")
    return dict(start=start,full=full,cap=CAP,factors=(288 if g else 384),rhs=(1500 if g else 2028))


def reject(tail,n,total):
    if not tail or total<=0 or log_capital(tail,n,total)<=math.log(LEVEL)+SLACK:
        return False
    wealth=Fraction(1)
    rem=Fraction(total)
    for i,x in enumerate(tail):
        if rem<=0:
            return False
        wealth*=Fraction(x)*(n-i)/rem
        rem-=Fraction(x)
    return wealth>LEVEL


def prepare(d,arm,items):
    # Unknown columns stay masked. Only the separate oracle holds full challenger fields.
    h=items["inc"][-1][:,study.OBS]
    caps=md.reference(d)[1]
    verified=[];constants={};base={};oracle={}
    for v,(k,r,g,a) in items.items():
        x=a[:,study.OBS]
        if v in study.LEGACY:
            row=me.complete(d,v,k,x,h,caps,"strict")
            if row["feasible"]:
                verified.append(row)
        else:
            y=np.full_like(x,np.nan)
            y[list(me.KNOWN)]=x[list(me.KNOWN)]
            c=me.fixed(d,v,study.key(k,r,g),y,h,caps,"strict")
            constants[v]=c
            base[v]=me.aggregate(d,y,h,me.KNOWN,"strict")
            oracle[v]=x
    if len(oracle)!=14:
        raise ValueError("Incorrect panel")
    def best_possible(r):
        scores=[]
        for g in lm.GAPS:
            v=study.name(r,g)
            q=me.lower(constants[v],base[v])
            scores.append((1-q["feasible"],q["score"],r))
        return min(scores)
    priority=sorted(lm.RISES,key=best_possible)
    blocks={}
    def query(r,t):
        if t not in me.BLOCKS:
            raise ValueError("Invalid purchase")
        if (r,t) not in blocks:
            blocks[r,t]={study.name(r,g):me.aggregate(d,oracle[study.name(r,g)],h,me.GROUPS[t],"strict")
                         for g in lm.GAPS}
        return blocks[r,t]
    return d,arm,verified,constants,base,priority,query


def run(prepared,policy,seed=SEED,record=False):
    d,arm,old,C,Z,rises,query=prepared
    if policy not in POLICIES:
        raise ValueError(policy)
    meta=dict(device=d,arm=arm,policy=policy,seed=seed)
    fixed=bill(arm)
    budget=fixed["start"]
    tau=.005 if policy=="relaxed" else 0.
    verified=list(old)
    counts=dict(failure=0,dominated=0,score_cut=0,risk=0,complete=0)
    paid=set();trace=[]
    for r in rises:
        warm=[] if policy in ("cold","shuffle") else list(WARM)
        rest=[t for t in me.BLOCKS if t not in warm]
        if policy in POLICIES[3:]:
            np.random.default_rng([seed,lm.DEVICES.index(d),r]).shuffle(rest)
        seq=warm+rest
        active={study.name(r,g):Z[study.name(r,g)] for g in lm.GAPS}
        tail={v:[] for v in active}
        leader=me.best(verified)
        bound=None if leader is None else leader["score"]-tau
        for i in range(len(seq)+1):
            for v,z in list(active.items()):
                q=me.lower(C[v],z)
                b=None
                why="continue"
                if i==len(seq):
                    if q["feasible"]:
                        verified.append(q)
                    why="complete"
                elif policy!="census":
                    if not q["feasible"]:
                        why="failure"
                    elif bound is not None:
                        if policy=="front":
                            if all(any(dominated(w,q,cols) for w in verified) for cols in (DIMS,DIMS[:2])):
                                why="dominated"
                        elif q["score"]>bound+SLACK:
                            why="score_cut"
                        elif tail[v] and policy in ("risk","cold","relaxed"):
                            known=z[2]-math.fsum(tail[v])
                            b=(bound-q["base"]+SLACK)*me.M/.24-known
                            if reject(tail[v],len(rest),b):
                                why="risk"
                if record:
                    trace.append(dict(**meta,variant=v,step=i,last=seq[i-1] if i else "",cost=budget,
                                      lower=q["score"],hard=q["hard"],DL=q["DL"],DF=q["DF"],reason=why,
                                      target=bound,null=b,subtotal=math.fsum(tail[v])))
                if why!="continue":
                    counts[why]+=1
                    del active[v]
            if not active:
                break
            t=seq[i]
            if (r,t) in paid or budget+2>CAP:
                raise ArithmeticError("Incorrect shared billing")
            paid.add((r,t));budget+=2
            response=query(r,t)
            for v in active:
                active[v]=me.add(active[v],response[v])
                if i>=len(warm):
                    tail[v].append(response[v][2])
    if sum(counts.values())!=14 or budget>fixed["full"]:
        raise ArithmeticError("Unfinished run")
    top=me.best(verified)
    row=dict(**meta,**fixed,**counts,mac=budget,tau=tau,choice="" if top is None else top["variant"],
             score=None if top is None else top["score"])
    return row,trace,verified


def replay(bank,pairs,trials=TRIALS):
    log=[];rows=[];summary=[]
    for d in lm.DEVICES:
        for arm in md.ARMS:
            items=study.menu(d,arm,bank,pairs)
            truth=list(study.observe(d,arm,items))
            winner=me.fronts(truth)
            job=prepare(d,arm,items)
            for policy in POLICIES:
                batch=[]
                for j in range(trials if policy in POLICIES[3:] else 1):
                    q,t,pool=run(job,policy,SEED+j,j==0)
                    if (q["score"] is None)!=(winner is None):
                        raise ArithmeticError("Misclassified emptiness")
                    loss=0. if winner is None else q["score"]-winner["score"]
                    q.update(regret=loss,miss=int(loss>q["tau"]+SLACK))
                    if policy in POLICIES[:3] and q["miss"]:
                        raise ArithmeticError("Deterministic cut changed optimum")
                    if policy in ("front","census"):
                        me.fronts(pool)
                        for field in ("nw","front"):
                            if {p["key"] for p in truth if p[field]}!={p["key"] for p in pool if p[field]}:
                                raise ArithmeticError("Incorrect Pareto set")
                    log.extend(t);rows.append(q);batch.append(q)
                x=[a["mac"] for a in batch]
                summary.append(dict(device=d,arm=arm,policy=policy,n=len(batch),**bill(arm),mac=np.mean(x),
                                    low=min(x),high=max(x),miss=sum(a["miss"] for a in batch),
                                    max_regret=max(a["regret"] for a in batch),
                                    cuts=sum(a["risk"] for a in batch)))
    return dict(policy=summary,paths=rows,trace=log)


if __name__=="__main__":
    for k,rows in replay(st.load_bank(),study.layouts()).items():
        lm.save(k,rows)
