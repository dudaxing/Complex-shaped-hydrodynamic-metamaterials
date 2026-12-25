"""Decision-aware replay on blinded Reserve challenges. No fresh field solves.

The scheduler only sees Public and past paid answers. Offline truth is used
for the oracle, deterministic evaluation and exact random-policy expectation.
"""
from dataclasses import dataclass, replace
from math import comb
import numpy as np
from .reserve_analysis import (COSTS, DATA, DIMS, EPS, TOL, MESHES, FULL, OUT, LOCK, ORDER, SOURCES,
                               LEVELS, cases, criterion, values, equiv, scale, records, read,
                               write_table)
from .reserve_stress import ACTIVE


PANELS = ("fixed", "post")
METHODS = ("cycle", "raw", "bound", "decision", "point", "random")
# Full candidate = shared H plus one nomination for each distinct geometry.
# H stays feasible and has zero reserve throughout.
H = "inc"
METRICS = ("L", "F")
HARD_CAP = 1+TOL


@dataclass(frozen=True)
class Public:
    panel: str
    d: str
    names: tuple
    aliases: tuple
    keys: tuple
    states: tuple
    ref: np.ndarray          # all points x (L,F), actual H
    fixed: np.ndarray        # layouts x known points x (L,F)
    speed: np.ndarray        # all points
    inherited: np.ndarray    # known nested hard caps including Fab
    caps: np.ndarray         # unseen states x (L,F), most stringent nested H peak
    estimate: np.ndarray     # layouts x states x meshes x (L,F), original R6 levels
    base_pred: np.ndarray    # states x meshes x (L,F), original R6 levels of H
    centre: np.ndarray       # layouts x states x meshes x (L,F), R6 paired changes, µm/s
    lower: np.ndarray        # per metric, empirical negative radius
    upper: np.ndarray        # per metric, empirical positive radius
    eps: float = EPS

    @property
    def n(self):
        return len(self.names)-1

    @property
    def k(self):
        return len(self.states)

    @property
    def budget(self):
        return self.n*self.k


def phi(d, x):
    y = x.copy()
    y[...,1] = equiv(d, y[...,1])
    return y


def inverse(d, x):
    if np.any(x < 0.) or (d.endswith("rot") and np.any(x[...,1] > 2.)):
        raise ArithmeticError("Endpoint outside the physical observation domain")
    if d.endswith("rot"):
        x = x.copy()
        x[...,1] = 2*np.rad2deg(np.arcsin(x[...,1]*.5))
    return x


def index(rows):
    return {(x["device"], x["variant"], int(x["mesh"]), x["scenario"]): x for x in rows}


def lf(row):
    return [float(row[k]) for k in METRICS]


def historical():
    """Bridge only. Reconstruct both signs and the old predictions of H."""
    history = {d: [[], []] for d in ORDER}
    pred = {}
    for state, file in ((FULL, "held"), (OUT, "outside_errors")):
        for q in read(DATA/f"bridge_{file}.csv"):
            d, j = q["device"], METRICS.index(q["metric"])
            if q["variant"] == H:
                pred[d, int(q["mesh"]), state, j] = float(q["predicted"])
            else:
                history[d][j].append(float(q["delta"])-float(q["est_delta"]))
    if any(len(x) != 32 for h in history.values() for x in h):
        raise ValueError("Historical calibration coverage")
    return history, pred


def released(panel):
    """Construct only visible inputs. No results, post-hoc scores or ranks are read."""
    if panel not in PANELS:
        raise ValueError(panel)
    history, paired = historical()
    # All these new nominations still have 'prediction' at the hidden states.
    rows = index(records("panel"))
    inc = index(q for q in read(DATA/"bridge_matched.csv") if q["variant"] == H)
    inc_pred = inc.copy()
    inc.update(index(q for q in read(DATA/"bridge_outside.csv") if q["variant"] == H))
    if panel == "fixed":
        inc.update(index(q for q in records("critical") if q["variant"] == H))
    else:
        # Earlier 20-point results are public only in the separate 20 -> 22 test.
        rows.update(index(records("extra")+records("critical")))
        inc.update(index(q for q in records("critical")+records("stress") if q["variant"] == H))
    for d in ORDER:
        grid = LEVELS["direct"] if panel == "fixed" else cases(d, "verified")
        states = (FULL, OUT, LOCK[d]) if panel == "fixed" else ACTIVE[d]
        targets = tuple((m,s) for s in states for m in MESHES)
        if len(set(grid+targets)) != len(grid+targets):
            raise ArithmeticError("Overlapping sources")
        npoints = len(grid)
        aliases = {}
        for v in SOURCES:
            key = rows[d, v, 30, "nominal"]["key"]
            aliases.setdefault(key, []).append(v)
        names = (H, *(group[0] for group in aliases.values()))
        keys = (inc[d, H, 30, "nominal"]["key"], *aliases)
        if len(set(keys)) != len(keys):
            raise ValueError("Nomination equals H")
        for key, group in aliases.items():
            for m,s in grid+targets:
                x = [rows[d, v, m, s] for v in group]
                if (any(q["key"] != key for q in x)
                        or (m,s) in targets and any(q["method"] != "prediction" for q in x)
                        or any(np.max(np.abs(np.subtract(lf(q),lf(x[0])))) > 1.e-12 for q in x)):
                    raise ValueError("Aliased geometries or hidden inputs changed")
        all_points = grid+targets
        speed = np.array([scale(s) for m,s in all_points])
        ref = np.array([lf(inc[d,H,m,s]) for m,s in all_points])
        fixed, inherited, raw = [], [], []
        for v in names:
            source = inc if v == H else rows
            obs = [source[d,v,m,s] for m,s in grid]
            L,F,b = values(d,obs)
            fixed.append(np.stack((L,F),axis=1))
            prev = 0.
            for stop in ((18,34) if panel == "fixed" else (18,34,38,40)):
                reference = (*ref[:stop].T, speed[:stop])
                prev = criterion(d,L[:stop],F[:stop],b,inherited=prev,reference=reference)[1]
            inherited.append(prev)
            if v != H:
                raw.append([lf(rows[d,v,m,s]) for m,s in targets])
        base = np.array([[paired[d,m,s,j] for j in range(2)] if s in (FULL,OUT)
                         else lf(inc_pred[d,H,m,s]) for m,s in targets])
        raw = np.array(raw)
        delta = (phi(d,raw)-phi(d,base))*speed[npoints:,None]
        shape = (len(states),len(MESHES),2)
        caps = np.array([ref[:38 if s in (FULL,OUT) else len(ref)].max(axis=0) for s in states])
        e = np.array(history[d])
        yield Public(panel,d,names,((H,),*map(tuple,aliases.values())),keys,states,ref,np.array(fixed),
                     speed,np.array(inherited),caps,raw.reshape(-1,*shape),base.reshape(shape),
                     delta.reshape(-1,*shape),np.maximum(0.,-e.min(axis=1)),np.maximum(0.,e.max(axis=1)))


def sealed(panel):
    """Tables for the pay-per-query oracle, separate from the public constructor."""
    if panel == "fixed":
        return index(records("extra")+records("critical"))
    if panel == "post":
        return index(records("stress"))
    raise ValueError(panel)


def answer(public, table, i, s):
    """One paid query yields both meshes of exactly one geometry and scenario."""
    v = public.names[i+1]
    rows = [table[public.d,v,m,public.states[s]] for m in MESHES]
    if any(x["key"] != public.keys[i+1] for x in rows):
        raise ValueError("Oracle geometry mismatch")
    observed = np.array([lf(x) for x in rows])
    if not np.all(np.isfinite(observed)) or not np.all(observed > 0.):
        raise ValueError("Invalid MAC response")
    start = len(public.speed)-2*public.k+2*s
    h = slice(start,start+2)
    return (phi(public.d,observed)-phi(public.d,public.ref[h]))*public.speed[h,None]


@dataclass(frozen=True)
class Summary:
    terms: np.ndarray    # (n+1) x 8, row zero is H
    score: np.ndarray
    ok: np.ndarray
    blocker: np.ndarray  # n x k


def assess(p, delta):
    """Extend the visible prefix using paired changes at either box corner or centre."""
    width = p.k*2
    layer = phi(p.d,p.ref[-width:])[None]+delta.reshape(p.n,width,2)/p.speed[-width:,None]
    # Intersect the error box with nonnegative loss and functional error.
    update = inverse(p.d,np.maximum(0.,layer))
    all_updates = np.concatenate([p.ref[None,-width:],update])
    L,F = np.concatenate([p.fixed,all_updates],axis=1).transpose(2,0,1)
    H_L,H_F = p.ref.T
    nominal = L[:,[0,6]].max(axis=1)
    worst = L.max(axis=1)
    short = (F[:,[1,7]]/H_F[[1,7]]).max(axis=1)
    both = (L[:,[5,11]]/H_L[[5,11]]).max(axis=1)
    avg = (L/H_L).mean(axis=1)
    fun = F.max(axis=1)/H_F.max()
    dl = ((L-H_L)*p.speed).max(axis=1)
    df = ((equiv(p.d,F)-equiv(p.d,H_F))*p.speed).max(axis=1)
    u, w = nominal/nominal[0], worst/worst[0]
    score = (np.maximum.reduce([u,w,short,both,fun])+.30*u+.45*w+.50*short+
             .19*both+.24*avg+.25*fun+.012*dl+.012*df)
    terms = np.stack((nominal,worst,short,both,avg,fun,dl,df),axis=1)
    speed_fail = delta.max(axis=(2,3)) > p.eps+10*TOL
    levels = update.reshape(p.n,p.k,2,2)
    peak_fail = np.any(levels > p.caps[None,:,None,:]*HARD_CAP,axis=(2,3))
    blockers = speed_fail | peak_fail
    ok = (p.inherited <= HARD_CAP) & (np.maximum(dl,df) <= p.eps+10*TOL)
    ok[1:] &= ~blockers.any(axis=1)
    if not ok[0]:
        raise ArithmeticError("H must remain available")
    return Summary(terms,score,ok,blockers)


def rank(mid, i):
    return (mid.score[i], *mid.terms[i], i)


def dominates(x, y):
    return all(a <= b for a,b in zip(x,y,strict=True)) and any(a < b for a,b in zip(x,y,strict=True))


def decision(mid, ok):
    valid = np.flatnonzero(ok)
    best = min(valid, key=lambda i: rank(mid,i))
    front = {i for i in valid if not any(dominates(mid.terms[j],mid.terms[i]) for j in valid)}
    return best,front


def bounds(p, current, seen, point=False):
    mask = (~seen)[...,None,None] if not point else 0.
    return (assess(p,current-mask*p.lower),assess(p,current),assess(p,current+mask*p.upper))


def policy(p, method, seen, current, stats):
    """Choose without access to sealed fields or oracle scores. Indices exclude H."""
    if method not in METHODS[:-1]:
        raise ValueError(method)
    lo, mid, hi = stats
    remaining = list(zip(*np.where(~seen),strict=True))
    if not remaining:
        raise ValueError("No unpaid queries")
    safety = (current+p.upper).max(axis=(2,3))

    def blocked_risk(x):
        return safety[x]

    if method == "cycle":
        t = int(seen.sum())
        return (t % p.n, (t//p.n+t%p.n)%p.k), "cycle"
    if method in ("raw","point"):
        return max(remaining,key=lambda x: current[x].max()),"raw"
    if method == "bound":
        return max(remaining,key=blocked_risk),"bound"

    # A conditional certificate must clear every blocking pair in this geometry.
    incumbent = min(hi.score[hi.ok])
    todo = hi.blocker & ~seen & lo.ok[1:,None]
    count = todo.sum(axis=1)
    if np.any(count):
        def unlock(i):
            return (max(0.,incumbent-lo.score[i+1])/count[i], -count[i], -mid.score[i+1])
        target = max(np.flatnonzero(count),key=unlock)
        return max((x for x in remaining if x[0]==target and todo[x]),key=blocked_risk),"unlock"

    # No ambiguous feasibility remains. Contract score intervals of plausible winners first.
    # Evaluate at the model centre. This is a plug-in utility, not an expected contraction.
    def contraction(x):
        i,j = x
        known = seen.copy()
        known[i,j] = True
        mask = (~known)[...,None,None]
        lower = assess(p,current-mask*p.lower)
        upper = assess(p,current+mask*p.upper)
        gain = hi.score[i+1]-lo.score[i+1]-(upper.score[i+1]-lower.score[i+1])
        live = lo.ok[i+1]
        return (live and lo.score[i+1] <= incumbent, live, round(gain,13), safety[x])

    return max(remaining,key=contraction),"contract"


def replay(p, method, query):
    """Yield public estimates *before* purchasing each pair. query is the only label access."""
    current = p.centre.copy()
    seen = np.zeros((p.n,p.k),bool)
    for t in range(p.budget+1):
        state = bounds(p,current,seen,method=="point")
        if t == p.budget:
            yield t,state,None,"end"
            return
        action,reason = policy(p,method,seen,current,state)
        if seen[action]:
            raise ValueError("Already paid")
        yield t,state,action,reason
        current[action] = query(*action)
        seen[action] = True


def result(mid, ok, truth):
    choice,front = decision(mid,ok)
    top,goal = decision(truth,truth.ok)
    # The fallback if a choice fails is H. The failure count is always reported separately.
    fallback = choice if truth.ok[choice] else 0
    return dict(fp=int(np.count_nonzero(ok & ~truth.ok)), fn=int(np.count_nonzero(truth.ok & ~ok)),
                error=len(front ^ goal), missed=len(goal-front), false=len(front-goal),
                hit=int(choice==top), unsafe=int(not truth.ok[choice]),
                regret=float(truth.score[fallback]-truth.score[top]))


def certificate(state):
    lo,mid,hi = state
    choice,_ = decision(mid,hi.ok)
    return int(all(hi.score[choice] < lo.score[i] for i in np.flatnonzero(lo.ok) if i != choice))


def statuses(p, answers):
    """Local decisions for all masks, used only after deterministic schedules have been run."""
    by_layout = [[] for _ in p.names]
    for mask in range(1 << p.k):
        paid = np.array([bool(mask >> j & 1) for j in range(p.k)])
        seen = np.broadcast_to(paid,(p.n,p.k))
        current = np.where(seen[...,None,None], answers, p.centre)
        _,mid,hi = bounds(p,current,seen)
        for i in range(len(p.names)):
            if i or not mask:
                by_layout[i].append((mask.bit_count(),hi.ok[i],rank(mid,i),tuple(mid.terms[i])))
    return by_layout


def random_exact(p,answers,truth):
    """Exact conditional expectations for sampling without replacement, by counting masks."""
    top,goal = decision(truth,truth.ok)
    names = ("fp","fn","error","missed","false","hit","unsafe","regret")
    totals = {k: np.zeros(p.budget+1) for k in names}
    masks = statuses(p,answers)
    mass = np.zeros(p.budget+1,dtype=np.int64)
    den = np.array([comb(p.budget,i) for i in range(p.budget+1)])
    for i,group in enumerate(masks):
        others = p.budget - (p.k if i else 0)
        base = np.array([comb(others,j) for j in range(others+1)])
        for cost,ok,r,terms in group:
            sl = slice(cost,cost+others+1)
            totals["fp"][sl] += base*int(ok and not truth.ok[i])
            totals["fn"][sl] += base*int(truth.ok[i] and not ok)
            if not ok:
                continue
            best = pareto = np.ones(1,dtype=np.int64)
            for j,cases_for_j in enumerate(masks):
                if i==j:
                    continue
                rank_hist = np.zeros(1+(p.k if j else 0),dtype=np.int64)
                front_hist = np.zeros_like(rank_hist)
                for n,other_ok,other_r,other_terms in cases_for_j:
                    rank_hist[n] += int(not other_ok or other_r > r)
                    front_hist[n] += int(not other_ok or not dominates(other_terms,terms))
                best = np.convolve(best,rank_hist)
                pareto = np.convolve(pareto,front_hist)
            if i in goal:
                totals["missed"][sl] -= pareto
            else:
                totals["false"][sl] += pareto
            mass[sl] += best
            totals["hit"][sl] += best*int(i==top)
            totals["unsafe"][sl] += best*int(not truth.ok[i])
            fallback = i if truth.ok[i] else 0
            totals["regret"][sl] += best*(truth.score[fallback]-truth.score[top])
    if not np.array_equal(mass,den):
        raise ArithmeticError("Random-policy mass imbalance")
    totals["missed"] += len(goal)*den
    totals["error"] = totals["missed"]+totals["false"]
    for t,z in enumerate(den):
        yield dict(draws=int(z),**{k:float(v[t]/z) for k,v in totals.items()})


def costs(p,t):
    return dict(panel=p.panel,device=p.d,queries=t,mac=2*t,fixed_mac=4*p.k,
                total_mac=4*p.k+2*t,saturation=p.budget)


def inspect(p,table):
    """Only this evaluation layer constructs full truth and labels masked actions."""
    def query(i,s):
        return answer(p,table,i,s)

    receipts = {method:list(replay(p,method,query)) for method in METHODS[:-1]}
    answers = np.array([[query(i,s) for s in range(p.k)] for i in range(p.n)])
    truth = assess(p,answers)
    top,goal = decision(truth,truth.ok)
    score = float(truth.score[top])
    statuses0 = bounds(p,p.centre,np.zeros((p.n,p.k),bool))
    oracle,points,paths = [],[],[]
    lo,mid,hi = statuses0
    initial,initial_pf = decision(mid,hi.ok)
    for i,v in enumerate(p.names):
        oracle.append(dict(panel=p.panel,device=p.d,variant=v,key=p.keys[i],aliases=" ".join(p.aliases[i]),
                           lower_ok=int(lo.ok[i]),raw_ok=int(mid.ok[i]),guarded=int(hi.ok[i]),
                           lower_score=lo.score[i],initial_score=mid.score[i],upper_score=hi.score[i],
                           initial=int(initial==i),initial_front=int(i in initial_pf),
                           blockers=0 if i==0 else int(hi.blocker[i-1].sum()),score=truth.score[i],
                           accepted=int(truth.ok[i]),winner=int(top==i),front=int(i in goal),
                           **dict(zip(DIMS,truth.terms[i],strict=True))))
    for i in range(p.n):
        for s,state in enumerate(p.states):
            for k,m in enumerate(MESHES):
                for j,name in enumerate(METRICS):
                    d = p.centre[i,s,k,j]
                    a = answers[i,s,k,j]
                    idx = -2*p.k+2*s+k
                    lower = max(d-p.lower[j], -p.speed[idx]*phi(p.d,p.ref[idx])[j])
                    points.append(dict(panel=p.panel,device=p.d,variant=p.names[i+1],key=p.keys[i+1],
                                       scenario=state,mesh=m,metric=name,original=p.estimate[i,s,k,j],
                                       control=p.base_pred[s,k,j],pred=d,actual=a,lower=lower,
                                       upper=d+p.upper[j],covered=int(lower <= a <= d+p.upper[j]),
                                       upper_ok=int(a <= d+p.upper[j]),blocked=int(hi.blocker[i,s])))
    for method,traces in receipts.items():
        for t,state,action,reason in traces:
            _,mid,hi = state
            choice,_ = decision(mid,hi.ok)
            paths.append(dict(**costs(p,t),method=method,draws=1,choice=p.names[choice],oracle=p.names[top],
                              full_score=score,certificate=certificate(state) if method!="point" else "",
                              next_layout=p.names[action[0]+1] if action else "",
                              next_scenario=p.states[action[1]] if action else "",rule=reason,
                              **result(mid,hi.ok,truth)))
    for t,r in enumerate(random_exact(p,answers,truth)):
        paths.append(dict(**costs(p,t),method="random",choice="",oracle=p.names[top],full_score=score,
                          certificate="",next_layout="",next_scenario="",rule="uniform",**r))
    return oracle,points,paths


def oracle_limits(truth,paths):
    """Offline attainability bounds. The actual selectors never see these."""
    for q in paths:
        if q["method"] != "random":
            continue
        group = [r for r in truth if (r["device"],r["panel"]) == (q["device"],q["panel"])]
        budget,paid = q["queries"],0
        need = sorted(r["blockers"] for r in group if r["accepted"] and not r["guarded"])
        for b in need:
            if b <= 0:
                raise ArithmeticError("A true feasible rejection must have an unpaid blocker")
            if budget < b:
                break
            budget -= b
            paid += 1
        winning = round(q["hit"]*q["draws"])
        yield dict(panel=q["panel"],device=q["device"],queries=q["queries"],
                   min_fn=len(need)-paid,subsets=q["draws"],top_subsets=winning,
                   attainable=int(winning>0))


def common(paths):
    rows = []
    for panel in PANELS:
        runs = [q for q in paths if q["panel"]==panel]
        for method in METHODS:
            for t in range(1+min(q["saturation"] for q in runs)):
                cohort = [q for q in runs if q["method"]==method and q["queries"]==t]
                if len(cohort) != len(ORDER):
                    raise ArithmeticError("Unequal comparison")
                names = ("fp","fn","error","missed","false","hit","unsafe","regret")
                value = {k:sum(q[k] for q in cohort) for k in names}
                rows.append(dict(panel=panel,method=method,queries=t,mac=2*t,
                                 total_mac=cohort[0]["total_mac"],**value,
                                 mean_regret=value["regret"]/len(ORDER)))
    return rows


def tolerance(p,table):
    """Rerun the three rules on the complete preexisting Bridge tolerance grid."""
    for eps in COSTS:
        task = replace(p,eps=eps)

        def query(i,s):
            return answer(task,table,i,s)

        for method in ("raw","decision","point"):
            path = []
            for t,state,_,_ in replay(task,method,query):
                if t in (0,1,3,6):
                    path.append((t,state))
                if t == 6:
                    break
            truth = assess(task,np.array([[query(i,s) for s in range(p.k)] for i in range(p.n)]))
            for t,(_,mid,hi) in path:
                choice,_ = decision(mid,hi.ok)
                top,_ = decision(truth,truth.ok)
                yield dict(**costs(p,t),eps=eps,method=method,choice=p.names[choice],
                           oracle=p.names[top],**result(mid,hi.ok,truth))


def tables():
    truth,points,paths = [],[],[]
    sweep = []
    for panel in PANELS:
        table = sealed(panel)
        for p in released(panel):
            a,b,c = inspect(p,table)
            truth.extend(a)
            points.extend(b)
            paths.extend(c)
            if panel == "fixed":
                sweep.extend(tolerance(p,table))
    return dict(oracle=truth,points=points,trace=paths,curve=common(paths),
                limits=list(oracle_limits(truth,paths)),sweep=sweep)


if __name__ == "__main__":
    for name,rows in tables().items():
        write_table(DATA/f"active_bench_{name}.csv",rows)
        print(name,len(rows))
