"""Apply new evidence to the same three layouts, without changing the six-device trials."""
import numpy as np
from .reserve_analysis import (DATA, MESHES, METRICS, EPS, TOL, records, cases, criterion, values,
                               scale, check, report, calibration, write_table)
from .reserve_followup import DEVICE as D, STATE, TAGS
from .reserve_stress import ACTIVE
from .reserve_analysis import frozen, load, geometry_id, write_npz


def audit():
    def index(rows):
        return {(q["variant"], int(q["mesh"]), q["scenario"]):
                dict(q, **{k: float(q[k]) for k in METRICS})
                for q in rows if q["device"] == D and q["variant"] in TAGS}

    evidence = index(records("checked"))
    additions = index(records("stress")+records("followup"))
    old = {(q["variant"],q["stage"]):q for q in records("stress_profiles")
           if q["device"] == D and q["arm"] == "union"}
    parent = {v:float(old[v,"supported22"]["hard"]) for v in TAGS}
    points = cases(D,"verified")
    outcomes = []
    trace = []
    for count, extra in ((22,ACTIVE[D]),(23,("expand50",)),(24,(STATE,))):
        points += tuple((m,s) for s in extra for m in MESHES)
        if len(set(points)) != count*2:
            raise ArithmeticError("Incorrect support")
        for v in TAGS:
            for m in MESHES:
                for s in extra:
                    i = v,m,s
                    r = additions[i]
                    check(D, r)
                    prev = evidence[i]
                    if prev["key"] != r["key"] or prev["method"] != "prediction":
                        raise ValueError("Unexpected measurement")
                    evidence[i] = dict(r, method="MAC")
        for stage, grid in (("supported",points), ("hybrid",cases(D,"panel"))):
            speed = np.array([scale(s) for m,s in grid])
            L0,F0,_ = values(D,[evidence["inc",m,s] for m,s in grid])
            for v in TAGS:
                pool = [evidence[v,m,s] for m,s in grid]
                L,F,b = values(D,pool)
                stats = report(criterion(D,L,F,b,inherited=parent[v],reference=(L0,F0,speed)))
                if stage == "supported":
                    parent[v] = stats["hard"]
                predicted = np.array([q["method"]=="prediction" for q in pool])
                if predicted.sum() != (0 if stage=="supported" else 2*(57-count)):
                    raise ValueError("Unverified support")
                delta = speed[:,None]*np.stack((L-L0,F-F0),axis=1)  # cloak, F=E
                upper = delta + predicted[:,None]*calibration(D)[0]*(v!="inc")
                k = np.argmax(upper,axis=0)
                guarded = int(stats["hard"] <= 1+TOL and upper.max() <= EPS+10*TOL)
                row = dict(device=D,variant=v,key=pool[0]["key"],count=count,stage=stage,**stats,
                           upper_L=upper[k[0],0],upper_F=upper[k[1],1],guarded=guarded,
                           limit_L="%d_%s"%grid[k[0]],limit_F="%d_%s"%grid[k[1]])
                if count==22:
                    baseline = old[v,"updated" if stage=="hybrid" else "supported22"]
                    for label in ("N","W","upper_L","upper_F","score","guarded"):
                        if abs(row[label]-float(baseline[label])) > 1.e-10:
                            raise ValueError("Drift against stress comparison")
                if count==23 and v=="adaptive_refine" and stage=="hybrid":
                    if row["limit_F"] != "30_"+STATE or guarded:
                        raise ValueError("Changed escalation trigger")
                outcomes.append(row)
                if count==24 and stage=="hybrid":
                    for i, (m,s) in enumerate(grid):
                        trace.append(dict(device=D, variant=v, key=row["key"], mesh=m, scenario=s,
                                          method=pool[i]["method"], L=L[i], F=F[i], DL=delta[i,0],
                                          DF=delta[i,1], upper_L=upper[i,0], upper_F=upper[i,1]))
    return outcomes,trace


if __name__ == "__main__":
    a,b = audit()
    write_table(DATA/"reserve_duel.csv",a)
    write_table(DATA/"reserve_duel_points.csv",b)
    pool = {**frozen(), **load(DATA/"reserve_shortlist.npz")}
    layouts = {(D, v): pool[D,v] for v in TAGS}
    for q in a:
        if q["key"] != geometry_id(*layouts[D,q["variant"]]):
            raise ValueError("Substituted layout")
    write_npz(DATA/"reserve_duel.npz",layouts)
    for y in a:
        if y["stage"]=="hybrid":
            print(y["count"],y["variant"],y["guarded"],y["upper_L"],y["upper_F"],y["score"],y["limit_F"])
