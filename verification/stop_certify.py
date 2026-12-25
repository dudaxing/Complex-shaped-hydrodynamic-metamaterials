"""Independent checks of finite-population witnesses, using integer products."""
from fractions import Fraction
from itertools import combinations
from math import comb, fsum
from .stop_model import DATA, rows, write_table, ORDER
from .stop_engine import EXTRA, GROUP, POINTS, log_capital, SINGLE


def stress():
    # All possible locations of nonzero entries. No random seeds or asymptotics.
    for n,k in ((8,3),(12,6),(13,6),(16,8)):
        thresholds=(2,10,100,720)
        counts=dict.fromkeys(thresholds,0)
        for slots in combinations(range(n),k):
            # First zero wipes out all wealth. Prior to that, each factor is >= 1.
            r=next(j for j in range(n) if j not in slots)
            top=comb(n,r)
            bottom=comb(k,r)
            for c in thresholds:
                counts[c]+=int(top>=c*bottom)
        for level,count in counts.items():
            paths=comb(n,k)
            if count*level>paths:
                raise ArithmeticError("Invalid finite bound")
            yield dict(size=n,positive=k,threshold=level,paths=paths,crossings=count,
                       probability=count/paths,bound=1/level)


def witnesses(dest=DATA):
    points={(q["device"],q["variant"],int(q["mesh"]),q["scenario"]):float(q["L"])
            for q in rows("points",dest)}
    truth={(q["device"],q["variant"]):q for q in rows("truth",dest)}
    trace={}
    for q in rows("trajectory",dest):
        trace.setdefault((q["device"],q["policy"],q["variant"]),[]).append(q)
    for (d,p,v),seq in trace.items():
        end=seq[-1]
        if end["reason"]!="risk":
            continue
        total=Fraction(float(end["null"]))
        seen=Fraction(0)
        capital=Fraction(1)
        n=len(EXTRA)-(0 if p=="cold" else 2)
        for i,q in enumerate(seq[1:]):
            index=GROUP[q["source"]]
            x=Fraction(fsum(points[d,v,*POINTS[j]]/points[d,"inc",*POINTS[j]] for j in index))
            if x<=0 or total<=seen:
                raise ArithmeticError("Unexpected boundary")
            capital*=x*(n-i)/(total-seen)
            seen+=x
        if capital<=720 or abs(float(seen)-float(end["sum_seen"]))>1.e-10:
            raise ArithmeticError("Unverified product")
        z=truth[d,v]
        margin=float(z["score"])-float(end["leader"])+(.005 if p=="relaxed" else 0.)
        yield dict(device=d,policy=p,variant=v,sampled=len(seq)-1,total=n,threshold=float(total),
                   wealth=float(capital),ratio=float(capital/720),bits=capital.numerator.bit_length(),
                   feasible=z["feasible"],gap=margin,unsafe=int(int(z["feasible"]) and margin< -1.e-9))


if __name__=="__main__":
    write_table(DATA/"stop_stress.csv",list(stress()))
    write_table(DATA/"stop_witnesses.csv",list(witnesses()))
