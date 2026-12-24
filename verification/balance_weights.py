"""Exact rational parameter sweep conditional on the floating-point front table."""
from fractions import Fraction as F
from itertools import combinations
from .balance_model import PRIORITY, DATA, limits, write_table, read


def sweep(d, rows):
    # Decimal strings in the direct ledger define this conditional arithmetic.
    _, n, _, w, _ = limits(d)
    pool = [q for q in rows if int(q["feasible"])]
    if any(int(q["protected"]) for q in pool):
        pool = [q for q in pool if int(q["protected"])]
    if not pool:
        raise ValueError("Empty feasible set")
    lines, keys = {}, {}
    for q in pool:
        t = q["tag"]
        a, b, r = F(q["N"])/F(str(n)), F(q["W"])/F(str(w)), F(q["R"])
        offset = F(3, 25)*(a+b+r)
        lines[t] = [(max(a, b)+offset, F(0)), (1+offset, r-1)]
        keys[t] = F(q["N"]), F(q["W"]), r
    points = {F(0), F(1)}
    for (a, b), (c, e) in combinations([v for p in lines.values() for v in p], 2):
        if b != e:
            x = (c-a)/(b-e)
            if 0 < x < 1:
                points.add(x)

    def choice(x):
        return min(lines, key=lambda t: (max(a+b*x for a, b in lines[t]), *keys[t]))

    grid = sorted(points)
    base = choice(F(7, 20))
    if base != next(q["tag"] for q in rows if int(q["chosen"])):
        raise ArithmeticError("Decimal and machine recommendations differ at 0.35")
    for a, b in zip(grid[:-1], grid[1:], strict=True):
        yield dict(device=d, lo=str(a), hi=str(b), left=choice(a), middle=choice((a+b)/2),
                   right=choice(b), baseline=base)


def audit(front):
    intervals, summaries = [], []
    for d in PRIORITY:
        subset = [q for q in front if q["device"] == d]
        pieces = list(sweep(d, subset))
        intervals.extend(pieces)
        base = pieces[0]["baseline"]
        total = sum((F(q["hi"])-F(q["lo"]) for q in pieces if q["middle"] == base), F(0))
        summaries.append(dict(device=d, chosen=base, segments=len(pieces), at_zero=pieces[0]["left"],
                              at_one=pieces[-1]["right"], share=float(total),
                              winners=len({q["middle"] for q in pieces})))
    return intervals, summaries


if __name__ == "__main__":
    for name, rows in zip(("weight_intervals", "weight_summary"), audit(read(DATA/"balance_front.csv")),
                          strict=True):
        write_table(DATA/f"balance_{name}.csv", rows)
