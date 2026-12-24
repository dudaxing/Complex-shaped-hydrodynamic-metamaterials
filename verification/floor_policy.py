"""Offline decision ablations and gain requirements, without pooling candidates across arms."""
from itertools import product
import numpy as np
from .floor_model import ORDER, ARMS, SLOTS, MESHES, DIMS, TOL, constants, values, report, reduce
from .balance_model import STATES
from .floor_gain import TARGET, DEV, proof, max_gap, Rat

LEVELS = (0., .05, .10, .25, .50, .75, 1.)


def decisions(front, shots):
    """Keep the same 13 measured points. Cross a short-pillar gate with a score term."""
    for d, a in product(ORDER, ARMS):
        rows = [q for q in front if q["device"] == d and q["arm"] == a]
        both = {}
        for q in rows:
            t = q["tag"]
            vals = values(d, [shots[d, a, t, m, s] for m in MESHES for s in STATES])
            for model in ARMS:
                both[t, model] = report(d, model, reduce(d, model, *vals))
        for eligibility, weights in (("full", "full"), ("free", "full"), ("full", "free"),
                                     ("free", "free"), ("five", "five")):
            def rank(t):
                u = both[t, weights]
                return (-both[t, eligibility]["protected"], u["score"], *(u[k] for k in DIMS))
            ok = [r["tag"] for r in rows if both[r["tag"], eligibility]["feasible"]]
            winner = min(ok, key=rank)
            if eligibility == weights == "full":
                if not any(int(q["chosen"]) and q["tag"] == winner for q in rows):
                    raise ValueError("Acceptance changed")
            proposed = [t for t in ok if t in SLOTS]
            common = both[winner, "full"]
            yield dict(device=d, arm=a, gate=eligibility, weight=weights, tag=winner,
                       n=len(ok), new=len(proposed), new_best=min(proposed, key=rank, default=""),
                       n_excluded_full=sum(not both[t, "full"]["feasible"] for t in ok),
                       common_pass=common["feasible"], common_protected=common["protected"],
                       common_score=common["score"], **{k: common[k] for k in DIMS})


def ladder(dest, front, shots):
    """Refine the independent per-mesh gain limits. No change to the tested 160 um designs."""
    d = DEV
    _, n, base, caps, *_ = constants(d, "full")
    nominal = base[[0, 6]].max()
    joint = np.array([float(shots[d, "full", "joint", m, "short160"]["F"]) for m in MESHES])
    if not (caps > joint).all():
        raise ValueError("No positive historical gap")
    with np.load(dest/"floor_continuous.npz") as fields:
        for a in ARMS:
            rows = [q for q in front if q["device"] == d and q["arm"] == a]
            pool = [q for q in rows if int(q["functional"]) and float(q["N"]) <= n*(1+TOL)]
            safe = [q for q in pool if float(q["N"]) <= nominal*(1+TOL)
                    and float(q["W"]) <= base.max()*(1+TOL)]
            def progress(q):
                obs = np.array([float(shots[d, a, q["tag"], m, "short160"]["F"]) for m in MESHES])
                return float(min((caps-obs)/(caps-joint)))
            chosen, = [q for q in rows if int(q["chosen"])]
            models = {m: proof(fields[f"{d}_{a}_{m}_nominal"][:8, :2].reshape(4, 2, 2))[:2] for m in MESHES}
            for fraction in LEVELS:
                limits = caps-fraction*(caps-joint)
                out = dict(device=d, arm=a, fraction=fraction, key=chosen["key"], achieved=progress(chosen))
                for label, group in (("eligible", pool), ("guarded", safe)):
                    best = max(group, key=progress)
                    out[label+"_best"] = best["tag"]
                    out[label+"_max"] = progress(best)
                    out[label+"_count"] = sum(progress(q) >= fraction-TOL for q in group)
                for m, value in zip(MESHES, limits, strict=True):
                    # Upper absolute-error side is worst at zero gap, by strict monotonicity.
                    p, q = models[m]
                    if p[0] > Rat(float(TARGET+value))**2*q[0]:
                        raise ArithmeticError("Overshoot at zero gap")
                    band = max_gap(*models[m], TARGET-value)
                    if band is None:
                        raise ArithmeticError("Undershoot at zero gap")
                    out.update({f"limit{m}": value, f"lo{m}": band[0], f"hi{m}": band[1]})
                out["limit_lo"] = min(out["lo30"], out["lo40"])
                out["limit_hi"] = min(out["hi30"], out["hi40"])
                yield out
