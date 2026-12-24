"""Scale the historical allowance on frozen pools, without feeding back the critical measurements."""
import numpy as np
from .reserve_analysis import (DATA, ORDER, ARMS, VARIANTS, STARTS, SLOTS, TOL, EPS, calibration,
                               records, write_table, DIMS, allowance)

MULTIPLIERS = (0., .25, .5, .75, 1., 1.25, 1.5, 2.)


def admissible_scale(limits, hard, eps=EPS):
    """Return the maximum nonnegative multiplier or None if even zero fails."""
    if any(e < 0. or not np.all(np.isfinite((p, u, e))) for p, u, e in limits):
        raise ValueError("Invalid prediction radius")
    if not hard or any(max(p, u) > eps+10*TOL for p, u, _ in limits):
        return None
    return min((max(0., eps-u)/e for _, u, e in limits if e > 0.), default=np.inf)


def budgets(dest=DATA):
    points = records("checked", dest)
    costs = records("profiles", dest)
    profiles, curves, alternatives = [], [], []
    new = {(q["device"], q["arm"]+"_"+q["slot"]): q for q in records("search", dest) if q["slot"]}
    for d in ORDER:
        by_key = {r["variant"]: r for r in costs if r["stage"] == "panel" and r["device"] == d
                  and r["arm"] == "union"}
        model = calibration(d)[0]
        for v in VARIANTS:
            r = by_key[v]
            group = [q for q in points if q["device"] == d and q["variant"] == v]
            direct = [q for q in group if q["method"] != "prediction"]
            remain = [q for q in group if q["method"] == "prediction"]
            if (len(direct), len(remain)) != (40, 74):
                raise ValueError("Incorrect validation split")
            ref = [q for q in points if q["device"] == d and q["variant"] == "inc"]
            limits = []
            for j, k in enumerate(("DL", "DF")):
                peak, unknown = [max(float(q[k]) for q in p) for p in (direct, remain)]
                error = model[j] if v != "inc" else 0.
                limits.append((peak, unknown, error))
                if abs(float(r["upper_"+k[-1]])-max(peak, unknown+error)) > 1.e-10:
                    raise ArithmeticError("Envelope mismatch")
            # A separate sufficient absolute budget for the two peak caps:
            # anchor the comparator with its directly supported maximum.
            caps = []
            for k in ("L", "F"):
                lower_ref = max(float(q[k]) for q in ref if q["method"] != "prediction")
                x = max(float(q[k]) for q in remain)
                caps.append((lower_ref-x, int(max(float(q[k]) for q in direct) <= lower_ref+1.e-10)))
            hard = float(r["hard"]) <= 1+TOL
            feasible = hard and max(t[0] for t in limits) <= EPS+10*TOL
            limit = admissible_scale(limits, hard)
            max_scale = limit if limit is not None and v != "inc" else ""
            profiles.append(dict(device=d, variant=v, key=r["key"], hard_ok=int(hard),
                supported_ok=int(feasible), scale_max=max_scale, raw=int(r["feasible"]), guarded=int(r["guarded"]),
                known_DL=limits[0][0], known_DF=limits[1][0], unknown_DL=limits[0][1], unknown_DF=limits[1][1],
                cap_L=caps[0][0], cap_F=caps[1][0], supported_L=caps[0][1], supported_F=caps[1][1],
                predicted_W=int(float(r["W"]) > max(float(q["L"]) for q in direct)+1.e-10),
                predicted_K=int(float(r["maxF"]) > max(float(q["F"]) for q in direct)+1.e-10)))
            r["limit"] = max_scale
        for a in (*ARMS, "union"):
            names = VARIANTS if a == "union" else (*STARTS, *(a+"_"+t for t in SLOTS))
            for lam in MULTIPLIERS:
                pool = [by_key[v] for v in names if v == "inc" or
                        (by_key[v]["limit"] != "" and by_key[v]["limit"] >= lam-1.e-10)]
                win = min(pool, key=lambda q: tuple(float(q[k]) for k in ("score", *DIMS)))
                curves.append(dict(device=d, arm=a, scale=lam, count=len(pool), variant=win["variant"],
                                   key=win["key"], **{k: win[k] for k in (*DIMS, "score")}))
            for rule in ("common", "strict", "adaptive"):
                for stage in ("pred", "train"):
                    l, f = allowance(d, rule, measured=stage == "train")
                    pool = []
                    for v in names:
                        if v in STARTS:
                            continue
                        p = new[d, v]
                        if stage == "train":
                            p, = [q for q in costs if q["device"] == d and q["arm"] == "union"
                                  and q["variant"] == v and q["stage"] == "train"]
                        pool.append((v, float(p["hard"]) <= 1+TOL and
                                     float(p["DL"]) <= l+10*TOL and float(p["DF"]) <= f+10*TOL,
                                     bool(int(by_key[v]["guarded"]))))
                    alternatives.append(dict(device=d, arm=a, mode=rule, stage=stage, n=len(pool),
                        tp=sum(x and y for _, x, y in pool), fp=sum(x and not y for _, x, y in pool),
                        tn=sum(not x and not y for _, x, y in pool), fn=sum(not x and y for _, x, y in pool)))
    return {"radius": profiles, "scaling": curves, "classification": alternatives}


if __name__ == "__main__":
    from .reserve_migration import validation, grid
    for name, rows in dict(budgets(), validation=list(validation()), grid=list(grid())).items():
        write_table(DATA/f"reserve_{name}.csv", rows)
