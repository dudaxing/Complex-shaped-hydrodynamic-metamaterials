"""Pointwise gap comparison on fixed-depth MAC fields, independent of discrete selection."""
import csv
import numpy as np
from .coop_analysis import DATA, STARTS, SOURCES, MESHES, ORDER, records, write_table
from .balance_comp import Family, ALPHA, EYE, Q
from .balance_model import function

SAFETY = 1.e-11


def singular(x):
    return np.linalg.svd(x, compute_uv=False)


def norm(x):
    return singular(x)[..., 0]


def bounds(family, d, goal, t, r):
    """Center observation and absolute variation on each t +/- r interval."""
    if not (np.all(0 <= t-r) and np.all(t+r <= 1.) and r >= 0):
        raise ValueError("Outside fixed-lid range")
    local = []
    for H, a, z in family.h:
        s = ALPHA*t[:, None, None]
        M = np.linalg.inv(EYE-s*H)
        P, D = (1.-s)*M, ALPHA*(H-EYE)@M@M
        e = r*r*ALPHA**2*norm(H-EYE)*norm(H)/(1.-ALPHA*norm(H))**3
        local.append((EYE/Q+a@P, family.base+z@P, a@D, z@D, norm(a)*e, norm(z)*e))
    (A, U, Ap, Up, ea, eu), (B, V, Bp, Vp, eb, ev) = local
    C = A@np.linalg.inv(B)
    sv = singular(C)
    E = norm((U-V)@np.linalg.inv(np.linalg.qr(V, mode="r")))
    angle = np.degrees(np.arctan2(C[:, 1, 0]-C[:, 0, 1], C[:, 0, 0]+C[:, 1, 1]))
    if np.any(np.linalg.det(C) <= 0.):
        raise ArithmeticError("Nonpositive gain")
    g = np.sqrt(np.linalg.det(C))
    obs = np.column_stack([np.hypot(E, norm(C-goal)), function(d, E, angle, g)])
    db, dv = norm(Bp)*r+eb, norm(Vp)*r+ev
    sb, se = singular(B)[:, -1]-db, singular(V)[:, -1]-dv
    if min(sb.min(), se.min()) <= 0.:
        raise ArithmeticError("Unresolved normalization")
    dc = (norm(Ap-C@Bp)*r+ea+sv[:, 0]*eb)/sb
    de = (norm(Up-Vp)*r+eu+ev+E*dv)/se
    if np.any(dc >= sv[:, -1]):
        raise ArithmeticError("Unresolved orientation")
    if d.endswith("conc"):
        df = np.maximum(np.sqrt((sv+dc[:, None]).prod(axis=1))-g, g-np.sqrt((sv-dc[:, None]).prod(axis=1)))
    elif d.endswith("rot"):
        df = np.degrees(np.arcsin(2*dc/sv.sum(axis=1)))
    else:
        df = de
    delta = np.column_stack([np.hypot(de, dc), np.maximum(0., df)])
    if not (np.isfinite(obs).all() and np.isfinite(delta).all()):
        raise ArithmeticError("Invalid observation")
    return obs, delta


def certify(candidate, reference, d, goal):
    """Return a sampled violation or a full cover. Do not treat a limit as a pass."""
    def pair(t, radius):
        x, a = bounds(candidate, d, goal, t, radius)
        y, b = bounds(reference, d, goal, t, radius)
        return x-y, x-y+a+b

    t = np.linspace(0., 1., 33)
    sample = pair(t, 0.)[0]
    best = sample.max(axis=0)
    where = t[sample.argmax(axis=0)]
    pending = np.tile(best <= SAFETY, (32, 1))
    t = (t[1:]+t[:-1])/2
    r = 1./64
    high, calls = np.full(2, -np.inf), 33
    while pending.any():
        if r < 2.**-34 or calls > 250000:
            raise ArithmeticError("Indeterminate margin")
        active = pending.any(axis=1)
        pending, t = pending[active], t[active]
        val, upper = pair(t, r)
        calls += len(t)
        where = np.where(val.max(axis=0) > best, t[val.argmax(axis=0)], where)
        best = np.maximum(best, val.max(axis=0))
        close = pending & (upper < -SAFETY)
        high = np.maximum(high, np.where(close, upper, -np.inf).max(axis=0))
        pending &= ~close & (best <= SAFETY)
        r /= 2.
        pending = np.vstack([pending, pending])
        t = np.r_[t-r, t+r]
    for j, metric in enumerate(("L", "F")):
        ok = best[j] <= SAFETY
        if ok and not (np.isfinite(high[j]) and best[j] <= high[j]+SAFETY and high[j] < -SAFETY):
            raise ArithmeticError("Unclosed comparison")
        yield dict(metric=metric, passed=int(ok), sample_max=best[j], gap_um=160.*np.cbrt(where[j]),
                   cover_upper=high[j] if ok else "", calls=calls)


def run(dest=DATA, devices=ORDER):
    with (np.load(DATA/"floor_continuous.npz") as old, np.load(dest/"coop_continuous.npz") as new,
          np.load(dest/"coop_observations.npz") as obs):
        keys = {q["code"]: q["key"] for q in records("continuous", dest)}
        with (DATA/"floor_continuous.csv").open(encoding="utf8") as file:
            keys.update({q["code"]: q["key"] for q in csv.DictReader(file)})
        for d in devices:
            goal = obs[d+"__goal"]
            for m in MESHES:
                for wall in ("nominal", "plus5"):
                    ref = f"{d}_full_{m}_{wall}"
                    baseline = Family(old[ref])
                    for v in (*STARTS[1:], *SOURCES):
                        code = f"{d}_{v}_{m}_{wall}"
                        x = Family((old if v in STARTS else new)[code])
                        for row in certify(x, baseline, d, goal):
                            yield dict(device=d, variant=v, mesh=m, wall=wall, key=keys[code], ref=keys[ref], **row)


if __name__ == "__main__":
    write_table(DATA/"coop_gap_pair.csv", list(run()))
