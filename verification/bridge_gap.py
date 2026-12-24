"""Uniform allowance checks on continuous lid-gap branches, ancillary to finite selection."""
import numpy as np
from .bridge_analysis import DATA, STARTS, VARIANTS, MESHES, ORDER, records, write_table, origin, read, EPS, scale
from .balance_comp import Family
from .coop_gap import bounds

SAFETY = 1.e-9


def certify(candidate, reference, d, goal):
    """Return a sampled violation or a full cover. Do not treat a limit as a pass."""
    def pair(t, radius):
        x, a = bounds(candidate, d, goal, t, radius)
        y, b = bounds(reference, d, goal, t, radius)
        if d.endswith("rot"):
            for u, v in ((x, a), (y, b)):
                u[:, 1] = 2*np.sin(np.deg2rad(u[:, 1])/2)
                v[:, 1] = np.deg2rad(v[:, 1])
        diff = scale("nominal")*(x-y)-EPS
        return diff, diff+scale("nominal")*(a+b)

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
        yield dict(metric=metric, passed=int(ok), sample_max=best[j]+EPS, gap_um=160.*np.cbrt(where[j]),
                   cover_upper=high[j]+EPS if ok else "", calls=calls)


def run(dest=DATA, devices=ORDER):
    with (np.load(DATA/"floor_continuous.npz") as first, np.load(DATA/"coop_continuous.npz") as second,
          np.load(dest/"bridge_continuous.npz") as new, np.load(dest/"bridge_observations.npz") as obs):
        keys = {q["code"]: q["key"] for q in records("continuous", dest)}
        for name in ("floor", "coop"):
            keys.update({q["code"]: q["key"] for q in read(DATA/(name+"_continuous.csv"))})
        for d in devices:
            goal = obs[d+"__goal"]
            for m in MESHES:
                for wall in ("nominal", "plus5"):
                    def load(v):
                        name = origin(d, v) if v in STARTS else v
                        code = f"{d}_{name}_{m}_{wall}"
                        lib = (first if code in first else second) if v in STARTS else new
                        return Family(lib[code]), keys[code]
                    baseline, ref = load("inc")
                    for v in VARIANTS[1:]:
                        x, key = load(v)
                        for row in certify(x, baseline, d, goal):
                            yield dict(device=d, variant=v, mesh=m, wall=wall, key=key, ref=ref, **row)


if __name__ == "__main__":
    write_table(DATA/"bridge_gap_pair.csv", list(run()))
