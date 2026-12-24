"""Continuous fixed-depth lid-gap checks independent of the reserve calibration."""
import numpy as np
from .reserve_analysis import DATA, STARTS, VARIANTS, MESHES, ORDER, records, write_table, origin, read, old
from .balance_comp import Family
from .bridge_gap import certify


def run(dest=DATA, devices=ORDER):
    with (np.load(DATA/"floor_continuous.npz") as first, np.load(DATA/"coop_continuous.npz") as second,
          np.load(DATA/"bridge_continuous.npz") as third, np.load(dest/"reserve_continuous.npz") as new,
          np.load(dest/"reserve_observations.npz") as obs):
        keys = {q["code"]: q["key"] for q in records("continuous", dest)}
        for name in ("floor", "coop", "bridge"):
            keys.update({q["code"]: q["key"] for q in read(DATA/(name+"_continuous.csv"))})
        for d in devices:
            goal = obs[d+"__goal"]
            for m in MESHES:
                for wall in ("nominal", "plus5"):
                    def load(v):
                        name = origin(d, v) if v in STARTS else v
                        if name in old.STARTS:
                            name = old.origin(d, name)
                        code = f"{d}_{name}_{m}_{wall}"
                        lib = next(x for x in (new, third, second, first) if code in x)
                        return Family(lib[code]), keys[code]

                    baseline, ref = load("inc")
                    for v in VARIANTS[1:]:
                        x, key = load(v)
                        for row in certify(x, baseline, d, goal):
                            yield dict(device=d, variant=v, mesh=m, wall=wall, key=key, ref=ref, **row)


if __name__ == "__main__":
    write_table(DATA/"reserve_gap_pair.csv", list(run()))
