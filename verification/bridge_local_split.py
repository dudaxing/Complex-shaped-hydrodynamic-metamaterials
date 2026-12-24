"""Partition the pair's tangent error before applying scalar norms."""
import numpy as np
from .bridge_local import DATA, TRAIN, EXPECTED, D, GOAL, observed, write_table


def split(data):
    for arm, start in EXPECTED:
        h, a, b, p, tangent = data[f"{arm}_{start}"]
        single = a+b-h
        for i, (m, s) in enumerate(TRAIN):
            g = data[f"{arm}_{start}_M{m}_{s}"]
            z = single[i].copy()
            # Recover the cross term lost by adding two separate Gram increments.
            xy = (g[0]+g[1])[2:4, 4:6]
            z[:3] += (xy+xy.T)[np.triu_indices(2)]
            stages = np.stack([tangent[i], single[i], z, p[i]])
            x, y, w = stages[:, :3].T
            mineig = .5*(x+w-np.hypot(x-w, 2*y))
            if not np.all(mineig > 0.):
                raise ValueError("Indefinite intermediate Gram")
            r = dict(arm=arm, start=start, mesh=m, scenario=s, min_eig=mineig.min())
            for name, scores in zip(("L", "E"), observed(D, stages, GOAL)[:2], strict=True):
                r.update({name+"_"+k: value for k, value in
                          zip(("single", "outer", "field"), np.diff(scores), strict=True)})
                r[name+"_gap"] = scores[-1]-scores[0]
            yield r


def export():
    with np.load(DATA/"bridge_local_gram.npz") as data:
        write_table(DATA/"bridge_local_split.csv", list(split(data)))


if __name__ == "__main__":
    export()
