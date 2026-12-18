"""Offline controls for generation, allocation and interpolation on the same menus."""
import numpy as np

from .collect_limit import read
from .grid_policy import losses, risk
from .limit_search import extend
from .limit_statistics import mag, rows
from .neighbor_fields import DATA
from .tangent_model import fit, predict, scale
from .tangent_policy import gram, transfer
from .tangent_statistics import pairs


def assess(estimate, actual, cost, goal, test):
    pred = losses(extend(estimate), goal)
    r = risk(pred, "robust")
    j = 1+int(np.argmin(r[1:]))
    rel = estimate-actual
    return dict(j=j, pairs=np.mean([pairs(a[test], b[test]) for a, b in zip(pred, cost, strict=True)]),
                MAE=abs(pred[:3, test]-cost[:3, test]).mean(), field=mag(rel[:, test]).mean(),
                regret_MAE=abs(r-risk(cost, "robust"))[test].mean())


def controls(name, obj, z, h, ids, d, goal):
    pilots = [obj["index"][i] for i in obj["pilots"]]
    a = pilots.index(0)
    f, res = fit(ids[pilots], d[pilots], z[:, pilots], a, scale(d[pilots], a))
    projected = np.stack([predict(f, res, i, y)[0] for i, y in zip(ids, d, strict=True)], axis=1)
    test = [i for i in range(len(ids)) if i not in pilots]
    base = h[0, 0]+(z[:, [0]]-z[0, 0])
    drift, cheap = projected-projected[0], d-d[0]
    truth = losses(extend(h), goal)
    for model, y in (("shared", base+cheap), ("coarse_only", base+projected[0]),
                     ("mixed_only", base+cheap+drift), ("integral", base+projected),
                     ("exact_R6", base+(z-z[:, [0]]))):
        cost = losses(extend(y), goal)
        for g, m in enumerate((20, 25, 30, "proxy")):
            yield dict(arm=name, model=model, mesh=m, count=len(test),
                       MAE=abs(cost[g, test]-truth[g, test]).mean(),
                       field=mag(extend(y-h)[g, test]).mean(),
                       pairs=pairs(cost[g, test], truth[g, test]))


def replay(name, s, obj, z, h, ids, goal, r):
    ix, ip = obj["index"], obj["pilots"]
    z, h = z[:, ix], h[:, ix]
    test = [i for i in range(len(ix)) if i not in ip]
    k = gram(ids[ix], z[0], ip)
    truth = losses(extend(h), goal)
    m = len(ix)

    def score(allocation, mode, hat, known):
        ans = assess(h[0, 0]+(hat-z[0, 0]), h, truth, goal, test)
        j = ans.pop("j")
        assert j != 0
        u = ~known
        return dict(arm=name, stage=s, allocation=allocation, model=mode, proposal=ix[j],
                    local_hit=int(j == 1+risk(truth, "robust")[1:].argmin()),
                    pair_cost=min(r[0], r[ix[j]])-r[ix].min(), unseen=int(u.sum()),
                    unseen_sq=float(np.sum((hat[u]-z[u])**2)),
                    M25=int(known[1].sum()), M30=int(known[2].sum()), **ans)

    for policy, rec in obj["decisions"].items():
        known = np.zeros((3, m), bool)
        known[0] = True
        known[:, ip] = True
        for step in rec["pre"]["trace"][:-1]:
            g, i = step["query"]
            assert not known[g, i]
            known[g, i] = True
        assert known.sum() == 19
        for model in ("flat", "secant"):
            masked = z.copy()
            masked[~known] = np.nan
            for g in (1, 2):
                masked[g] = transfer(k, masked[[0, g]], known[g], model == "flat")[0]
            row = score(policy, model, masked, known)
            if model == ("flat" if policy == "flat" else "secant"):
                assert row["proposal"] == ix[rec["proposal"]]
            yield row
    yield score("all", "all", z, np.ones((3, m), bool))


def main():
    records = read(DATA/"tangent_results.json")["cases"]
    gen, selection = [], []
    with (np.load(DATA/"tangent_ports.npz") as ports, np.load(DATA/"tangent_mac.npz") as mac,
          np.load(DATA/"tangent_layouts.npz") as layouts):
        for name, rec in records.items():
            z, h = (np.stack([a[f"{name}_{m}"] for m in (20, 25, 30)]) for a in (ports, mac))
            goal = np.array(rec["goal"])
            r = risk(losses(h, goal), "robust")
            ids = layouts[name]
            gen.extend(controls(name, rec["stages"]["plain"], z, h, ids, layouts[name+"_D"], goal))
            for s, obj in rec["stages"].items():
                selection.extend(replay(name, s, obj, z, h, ids, goal, r))
    rows("tangent_components.csv", gen)
    rows("tangent_allocation.csv", selection)
    print(len(gen), len(selection))


if __name__ == "__main__":
    main()
