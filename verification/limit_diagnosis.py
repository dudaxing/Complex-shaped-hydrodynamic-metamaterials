"""Isolate wall sampling, pre-generation model error and the final two-row objective."""
import csv
import numpy as np

from .collect_limit import read
from .grid_policy import losses, risk
from .limit_policy import propose, update
from .limit_search import extend
from .limit_statistics import mag, rows
from .limit_wall import MESH
from .neighbor_fields import DATA


def changes(rec, name, h, old):
    out = []
    goal = np.array(rec["goal"])
    cur = losses(h[:, :7], goal)
    for g, m in enumerate(MESH):
        cases = [old[name, m, i] for i in range(7)]
        assert [row["key"] for row in cases] == rec["keys"][:7]
        a = np.array([float(v["L"]) for v in cases])
        b = cur[g]
        i, j = np.triu_indices(7, k=1)
        out.append(dict(arm=name, mesh=m, MAE=np.abs(a-b).mean(), maximum=np.abs(a-b).max(),
                        flips=np.sum((a[i]-a[j])*(b[i]-b[j]) < 0),
                        old_best=a.argmin(), new_best=b.argmin()))
    return out


def analyze(name, rec, h, z, layouts):
    rows_, paired = [], []
    goal = np.array(rec["goal"])
    truth = losses(extend(h), goal)
    r = risk(truth[:3], "robust")
    base = np.array(rec["stages"]["early"]["search"]["generation"]["benchmarks"])
    for stage, info in rec["stages"].items():
        ids = info["index"]
        d = layouts[stage+"_"+name+"_D"]
        # Use the same four-scenario diagnostic for both panels.
        estimate = h[0, 0]+(d-d[0])[None]+(z[:, 0]-z[0, 0])[:, None]
        actual = h[:, ids]
        first = (actual[0]-estimate[0])[None]
        delta = actual-actual[0]
        second = delta-delta[:, :1]
        third = delta[:, :1]-(z[:, 0]-z[0, 0])[:, None]
        np.testing.assert_allclose(actual-estimate, first+second+third, atol=1.e-11)
        a = losses(extend(estimate), goal)
        b = truth[:, ids]
        if stage == "early":
            np.testing.assert_allclose((a[:, 1:]-base[:, None]).max(axis=0),
                                       [t["loss"] for t in info["search"]["rows"][1:]], atol=1.e-11)
        for g, m in enumerate((*MESH, "proxy")):
            i, j = np.triu_indices(6, k=1)
            x, y = a[g, 1:], b[g, 1:]
            rows_.append(dict(arm=name, stage=stage, mesh=m, MAE=np.mean(abs(x-y)),
                              field=mag(extend(actual-estimate)[g, 1:]).mean(),
                              darcy=mag(first[0, 1:]).mean(),
                              layout=mag(extend(second)[g, 1:]).mean(),
                              anchor=mag(extend(third)[g, 0]),
                              pairs=np.mean((x[i]-x[j])*(y[i]-y[j]) > 0)))
        j, f, _ = propose(h[0, 0], goal, lambda g, i: z[g, ids[i]], "screen")
        screen, _, cost = update(h[0, 0], h[0, ids[j]], goal, f, j, "screen")
        e = info["methods"]["adaptive"]
        assert j == e["proposal"] and screen == info["methods"]["screen"]["selected"]
        for mode, t in (("point", cost), ("measured", b)):
            gap = t[:, j]-t[:, 0]
            row = ids[j] if gap.max()+gap.min() <= 0 else 0
            hold = next(q for q in rec["metrics"]["35"] if q["i"] == row)
            paired.append(dict(arm=name, stage=stage, method=mode, selected=row, proposal=ids[j],
                               R=r[row], mean=truth[:3, row].mean(), L35=hold["L"],
                               differs_screen=int(row != ids[screen]),
                               differs_adaptive=int(row != ids[e["selected"]])))
    return rows_, paired


def main():
    report = read(DATA/"limit_results.json")
    with (DATA/"grid_panel.csv").open("r", encoding="utf8") as f:
        old = {(a["arm"], int(a["mesh"]), int(a["candidate"])): a for a in csv.DictReader(f)}
    change, data, pair = [], [], []
    with (np.load(DATA/"limit_layouts.npz") as layouts, np.load(DATA/"limit_mac.npz") as mac,
          np.load(DATA/"limit_ports.npz") as ports):
        for name, rec in report["cases"].items():
            h = np.stack([mac[f"{name}_{m}"] for m in MESH])
            z = np.stack([ports[f"{name}_{m}"] for m in MESH])
            change.extend(changes(rec, name, h, old))
            a, b = analyze(name, rec, h, z, layouts)
            data.extend(a)
            pair.extend(b)
    rows("limit_wall_effect.csv", change)
    rows("limit_generation.csv", data)
    rows("limit_pair_ablation.csv", pair)


if __name__ == "__main__":
    main()
