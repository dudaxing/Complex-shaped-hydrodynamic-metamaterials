"""Replay the residual-only stopping criterion against independent MAC fields."""
import argparse
from pathlib import Path

import numpy as np

from .collect_limit import read
from .grid_policy import losses, risk
from .limit_guard import guard
from .limit_policy import pair_interval
from .limit_search import extend
from .limit_statistics import mag, rows
from .limit_wall import MESH
from .neighbor_fields import DATA
from .study_lattice_mfdco import dump


def collect(work, report):
    arrays, data = {}, {}
    for name, rec in report["cases"].items():
        for s, source in rec["stages"].items():
            root = s+"_"+name
            obj = data[root] = read(work/(root+"_guard.json"))
            assert obj["proposal"] == source["methods"]["screen"]["proposal"]
            with np.load(work/(root+"_guard.npz")) as z:
                for tag in obj["logs"]:
                    arrays[root+"_"+tag] = z[tag]
    np.savez_compressed(DATA/"limit_guard.npz", **arrays)
    dump(DATA/"limit_guard.json", data)


def verify(report, data, mac, stored):
    checks, results = {}, []
    for name, rec in report["cases"].items():
        goal = np.array(rec["goal"])
        h = np.stack([mac[f"{name}_{m}"] for m in MESH])
        y = extend(h)
        all_losses = losses(y, goal)
        r = risk(all_losses[:3], "robust")
        for s, source in rec["stages"].items():
            root = s+"_"+name
            obj = data[root]
            ix = source["index"]
            j = obj["proposal"]
            assert j == source["methods"]["screen"]["proposal"]
            pair = [0, ix[j]]
            spread = np.diff(all_losses[:, pair], axis=1)[:, 0]
            margin = float(spread.min()+spread.max())
            fields = h[:, pair].copy()
            errors = np.zeros((3, 2))
            called, timing, coverage = set(), {}, []

            def request(g, steps):
                m = MESH[g]
                for a, i in enumerate((0, j)):
                    tag = f"{steps}_{m}_{i}"
                    item = obj["logs"][tag]
                    called.add(tag)
                    case, bg = item["info"]
                    assert case["key"] == rec["keys"][ix[i]]
                    for diag in (case, bg):
                        assert diag["steps"] == steps and diag["mesh"] == m
                        timing[steps, m, diag["key"]] = diag["sec"]
                    z = fields[g, a] = stored[root+"_"+tag]
                    d = z-h[g, ix[i]]
                    eps = np.array(item["bounds"])
                    errors[g, a] = np.linalg.norm(eps)
                    err = [np.linalg.norm(t, 2) for t in (d[:-2], d[-2:])]
                    checks[steps, m, case["key"]] = dict(arm=name, i=ix[i], steps=steps, mesh=m,
                        W_bound=eps[0], C_bound=eps[1], W_error=err[0], C_error=err[1],
                        field=mag(d), radius=np.linalg.norm(eps), covered=int(np.all(err <= eps)),
                        clipped=case["altered_cells"], sealed=case["sealed_pressure_points"])
                if len(called) >= 4:
                    state = pair_interval(fields, errors, goal)
                    lo, hi = state["limits"]
                    coverage.append(lo <= margin <= hi)
                return fields[g], errors[g]

            winner, hist = guard(h[0, 0], h[0, ix[j]], goal, request)
            assert called == set(obj["logs"])
            assert len(hist) == len(obj["history"])
            for a, b in zip(hist, obj["history"], strict=True):
                assert a["levels"] == b["levels"] and a["resolved"] == b["resolved"]
                for tag in ("limits", "upper", "values", "widths"):
                    np.testing.assert_allclose(a[tag], b[tag], atol=1.e-11)
            k = pair[winner]
            assert k == ix[obj["selected"]] and obj["key"] == rec["keys"][k]
            ref = next(row for row in rec["metrics"]["35"] if row["i"] == k)
            final = hist[-1]
            lo, hi = final["limits"]
            results.append(dict(arm=name, stage=s, selected=k, proposal=ix[j], margin=margin,
                                first_width=np.ptp(hist[0]["limits"]), width=hi-lo, lo=lo, hi=hi,
                                resolved=int(final["resolved"]), correct=int(winner == int(margin <= 0)),
                                all_intervals_cover=int(all(coverage)), updates=len(hist)-1,
                                level25=final["levels"][0], level30=final["levels"][1],
                                lift_calls=len(timing), lift_sec=sum(timing.values()),
                                R=r[k], excess=r[k]-r.min(), mean=all_losses[:3, k].mean(),
                                worst=all_losses[:3, k].max(), L35=ref["L"]))
    return list(checks.values()), results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path)
    a = p.parse_args()
    report = read(DATA/"limit_results.json")
    if a.work:
        collect(a.work.resolve(), report)
    data = read(DATA/"limit_guard.json")
    with np.load(DATA/"limit_mac.npz") as mac, np.load(DATA/"limit_guard.npz") as est:
        checks, results = verify(report, data, mac, est)
    rows("limit_guard_bounds.csv", checks)
    rows("limit_guard_decisions.csv", results)
    print("pairs", len(results), "separated", sum(r["resolved"] for r in results))
