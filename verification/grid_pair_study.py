"""Apply the signed field decompositions to every pair of frozen C candidates."""
import csv
from itertools import combinations

import numpy as np

from .collect_grid import read
from .grid_panel import NAMES, STEM
from .grid_reversal import split, squared
from .neighbor_fields import DATA
from .study_lattice_mfdco import dump


def contrast(before, after, goal):
    c0, c1 = before[:, -2:]-goal, after[:, -2:]-goal
    e, _ = split(before[:, :-2], after[:, :-2])
    j, _ = split(c0, c1)
    shift = float(.5*np.trace((c1-c0).mean(axis=0)))
    scalar = c0+shift*np.eye(2)
    record = {k: float(e[k]+j[k]) for k in ("initial", "final", "common_only", "mismatch_only")}
    record.update(outer_change=float(e["change"]), core_change=float(j["change"]),
                  shift=shift, shift_only=float(e["initial"]+squared(scalar[1])-squared(scalar[0])),
                  common=float(e["adaptive"][0]+j["adaptive"][0]),
                  differential=float(e["adaptive"][1]+j["adaptive"][1]),
                  fixed_axes=float(record["final"]-e["frozen"][2]-j["frozen"][2]))
    change = record["final"]-record["initial"]
    np.testing.assert_allclose([record["common"]+record["differential"],
                                record["outer_change"]+record["core_change"]], change, atol=2.e-14)
    record["flip"] = int(record["initial"]*record["final"] < 0)
    return record


def counts(rows):
    flip = [r for r in rows if r["flip"]]
    return dict(pairs=len(rows), flipped=len(flip),
                core_larger=sum(abs(r["core_change"]) > abs(r["outer_change"]) for r in flip),
                **{k: sum(r[k]*r["initial"] < 0 for r in flip)
                   for k in ("shift_only", "common_only", "mismatch_only", "fixed_axes")})


def study():
    cases = read(DATA/"grid_results.json")["cases"]
    rows, selected, summary = [], {}, {}
    with (np.load(DATA/(STEM+"_audit.npz")) as old, np.load(DATA/"grid_responses.npz") as new,
          np.load(DATA/(STEM+"_fields.npz")) as base):
        for name in NAMES:
            goal = base[name+"_goal"]
            methods = cases[name]["modes"]["world"]["methods"]
            a, b = (methods[k]["selected"] for k in ("legacy", "robust"))
            h0 = old[name+"_H"]
            for m in (25, 30):
                h = new[f"{name}_H{m}"]
                for i, j in combinations(range(7), 2):
                    rows.append(dict(arm=name, mesh=m, i=i, j=j,
                                     **contrast(h0[[i, j]], h[[i, j]], goal)))
                if a != b:
                    selected.setdefault(name, {})[m] = dict(legacy=a, robust=b,
                                                             **contrast(h0[[a, b]], h[[a, b]], goal))
    for m in (25, 30):
        part = [r for r in rows if r["mesh"] == m]
        summary[m] = {"all": counts(part), "cloak": counts([r for r in part if r["arm"].startswith("comp_cloak")])}
    return rows, dict(summary=summary, selected=selected)


if __name__ == "__main__":
    data, info = study()
    with (DATA/"grid_pairs.csv").open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        out.writeheader()
        out.writerows(data)
    dump(DATA/"grid_pairs.json", info)
    print(info["summary"])
