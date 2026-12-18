"""Export a frozen design and optionally compare a fresh robust run with it."""
import argparse
from pathlib import Path

import numpy as np

from .collect_grid import read
from .grid_panel import NAMES, STEM, geometries, panel
from .neighbor_fields import DATA, geometry_id
from .study_lattice_mfdco import dump


def verify(name, method, output=None, live=None):
    rec = read(DATA/"grid_results.json")["cases"][name]["modes"]["world"]
    decision = rec["methods"][method]
    i = decision["selected"]
    sid, params = panel(name)[i]
    idx = geometries()[name][i]
    if geometry_id(sid, params) != decision["key"]:
        raise ValueError("geometry mismatch")
    if output:
        np.savez_compressed(output, sid=sid, params=params, idx=idx)
    print(name, method, "proposal", decision["proposal"], "selected", i, decision["key"])
    if not live:
        return
    if method != "robust":
        raise ValueError("live comparison is for the robust policy")
    base = name+"_robust_world"
    actual = read(live/(base+"_choice.json"))
    fresh = actual["methods"][method]
    menu = read(live/(name+"_menu.json"))
    src = read(DATA/(STEM+"_results.json"))["cases"][name]["search"]
    keys = [r["key"] for r in menu["rows"]]
    if not keys == actual["lock"]["keys"] == rec["lock"]["keys"]:
        raise ValueError("live menu differs")
    runs = []
    for a, b in zip(menu["runs"], src["runs"], strict=True):
        for key in ("stage", "seed", "start"):
            if a[key] != b[key]:
                raise ValueError("changed search initial conditions")
        if len(a["trace"]) != len(b["trace"]):
            raise ValueError("search budgets differ")
        runs.append(dict(stage=a["stage"], seed=a["seed"], calls=len(a["trace"])))
    with np.load(live/(base+"_layout.npz")) as f:
        for k, v in (("sid", sid), ("params", params), ("idx", idx)):
            np.testing.assert_array_equal(f[k], v)
    for k in ("proposal", "selected", "key", "queries"):
        if decision[k] != fresh[k]:
            raise ValueError(f"changed {k}")
    for k in ("scores", "predicted", "updated"):
        np.testing.assert_allclose(fresh[k], decision[k], atol=1.e-10, rtol=1.e-7)
    error = abs(np.array(actual["lock"]["loss"])-rec["lock"]["loss"]).max()
    if error > 1.e-8:
        raise ValueError("changed predictions")
    report = dict(arm=name, starts=runs, keys=keys, decision=fresh, max_loss_change=float(error),
                  same_prediction_digest=actual["lock"]["digest"] == rec["lock"]["digest"],
                  same_trial_digest=fresh["trial_digest"] == decision["trial_digest"])
    dump(live/(name+"_replay.json"), report)
    print("verified independent search", name, "max loss change", error)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=NAMES)
    p.add_argument("--method", choices=("legacy", "robust"), default="robust")
    p.add_argument("--output", type=Path, help="write sid, params and idx as a compressed NPZ")
    p.add_argument("--live", type=Path, help="compare a fresh grid_design run and save an audit in its folder")
    a = p.parse_args()
    verify(a.arm, a.method, a.output, a.live)
