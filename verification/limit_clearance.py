"""Contour refinement on the union of final, locked limit-design winners.

Run from the repository root with python -B -m verification.limit_clearance WORK.
Optional --wait consumes completed decision files as they arrive. No candidate
generation, pressure/velocity solves or changes to the search cache are needed.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from time import sleep

if __name__ == "__main__":
    os.environ.update(MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MKL_DYNAMIC="FALSE")

import numpy as np

from .check_mfdco_clearance import DIRECTIONS, _minimum, _neighbors
from .limit_design import MODES
from .limit_search import ARMS, STAGES, catalog, label, menu
from .neighbor_fields import DATA, REV, archived_workflow, masks
from .study_lattice_mfdco import dump


POINTS = (320, 640, 1280)
OUTPUT = DATA/"limit_clearance.json"


def contour_check(micro, db):
    """Cache contours by catalog entry and resolution. Include background pairs."""
    neighbors = _neighbors((50, 50))
    bg = np.zeros(9)
    bg[:2] = micro.BG_PILLAR_W

    @lru_cache(maxsize=4096)
    def polygon(i, n):
        kind, p = (0, bg) if i == -1 else (int(db["shape_id"][i]), db["params"][i])
        xy = micro.shape_world_polygon(kind, p, 0., 0., n_pts=n)
        if not np.all(np.abs(xy) < .5):
            raise ValueError(f"contour outside cell for catalog row {i} at {n} points")
        proj = xy@DIRECTIONS
        return xy, proj.min(axis=0), proj.max(axis=0)

    def check(grid):
        out = {}
        for n in POINTS:
            result = _minimum(grid, neighbors, lambda i: polygon(i, n), micro)
            result["n_pts"] = n
            out[str(n)] = result
        return out

    return check


def stats(layouts, keys):
    """All extrema and changes here count each ordered geometry at most once."""
    selected = sorted(set(keys))
    if not selected:
        raise ValueError("no decisions")
    out = dict(selections=len(keys), layouts=len(selected), levels={})
    for n in POINTS:
        key = str(n)
        rows = [layouts[k][key] for k in selected]
        i = int(np.argmin([r["min_gap_um"] for r in rows]))
        out["levels"][key] = dict(min_key=selected[i], min_gap_um=rows[i]["min_gap_um"],
                                  pass_count=sum(r["pass_8um"] for r in rows))
    out["passing_all"] = sum(all(layouts[k][str(n)]["pass_8um"] for n in POINTS) for k in selected)
    out["min_thickness_um"] = min(layouts[k]["thickness_um"] for k in selected)
    for a, b in (("320", "640"), ("640", "1280"), ("320", "1280")):
        diffs = np.array([layouts[k][b]["min_gap_um"]-layouts[k][a]["min_gap_um"] for k in selected])
        changed = sum(layouts[k][a]["closest_cells"] != layouts[k][b]["closest_cells"] for k in selected)
        out[a+"_to_"+b] = dict(max_abs_um=float(abs(diffs).max()),
                               max_abs_key=selected[int(abs(diffs).argmax())],
                               min_change_um=float(diffs.min()), max_change_um=float(diffs.max()),
                               changed_closest_pair=changed)
    return out


def audit(work, wait=False):
    if not (work/REV).is_dir() or not (work/"catalog"/"geometry.npz").is_file():
        raise ValueError("expected an existing limit-search working directory with the V6 archive")
    micro, _, cap = archived_workflow(work)
    db, _ = catalog(work)
    check = contour_check(micro, db)
    tasks = {stage+"_"+label(dev, matched): (dev, matched, stage)
             for dev, matched in ARMS for stage in STAGES}
    done, layouts, selections = {}, {}, []
    while len(done) < len(tasks):
        for name, (dev, matched, stage) in tasks.items():
            path = work/(name+"_decisions.json")
            if name in done or not path.is_file():
                continue
            raw = path.read_bytes()
            decision = json.loads(raw)
            if decision["name"] != name or set(decision["methods"]) != set(MODES):
                raise ValueError(f"incomplete decision: {name}")
            meta, arrays, _ = menu(work, dev, matched, stage)
            shell = masks(cap, dev)[1]
            keys = [r["key"] for r in meta["rows"]]
            if meta["device"] != dev or meta["matched"] != matched:
                raise ValueError("menu group mismatch")
            for policy in MODES:
                record = decision["methods"][policy]
                lock = record["lock"]
                i = record["selected"]
                if (lock["keys"] != keys or lock["stage"] != stage or lock["mode"] != policy
                        or i not in (0, record["proposal"]) or not 0 <= i < len(keys)
                        or record["key"] != keys[i]):
                    raise ValueError(f"unexpected selection: {name} {policy}")
                key = keys[i]
                row = meta["rows"][i]
                if key not in layouts:
                    ids = arrays["idx"][i]
                    if np.any((ids < 0) | (ids >= len(db["params"]))):
                        raise ValueError("invalid catalog indices")
                    grid = np.full(shell.shape, -1, dtype=int)
                    grid[shell] = ids
                    levels = check(grid)
                    thickness = float(db["h_eff_um"][ids].min())
                    layouts[key] = dict(thickness_um=thickness, **levels)
                    print(name, i, key[:10], [levels[str(n)]["min_gap_um"] for n in POINTS],
                          flush=True)
                # Recheck the original record for *every* policy, including
                # identical geometries selected through different menus.
                if layouts[key]["320"] != row["clearance"]:
                    raise ValueError(f"original 320-point clearance mismatch: {name} {i}")
                np.testing.assert_allclose(layouts[key]["thickness_um"], row["thickness"],
                                           atol=1.e-10, rtol=0.)
                selections.append(dict(stage=stage, arm=label(dev, matched), method=policy,
                                       selected=i, key=key))
            done[name] = hashlib.sha256(raw).hexdigest()
        missing = sorted(set(tasks)-done.keys())
        if missing:
            if not wait:
                raise FileNotFoundError(f"missing decisions: {missing}")
            print(len(done), "menus checked,", len(layouts), "unique winners; waiting for", missing,
                  flush=True)
            sleep(15)
    for name, digest in done.items():
        if hashlib.sha256((work/(name+"_decisions.json")).read_bytes()).hexdigest() != digest:
            raise ValueError(f"decision changed during audit: {name}")
    selections.sort(key=lambda r: (r["arm"], r["stage"], r["method"]))
    overall = stats(layouts, [r["key"] for r in selections])
    by_stage = {s: stats(layouts, [r["key"] for r in selections if r["stage"] == s]) for s in STAGES}
    by_method = {k: stats(layouts, [r["key"] for r in selections if r["method"] == k]) for k in MODES}
    result = dict(revision=REV, levels=list(POINTS), pitch_um=float(micro.PITCH_UM),
                  threshold_um=8., menus=len(done), pairs_per_layout=len(_neighbors((50, 50))[0]),
                  overall=overall, by_stage=by_stage, by_method=by_method, selections=selections,
                  layouts=dict(sorted(layouts.items())))
    dump(OUTPUT, result)
    print(json.dumps(overall, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--wait", action="store_true", help="wait for remaining locked decisions")
    args = parser.parse_args()
    audit(args.work.resolve(), args.wait)
