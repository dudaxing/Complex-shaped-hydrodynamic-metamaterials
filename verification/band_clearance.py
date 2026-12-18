"""Recheck selected designs with refined pillar contours, without reselection."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .band_statistics import RULES, STEMS
from .check_mfdco_clearance import DIRECTIONS, _minimum, _neighbors
from .collect_band import read
from .neighbor_fields import DATA, archived_workflow, geometry_id
from .neighbor_search import rebuild
from .port_search import ARMS, catalog, label
from .study_lattice_mfdco import dump


def selected(work, rule, name):
    if work is None:
        c = read(STEMS[rule]+"_results")["cases"][name]
        i = c["validation"]["selected"]
        if rule == "center":
            i = i["port6"]
        with np.load(DATA/(STEMS[rule]+"_layouts.npz")) as a:
            return a[name][i], c["search"]["rows"][i]
    rec = json.loads((work/(name+"_band_choice.json")).read_text())
    src = json.loads((work/(name+"_menu.json")).read_text())
    i = rec["selected"]
    assert src["rows"][i]["key"] == rec["key"]
    with np.load(work/(name+"_menu.npz")) as a:
        return a["idx"][i], src["rows"][i]


def audit(work, band=None, conserve=None):
    micro, _, cap = archived_workflow(work)
    db, _ = catalog(work)
    pairs = _neighbors((50, 50))
    bg = np.zeros(9)
    bg[:2] = micro.BG_PILLAR_W
    X, Y = cap.unit_centroids_mm()
    cases = {}

    @lru_cache(maxsize=1500)
    def poly(i, n):
        p, sid = (bg, 0) if i == -1 else (db["params"][i], int(db["shape_id"][i]))
        a = micro.shape_world_polygon(sid, p, 0., 0., n_pts=n)
        if not np.all(np.abs(a) < .5):
            raise ValueError("contour outside its cell")
        z = a @ DIRECTIONS
        return a, z.min(axis=0), z.max(axis=0)

    for rule, src in zip(RULES, (None, band, conserve), strict=True):
        groups = {}
        for dev, matched in ARMS:
            name = label(dev, matched)
            idx, row = selected(src, rule, name)
            shell = cap.device_region_masks(X, Y, dev)[1]
            assert geometry_id(*rebuild(db, shell, idx)) == row["key"]
            grid = np.full(shell.shape, -1, dtype=int)
            grid[shell] = idx
            entry = dict(key=row["key"])
            for n in (320, 640, 1280):
                check = _minimum(grid, pairs, lambda i: poly(i, n), micro)
                check["n_pts"] = n
                entry[str(n)] = check
                if n == 320:
                    assert check == row["clearance"]
            groups[name] = entry
            print(rule, name, *(round(entry[k]["min_gap_um"], 6) for k in ("320", "640", "1280")),
                  flush=True)
        cases[rule] = groups
    dump(DATA/"band_clearance.json", cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path, help="prepared work directory with V6 catalog")
    p.add_argument("--band", type=Path, help="use frozen first-layer menus instead of archive")
    p.add_argument("--conserve", type=Path, help="use frozen conservative menus instead of archive")
    a = p.parse_args()
    audit(a.work.resolve(), a.band, a.conserve)
