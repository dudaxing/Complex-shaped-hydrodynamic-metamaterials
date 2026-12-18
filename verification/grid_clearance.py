"""Audit sampled pillar gaps on the union of legacy and robust winners."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .check_mfdco_clearance import DIRECTIONS, _minimum, _neighbors
from .grid_panel import NAMES, STEM, geometries, keys
from .neighbor_fields import DATA, archived_workflow
from .study_lattice_mfdco import dump


def audit(work):
    micro, _, _ = archived_workflow(work)
    db = geometries()
    ref = json.loads((DATA/(STEM+"_results.json")).read_text())["cases"]
    neighbors = _neighbors((50, 50))
    bg = np.zeros(9)
    bg[:2] = micro.BG_PILLAR_W

    @lru_cache(maxsize=4096)
    def polygon(i, n):
        shape, params = (0, bg) if i == -1 else (int(db["shape_id"][i]), db["params"][i])
        points = micro.shape_world_polygon(shape, params, 0., 0., n_pts=n)
        if not np.all(np.abs(points) < .5):
            raise ValueError("contour outside cell")
        proj = points @ DIRECTIONS
        return points, proj.min(axis=0), proj.max(axis=0)

    cases = {}
    for name in NAMES:
        selected = json.loads((work/(name+"_aligned_grid_choices.json")).read_text())["methods"]
        layout_keys = keys(name)
        for method in ("legacy", "robust"):
            entry = selected[method]
            i = entry["selected"]
            row = ref[name]["search"]["rows"][i]
            if not layout_keys[i] == row["key"] == entry["key"]:
                raise ValueError("inconsistent layout")
            key = f"{name}_{i}"
            if key in cases:
                continue
            shell = db[name+"_shell"]
            grid = np.full(shell.shape, -1, dtype=int)
            grid[shell] = np.searchsorted(db["ids"], db[name][i])
            np.testing.assert_array_equal(db["ids"][grid[shell]], db[name][i])
            rec = cases[key] = dict(key=entry["key"])
            for n in (320, 640, 1280):
                gap = _minimum(grid, neighbors, lambda j: polygon(j, n), micro)
                gap["n_pts"] = n
                if n == 320 and gap != row["clearance"]:
                    raise ValueError("inconsistent original clearance")
                rec[str(n)] = gap
            print(key, rec["1280"]["min_gap_um"], flush=True)
    dump(DATA/"grid_clearance.json", cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path, help="cross-grid predictions and locked decisions")
    audit(p.parse_args().work.resolve())
