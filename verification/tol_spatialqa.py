"""Measure the dense source geometry of the 16 spatial tolerance patterns."""
import argparse
import csv
from pathlib import Path
import tempfile

import numpy as np

from .neighbor_fields import geometry_id
from .study_lattice_mfdco import DATA, archived_workflow
from .tol_clearance import PITCH, _measure_all
from .tol_extra import SPATIAL, pattern
from .tol_flow import GEOMETRY, SAMPLES, layout_ids
from .tol_layouts import load_layouts


REPORT = DATA / "tol_spatialqa.csv"
STATES = ("minus2", "nominal", "plus2")


class _SpatialWall:
    """Append the bias index only to the catalogue keys, never to physical parameters."""
    def __init__(self, micro):
        from .tol_geometry import ProcessWall
        self.walls = [ProcessWall(micro, *GEOMETRY[s], pitch_um=PITCH, samples=SAMPLES) for s in STATES]

    def shape_local_polygon(self, kind, p):
        return self.walls[int(p[-1])].shape_local_polygon(kind, p[:-1])


def _measure(micro, keys, grids):
    # Use one rotated catalogue and one polygon-distance cache across all
    # layouts. The keys of unlike neighbours must retain both offset indices.
    tagged = [(kind, raw + np.float64(i).tobytes()) for i in range(len(STATES))
              for kind, raw in keys]
    return _measure_all(_SpatialWall(micro), tagged, grids)


def _grids(layouts, ids, total):
    for name in SPATIAL:
        sign, mode = name.split("_")
        for case, (sid, _) in layouts.items():
            bias = (1 if sign == "plus2" else -1)*pattern(mode, case[0])
            if bias.shape != sid.shape or not np.isin(bias, [-1, 0, 1]).all():
                raise ValueError(f"Unexpected offset field for {case} {name}")
            yield (name, *case), ids[case].reshape(sid.shape) + (bias+1)*total


def evaluate():
    layouts = load_layouts()
    keys, ids = layout_ids(layouts)
    grids = dict(_grids(layouts, ids, len(keys)))
    digests = {k: geometry_id(*layout) for k, layout in layouts.items()}
    with tempfile.TemporaryDirectory() as td:
        micro = archived_workflow(Path(td))[0]
        measures = _measure(micro, keys, grids)
    return [dict(device=device, variant=variant, geometry=name, bias_um="",
                 radius_um=0., shrink=0., layout_sha256=digests[device, variant], **data)
            for (name, device, variant), data in measures.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    rows = evaluate()
    with args.output.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} spatial clearance records to {args.output}")


if __name__ == "__main__":
    main()
