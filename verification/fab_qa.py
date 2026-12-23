"""Recheck new layouts on 14 uniform geometries and 16 spatial offset maps.

Run python -B -m verification.fab_qa layouts.npz out.csv --workers 2
from the repository root. All geometric measurements are in micrometres.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
from reproduction.geometry import device_region_masks, unit_centroids_mm
from .neighbor_fields import DEVICES, geometry_id
from .study_lattice_mfdco import archived_workflow
from .tol_clearance import FLOOR, PITCH, _measure_all
from .tol_extra import SPATIAL
from .tol_flow import GEOMETRY, SAMPLES, layout_ids
from .tol_layouts import _validate
from .tol_spatialqa import _grids, _measure


STRICT_EPS_UM = 1.e-8
STATES = (*GEOMETRY, *SPATIAL)


def load_layouts(path, tags=None):
    """Check the physical arrays before computing their canonical SHA-256 keys."""
    selected = set(tags or ())
    layouts = {}
    with np.load(path, allow_pickle=False) as data:
        keys = {name[:-5] for name in data.files if name.endswith("__sid")}
        if (not keys or keys != {name[:-8] for name in data.files if name.endswith("__params")}
                or len(data.files) != len(set(data.files))):
            raise ValueError("Missing, unpaired or duplicate layout arrays")
        for key in sorted(keys):
            device, sep, tag = key.partition("__")
            if not sep or not tag or device not in DEVICES:
                raise ValueError(f"Invalid layout name {key}")
            if selected and tag not in selected:
                continue
            sid, params = data[key+"__sid"], data[key+"__params"]
            if (sid.dtype.kind not in "iu" or not np.isin(sid, np.arange(6)).all()
                    or params.dtype.kind != "f" or params.dtype.itemsize != 8):
                raise ValueError(f"Invalid pillar type or precision for {key}")
            pair = sid.astype(np.int32), params.astype(np.float64)
            shell = device_region_masks(*unit_centroids_mm(), device)[1]
            _validate(device, *pair, shell, geometry_id(*pair))
            layouts[device, tag] = pair
    if not layouts or selected.difference(tag for _, tag in layouts):
        raise ValueError("Requested tags absent from the archive")
    return layouts


def _row(name, case, digest, measurements):
    bias, radius, shrink = GEOMETRY.get(name, ("", 0., 0.))
    h, g = measurements["h_min_um"], measurements["g_min_um"]
    if not np.isfinite([h, g, measurements["wall_min_um"]]).all():
        raise ValueError(f"Nonfinite measurement for {case} {name}")
    return dict(device=case[0], variant=case[1], geometry=name, bias_um=bias,
                radius_um=radius, shrink=shrink, layout_sha256=digest, **measurements,
                strict_ok=int(min(h, g) >= FLOOR-STRICT_EPS_UM))


def _scan(micro, layouts, uniform, spatial):
    """Share rotated outline and distance caches without mixing offset states."""
    from .tol_geometry import ProcessWall

    keys, ids = layout_ids(layouts)
    digests = {k: geometry_id(*pair) for k, pair in layouts.items()}
    grids = {k: ids[k].reshape(sid.shape) for k, (sid, _) in layouts.items()}
    rows = []
    for name in uniform:
        wall = ProcessWall(micro, *GEOMETRY[name], pitch_um=PITCH, samples=SAMPLES)
        for case, data in _measure_all(wall, keys, grids).items():
            rows.append(_row(name, case, digests[case], data))
    if spatial:
        mixed = dict(_grids(layouts, ids, len(keys)))
        for (name, device, tag), data in _measure(micro, keys, mixed).items():
            case = device, tag
            rows.append(_row(name, case, digests[case], data))
    return rows


def _batch(task):
    root, layouts, uniform, spatial = task
    micro = archived_workflow(root / str(os.getpid()))[0]
    return _scan(micro, layouts, uniform, spatial)


def evaluate(layouts, workers=1):
    """Distribute geometry groups, then restore a deterministic row order."""
    if not layouts or workers < 1:
        raise ValueError("Expected nonempty layouts and at least one worker")
    workers = min(workers, len(GEOMETRY)+1)
    # The spatial batch builds three catalogues. Distribute the uniform
    # groups as if these three units of work had already been assigned.
    groups = [[] for _ in range(workers)]
    costs = [0]*(workers-1)+[3]
    for state in GEOMETRY:
        i = costs.index(min(costs))
        groups[i].append(state)
        costs[i] += 1
    with TemporaryDirectory() as td:
        jobs = [(Path(td), layouts, names, i == workers-1) for i, names in enumerate(groups)]
        # Always isolate the frozen V6 import from other runs in the caller.
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            rows = [r for batch in pool.map(_batch, jobs) for r in batch]
    index = {(r["geometry"], r["device"], r["variant"]): r for r in rows}
    if len(index) != len(rows) or len(rows) != len(STATES)*len(layouts):
        raise ValueError("Incomplete or duplicate geometry records")
    return [index[(name, *case)] for name in STATES for case in layouts]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tags", nargs="+")
    args = parser.parse_args()
    if args.archive.resolve() == args.output.resolve():
        parser.error("Output must differ from the layout archive")
    start = perf_counter()
    rows = evaluate(load_layouts(args.archive, args.tags), args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Checked {len(rows)} cases in {perf_counter()-start:.2f} s. "
          f"QA {sum(r['qa_ok'] for r in rows)}, strict {sum(r['strict_ok'] for r in rows)}.")


if __name__ == "__main__":
    main()
