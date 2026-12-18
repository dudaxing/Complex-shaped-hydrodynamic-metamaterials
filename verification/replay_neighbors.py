"""Rebuild a stored geometry and verify it at the archived or a finer resolution."""
import argparse
import json
from pathlib import Path

import numpy as np

from .neighbor_fields import DATA, DEVICES, bind, geometry_id, mac_observation
from .study_lattice_mfdco import dump


def recover(archive, dev, j):
    rows = archive[dev][j]
    ids = archive["ids"]
    loc = np.searchsorted(ids, rows)
    np.testing.assert_array_equal(ids[loc], rows)
    sh = archive[dev+"_shell"]
    sid = np.zeros((50, 50), int)
    p = np.zeros((50, 50, 9))
    p[..., :2] = .56
    sid[sh] = archive["shape_id"][loc]
    p[sh] = archive["params"][loc]
    return sid, p


def run(work, device, method, mesh):
    bind(work)
    if method == "boundary":
        if device != "comp_rot":
            raise ValueError("boundary experiment only for comp_rot")
        result = json.loads((DATA/"neighbor_boundary_results.json").read_text())
        j = result["selected"]["coupled"]
        with np.load(DATA/"neighbor_boundary_layouts.npz") as a:
            sid, p = a["sid"][j], a["params"][j]
        key = result["candidate"][j]["key"]
    else:
        archive = json.loads((DATA/"neighbor_mfdco_results.json").read_text())["devices"][device]
        result = archive["validation"]
        j = result["selected"][method]
        with np.load(DATA/"neighbor_mfdco_layouts.npz") as a:
            sid, p = recover(a, device, j)
        key = archive["search"]["rows"][j]["key"]
    if key != geometry_id(sid, p):
        raise ValueError("geometry changed")
    _, metrics = mac_observation(work, device, sid, p, mesh)
    if mesh in (20, 25):
        orig = result["M25"][str(j)] if mesh == 25 else result["M20"][j]
        for k in ("L", "E", "J", "C", "cv", "polar_iso_gain", "polar_rot_deg", "Ep_worst_mPa"):
            np.testing.assert_allclose(metrics[k], orig[k], rtol=1e-6, atol=1e-7)
    if mesh == 30 and method == "boundary":
        dump(DATA/"neighbor_boundary_m30.json", dict(key=key, selected=j, M30=metrics))
    print(device, method, j, mesh, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("device", choices=DEVICES)
    parser.add_argument("method", choices=("legacy", "field", "coarse", "coupled", "boundary"))
    parser.add_argument("--mesh", type=int, choices=(20, 25, 30), default=25)
    args = parser.parse_args()
    run(args.work.resolve(), args.device, args.method, args.mesh)
