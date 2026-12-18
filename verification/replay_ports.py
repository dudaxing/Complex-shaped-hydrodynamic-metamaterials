"""Replay one ROM or Stokes observation from the compact catalogue subset."""
import argparse
import json
from pathlib import Path

import numpy as np

from .neighbor_fields import DATA, DEVICES, archived_workflow, bind, geometry_id, mac_observation
from .neighbor_fields import masks, norms, observation, target
from .port_operator import solve
from .port_search import label
from .replay_neighbors import recover
from .study_ports import COMPARE, M


def replay(work, dev, matched, method, mesh, index=None):
    name = label(dev, matched)
    record = json.loads((DATA/"port_mfdco_results.json").read_text())["cases"][name]
    i = record["validation"]["selected"][method] if index is None else index
    bind(work)
    micro, _, cap = archived_workflow(work)
    with np.load(DATA/"port_mfdco_layouts.npz") as archive:
        sid, p = recover(archive, name, i)
    if geometry_id(sid, p) != record["search"]["rows"][i]["key"]:
        raise ValueError("layout changed")
    if mesh in (4, 6):
        cache = {}
        core, _, outer = masks(cap, dev)
        p0 = np.zeros_like(p)
        p0[..., :2] = .56
        bg, _ = solve(micro, np.zeros_like(sid), p0, M, mesh, cache)
        u, diag = solve(micro, sid, p, M, mesh, cache)
        f = observation(u, bg, core, outer)
        print(diag)
        key = name+("_Z" if mesh == 4 else "_Z6")
        metrics = norms(f, target(cap, dev))
    else:
        f, metrics = mac_observation(work, dev, sid, p, mesh)
        key = name+("_H" if mesh == 20 else f"_M{mesh}_{i}")
    filename = "port_mfdco_M30.npz" if mesh == 30 else "port_mfdco_fields.npz"
    with np.load(DATA/filename) as ar:
        if key in ar:
            ref = ar[key] if mesh >= 25 else ar[key][i]
            np.testing.assert_allclose(f, ref, atol=2.e-8, rtol=1.e-6)
            print("Archive check passed")
    print(name, i, mesh, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("device", choices=DEVICES)
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--method", choices=COMPARE, default="port6")
    parser.add_argument("--mesh", type=int, choices=(4, 6, 20, 25, 30), default=6,
                        help="4/6 replay the raw port prediction, 20/25/30 run full MAC")
    parser.add_argument("--index", type=int, choices=range(7), help="override selection")
    args = parser.parse_args()
    replay(args.work.resolve(), args.device, args.matched, args.method, args.mesh, args.index)
