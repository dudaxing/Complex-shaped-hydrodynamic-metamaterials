"""Check the star-shaped kernel and wall reserve of every local option, including unused ones."""
import argparse
from pathlib import Path
import numpy as np

from .fab_search import library, surroundings
from .fab_generate import ORDER, WIDTH, EXTENT, GAP
from .tol_flow import SAMPLES
from .tol_response import DATA, write_table, archived_workflow


def kernel(xy):
    """Minimum signed distance from (0,0) to any CCW supporting line."""
    other = np.roll(xy, -1, axis=0)
    edges = other-xy
    length = np.linalg.norm(edges, axis=1)
    if np.any(length <= 0):
        raise ValueError("Repeated vertex")
    return float(np.min((xy[:, 0]*other[:, 1]-xy[:, 1]*other[:, 0])/length))


def inspect(root, dev, micro):
    with np.load(library(surroundings(root, dev), dev)) as f:
        kinds, params, width = f["sid"], f["params"], f["width"]
    out = []
    for k in np.unique(kinds):
        idx = np.where(kinds == k)[0]
        margin, radius, extent = np.inf, 0., 0.
        for x in params[idx]:
            xy = 800*micro.shape_local_polygon(int(k), x, n_pts=SAMPLES)
            c, s = np.cos(x[2]), np.sin(x[2])
            extent = max(extent, abs(xy@np.array([[c, s], [-s, c]])).max())
            margin = min(margin, kernel(xy))
            radius = max(radius, np.linalg.norm(xy, axis=1).max())
        e = max(5., radius*.005)
        if not (margin > 0 and extent < EXTENT+1.e-8 and min(width[idx]) >= WIDTH
                and GAP-2*e >= 80. and 400-extent-e > 400/30):
            raise ValueError(f"Admissibility not established {dev} {k} {margin} {extent}")
        out.append(dict(device=dev, kind=k, count=len(idx), min_kernel_um=margin, max_radius_um=radius,
                        max_extent_um=extent, max_outward_um=e, min_feature_um=min(width[idx]),
                        trace_margin_um=400-extent-e-400/30))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    micro = archived_workflow(args.root)[0]
    rows = [r for d in ORDER for r in inspect(args.root, d, micro)]
    print(sum(x["count"] for x in rows), min(x["min_kernel_um"] for x in rows),
          min(x["trace_margin_um"] for x in rows), max(x["max_radius_um"] for x in rows))
    write_table(DATA/"fab_kernel.csv", rows)
