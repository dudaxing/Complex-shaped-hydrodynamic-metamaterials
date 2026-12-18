"""Sensitivity of the three-grid optimum to a fourth, uncertain continuum scenario."""
import numpy as np

from .collect_limit import read
from .grid_policy import losses, risk
from .limit_search import extend, weights
from .limit_statistics import rows
from .limit_wall import MESH
from .neighbor_fields import DATA


def constants(h, goal):
    data = losses(extend(h), goal)
    grid, proxy = data[:3], data[3]
    r = risk(grid, "robust")
    j = weights()@grid-proxy
    c = weights()@grid.min(1)-proxy.min()
    d = proxy-proxy.min()
    slack = r-d
    np.testing.assert_array_less(-1.e-12, j)
    np.testing.assert_array_less(d, r+c-j+1.e-12)
    first, second = np.argsort(r, kind="stable")[:2]
    # Compare the deployed optimum with every OTHER layout in the uncertain scenario.
    others = np.delete(proxy, first)
    worst = proxy[first]-others.min()
    radius = .5*(r[second]-worst)
    return dict(optimal=int(first), R=r[first], next_R=r[second], count=len(r),
                inactive=int((slack >= -1.e-12).sum()), sufficient=int((j >= c-1.e-12).sum()),
                offset=c, min_jensen=j.min(), least_slack=slack.min(), active_difference=worst,
                radius=radius, strict=int(r[first] < r[second] and radius > 0))


if __name__ == "__main__":
    result = []
    report = read(DATA/"limit_results.json")
    with np.load(DATA/"limit_mac.npz") as mac:
        for arm, rec in report["cases"].items():
            h = np.stack([mac[f"{arm}_{m}"] for m in MESH])
            result.append(dict(arm=arm, **constants(h, np.array(rec["goal"]))))
    rows("limit_continuum_margin.csv", result)
