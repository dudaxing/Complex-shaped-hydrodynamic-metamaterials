"""Exploratory first/second-layer mixed-response conservation."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import distance_transform_cdt

from reproduction.geometry import device_region_masks, unit_centroids_mm
from .band_rule import FACE_COST, QUAD, average, contacts, frame, inverse
from .port_maps import kfunc


@lru_cache(maxsize=6)
def groups(dev):
    """One inward partner per boundary tile. Ties use raster order."""
    X, Y = unit_centroids_mm()
    core, shell, outside = device_region_masks(X, Y, dev)
    layers = contacts(dev)
    blocked = layers[0][0] | layers[1][0]
    taken = blocked.copy()
    result = []
    for edge, region in enumerate((core, outside)):
        first, counts, n0 = layers[edge]
        second = shell & ~taken & (distance_transform_cdt(~region, metric="taxicab") == 2)
        p, z = np.argwhere(first), np.argwhere(second)
        dx = z[None, :, :]-p[:, None, :]
        # Minimize lattice distance, then maximize projection into the shell.
        projection = (1-2*edge)*np.sum(dx*n0[:, None, :], axis=2)
        best = np.lexsort((-projection, np.sum(dx**2, axis=2)), axis=1)[:, 0]
        partner = np.zeros(shell.shape, bool)
        partner[tuple(z[best].T)] = True
        taken |= partner
        use = first | partner
        group = np.full(shell.shape, -1, int)
        group[partner] = np.arange(partner.sum())
        group[first] = group[tuple(z[best].T)]
        normal = frame(dev, X[partner], Y[partner], edge)[group[use]]
        rho = np.zeros_like(X)
        rho[first] = counts*FACE_COST
        result.append((use, group[use], normal, rho[use],
                       np.linalg.norm(z[best]-p, axis=1)))
    return result


def balance(t, group, rho):
    """Constrained least squares in a common frame for each group."""
    ref = np.array([1., 0., 1.])
    w = 1./(1.+rho)
    u = ref+w[:, None]*(t-ref)
    mass = np.bincount(group, weights=w)
    shift = np.zeros((len(mass), 3))
    np.add.at(shift, group, u-t)
    step = u-w[:, None]*(shift/mass[:, None])[group]-t
    # Backtrack the entire column on the ray if a diagonal could fall below
    # half of its initial value. The sum constraint survives this safeguard.
    limit = np.ones_like(mass)
    for j in (0, 2):
        mask = step[:, j] < -.5*t[:, j]
        np.minimum.at(limit, group[mask], -.5*t[mask, j]/step[mask, j])
    return t+limit[group, None]*step, limit


def corrected(cap, dev, x):
    base = kfunc(cap, dev, x)
    def tensor(X, Y):
        bx, by = unit_centroids_mm()
        if not (np.array_equal(X, bx) and np.array_equal(Y, by)):
            raise ValueError("column targets require the V6 lattice")
        xx, xy, yy = base(X, Y)
        for use, group, n, rho, _ in groups(dev):
            t = average(base, X, Y, use, n, QUAD)
            z, _ = balance(t, group, rho)
            k = inverse(z, n)
            xx[use], xy[use], yy[use] = k[:, 0, 0], k[:, 0, 1], k[:, 1, 1]
        return xx, xy, yy
    return tensor


def proposed(cap, dev, x, db):
    return cap.design_tomas_clearance_safe(dev, corrected(cap, dev, x), db,
                                           enforce_gmin_um=8.15)
