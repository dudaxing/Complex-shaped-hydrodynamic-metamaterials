"""First shell layer targets from area averages of mixed Darcy responses."""
from functools import lru_cache

import numpy as np

from reproduction.geometry import device_region_masks, get_device_boundaries, unit_centroids_mm
from .lattice_coupling import matrices
from .port_maps import kfunc

QUAD = 16
FACE_COST = .25


def frame(dev, X, Y, edge):
    """Outward unit normal of R(theta), frozen at each contact cell's angle."""
    a = np.arctan2(Y, X)
    radii = get_device_boundaries(dev)
    v = radii[2+edge](a)/radii[edge](a)
    nx, ny = np.cos(a)+v*np.sin(a), np.sin(a)-v*np.cos(a)
    return np.stack((nx, ny), axis=-1)/np.sqrt(1.+v*v)[..., None]


def mixed(K, n):
    """Compact T = [[a,-b],[b,c]], mapping (q_n,g_t) to (g_n,q_t)."""
    k = np.asarray(K, float)
    t = np.stack((-n[..., 1], n[..., 0]), axis=-1)
    kn = (k@n[..., None])[..., 0]
    x, y = np.sum(n*kn, axis=-1), np.sum(t*kn, axis=-1)
    det = k[..., 0, 0]*k[..., 1, 1]-k[..., 0, 1]**2
    if not ((x > 0).all() and (det > 0).all()):
        raise ValueError("mixed coordinates require positive definite tensors")
    return np.stack((1./x, y/x, det/x), axis=-1)


def inverse(T, n):
    T = np.asarray(T, float)
    a, b, c = np.moveaxis(T, -1, 0)
    if not ((a > 0).all() and (c > 0).all()):
        raise ValueError("inadmissible mixed coordinates")
    t = np.stack((-n[..., 1], n[..., 0]), axis=-1)
    v = n+b[..., None]*t
    return ((v[..., :, None]*v[..., None, :])/a[..., None, None]
            + c[..., None, None]*t[..., :, None]*t[..., None, :])


@lru_cache(maxsize=18)
def contacts(dev):
    X, Y = unit_centroids_mm()
    core, shell, exterior = device_region_masks(X, Y, dev)
    records = []
    for j, side in enumerate((core, exterior)):
        count = np.zeros(X.shape, dtype=int)
        count[:-1] += side[1:]
        count[1:] += side[:-1]
        count[:, :-1] += side[:, 1:]
        count[:, 1:] += side[:, :-1]
        use = (count > 0) & shell
        records.append((use, count[use], frame(dev, X[use], Y[use], j)))
    if np.any(records[0][0] & records[1][0]):
        raise ValueError("overlapping inner and outer layers not supported")
    return records


def nodes(X, Y, use, q):
    if q < 1:
        raise ValueError("positive quadrature order required")
    h = float(abs(X[1, 0]-X[0, 0]))
    assert h > 0 and np.isclose(h, abs(Y[0, 1]-Y[0, 0]))
    offsets = ((np.arange(q)+.5)/q-.5)*h
    return (X[use, None, None]+offsets[None, :, None],
            Y[use, None, None]+offsets[None, None, :])


def average(base, X, Y, use, normal, q):
    u, v = nodes(X, Y, use, q)
    sampled = matrices(*base(u, v))
    return mixed(sampled, normal[:, None, None, :]).mean(axis=(1, 2))


def adjust(mean, faces, cost=FACE_COST):
    """One quarter cell area per exposed face, nonnegative contact penalty."""
    if cost < 0:
        raise ValueError("negative penalty")
    ref = np.array([1., 0., 1.])
    return ref + (mean-ref)/(1.+cost*faces[..., None])


def corrected(cap, dev, x, q=QUAD, cost=FACE_COST):
    base = kfunc(cap, dev, x)
    layers = contacts(dev)

    def tensor(X, Y):
        cx, cy = unit_centroids_mm()
        if not (np.array_equal(cx, X) and np.array_equal(cy, Y)):
            raise ValueError("finite-layer targets are defined on the V6 lattice")
        xx, xy, yy = base(X, Y)
        for use, counts, n in layers:
            avg = average(base, X, Y, use, n, q)
            k = inverse(adjust(avg, counts, cost), n)
            xx[use], xy[use], yy[use] = k[:, 0, 0], k[:, 0, 1], k[:, 1, 1]
        return xx, xy, yy
    return tensor


def proposed(cap, dev, x, db):
    return cap.design_tomas_clearance_safe(dev, corrected(cap, dev, x), db,
                                           enforce_gmin_um=8.15)
