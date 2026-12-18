"""Same-resolution periodic reference for the assembled TOMAS MAC problem.

The cache holds raw permeabilities for unit pitch. The public grid is normalized
by the square background on that very mesh. Only geometry is taken from V6.
"""
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu


@lru_cache(maxsize=4)
def _stencil(m):
    """Staggered pressure / u / v points and their periodic images."""
    ids = np.arange(m*m).reshape(m, m)
    ij = np.indices(ids.shape).reshape(2, -1)
    xc, yc = (ij + .5) * (1./m)
    xf, yf = ij * (1./m)
    ox, oy = np.indices((3, 3)).reshape(2, 9, 1) - 1
    x = np.concatenate((xc, xf, xc)) - (.5 + ox)
    y = np.concatenate((yc, yc, yf)) - (.5 + oy)
    neighbors = np.stack([np.roll(ids, step, axis=ax).ravel()
                          for step in (1, -1) for ax in (0, 1)])
    return x, y, np.hypot(x, y), neighbors


def _raw(micro, kind, p, m):
    """Periodic staggered MAC, one pressure gauge per retained component."""
    x, y, r, neighbors = _stencil(m)
    # Signs and wall crossings only require a one-link band around each
    # obstacle. Use two links of padding around the rotated bounding disk.
    near = r <= .5*np.hypot(*p[:2]) + 2./m
    poly = micro.shape_local_polygon(kind, p, n_pts=80) if kind in (4, 5) else None
    values = micro.eval_shape_sdf_world(x[near], y[near], 0., 0., kind, p, poly)
    dist = np.full(3*m*m, 2./m)
    np.minimum.at(dist, np.nonzero(near)[1], values)
    dp, du, dv = dist.reshape(3, -1)
    if not np.isfinite(dist).all() or np.all(dp > 0):
        raise ArithmeticError("invalid SDF or obstacle unresolved on pressure mesh")
    sdf = np.stack((du, dv))
    previous = neighbors[:2]
    fluid = dp > 0
    active = fluid & fluid[previous] & (sdf > 0)
    axis, site = np.nonzero(active)
    left = previous[axis, site]
    graph = coo_matrix((np.ones(len(site), dtype=np.int8), (left, site)),
                       shape=(m*m, m*m))
    _, labels = connected_components(graph, directed=False)
    # Match V6's removal of isolated fluid fragments of fewer than four cells.
    free = fluid & (np.bincount(labels)[labels] >= 4)
    axis, site = np.nonzero(active & free)
    if np.any(np.bincount(axis, minlength=2) == 0):
        raise ArithmeticError("non-percolating mesh: missing velocity component")
    left = previous[axis, site]
    free[np.unique(labels, return_index=True)[1]] = False
    nf = len(site)
    faces = np.arange(nf)
    face_id = np.full((2, m*m), -1)
    face_id[axis, site] = faces
    pid = np.full(m*m, -1)
    ndof = nf + int(free.sum())
    pid[free] = np.arange(nf, ndof)

    # Five-point velocity blocks and the two transposed incidence blocks.
    adj = neighbors[:, site]
    col = face_id[axis, adj]
    rows = np.broadcast_to(faces, col.shape)
    exists = col >= 0
    alpha = micro._cutcell_alpha(sdf[axis, site], sdf[axis, adj], .05)
    diag = 4. + np.where(exists, 0., 1./alpha - 1.).sum(axis=0)
    pressure = np.stack((pid[site], pid[left]))
    use = pressure >= 0
    i, j = rows[:2][use], pressure[use]
    signs = np.broadcast_to([[1.], [-1.]], pressure.shape)[use]
    data = np.concatenate((diag, -np.ones(exists.sum()), signs, signs))
    row = np.concatenate((faces, rows[exists], i, j))
    col = np.concatenate((faces, col[exists], j, i))
    matrix = coo_matrix((data, (row, col)), shape=(ndof, ndof)).tocsc()
    rhs = np.zeros((ndof, 2))
    rhs[faces, axis] = 1./(m*m)
    solution = splu(matrix).solve(rhs)
    residual = np.linalg.norm(matrix @ solution - rhs, axis=0) / np.linalg.norm(rhs, axis=0)
    if not np.all(residual < 1e-8):
        raise ArithmeticError(f"relative Stokes residual {residual}")
    # The load weights also integrate flux over the full cell (including solid).
    k = rhs.T @ solution
    if not np.isfinite(k).all() or np.linalg.norm(k-k.T) > 1e-8*np.linalg.norm(k):
        raise ArithmeticError(f"failed reciprocity: K={k}")
    k = .5*(k+k.T)
    eig = np.linalg.eigvalsh(k)
    if eig[0] <= max(1e-14, 1e-10*eig[1]):
        raise ArithmeticError(f"non-percolating or non-SPD: eigenvalues={eig}")
    return k


def periodic_grid(micro, sid, params, m, cache):
    """Return K/K0 for a 50 x 50 layout. Share a raw-tensor dict across layouts.

    A failed cell aborts with its location and geometry, without substituting a
    library label or regularizing the tensor.
    """
    sid, params = np.asarray(sid), np.asarray(params, dtype=float)
    if sid.shape != (50, 50) or params.shape != (50, 50, 9):
        raise ValueError("expected sid=(50,50), params=(50,50,9)")
    if not isinstance(m, (int, np.integer)) or m < 4:
        raise ValueError("m must be an integer >= 4")
    if not np.isin(sid, np.arange(6)).all() or not np.isfinite(params).all() or (params[..., :2] <= 0).any():
        raise ValueError("invalid TOMAS shape id or parameters")

    def get(kind, p, location):
        key = (m, int(kind), p.tobytes())
        if key not in cache:
            try:
                cache[key] = _raw(micro, int(kind), p, m)
            except (ArithmeticError, RuntimeError, ValueError) as exc:
                raise ArithmeticError(
                    f"M={m} cell={location} S{kind} parameters={p.tolist()}: {exc}"
                ) from exc
        return cache[key]

    bg = np.zeros(9)
    bg[:2] = .56
    reference = get(0, bg, "background")
    k0 = np.trace(reference)/2.
    if not k0 > 0. or np.linalg.norm(reference-k0*np.eye(2)) > 1e-8*k0:
        raise ArithmeticError(f"M={m} invalid background K={reference}")
    out = np.empty((*sid.shape, 2, 2))
    for ij in np.ndindex(sid.shape):
        out[ij] = get(sid[ij], params[ij], ij)
    return out / k0
