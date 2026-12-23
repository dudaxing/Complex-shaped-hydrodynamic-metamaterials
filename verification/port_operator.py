"""Reduced Stokes interface operators on an open square array of TOMAS tiles.

The pressure gradient, viscosity and pitch are one. The global unknowns
are shared normal and tangential traces plus one pressure per tile.
"""
from functools import lru_cache

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu

from .neighbor_schur import mac


@lru_cache(maxsize=12)
def _coordinates(m):
    c = (np.arange(m)+.5)/m-.5
    f = np.arange(m+1)/m-.5
    points = [np.meshgrid(x, y, indexing="ij") for x, y in ((c, c), (f, c), (c, f))]
    x, y = [np.concatenate([z[j].ravel() for z in points]) for j in (0, 1)]
    return x, y, .5-np.maximum(abs(x), abs(y))


def distances(micro, kind, p, m):
    """SDF samples, with a half-step clear strip only if the trace is cut."""
    x, y, margin = _coordinates(m)
    poly = micro.shape_local_polygon(kind, p, n_pts=80) if kind in (4, 5) else None
    d = micro.eval_shape_sdf_world(x, y, 0., 0., kind, p, poly)
    if not np.isfinite(d).all() or np.any(d[margin == 0] <= 0):
        raise ValueError("nonfinite SDF or solid intersects tile edge")
    band = .5/m+1.e-12
    bad = (margin < band) & (d <= 0)
    if bad.any():
        d = np.maximum(d, band-margin)
    pp, u, v = np.split(d, [m*m, 2*m*m+m])
    if not np.any(pp <= 0):
        raise ValueError("solid unresolved on the pressure grid")
    pp, u, v = pp.reshape(m, m), u.reshape(m+1, m), v.reshape(m, m+1)
    # Match the global open MAC solver, which omits sealed fluid pockets.
    # The clear outer ring of this tile belongs to one connected component.
    fluid = pp > 0
    along_x = np.flatnonzero(fluid[:-1] & fluid[1:] & (u[1:-1] > 0))
    i, j = np.where(fluid[:, :-1] & fluid[:, 1:] & (v[:, 1:-1] > 0))
    along_y = i*m+j
    a, b = np.r_[along_x, along_y], np.r_[along_x+m, along_y+1]
    graph = sp.coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(m*m, m*m))
    _, labels = sp.csgraph.connected_components(graph, directed=False)
    sealed = fluid & (labels.reshape(m, m) != labels[0])
    pp[sealed] = 0.
    return (pp, u, v), (int(bad[:m*m].sum()), int(bad[m*m:].sum()), int(sealed.sum()))


@lru_cache(maxsize=32)
def _basis(m, r):
    """Columns: four normals, four tangent bubbles, u/v corners, pressure."""
    normal = np.cos(np.pi*(np.arange(m)+.5)[:, None]*np.arange(r)/m)*np.sqrt(2./m)
    normal[:, 0] = 1/np.sqrt(m)
    t = np.arange(m+1)/m
    bubble = np.sin(np.pi*t[:, None]*np.arange(1, r))*np.sqrt(2./m)
    bubble[[0, -1]] = 0
    dim = 8*r+5
    normal_map = np.zeros((4*m, dim))
    tangent_map = np.zeros((4*(m+1), dim))
    # Face order x-, x+, y-, y+. Corner order (00,01,10,11) for u then v.
    for side, (left, right) in enumerate(((4, 5), (6, 7), (0, 2), (1, 3))):
        normal_map[side*m:(side+1)*m, side*r:(side+1)*r] = normal
        z = tangent_map[side*(m+1):(side+1)*(m+1)]
        start = 4*r+side*(r-1)
        z[:, start:start+r-1] = bubble
        z[:, left-9], z[:, right-9] = (1-t)/np.sqrt(m), t/np.sqrt(m)
    weight = np.tile(np.r_[1., np.full(m-1, 2.), 1.], 4)
    return normal_map, tangent_map, weight


def _block(micro, kind, p, m, r):
    """Condense directly onto reduced traces, without a full Schur matrix."""
    sdf, changed = distances(micro, kind, p, m)
    return condense_tile(sdf, changed, m, r)


def condense_tile(sdf, changed, m, r, drag=0.):
    """Shared pressure-constrained condensation, optionally with depth drag.

    MAC body-force rows sum to the dual area (half on external normals).
    Pressure rows carry zero weight. Keep the original Stokes path exact.
    """
    if not np.isfinite(drag) or drag < 0.:
        raise ValueError("Expected nonnegative finite drag")
    sys = mac(sdf, 1./m, False)
    if drag:
        sys.A = (sys.A + sp.diags(drag*sys.F.sum(axis=1))).tocsc()
    u, v = sys.faces
    normal = np.r_[u[0], u[-1], v[:, 0], v[:, -1]]
    tangent = np.r_[v[0], v[-1], u[:, 0], u[:, -1]]
    if normal.min() < 0 or tangent.min() < 0:
        raise ArithmeticError("inactive interface after clipping")
    pressure = sys.pressure[sys.pressure >= 0]
    # p = pi + p', with p'[0] = 0. pi remains as the net flux multiplier.
    free = np.ones(len(sys.F), dtype=bool)
    free[normal] = False
    free[pressure[0]] = False
    N, T, weight = _basis(m, r)
    lift = np.zeros((len(sys.F), N.shape[1]))
    lift[normal] = N
    lift[pressure, -1] = 1.
    B = sys.A@lift
    jump = lift[tangent]-T
    C = lift.T@B + jump.T@(weight[:, None]*jump)
    B[tangent] += weight[:, None]*jump
    B = B[free]
    F = sys.F[free]
    diagonal = np.zeros(len(sys.F))
    diagonal[tangent] = weight
    A = (sys.A+sp.diags(diagonal))[free][:, free].tocsc()
    lu = splu(A, diag_pivot_thresh=.01)
    X = lu.solve(np.asfortranarray(np.column_stack((B, F))))
    S = C-B.T@X[:, :-2]
    d = lift.T@sys.F-B.T@X[:, -2:]
    base = F.T@X[:, -2:]
    asym = np.linalg.norm(S-S.T)/np.linalg.norm(S)
    if not asym < 1.e-8 or not np.isfinite(d).all():
        raise ArithmeticError(f"invalid local Schur block {asym=}")
    # The same d transposed is the two-component mean-velocity observation.
    return .5*(S+S.T), d, base, changed, float(asym)


@lru_cache(maxsize=12)
def _indices(n, r):
    nf = 2*n*(n+1)
    width = 8*r+5
    ids = np.empty((n, n, width), dtype=np.int32)
    x = np.arange(nf//2).reshape(n+1, n)
    y = np.arange(nf//2, nf).reshape(n, n+1)
    sides = np.stack([x[:-1], x[1:], y[:, :-1], y[:, 1:]], axis=-1)
    ids[:, :, :4*r] = (sides[..., None]*r+np.arange(r)).reshape(n, n, 4*r)
    ids[:, :, 4*r:-9] = (nf*r+sides[..., None]*(r-1)+np.arange(r-1)).reshape(n, n, 4*(r-1))
    start = nf*(2*r-1)
    corners = np.arange(start, start+2*(n+1)**2).reshape(2, n+1, n+1)
    for a, z in enumerate(corners):
        ids[:, :, -9+4*a:-5+4*a] = np.stack([z[:-1, :-1], z[:-1, 1:], z[1:, :-1], z[1:, 1:]], -1)
    start += corners.size
    ids[:, :, -1] = start+np.arange(n*n).reshape(n, n)
    # The pressure couples only to the constant normal mode of each edge.
    i, j = np.triu_indices(width-1)
    i = np.r_[i, np.arange(0, 4*r, r), width-1]
    j = np.r_[j, np.full(5, width-1)]
    return ids.reshape(n*n, width), i, j, start+n*n


def _global(blocks, n, r):
    ids, i, j, size = _indices(n, r)
    d = np.stack([op[1] for op in blocks])
    rhs = np.zeros((size, 2))
    np.add.at(rhs, ids, d)
    data = np.stack([op[0][i, j] for op in blocks])
    a, b = ids[:, i], ids[:, j]
    upper = sp.coo_matrix((data.ravel(), (np.minimum(a, b).ravel(), np.maximum(a, b).ravel())),
                          shape=(size, size)).tocsr()
    diagonal = upper.diagonal()
    if size < 4000:
        S = upper+upper.T-sp.diags(diagonal)
        y = splu(S.tocsc()).solve(rhs)
    else:
        import pypardiso
        solver = pypardiso.PyPardisoSolver(mtype=-2)
        try:
            y = solver.solve(upper, np.asfortranarray(rhs))
        finally:
            solver.free_memory(everything=True)
    residual = upper@y + upper.T@y - diagonal[:, None]*y - rhs
    rel = np.linalg.norm(residual)/np.linalg.norm(rhs)
    flux = np.linalg.norm(residual[-n*n:])/np.linalg.norm(y[:-n*n])
    if not (rel < 1.e-7 and flux < 1.e-7):
        raise ArithmeticError(f"interface failure: {rel=}, {flux=}")
    q = np.stack([op[2] for op in blocks])+d.transpose(0, 2, 1)@y[ids]
    K = q.mean(axis=0)
    symmetry = np.linalg.norm(K-K.T)/np.linalg.norm(K)
    if not (symmetry < 1.e-7 and np.linalg.eigvalsh(K)[0] > 0):
        raise ArithmeticError(f"invalid overall permeability: {K}")
    return q.reshape(n, n, 2, 2), dict(ndof=size, ndof_local=8*r+5, rel_res=float(rel),
                                     flux_res=float(flux), reciprocity=float(symmetry))


def solve(micro, sid, params, m, r, cache):
    """Return (N,N,2,2) cell mean velocities and diagnostics for two unit drives.

    micro is the first module from archived_workflow(). Use one dictionary
    per pinned geometry implementation. Its entries can be shared across
    layout sizes and choices of integer grid m and order 1 <= r <= m.
    """
    sid, params = np.asarray(sid), np.asarray(params, dtype=float)
    n = len(sid)
    if sid.shape != (n, n) or not n or params.shape != (n, n, 9):
        raise ValueError("expected square sid and nine parameters per cell")
    if not (isinstance(m, (int, np.integer)) and isinstance(r, (int, np.integer))
            and m >= 4 and 1 <= r <= m):
        raise ValueError("require integer m >= 4 and 1 <= r <= m")
    if not (np.isin(sid, np.arange(6)).all() and np.isfinite(params).all()
            and (params[..., :2] > 0).all()):
        raise ValueError("invalid TOMAS parameters")
    m, r = int(m), int(r)
    before = len(cache)
    blocks = []
    for ij in np.ndindex(n, n):
        kind, p = int(sid[ij]), params[ij]
        key = (m, r, kind, p.tobytes())
        if key not in cache:
            try:
                cache[key] = _block(micro, kind, p, m, r)
            except (ArithmeticError, RuntimeError, ValueError) as exc:
                raise ArithmeticError(f"M={m} cell={ij} S{kind} params={p.tolist()}: {exc}") from exc
        blocks.append(cache[key])
    u, diag = _global(blocks, n, r)
    changes = np.array([op[3] for op in blocks])
    misses = len(cache)-before
    diag.update(cache_hits=n*n-misses, cache_misses=misses, cache_size=len(cache),
                altered_cells=int(changes[:, :2].any(axis=1).sum()),
                altered_pressure_points=int(changes[:, 0].sum()),
                altered_velocity_points=int(changes[:, 1].sum()),
                sealed_pressure_points=int(changes[:, 2].sum()),
                local_asymmetry=max(op[4] for op in blocks))
    return u, diag
