"""MAC reference and exact velocity/pressure trace condensation on square tiles.

The pitch and viscosity are one. Pressure unknowns are scaled by h.
The monolithic calculation has no interface unknowns. The condensed calculation
starts from isolated tiles and joins them through their condensed operators.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu

from reproduction.em_solver import _cutcell_alpha, rect_sdf
from .lattice_stokes_holdout import _ellipse_distance


def relative(value, reference):
    return float(np.linalg.norm(value-reference)/np.linalg.norm(reference))


@lru_cache(maxsize=128)
def distances(shape, m):
    """Return (pressure, u, v) distances for an obstacle strictly inside a tile."""
    sid, w, b, theta = shape
    c, s = np.cos(theta), np.sin(theta)
    if sid == 0:
        width = np.array([w*abs(c)+b*abs(s), w*abs(s)+b*abs(c)])
    elif sid == 1 and w >= b:
        width = np.array([np.hypot(w*c, b*s), np.hypot(w*s, b*c)])
    else:
        raise ValueError("expected a rectangle or ellipse, with the long ellipse axis first")
    # A full mesh interval of clear fluid protects each cut-cell stencil
    # from dependence on the wall representation in any neighboring tile.
    if min(w, b) <= 0 or max(width) > 1-2/m:
        raise ValueError("require at least one fluid mesh interval to every tile edge")

    def evaluate(x, y):
        x, y = np.meshgrid(x, y, indexing="ij")
        if sid == 0:
            return rect_sdf(x, y, 0., 0., w, b, theta)
        return _ellipse_distance(c*x+s*y, -s*x+c*y, w/2, b/2)

    centers = (np.arange(m)+.5)/m-.5
    faces = np.arange(m+1)/m-.5
    return evaluate(centers, centers), evaluate(faces, centers), evaluate(centers, faces)


def assembled_distances(tiles, m):
    n = len(tiles)
    size = n*m
    grids = [np.full(sh, np.inf) for sh in ((size, size), (size+1, size), (size, size+1))]
    for i, j in np.ndindex(n, n):
        for a, d in zip(grids, distances(tiles[i][j], m)):
            view = a[i*m:i*m+d.shape[0], j*m:j*m+d.shape[1]]
            np.minimum(view, d, out=view)
    return grids


def _indices(mask, offset):
    idx = np.full(mask.shape, -1, dtype=int)
    idx[mask] = offset+np.arange(mask.sum())
    return idx


def _springs(a, b, w, size):
    """Quadratic form sum w*(x_a-x_b)^2."""
    return sp.coo_matrix((np.r_[w, w, -w, -w], (np.r_[a, b, a, b], np.r_[a, b, b, a])),
                         shape=(size, size)).tocsc()


@dataclass
class MAC:
    A: sp.csc_matrix
    F: np.ndarray
    faces: list
    pressure: np.ndarray
    periodic: bool

    def fields(self, sol):
        z = np.vstack((sol, np.zeros((1, sol.shape[1]))))
        u, v = (z[ix] for ix in self.faces)
        if self.periodic:
            u = np.concatenate((u, u[:1]), axis=0)
            v = np.concatenate((v, v[:, :1]), axis=1)
        return u, v, z[self.pressure]


def mac(grids, h, periodic):
    """Symmetric staggered Laplacian with cut-wall penalties and exact continuity."""
    fluid = grids[0] > 0
    n = len(fluid)
    faces, weights = [], []
    size = 0
    for a, phi in enumerate(grids[1:]):
        active = (fluid & np.roll(fluid, 1, axis=a)) if periodic else (
            np.take(fluid, np.maximum(np.arange(n+1)-1, 0), axis=a)
            & np.take(fluid, np.minimum(np.arange(n+1), n-1), axis=a))
        idx = _indices(active & (phi[:active.shape[0], :active.shape[1]] > 0), size)
        size += (idx >= 0).sum()
        faces.append(idx)
        weight = np.ones(idx.shape)
        if not periodic:
            np.moveaxis(weight, a, 0)[[0, -1]] = .5
        weights.append(weight)

    p = _indices(fluid, size)
    ndof = int(size+fluid.sum())
    F = np.zeros((ndof, 2))
    penalty = np.zeros(ndof)
    A = sp.csc_matrix((ndof, ndof))
    for a, (idx, weight, phi) in enumerate(zip(faces, weights, grids[1:])):
        mask = idx >= 0
        F[idx[mask], a] = h*h*weight[mask]
        for axis in (0, 1):
            i, j = np.indices(idx.shape)
            if not periodic:
                ok = (i if axis == 0 else j) < idx.shape[axis]-1
                i, j = i[ok], j[ok]
            i1, j1 = (i+(axis == 0)) % idx.shape[0], (j+(axis == 1)) % idx.shape[1]
            l, r = idx[i, j].ravel(), idx[i1, j1].ravel()
            d0, d1 = phi[i, j].ravel(), phi[i1, j1].ravel()
            w = weight[i, j].ravel() if a != axis else np.ones(len(l))
            both = (l >= 0) & (r >= 0)
            A += _springs(l[both], r[both], w[both], ndof)
            for u, v, left, right in ((l, r, d0, d1), (r, l, d1, d0)):
                cut = (u >= 0) & (v < 0)
                alpha = _cutcell_alpha(left[cut], right[cut], .05)
                penalty[u[cut]] += w[cut]/alpha

        for sign, shift in ((1, 0), (-1, 1)):
            dof = np.take(idx, (np.arange(n)+shift) % idx.shape[a], axis=a)
            ok = fluid & (dof >= 0)
            B = sp.coo_matrix((np.full(ok.sum(), float(sign)), (p[ok], dof[ok])),
                              shape=(ndof, ndof)).tocsc()
            A += B + B.T
    return MAC((A+sp.diags(penalty)).tocsc(), F, faces, p, periodic)


def _solve(A, F, pin=None):
    free = np.arange(len(F)) != (-1 if pin is None else pin)
    sol = np.zeros_like(F)
    sol[free] = splu(A[free][:, free].tocsc(), diag_pivot_thresh=.01).solve(F[free])
    return sol


def _means(fields, m):
    u, v, _ = fields
    n = len(v)//m
    avg = np.stack(((u[:-1]+u[1:])/2, (v[:, :-1]+v[:, 1:])/2), axis=-2)
    return avg.reshape(n, m, n, m, 2, 2).mean(axis=(1, 3))


def direct(tiles, m, periodic):
    """Whole-patch solve. Open edges are driven by affine pressure explicitly."""
    n, h = len(tiles), 1./m
    sys = mac(assembled_distances(tiles, m), h, periodic)
    p = sys.pressure
    rhs = sys.F.copy()
    if periodic:
        x = _solve(sys.A, rhs, pin=p[0, 0])
    else:
        rhs.fill(0)
        for a, idx in enumerate(sys.faces):
            for side, sign in ((0, 1), (n*m, -1)):
                edge = np.take(idx, side, axis=a)
                rhs[edge, a] = -sign*h*(side*h-n/2)
                rhs[edge, 1-a] = -sign*h*((np.arange(n*m)+.5)*h-n/2)
        x = _solve(sys.A, rhs)
    residual = relative(sys.A@x, rhs)
    u, v, pressure = sys.fields(x)
    if not periodic:
        # Remove the affine part, matching the body-force form used on tiles.
        centers = (np.arange(n*m)+.5)*h-n/2
        affine = np.stack(np.meshgrid(centers, centers, indexing="ij"), axis=-1)
        pressure[p >= 0] += h*affine[p >= 0]
    means = _means((u, v, pressure), m)
    k = means.mean(axis=(0, 1))
    nv = int(p[p >= 0].min())
    diss = x[:nv].T @ (sys.A[:nv, :nv]@x[:nv]) / n**2
    diagnostics = dict(ndof=len(x)-int(periodic), direct_residual=residual,
                       energy_error=relative(diss, k), reciprocity=relative(k.T, k),
                       work_error=relative(rhs.T@x/n**2, k),
                       min_eigenvalue=float(np.linalg.eigvalsh(k)[0]))
    return (u, v, pressure), means, diagnostics


def _tile(shape, m, pos, n, periodic):
    """One subdomain. Join normal faces and split tangential springs at their midpoint."""
    sys = mac(distances(shape, m), 1./m, False)
    keys, normal, interior = [], [], []
    tangential, weights, extra = [], [], []
    origin = np.array(pos)*m
    for a, idx in enumerate(sys.faces):
        local = np.moveaxis(idx, a, 0)
        ids = local[1:-1].ravel()
        interior.extend(ids[ids >= 0])
        for side in (0, m):
            normal.extend(local[side])
            for k in range(m):
                pt = origin + ((side, k) if a == 0 else (k, side))
                keys.append((a, "n", *(pt % (m*n) if periodic else pt)))

            # A tangential trace at a tile corner is shared by up to four tiles.
            side_id = pos[1-a]+int(side == m)
            if periodic or 0 < side_id < n:
                tangential.extend(local[:, 0 if side == 0 else -1])
                weights.extend([1.] + [2.]*(m-1) + [1.])
                for k in range(m+1):
                    pt = origin + ((k, side) if a == 0 else (side, k))
                    extra.append((a, "t", *(pt % (m*n) if periodic else pt)))
    if min(normal+tangential) < 0:
        raise ValueError("boundary trace intersects an obstacle")
    p = sys.pressure[sys.pressure >= 0]
    # p_i = pi + p'_i, with p'_0 = 0. Its dual coarse row is net flux.
    T = sp.eye(len(sys.F), format="csc") + sp.coo_matrix(
        (np.ones(len(p)-1), (p[1:], np.full(len(p)-1, p[0]))), shape=sys.A.shape)
    interior = np.r_[interior, p[1:]].astype(int)
    trace = np.r_[normal, np.arange(len(sys.F), len(sys.F)+len(extra)), p[0]].astype(int)
    keys += extra + [("pressure", *pos)]
    A = sp.block_diag((T.T@sys.A@T, sp.csc_matrix((len(extra), len(extra)))), format="csc")
    A += _springs(np.array(tangential, int), np.arange(len(sys.F), A.shape[0]),
                  np.array(weights), A.shape[0])
    F = np.vstack((sys.F, np.zeros((len(extra), 2))))
    Aii = A[interior][:, interior].tocsc()
    Ait = A[interior][:, trace].tocsc()
    lu = splu(Aii, diag_pivot_thresh=.01)
    # Only the actual coupling columns need back-substitution.
    live = np.flatnonzero(np.diff(Ait.indptr))
    lifts = lu.solve(Ait[:, live].toarray())
    S = A[trace][:, trace].toarray()
    S[:, live] -= Ait.T@lifts
    d = F[trace]-Ait.T@lu.solve(F[interior])

    def recover(t):
        y = np.zeros_like(F)
        y[trace] = t
        y[interior] = lu.solve(F[interior]-Ait@t)
        return sys.fields(T@y[:len(sys.F)])

    return keys, S, d, recover


def schur(tiles, m, periodic, reference):
    """Independent local eliminations, interface assembly, and full recovery check."""
    n = len(tiles)
    ids, parts = {}, []
    for i, j in np.ndindex(n, n):
        keys, S, d, recover = _tile(tiles[i][j], m, (i, j), n, periodic)
        ix = np.array([ids.setdefault(key, len(ids)) for key in keys])
        parts.append((i, j, ix, S, d, recover))

    F = np.zeros((len(ids), 2))
    S = sp.csc_matrix((len(ids), len(ids)))
    for _, _, ix, local, d, _ in parts:
        np.add.at(F, ix, d)
        a, b = np.nonzero(local)
        S += sp.coo_matrix((local[a, b], (ix[a], ix[b])), shape=S.shape)
    x = _solve(S, F, pin=ids["pressure", 0, 0] if periodic else None)
    residual = S@x-F
    flux_ids = np.array([key[0] == "pressure" for key in ids])
    traction = np.linalg.norm(residual[~flux_ids])/np.linalg.norm(F)
    flux = np.linalg.norm(residual[flux_ids])/np.linalg.norm(x[~flux_ids])
    asymmetry = sp.linalg.norm(S-S.T)/sp.linalg.norm(S)
    err, norm = np.zeros(3), np.zeros(3)
    means = np.empty((n, n, 2, 2))
    for i, j, ix, _, _, recover in parts:
        fields = recover(x[ix])
        means[i, j] = _means(fields, m)[0, 0]
        for a, (field, truth) in enumerate(zip(fields, reference)):
            ref = truth[i*m:i*m+field.shape[0], j*m:j*m+field.shape[1]]
            err[a] += np.sum((field-ref)**2)
            norm[a] += np.sum(ref**2)
    return means, dict(trace_dofs=len(x)-int(periodic), schur_asymmetry=float(asymmetry),
                       traction_residual=float(traction), flux_residual=float(flux),
                       velocity_rel=float(np.sqrt(err[:2].sum()/norm[:2].sum())),
                       pressure_rel=float(np.sqrt(err[2]/norm[2])))
