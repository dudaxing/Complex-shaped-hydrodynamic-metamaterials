"""Conforming two-slab no-slip Stokes cross-check with open pillar-tip faces.

P2 velocities and P1 constraint moments on compatible per-cell meshes.
The top-only bubble spans the whole upper sheet. See GAP_TIPFIT_ZH.md.
"""
from functools import lru_cache
import hashlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy import sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay

from . import gap_fitted as gf


def _vertical(z, t, gap, level):
    s = z/t
    a, b, e = np.exp(-8*z), np.exp(-8*(t-z)), math.exp(-8*t)
    f = [4*s*(1-s)]
    df = [4*(1-2*s)/t]
    prim = [t*(2*s**2-4*s**3/3)]
    if level == 1:
        f.append((1-a)*(1-b))
        df.append(8*(a-b))
        prim.append((1+e)*z-(1-a+b-e)/8)
    r = (z-(t-gap))/gap
    x = np.clip(r, 0., 1.)
    f.append(4*x*(1-x))
    df.append(np.where(r > 0., 4*(1-2*x)/gap, 0.))
    prim.append(gap*(2*x**2-4*x**3/3))
    return np.array(f), np.array(df), np.array(prim)


@lru_cache(None)
def modes(t, gap, level):
    """Horizontal modes and independent primitive modes vanishing at both plates."""
    if not (0 < gap < t and level in (-1, 1)):
        raise ValueError("Positive gap below plate spacing and a matched 3D level required")
    x, w = np.polynomial.legendre.leggauss(64)
    z = np.r_[(1+x)*(t-gap)/2, t-gap+(1+x)*gap/2]
    weight = np.r_[w*(t-gap)/2, w*gap/2]
    f, df, prim = _vertical(z, t, gap, level)
    ends = _vertical(np.array([0., t-gap, t]), t, gap, level)[2]
    def gram(k):
        return (k*weight)@k.T
    # Mix only the through modes. The top bubble must retain the full sheet.
    mass, stiff = gram(f), gram(df)
    rot = np.zeros_like(mass)
    _, rot[:-1, :-1] = eigh(stiff[:-1, :-1], mass[:-1, :-1])
    rot[-1, -1] = 1/math.sqrt(mass[-1, -1])
    H, K = rot.T@mass@rot, rot.T@stiff@rot
    c = rot.T@ends[:, -1]
    R = np.vstack((np.eye(len(c)-1), -c[:-1]/c[-1]))
    # psi' = beta.T @ Phi, psi = beta.T @ integral(Phi).
    mw = gram(R.T@rot.T@prim)
    kw = R.T@H@R
    lam, Q = eigh(kw, mw)
    beta = R@Q
    tip = beta.T@rot.T@ends[:, 1]
    if (np.linalg.norm(beta.T@c) > 1.e-10 or np.linalg.norm(tip) < 1.e-8
            or min(np.linalg.eigvalsh(H)) <= 0 or min(lam) <= 0):
        raise ArithmeticError("Degenerate opening or vertical mode")
    return dict(H=H, K=K, c=c, lam=lam, beta=beta, tip=tip, rotation=rot)


def _edges(tri, n):
    pairs = np.sort(np.stack((tri, np.roll(tri, -1, axis=1)), axis=2).reshape(-1, 2), axis=1)
    ids = pairs[:, 0]*np.int64(n)+pairs[:, 1]
    return np.unique(ids, return_inverse=True, return_counts=True)


def _inside(wall, q):
    """Fill the pillar footprint. Leave every existing lateral chord intact."""
    import shapely as sh
    poly = sh.Polygon(wall)
    xy = np.arange(1, q)/q-.5
    seeds = np.array(np.meshgrid(xy, xy)).reshape(2, -1).T
    keep = sh.contains_xy(poly, *seeds.T) & (sh.distance(poly.boundary, sh.points(seeds)) > .24/q)
    nodes = np.vstack((wall, seeds[keep]))
    tri = Delaunay(nodes).simplices
    tri = tri[sh.contains_xy(poly, *nodes[tri].mean(axis=1).T)]
    ids, _, count = _edges(tri, len(nodes))
    i = np.arange(len(wall))
    j = np.roll(i, -1)
    ring = np.minimum(i, j)*len(nodes)+np.maximum(i, j)
    if (not np.array_equal(np.sort(ring), ids[count == 1])
            or not np.isin(np.arange(len(nodes)), tri).all()):
        # Non-Delaunay wall. GEOS enforces its actual segments.
        tris = sh.get_parts(sh.constrained_delaunay_triangles(poly))
        lookup = {tuple(p): i for i, p in enumerate(wall)}
        tri = np.array([[lookup[tuple(p)] for p in sh.get_coordinates(a)[:3]] for a in tris])
        nodes = wall
        flip = np.linalg.det(nodes[tri[:, 1:]]-nodes[tri[:, :1]]) < 0
        tri[flip] = tri[flip, ::-1]
    return nodes, tri


def _sheet(coords, vel, pres, nwall, q):
    """Full upper sheet and the exact injection of the lower no-slip space."""
    n = 4*q
    nv = int(vel.max()+1)
    m = int(pres.max()+1)
    xy = np.empty((m, 2))
    xy[pres] = coords
    local, fill = _inside(xy[n:n+nwall], q)
    ids = np.r_[np.arange(n, n+nwall), np.arange(m, m+len(local)-nwall)]
    xy = np.vstack((xy, local[nwall:]))
    p = np.vstack((pres, ids[fill]))
    nt = len(xy)
    edges, inv, count = _edges(p, nt)
    i = np.arange(n)
    j = np.roll(i, -1)
    rim = np.minimum(i, j)*nt+np.maximum(i, j)
    if (np.max(count) != 2 or not np.array_equal(np.sort(rim), edges[count == 1])
            or len(np.unique(p)) != nt):
        raise ArithmeticError("Nonconforming tip mesh")
    x = xy[p]
    areas = np.linalg.det(x[:, 1:]-x[:, :1])/2
    if min(areas) <= 0. or abs(sum(areas)-1.) > 5.e-12:
        raise ArithmeticError("Hole, fold or overlap on tip mesh")
    labels = np.full(nt+len(edges), -1, int)
    labels[:n] = i
    labels[nt+np.searchsorted(edges, rim)] = i+n
    labels[labels < 0] = np.arange(2*n, len(labels))
    v = labels[np.c_[p, nt+inv.reshape(-1, 3)]]
    injection = np.full(nv, -1)
    ok = vel >= 0
    injection[vel[ok]] = v[:len(vel)][ok]
    if (injection.min() < 0 or len(np.unique(injection)) != nv
            or np.any(injection[vel[ok]] != v[:len(vel)][ok])
            or np.intersect1d(injection, v[len(vel):]).size):
        raise ArithmeticError("Zero extension crossed a pillar boundary")
    d2 = np.sum((x-np.roll(x, 1, axis=1))**2, axis=2)
    stats = dict(sheet_triangles=len(x), sheet_quality=float(min(4*np.sqrt(3)*areas/d2.sum(axis=1))),
                 sheet_hmax=float(np.sqrt(d2.max())))
    return (x, v, p), injection, stats


def _xy(coords, vel, pres, q):
    th, _ = gf._backend()
    nv, npres = int(vel.max()+1), int(pres.max()+1)
    A, F = th.mixed(coords, vel, pres, q, drag=0.)
    idx = np.argsort(gf._trace_order(q, nv, npres, 2, 1))
    A, F = A[idx, :][:, idx], F[idx]
    area = .5*np.linalg.det(coords[:, 1:]-coords[:, :1])
    def mass(row, block, n):
        block = area[:, None, None]*block
        i = np.broadcast_to(row[:, :, None], block.shape)
        j = np.broadcast_to(vel[:, None, :], block.shape)
        ok = (i >= 0) & (j >= 0)
        return sp.coo_matrix((block[ok], (i[ok], j[ok])), shape=(n, nv)).tocsc()
    L = np.array([[1,0,0,.5,0,.5], [0,1,0,.5,.5,0], [0,0,1,0,.5,.5]])
    return (A[:nv, :nv], mass(vel, th.MASS, nv), A[2*nv:, :nv],
            A[2*nv:, nv:2*nv], mass(pres, L@th.MASS, npres), F[:nv, 0])


def _mixed(low, sheet, inject, q, basis):
    K, M, dx, dy, C, f = _xy(*low, q)
    L, N, ex, ey, E, g = _xy(*sheet, q)
    H, Kz, c, lam, beta = (basis[k] for k in ("H", "K", "c", "lam", "beta"))
    nz = len(lam)
    nv = 2*(nz+1)+nz
    npres = nz+1
    n, m = len(f), len(g)
    sizes = [n]*(2*nz)+[m, m]+[n]*nz+[C.shape[0]]*nz+[E.shape[0]]
    blocks = [[None]*len(sizes) for _ in sizes]
    def pair(i, j, x):
        blocks[i][j] = x
        if i != j:
            blocks[j][i] = x.T
    rhs = np.zeros((sum(sizes), 2))
    for k in range(nz+1):
        top = k == nz
        stiff, mass, div, scalar, src = ((L, N, (ex, ey), E[:, inject], g)
                                         if top else (K, M, (dx, dy), C, f))
        for a in range(2):
            i = 2*k+a
            pair(i, i, H[k, k]*stiff+Kz[k, k]*mass)
            if not top:
                pair(i, 2*nz+a, H[k, -1]*L[inject, :]+Kz[k, -1]*N[inject, :])
            pair(nv+k, i, div[a])
            start = sum(sizes[:i])
            rhs[start:start+len(src), a] = c[k]*src
        for j in range(nz):
            pair(nv+k, 2*(nz+1)+j, -q*beta[k, j]*scalar)
    for j in range(nz):
        i = 2*(nz+1)+j
        pair(i, i, K+lam[j]*M)
    A = sp.bmat(blocks, format="csc")
    trace = np.concatenate([sum(sizes[:i])+np.arange((8 if i < nv else 4)*q)
                            for i in range(nv+npres)])
    perm = np.r_[trace, np.setdiff1d(np.arange(len(rhs)), trace)]
    return A[perm, :][:, perm], rhs[perm], perm, sizes


def _condense(A, F, k):
    inner, G = A[k:, k:], A[k:, :k]
    inv = splu(inner, diag_pivot_thresh=.01)
    rhs = np.column_stack((G.toarray(), F[k:]))
    X = inv.solve(rhs)
    res = np.max(np.linalg.norm(inner@X-rhs, axis=0)/np.maximum(np.linalg.norm(rhs, axis=0), 1.e-14))
    S = A[:k, :k].toarray()-G.T@X[:, :k]
    f = F[:k]-G.T@X[:, k:]
    base = F[k:].T@X[:, k:]
    asym = max(np.linalg.norm(S-S.T)/np.linalg.norm(S),
               np.linalg.norm(base-base.T)/np.linalg.norm(base),
               np.linalg.norm(f-F[:k]+X[:, :k].T@F[k:])/np.linalg.norm(f))
    if not max(res, asym) < 1.e-7:
        raise ArithmeticError(("Local tip factorization", res, asym))
    return .5*(S+S.T), f, .5*(base+base.T), dict(dof=len(F), local_res=float(res), asym=float(asym))


def _tile(micro, kind, p, q, basis, phase, chord):
    th, _ = gf._backend()
    c, s = np.cos(p[2]), np.sin(p[2])
    xy = micro.shape_local_polygon(kind, p, n_pts=2880)@np.array([[c, s], [-s, c]])
    wall, delta, area = th.profile(xy, q, chord)
    x, v, pr, stats = th.triangulate(wall, q, phase)
    upper, inj, extra = _sheet(x, v, pr, stats["wall_nodes"], q)
    A, F, _, _ = _mixed((x, v, pr), upper, inj, q, basis)
    k = (28*len(basis["lam"])+20)*q
    S, f, base, checks = _condense(A, F, k)
    h = hashlib.sha256()
    for arr in (x, v, pr, *upper):
        h.update(arr.tobytes())
    info = dict(stats, **extra, **checks, delta_area=delta, cad_area=area, mesh_digest=h.hexdigest())
    return S[np.triu_indices(len(S))], f, base, info


def _global(layout, q, t, basis, blocks, budget):
    _, nest = gf._backend()
    n = len(layout)
    S, f, B, stats = zip(*blocks, strict=True)
    tree = nest.Tree(n, q, S, f, B)
    nz = len(basis["lam"])
    nv, npres = 3*nz+2, nz+1
    plane = tree.width**2
    ring = tree.labels[:8*q]
    tree.labels = np.concatenate([ring+i*plane for i in range(nv)] +
                                 [ring[:4*q]+(nv+i)*plane for i in range(npres)])
    k = len(tree.labels)
    tree.ix = np.triu_indices(k)
    tree.trace = np.zeros(((nv+npres)*plane, 2))
    root = tree.node(layout)
    with TemporaryDirectory() as tmp:
        tree.factor(Path(tmp), budget=budget)
        if len(root.ids):
            raise ArithmeticError("Unresolved open trace")
        x = np.full((n, n, 2, 2), np.nan)
        sums = np.zeros(5)
        root.recover(tree, np.empty((0, 2)), 0, 0, x, sums)
    trace_dof = (n+1)*(nv*(4*q*n+1-n)+npres*(2*q*n+1-n))
    if sums[4] != trace_dof or not np.isfinite(x).all() or min(sums[2:4]) <= 0:
        raise ArithmeticError(("Trace reconstruction failed", trace_dof, sums))
    residual = np.sqrt(sums[:2]/sums[2:4])
    avg = x.mean(axis=(0, 1))
    sym = np.linalg.norm(avg-avg.T)/np.linalg.norm(avg)
    eig = np.linalg.eigvalsh(.5*(avg+avg.T))
    if not (max(*residual, sym) < 1.e-7 and 0 < eig[0] <= eig[1] < t**3/12):
        raise ArithmeticError(("Fitted tip residual or energy failed", residual, sym, eig))
    # W at the opening on shared horizontal perimeter nodes. This diagnostic
    # concerns fluid-fluid communication, not flux through a solid pillar.
    pos = np.arange(tree.width) % (2*q) == 0
    valid = (pos[:, None] | pos[None, :]).ravel()
    w = tree.trace.reshape(nv+npres, plane, 2)[nv-nz:nv, valid]
    wt = np.einsum("i,ijb->jb", basis["tip"], w)
    info = [stats[i] for i in layout.ravel()]
    mesh_id = gf._sha(b"".join(bytes.fromhex(r["mesh_digest"]) for r in info))
    return x, dict(trace_dof=trace_dof, dof=int(trace_dof+sum(r["dof"]-k for r in info)),
                   triangles=sum(r["triangles"] for r in info), mesh_sha256=mesh_id,
                   sheet_triangles=sum(r["sheet_triangles"] for r in info),
                   local_res=max(r["local_res"] for r in info), asym=max(r["asym"] for r in info),
                   residuals=residual.tolist(), reciprocity=float(sym),
                   hmax=max(r["hmax"] for r in info), min_quality=min(r["quality"] for r in info),
                   sheet_hmax=max(r["sheet_hmax"] for r in info),
                   sheet_min_quality=min(r["sheet_quality"] for r in info),
                   delta_area=sum(r["delta_area"] for r in info)/n**2,
                   tip_trace_rms=np.sqrt(np.mean(wt**2, axis=0)).tolist(),
                   tip_trace_max=np.max(abs(wt), axis=0).tolist(),
                   fluid_fraction=sum(r["fluid"] for r in info)/n**2)


def solve(d, sid, params, P, *, level=1, depth_um=1600, gap_um=160, phase=0,
          chord=.012, budget=4., micro=None, cache=None):
    """Return integrated two-load fields and metadata for a positive gap.

    level=1 augments the gap_fitted Z1 subspace with a full-sheet bubble;
    level=-1 is the explicitly reduced parabolic through-mode control.
    """
    start = perf_counter()
    sid, params = np.asarray(sid), np.asarray(params, dtype="<f8")
    if (sid.ndim != 2 or sid.shape[0] != sid.shape[1] or len(sid) < 1
            or params.shape != (*sid.shape, 9) or not np.isfinite(params).all()
            or not np.isin(sid, np.arange(6)).all() or np.min(params[..., :2]) <= 0
            or not isinstance(P, int) or P < 3 or phase not in (-1, 0, 1)
            or not 0 < chord < 1 or not 0 <= budget < math.inf
            or not 0 < gap_um < depth_um < math.inf):
        raise ValueError("Invalid fitted geometry or discretization")
    if cache is None:
        cache = {}
    if micro is None:
        micro = gf._geometry()
    t = depth_um/800.
    basis = modes(t, gap_um/800., level)
    uid = gf._sha(sid.astype("<i4").tobytes()+params.tobytes())
    ids, blocks = {}, []
    layout = np.empty_like(sid, dtype=np.int64)
    fresh = 0
    for ij in np.ndindex(sid.shape):
        p, kind = params[ij], int(sid[ij])
        key = (id(micro), P, t, gap_um, level, phase, chord, kind, p.tobytes())
        if key not in ids:
            ids[key] = len(blocks)
            if key not in cache:
                cache[key] = _tile(micro, kind, p, P, basis, phase, chord)
                fresh += 1
            blocks.append(cache[key])
        layout[ij] = ids[key]
    local = perf_counter()-start
    x, meta = _global(layout, P, t, basis, blocks, budget)
    meta.update(device=d, key=uid, mesh=P, level=level, phase=phase, chord=chord,
                depth_um=depth_um, gap_um=gap_um, tiles=len(ids), fresh=fresh,
                local_seconds=local, seconds=perf_counter()-start, archive=gf.ARCHIVE,
                source_sha256=gf._sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
                base_sha256=gf._sha(Path(gf.__file__).read_bytes().replace(b"\r\n", b"\n")),
                field_sha256=gf._sha(x.astype("<f8", copy=False).tobytes()))
    return x, meta
