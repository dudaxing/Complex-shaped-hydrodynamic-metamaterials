"""Full-trace Taylor-Hood cross-checks for source-layout concentrators.

solve(..., level=0) is the 2.5D full-height Brinkman base, level=1 is the
closed-gap three-component Stokes Galerkin solve, and level=-1 retains just
the parabolic velocity mode. Every result is depth integrated in pitch units.
"""
import ast
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import ModuleType, SimpleNamespace

import numpy as np
from scipy import sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import splu


ARCHIVE = "01f3a33964ae525ebc73c81ea287bb025a0222b6"
FROZEN = {
    "lid_limit_fem.py": "d6c83e50bcbd202cff4a52515b0b49cecd9010618f0364e13af54dbc5b16f940",
    "lid_limit_nested.py": "2c5eb800aea92946197e4638f65af982150742b58fa1193d27e684e3aea157a6",
    "_v6_frozen/study_v6_tomas_micro.py": "67fc4859f2d70b9cec7bf05c51ca5443bd58433d6880e93181e45b18a9175ede",
}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _source(name):
    folder = Path(__file__).resolve().parent
    file = folder / name
    raw = (file.read_bytes() if file.exists() else subprocess.check_output(
        ["git", "show", ARCHIVE + ":verification/" + name], cwd=folder.parent))
    raw = raw.replace(b"\r\n", b"\n")
    if _sha(raw) != FROZEN[name]:
        raise ValueError("Unexpected archive source: " + name)
    return raw


@lru_cache(None)
def _backend():
    # Only these two small pinned files are needed. The nested kernel imports
    # its sibling ring() via a relative import. Keep both modules private.
    package = "_conc_fitted_" + ARCHIVE[:10]
    modules = []
    for name in ("lid_limit_fem", "lid_limit_nested"):
        mod = ModuleType(package+"."+name)
        mod.__package__ = package
        sys.modules[mod.__name__] = mod
        exec(compile(_source(name+".py"), name+".py", "exec"), mod.__dict__)
        modules.append(mod)
    return tuple(modules)


@lru_cache(None)
def _geometry():
    # Import just the frozen parametric wall law. No optional solver needed.
    path = "_v6_frozen/study_v6_tomas_micro.py"
    node, = [n for n in ast.parse(_source(path)).body
             if isinstance(n, ast.FunctionDef) and n.name == "shape_local_polygon"]
    scope = dict(np=np)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), scope)
    return SimpleNamespace(shape_local_polygon=scope["shape_local_polygon"])


@lru_cache(None)
def modes(t, level):
    """Diagonalize horizontal energy. W has unit vertical L2 norm."""
    if level == 0:
        return np.array([12/t**2]), np.array([math.sqrt(t)]), None
    if level == -1:
        return np.array([10/t**2]), np.array([math.sqrt(5*t/6)]), None
    if level != 1:
        raise ValueError("Unknown fitted level")
    x, w = np.polynomial.legendre.leggauss(64)
    w *= t/2
    s = (1+x)/2
    z = s*t
    a, b, e = np.exp(-8*z), np.exp(-8*(t-z)), math.exp(-8*t)
    f = np.array([4*s*(1-s), (1-a)*(1-b)])
    df = np.array([4*(1-2*s)/t, 8*(a-b)])
    prim = np.array([t*(2*s**2-4*s**3/3), (1+e)*z-(1-a+b-e)/8])
    c = np.array([2*t/3, (1+e)*t-2*(1-e)/8])
    mass = (f*w)@f.T
    lam, rotation = eigh((df*w)@df.T, mass)
    integral = c@rotation
    u = np.array([-c[1]/c[0], 1.])
    primitive = u@prim
    scale = np.sqrt(w@(primitive**2))
    beta = np.linalg.solve(rotation, u)/scale
    # Empty plates must reproduce the exact parabolic flux. The derivative
    # of the odd vertical mode integrates to zero.
    if (not np.isclose((integral**2/lam).sum(), t**3/12, rtol=1.e-12, atol=1.e-14)
            or abs(beta@integral) > 1.e-11):
        raise ArithmeticError("Inconsistent vertical quadrature")
    return lam, integral, beta


def _trace_order(q, nv, npres, nvel, npi):
    trace = np.concatenate([j*nv+np.arange(8*q) for j in range(nvel)] +
                           [nvel*nv+j*npres+np.arange(4*q) for j in range(npi)])
    return np.r_[trace, np.setdiff1d(np.arange(nv*nvel+npres*npi), trace)]


def _mixed(coords, vel, pres, q, t, level):
    """Three-component discrete Stokes system or its planar counterpart."""
    th, _ = _backend()
    lam, c, beta = modes(t, level)
    if beta is None:
        A, F = th.mixed(coords, vel, pres, q, drag=lam[0])
        return A, F*c[0]
    nv, npres = int(vel.max()+1), int(pres.max()+1)
    A, F = th.mixed(coords, vel, pres, q, drag=0.)
    # Undo the library trace ordering before lifting the elemental operators.
    idx = np.argsort(_trace_order(q, nv, npres, 2, 1))
    A, F = A[idx, :][:, idx], F[idx]
    K, D = A[:nv, :nv], A[2*nv:, :2*nv]
    area = .5*np.linalg.det(coords[:, 1:]-coords[:, :1])

    def mass(row, block, n):
        block = area[:, None, None]*block
        i = np.broadcast_to(row[:, :, None], block.shape)
        j = np.broadcast_to(vel[:, None, :], block.shape)
        ok = (i >= 0) & (j >= 0)
        return sp.coo_matrix((block[ok], (i[ok], j[ok])), shape=(n, nv)).tocsc()

    # Express each linear pressure basis exactly in the quadratic basis.
    L = np.array([[1,0,0,.5,0,.5], [0,1,0,.5,.5,0], [0,0,1,0,.5,.5]])
    M = mass(vel, th.MASS, nv)
    C = mass(pres, L@th.MASS, npres)
    h0, h1 = (K + r*M for r in lam)
    A = sp.block_diag((h0, h0, h1, h1, K+(beta@beta)*M), format="csc")
    B = sp.bmat([[D, None, -q*beta[0]*C], [None, D, -q*beta[1]*C]], format="csc")
    T = sp.bmat([[A, B.T], [B, None]], format="csc")
    H = np.zeros((T.shape[0], 2))
    for i, a in enumerate(c):
        H[i*2*nv:(i+1)*2*nv] = a*F[:2*nv]
    perm = _trace_order(q, nv, npres, 5, 2)
    return T[perm, :][:, perm], H[perm]


def _condense(A, F, q, level):
    if level != 1:
        return _backend()[0].condense(A, F, q)
    k = 48*q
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
        raise ArithmeticError(("Local factorization", res, asym))
    return .5*(S+S.T), f, .5*(base+base.T), dict(dof=len(F), local_res=float(res), asym=float(asym))


def _tile(micro, kind, p, q, t, level, phase, chord):
    th, _ = _backend()
    c, s = math.cos(p[2]), math.sin(p[2])
    xy = micro.shape_local_polygon(kind, p, n_pts=2880)@np.array([[c, s], [-s, c]])
    wall, delta, area = th.profile(xy, q, chord)
    coords, v, pr, a = th.triangulate(wall, q, phase)
    S, f, base, stats = _condense(*_mixed(coords, v, pr, q, t, level), q, level)
    h = hashlib.sha256()
    for arr in (coords, v, pr):
        h.update(arr.tobytes())
    info = dict(a, **stats, delta_area=delta, cad_area=area, mesh_digest=h.hexdigest())
    return S[np.triu_indices(len(S))], f, base, info


def _global(layout, q, t, level, blocks, budget):
    """Assemble the full trace, including all outer velocity and pressure DOFs."""
    _, nest = _backend()
    n = len(layout)
    S, f, B, stats = zip(*blocks, strict=True)
    tree = nest.Tree(n, q, S, f, B)
    nv, npres = (5, 2) if level == 1 else (2, 1)
    plane = tree.width**2
    ring = tree.labels[:8*q]
    tree.labels = np.concatenate([ring+i*plane for i in range(nv)] +
                                 [ring[:4*q]+(nv+i)*plane for i in range(npres)])
    k = len(tree.labels)
    tree.ix = np.triu_indices(k)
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
        raise ArithmeticError(("Fitted system residual or energy failed", residual, sym, eig))
    info = [stats[i] for i in layout.ravel()]
    mesh_id = _sha(b"".join(bytes.fromhex(r["mesh_digest"]) for r in info))
    return x, dict(trace_dof=trace_dof, dof=int(trace_dof+sum(r["dof"]-k for r in info)),
                   triangles=sum(r["triangles"] for r in info), mesh_sha256=mesh_id,
                   local_res=max(r["local_res"] for r in info), asym=max(r["asym"] for r in info),
                   residuals=residual.tolist(), reciprocity=float(sym),
                   hmax=max(r["hmax"] for r in info), min_quality=min(r["quality"] for r in info),
                   delta_area=sum(r["delta_area"] for r in info)/n**2,
                   fluid_fraction=sum(r["fluid"] for r in info)/n**2)


def solve(d, sid, params, P, *, level=0, depth_um=1600, phase=0, chord=.012,
          budget=4., micro=None, cache=None):
    """Return depth-integrated cell averages (n,n,2,2) and JSON-ready diagnostics.

    n=50 for a whole device. Smaller square arrays support direct algebra tests.
    cache={} may be shared across layouts in one interpreter at fixed settings.
    budget is a GiB threshold for spilling tree factors only, not a process cap.
    """
    start = perf_counter()
    sid, params = np.asarray(sid), np.asarray(params, dtype="<f8")
    if (sid.ndim != 2 or sid.shape[0] != sid.shape[1] or len(sid) < 1
            or params.shape != (*sid.shape, 9) or not np.isfinite(params).all()
            or not np.isin(sid, np.arange(6)).all() or np.min(params[..., :2]) <= 0
            or not isinstance(P, int) or P < 3 or level not in (-1, 0, 1)
            or phase not in (-1, 0, 1) or not 0 < chord < 1 or not 0 <= budget < math.inf
            or not 0 < depth_um < math.inf):
        raise ValueError("Invalid fitted geometry or discretization")
    if cache is None:
        cache = {}
    if micro is None:
        micro = _geometry()
    t = depth_um/800.
    uid = _sha(sid.astype("<i4").tobytes()+params.tobytes())
    ids, blocks = {}, []
    layout = np.empty_like(sid, dtype=np.int64)
    fresh = 0
    for ij in np.ndindex(sid.shape):
        p, kind = params[ij], int(sid[ij])
        key = (id(micro), P, t, level, phase, chord, kind, p.tobytes())
        if key not in ids:
            ids[key] = len(blocks)
            if key not in cache:
                cache[key] = _tile(micro, kind, p, P, t, level, phase, chord)
                fresh += 1
            blocks.append(cache[key])
        layout[ij] = ids[key]
    local = perf_counter()-start
    x, meta = _global(layout, P, t, level, blocks, budget)
    meta.update(device=d, key=uid, mesh=P, level=level, phase=phase, chord=chord,
                depth_um=depth_um, gap_um=0, tiles=len(ids), fresh=fresh,
                local_seconds=local, seconds=perf_counter()-start, archive=ARCHIVE,
                source_sha256=_sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
                field_sha256=_sha(x.astype("<f8", copy=False).tobytes()))
    return x, meta
