"""A posteriori interface truncation bounds on 3x3 patches.

The estimator solves only the retained global system. Full local response
blocks are needed. Full global trace solves occur only in the validation pass.
"""
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lu_factor, lu_solve, solve, eigvalsh

from . import grid_residual as gr
from . import port_operator as op
from .grid_alignment import _World

N = 3
MESHES = (20, 25, 30)
ORDERS = (2, 4, 6, 8)
HOLDOUT = ("oblique", "narrow", "thin", "opposite", "near")
METHODS = ("local", "dual", "centered", "lift1", "lift2", "lift4", "local4")
SMALL_SYSTEM = 4000
CASES = ("background", "trial", *HOLDOUT)
DATA = Path(__file__).resolve().parent/"data"
SECTORS = dict(outer=np.array([0, 1, 4, 5, 12, 13, 16, 17]), core=np.array([8, 9]))


def shape(phase):
    if phase in ("background", "trial"):
        return gr.fixture(phase)
    # Fixed alternate geometries. Each triple is (width, height, angle).
    cases = {
        "oblique": ((.70, .31, .81), (.57, .29, -.77), (.74, .36, .48), (.74, .28, .92)),
        "narrow": ((.81, .58, .10), (.83, .52, -.35), (.80, .66, -.11), (.86, .47, .16)),
        "thin": ((.64, .13, .27), (.67, .16, -.9), (.71, .17, -.52), (.74, .14, 1.05)),
        "opposite": ((.59, .30, -.42), (.75, .26, .51), (.77, .25, -.71), (.64, .32, .82)),
    }
    if phase == "near":
        kind, p = shape("oblique")
        p[1, 2, 2] += .0001
        return kind, p
    kind, p = gr.fixture("trial")
    for ij, triple in zip(((0, 1), (1, 0), (1, 2), (2, 1)), cases[phase], strict=True):
        p[ij][:3] = triple
    if phase == "opposite":
        kind = kind.T.copy()
    return kind, p


def opnorm(x):
    return float(np.linalg.norm(x, 2))


def largest(x):
    return float(np.linalg.eigvalsh(.5*(x+x.T))[-1])


def local_inverse(block):
    """Remove a constant normal coefficient by the per-tile flux constraint."""
    S, d = block[:2]
    m = (len(S)-5)//8
    # Only the four constant normals appear in the pressure row of op._global.
    flux = S[-1, np.arange(4)*m]
    Z = np.eye(len(S)-1)[:, 1:].copy()
    Z[0, m*np.arange(1, 4)-1] = -flux[1:]/flux[0]
    G = Z.T @ S[:-1, :-1] @ Z
    G = .5*(G+G.T)
    eye = np.eye(len(G))
    inv = cho_solve(cho_factor(G), eye)
    inv = .5*(inv+inv.T)
    inf = lambda x: float(np.linalg.norm(x, np.inf))
    error = inf(eye-G @ inv)
    # Conservative local inflation. This is not directed interval arithmetic.
    eta = error+64*len(G)*np.finfo(float).eps*(1.+inf(G)*inf(inv))
    if not eta < 1.:
        raise ArithmeticError("unresolved local inverse")
    pad = inf(inv)*eta/(1.-eta)
    inv += eye*pad
    moment = Z.T @ d[:-1]
    return inv, largest(moment.T @ inv @ moment), error, pad


def blocks(phase, m, cache):
    kind, p = shape(phase)
    out = []
    for i, j in np.ndindex(N, N):
        k, param = int(kind[i, j]), p[i, j]
        key = (m, i, j, k, param.tobytes())
        if key not in cache:
            world = _World(gr._Geometry, N, m, 4., i, j)
            full = op._block(world, k, param, m, m)
            if any(full[3]):
                raise ValueError("unexpected change to wall template")
            cache[key] = (full, *local_inverse(full))
        out.append(cache[key])
    return out


def _upper(records, m, q):
    """Assemble a bound for the inverse of the missing-mode Schur complement."""
    ids = op._indices(N, m)[0]
    positions = np.full(ids.max()+1, -1, int)
    positions[q] = np.arange(len(q))
    which = positions[ids]
    weight = np.bincount(which[which >= 0])
    alpha = np.zeros(len(q))
    U = np.zeros((len(q), len(q)))
    for row, (_, inv, _, _, _) in zip(which, records, strict=True):
        local = np.flatnonzero(row >= 0)
        if 0 in local or len(row)-1 in local:
            raise ValueError("missing a constant or pressure mode")
        ix = row[local]
        # The first velocity coefficient was eliminated from the local basis.
        H = inv[np.ix_(local-1, local-1)]
        alpha[ix] += 1./np.linalg.norm(H, np.inf)
        U[np.ix_(ix, ix)] += H/weight[ix, None]/weight[None, ix]
    return U, float(alpha.min())


def _product_bound(M, R, U):
    a, b = largest(M @ U @ M.T), largest(R.T @ U @ R)
    if min(a, b) < -1.e-12:
        raise ArithmeticError("nonpositive majorant")
    return float(np.sqrt(max(a, 0.)*max(b, 0.)))


def estimate(records, m, r):
    """No fine global solve. Return coarse field, centered correction and bounds."""
    S, F, C, H = gr._assemble([row[0] for row in records], m)
    p = gr.embedding(N, m, r)
    q = np.setdiff1d(np.arange(len(S)), p)
    A, B = S[np.ix_(p, p)], S[np.ix_(p, q)]
    D = S[np.ix_(q, q)]
    # Two primal and 18 dual right-hand sides on the retained system.
    factor = lu_factor(A)
    sol = lu_solve(factor, np.column_stack([F[p], C[:, p].T]))
    y, dual = sol[:, :2], sol[:, 2:]
    coarse = H+C[:, p] @ y
    R, M = F[q]-B.T @ y, C[:, q]-dual.T @ B
    U, alpha = _upper(records, m, q)
    if np.min(D.diagonal()) <= 0. or alpha <= 0.:
        raise ArithmeticError("degenerate trace block")
    w = 1./D.diagonal()
    # K <= D. Completing a square yields 2W-W D W <= K^{-1} <= U.
    lower = np.diag(2.*w)-w[:, None]*D*w[None, :]
    middle, radius = .5*(U+lower), .5*(U-lower)
    centered = coarse+M @ (middle @ R)
    energy_bound = largest(R.T @ U @ R)
    energy_scalar = opnorm(R)**2/alpha
    zone, constants = {}, {}
    for key, idx in SECTORS.items():
        gamma = max(records[i][2] for i in idx[::2]//2)
        constants[key] = gamma
        zone[key] = dict(local=float(np.sqrt(gamma*energy_bound)),
                         dual=_product_bound(M[idx], R, U),
                         centered=_product_bound(M[idx], R, radius))
    # Fixed trial corrections, no tolerance-based or full complementary solve.
    # K times a two-column vector uses the same coarse factorization.
    def apply(z):
        return D @ z-B.T @ lu_solve(factor, B @ z)

    trial = np.zeros_like(R)
    updates = {}
    h, previous = R, None
    for j in range(1, 5):
        z = U @ h
        rho = np.sum(h*z, axis=0)
        direction = z if previous is None else z+direction*(rho/previous)
        action = apply(direction)
        divisor = np.sum(direction*action, axis=0)
        if np.min(divisor) <= 0. or np.min(rho) <= 0.:
            raise ArithmeticError("degenerate residual direction")
        trial += direction*(rho/divisor)
        previous = rho
        h = R-apply(trial)
        if j in (1, 2, 4):
            tag = f"lift{j}"
            updates[tag] = coarse+M @ trial
            for key, idx in SECTORS.items():
                zone[key][tag] = _product_bound(M[idx], h, U)
    updates["local4"] = updates["lift4"]
    corrected_energy = largest(h.T @ U @ h)
    for key in SECTORS:
        zone[key]["local4"] = float(np.sqrt(constants[key]*corrected_energy))
    report = dict(alpha=alpha, size_retained=len(p), size_missing=len(q),
                  retained_res=float(np.linalg.norm(A @ y-F[p])/np.linalg.norm(F[p])),
                  omitted_res=float(np.linalg.norm(R)/np.linalg.norm(F)),
                  inverse_residual=max(k[3] for k in records), local_pad=max(k[4] for k in records),
                  energy_upper=energy_bound, energy_scalar=energy_scalar,
                  corrected_energy_upper=corrected_energy, zone=zone)
    return dict(coarse=coarse, centered=centered, report=report, **updates)



def radius(diag, mask, mean=False, coarse=False):
    """Bound the matrix 2-norm of a stacked or averaged masked response error."""
    mask = np.asarray(mask)
    gamma = diag["gamma"]
    if mask.dtype != bool or mask.shape != gamma.shape or not mask.any():
        raise ValueError("expected a nonempty boolean cell mask")
    values = gamma[mask]
    constant = values.sum()/len(values)**2 if mean else values.max()
    energy = diag["coarse_energy_upper" if coarse else "energy_upper"]
    return float(np.sqrt(constant*energy))


def _bounded_blocks(micro, cap, sid, params, m, r, cache):
    from .grid_alignment import _fill
    n = len(sid)
    size = float(cap.DOMAIN_SIZE_MM) if cap is not None else None
    groups = {}
    params = params.reshape(-1, 9)
    for k, kind in enumerate(sid.ravel()):
        key = ("limit", n, size, m, r, int(kind), params[k].tobytes())
        groups.setdefault(key, []).append(k)
    result = [None]*(n*n)
    lp = np.r_[np.arange(4*m).reshape(4, m)[:, :r].ravel(),
               np.arange(4*m, 8*m-4).reshape(4, m-1)[:, :r-1].ravel(),
               np.arange(8*m-4, 8*m+5)]
    lq = np.setdiff1d(np.arange(8*m+5), lp)
    for key, cells in groups.items():
        bucket, packed = cache.setdefault(key, ({}, {}))
        kind, p = key[-2], params[cells[0]]
        if cap is None:
            block = None if 0 in packed else op._block(micro, kind, p, m, m)
            full = [block]*len(cells)
        else:
            full, _ = _fill(micro, n, m, m, size, kind, p, cells, bucket)
        for i, block in zip(cells, full, strict=True):
            key_id = 0 if cap is None else id(block)
            if key_id not in packed:
                inv, gamma, err, pad = local_inverse(block)
                H = inv[np.ix_(lq-1, lq-1)]
                alpha = 1./np.linalg.norm(H, np.inf)
                A = block[0][np.ix_(lp, lp)]
                B = block[0][np.ix_(lp, lq)]
                B[-1] = 0.
                D = block[0][np.ix_(lq, lq)]
                packed[key_id] = (A, B, D, H, gamma, alpha, err, pad,
                                     block[1][lp], block[1][lq], block[2], block[3])
            result[i] = packed[key_id]
    return result, lq


def solve_bounded(micro, cap, sid, params, m, r, cache, *, steps=4):
    """Matrix-free missing-mode correction and local bounds, no fine global solve.

    Supply cap=None for unaligned tiles or cap.DOMAIN_SIZE_MM for world alignment.
    Use a dedicated cache per geometry implementation. The returned field is
    corrected. diag['coarse'] holds the field before any corrections. Pass diag
    to radius() for a spectral error bound on any nonempty observation mask.
    """
    from scipy import sparse
    from scipy.sparse.linalg import splu
    sid, params = np.asarray(sid), np.asarray(params, dtype=float)
    n = len(sid)
    if (not n or sid.shape != (n, n) or params.shape != (n, n, 9)
            or not np.isin(sid, np.arange(6)).all() or not np.isfinite(params).all()
            or (params[..., :2] <= 0).any()):
        raise ValueError("invalid TOMAS geometry")
    if not (all(isinstance(i, (int, np.integer)) for i in (m, r, steps))
            and m >= 4 and 1 <= r < m and steps >= 0):
        raise ValueError("expected m >= 4, 1 <= r < m, steps >= 0")
    rec, lq = _bounded_blocks(micro, cap, sid, params, m, r, cache)
    ids, i, j, size = op._indices(n, r)
    idx = np.unique(op._indices(n, m)[0][:, lq], return_inverse=True)[1].reshape(n*n, -1)
    weight = 1./np.bincount(idx.ravel())
    a, b = ids[:, i], ids[:, j]
    data = np.stack([s[0][i, j] for s in rec])
    upper = sparse.coo_matrix((data.ravel(), (np.minimum(a, b).ravel(), np.maximum(a, b).ravel())),
                              shape=(size, size)).tocsr()
    del a, b, data
    cp, cq = np.stack([s[8] for s in rec]), np.stack([s[9] for s in rec])
    base = np.stack([s[10] for s in rec])
    rhs, omitted = np.zeros((size, 2)), np.zeros((len(weight), 2))
    np.add.at(rhs, ids, cp)
    np.add.at(omitted, idx, cq)
    alpha = np.zeros(len(weight))
    np.add.at(alpha, idx, np.array([s[5] for s in rec])[:, None])

    def majorant(h):
        z = np.zeros_like(h)
        local = (weight[:, None]*h)[idx]
        for k, s in enumerate(rec):
            z[idx[k]] += s[3] @ local[k]
        return weight[:, None]*z

    def transpose(y):
        z = np.zeros_like(omitted)
        for k, s in enumerate(rec):
            z[idx[k]] += s[1].T @ y[ids[k]]
        return z

    def extend(z):
        load, out = np.zeros_like(rhs), np.zeros_like(omitted)
        for k, s in enumerate(rec):
            tile = z[idx[k]]
            load[ids[k]] += s[1] @ tile
            out[idx[k]] += s[2] @ tile
        x = backsolve(load)
        return out-transpose(x), x

    def field(y):
        return base+cp.transpose(0, 2, 1) @ y[ids]

    solver = None
    if size < SMALL_SYSTEM:
        backsolve = splu((upper+upper.T-sparse.diags(upper.diagonal())).tocsc()).solve
    else:
        try:
            import pypardiso
            solver = pypardiso.PyPardisoSolver(mtype=-2)

            def backsolve(b):
                return solver.solve(upper, np.asfortranarray(b))
        except ImportError as exc:
            if size <= 20000:
                backsolve = splu((upper+upper.T-sparse.diags(upper.diagonal())).tocsc()).solve
            else:
                raise ModuleNotFoundError(
                    f"pypardiso (Intel MKL) is required for large-scale R6 residual lifting (size={size})."
                ) from exc

    try:
        if solver is not None:
            solver.factorize(upper)
        y = backsolve(rhs)
        residual = upper @ y+upper.T @ y-upper.diagonal()[:, None]*y-rhs
        rel = float(np.linalg.norm(residual)/np.linalg.norm(rhs))
        if not rel < 1.e-7:
            raise ArithmeticError("coarse interface residual too large")
        R = omitted-transpose(y)
        initial = majorant(R)
        bound = largest(R.T @ initial)
        trial, h = np.zeros_like(R), R.copy()
        previous = None
        for step in range(steps):
            t = initial if not step else majorant(h)
            rho = np.sum(h*t, axis=0)
            active = rho > max(1.e-30*bound, 0.)
            if not active.any():
                break
            beta = None if not step else np.divide(rho, previous, out=np.zeros(2), where=previous > 0.)
            direction = t if not step else t+direction*beta
            direction[:, ~active] = 0.
            action, _ = extend(direction)
            divisor = np.sum(direction*action, axis=0)
            if np.min(divisor[active]) <= 0.:
                raise ArithmeticError("nonpositive missing-mode energy")
            scale = np.divide(rho, divisor, out=np.zeros(2), where=active)
            trial += direction*scale
            h -= action*scale
            previous = rho
        # Recompute residual independently to avoid accumulated recurrence drift.
        action, x = extend(trial) if steps else (np.zeros_like(R), np.zeros_like(y))
        h = R-action
        energy = largest(h.T @ majorant(h))
        u = field(y-x)+cq.transpose(0, 2, 1) @ trial[idx]
    finally:
        if solver is not None:
            solver.free_memory(everything=True)
    if not (energy >= 0. and bound >= 0. and np.isfinite(u).all()):
        raise ArithmeticError("invalid response")
    diag = dict(coarse=field(y).reshape(n, n, 2, 2), gamma=np.array([s[4] for s in rec]).reshape(n, n),
                energy_upper=energy, coarse_energy_upper=bound, alpha=float(alpha.min()),
                rel_res=rel, altered_cells=sum(bool(any(s[11][:2])) for s in rec),
                sealed_pressure_points=sum(s[11][2] for s in rec),
                inverse_residual=max(s[6] for s in rec), local_pad=max(s[7] for s in rec),
                size_retained=size, size_missing=len(weight), unique_blocks=len({id(s) for s in rec}))
    return u.reshape(n, n, 2, 2), diag


def metrics(u, bg):
    outer, core = SECTORS.values()
    b = bg[outer]
    eig, v = np.linalg.eigh(b.T @ b)
    e = opnorm((u[outer]-b) @ (v/np.sqrt(eig)))
    c = u[core] @ np.linalg.inv(bg[core])
    j = opnorm(c-np.eye(2))
    return dict(E=e, J=j, L=float(np.hypot(e, j)), core_norm=opnorm(c))


def certify(candidate, background, method):
    """A missing positive denominator means abstention, never a small bound."""
    name = "coarse" if method in ("local", "dual") else method
    u, bg = candidate[name], background[name]
    met = metrics(u, bg)
    denominators, bounds = [], []
    for zone, idx in SECTORS.items():
        du = candidate["report"]["zone"][zone][method]
        db = background["report"]["zone"][zone][method]
        minimum = float(np.linalg.svd(bg[idx], compute_uv=False)[-1])-db
        denominators.append(minimum)
        factor = 1.+met["E"] if zone == "outer" else met["core_norm"]
        bounds.append((du+factor*db)/minimum if minimum > 0 else None)
    value = None if min(denominators) <= 0 else float(np.hypot(*bounds))
    return dict(predicted=met, denominator=denominators, bound_E=bounds[0],
                bound_J=bounds[1], bound_L=value)


def forecast(m, cache, orders=ORDERS, cases=CASES):
    """No full global reference enters the estimation path."""
    records = {name: blocks(name, m, cache) for name in cases}
    all_orders = {}
    for r in orders:
        panel = {name: estimate(row, m, r) for name, row in records.items()}
        for row in panel.values():
            row["certificates"] = {method: certify(row, panel["background"], method)
                                   for method in METHODS}
        all_orders[r] = panel
    return all_orders


def check_stability(records, m, r):
    """Expensive retrospective eigenvalue test, never called by forecast()."""
    S = gr._assemble([row[0] for row in records], m)[0]
    p = gr.embedding(N, m, r)
    q = np.setdiff1d(np.arange(len(S)), p)
    A, B = S[np.ix_(p, p)], S[np.ix_(p, q)]
    K = S[np.ix_(q, q)]-B.T @ solve(A, B, assume_a="sym")
    return float(eigvalsh(K, subset_by_index=[0, 0])[0])


def validate(m, predictions, cache):
    records = {name: blocks(name, m, cache) for name in CASES}
    exact = {}
    for phase, tiles in records.items():
        field, _ = op._global([t[0] for t in tiles], N, m)
        exact[phase] = field.reshape(-1, 2)
    truth = {k: metrics(x, exact["background"]) for k, x in exact.items()}
    rows = {}
    for r, panel in predictions.items():
        for phase, prediction in panel.items():
            ref = truth[phase]
            report = prediction["report"]
            high = exact[phase]
            energy = largest((high-prediction["coarse"]).reshape(-1, 2, 2).sum(axis=0))
            if min(report["energy_upper"], report["energy_scalar"]) < energy-1.e-12:
                raise ArithmeticError("underestimated energy")
            actual = dict(energy=energy, output={}, loss={})
            if r == 6:
                actual["lambda_min"] = check_stability(records[phase], m, r)
                if report["alpha"] > actual["lambda_min"]+1.e-10:
                    raise ArithmeticError("stability lower bound failed")
            for method, cert in prediction["certificates"].items():
                key = "coarse" if method in ("local", "dual") else method
                errors = {}
                for zone, idx in SECTORS.items():
                    miss = opnorm((high-prediction[key])[idx])
                    if miss > report["zone"][zone][method]+1.e-11:
                        raise ArithmeticError("underestimated output error")
                    errors[zone] = miss
                actual["output"][method] = errors
                for k in ("E", "J", "L"):
                    bound = cert["bound_"+k]
                    delta = abs(ref[k]-cert["predicted"][k])
                    if bound is not None and delta > bound+1.e-10:
                        raise ArithmeticError("underestimated normalized error")
                actual["loss"][method] = float(delta)
            rows[f"{phase}_r{r}"] = dict(estimate=report, certificates=prediction["certificates"],
                                         observed=actual)
    return dict(truth=truth, rows=rows)


def summary(meshes):
    """Equal weight across preassigned held-out shapes and meshes."""
    from itertools import combinations
    aggregate = {}
    for r in ORDERS:
        scores = {}
        for method in METHODS:
            coverage = correct = certified = 0
            error, upper, effect, raw_effect = [], [], [], []
            for result in meshes.values():
                intervals = {}
                for phase in HOLDOUT:
                    row = result["rows"][f"{phase}_r{r}"]
                    cert = row["certificates"][method]
                    delta = row["observed"]["loss"][method]
                    value, bound = cert["predicted"]["L"], cert["bound_L"]
                    error.append(delta)
                    for zone in SECTORS:
                        b = row["estimate"]["zone"][zone][method]
                        raw_effect.append(b/row["observed"]["output"][method][zone])
                    if bound is not None:
                        coverage += 1
                        upper.append(bound)
                        effect.append(bound/delta)
                        intervals[phase] = (value-bound, value+bound)
                for a, b in combinations(intervals, 2):
                    lo, hi = intervals[a], intervals[b]
                    if lo[1] < hi[0] or hi[1] < lo[0]:
                        certified += 1
                        correct += int((lo[1] < hi[0]) ==
                                       (result["truth"][a]["L"] < result["truth"][b]["L"]))
            if correct != certified:
                raise ArithmeticError("wrong certified ordering")
            median = lambda x: float(np.median(x)) if x else None
            scores[method] = dict(finite=coverage, total=len(error), error=median(error),
                                  bound=median(upper), effectivity=median(effect),
                                  raw_effectivity=median(raw_effect), certified=certified,
                                  correct=correct, pairs=len(meshes)*len(HOLDOUT)*(len(HOLDOUT)-1)//2)
        aggregate[str(r)] = scores
    return aggregate


def study():
    import hashlib
    start = perf_counter()
    # Build all estimates first, then hash the frozen scalars and vectors.
    forecasts = {m: forecast(m, {}) for m in MESHES}
    encoded = json.dumps(forecasts, default=lambda v: v.tolist(), sort_keys=True, allow_nan=False)
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    estimate_sec = perf_counter()-start
    print("frozen", digest, estimate_sec, flush=True)
    start = perf_counter()
    meshes = {str(m): validate(m, forecasts[m], {}) for m in MESHES}
    return dict(holdout=HOLDOUT, orders=ORDERS, forecast_sha256=digest, forecast_sec=estimate_sec,
                verification_sec=perf_counter()-start, summary=summary(meshes), meshes=meshes)


if __name__ == "__main__":
    results = study()
    (DATA/"limit_residual.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n",
                                               encoding="utf8")
    for r, row in results["summary"].items():
        for name, stats in row.items():
            print(r, name, stats)
