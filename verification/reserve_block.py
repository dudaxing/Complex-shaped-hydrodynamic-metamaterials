"""Finite single-tile and joint R6 changes via an augmented block Krylov projection."""
from time import perf_counter
import numpy as np
from scipy import sparse
from .fab_adjoint import assemble, describe


def _basis(z, previous):
    # Two passes against the existing local basis. Complete deficient blocks
    # deterministically, without changing the number of RHS in an arm.
    x = z.copy()
    for _ in range(2):
        x -= previous @ (previous.T @ x)
    q, s, _ = np.linalg.svd(x, full_matrices=False)
    k = int(np.sum(s > 1.e-12*max(np.linalg.norm(z), 1.e-20)))
    q = q[:, :k]
    while q.shape[1] < 2:
        w = np.column_stack([previous, q])
        j = np.argmin(np.sum(w**2, axis=1))
        v = np.eye(len(x))[:, j]
        for _ in range(2):
            v -= w @ (w.T @ v)
        q = np.column_stack([q, v/np.linalg.norm(v)])
    return q


def _solve(columns, upper):
    """One sparse factorization. Return block operator, columns and residuals."""
    solver = None
    if upper.shape[0] < 4000:
        lu = sparse.linalg.splu((upper+upper.T-sparse.diags(upper.diagonal())).tocsc())
        solve = lu.solve
    else:
        import pypardiso
        solver = pypardiso.PyPardisoSolver(mtype=-2)
        solver.factorize(upper)

        def solve(b):
            return solver.solve(upper, np.asfortranarray(b))

    diag = upper.diagonal()
    X, F, AX, peak = [], [], [], 0.
    try:
        step = next(columns)
        while step is not None:
            y = solve(step)
            ay = upper@y+upper.T@y-diag[:, None]*y
            rel = np.linalg.norm(ay-step, axis=0)/np.maximum(np.linalg.norm(step, axis=0), 1.e-14)
            if not np.all(rel < 1.e-7):
                raise ArithmeticError(f"R6 block solve failed {rel}")
            peak = max(peak, float(max(rel)))
            X.append(y)
            F.append(step)
            AX.append(ay)
            step = columns.send(y)
    finally:
        if solver is not None:
            solver.free_memory(everything=True)
    return np.hstack(X), np.hstack(F), np.hstack(AX), peak


def _projection(lib, cur, edits, depth, n, r):
    S, d, B = (a[cur] for a in lib)
    ids, upper, f = assemble(S, d, n, r)
    sites, dest = edits.T
    rows = ids[sites]
    ds, dd, db = [a[dest]-a[cur[sites]] for a in lib]
    k, width = rows.shape

    def columns():
        y = yield f
        trial = dd-ds@y[rows]
        Q = np.zeros((k, width, 2*depth))
        for h in range(depth):
            rhs = np.zeros((len(f), 2*k))
            for i, index in enumerate(rows):
                q = _basis(trial[i], Q[i, :, :2*h])
                Q[i, :, 2*h:2*h+2] = q
                rhs[index, 2*i:2*i+2] = q
            p = yield rhs
            if h+1 < depth:
                for i, index in enumerate(rows):
                    trial[i] = ds[i] @ p[index, 2*i:2*i+2]
        yield None

    Z, F, AZ, residual = _solve(columns(), upper)
    y = Z[:, :2]
    base = B+d.transpose(0, 2, 1)@y[ids]
    D = Z.T@AZ
    D = .5*(D+D.T)
    response = np.einsum("nwi,nwj->nij", d, Z[ids], optimize=True)
    local = Z[rows]
    delta = local.transpose(0, 2, 1)@ds@local
    rhs = local.transpose(0, 2, 1)@(dd-ds@y[rows])
    # Interaction terms for a selected group use exactly its own local bases,
    # not the bases of unrelated alternatives.
    def update(group, stages):
        g = list(group)
        ii = np.r_[0, 1, (2+2*k*np.arange(stages)[:, None, None]+
                          2*np.array(g)[None, :, None]+np.arange(2)).ravel()]
        M = (D+delta[g].sum(axis=0))[np.ix_(ii, ii)]
        a = np.linalg.solve(M, rhs[g].sum(axis=0)[ii])
        coeff = np.zeros((D.shape[0], 2))
        coeff[ii] = a
        updated = y[rows[g]]+local[g]@coeff
        values = base+response@coeff
        values[sites[g]] += db[g]+dd[g].transpose(0, 2, 1)@updated
        # Actual global residual includes the finite-precision solve defects.
        fp = f.copy()
        np.add.at(fp, rows[g], dd[g])
        error = fp-AZ[:, :2]-AZ@coeff
        np.add.at(error, rows[g], -(ds[g]@updated))
        rel = np.linalg.norm(error, axis=0)/np.maximum(np.linalg.norm(fp, axis=0), 1.e-14)
        if not np.isfinite(rel).all():
            raise ArithmeticError("Nonfinite projected residual")
        return values, float(max(rel))

    return base, update, residual, F.shape[1]


def predict(lib, cur, scenarios, obsdata, edits, groups, offset, depth=3, n=50, r=6):
    """Return (group, scenario, seven observations) and auditable cost counters."""
    t0 = perf_counter()
    edits = np.asarray(edits)
    if (edits.ndim != 2 or edits.shape[1] != 2 or not np.issubdtype(edits.dtype, np.integer)
            or len(edits) == 0 or np.any(edits < 0) or np.max(edits[:, 0]) >= len(cur)
            or np.max(edits[:, 1]) >= len(lib[0]) or len(set(edits[:, 0])) != len(edits)
            or np.any(cur[edits[:, 0]] == edits[:, 1]) or not 1 <= depth <= 4*r+2):
        raise ValueError("Invalid edit menu")
    groups = [tuple(g) for g in groups]
    if (not groups or any(not g or len(set(g)) != len(g) or min(g) < 0 or max(g) >= len(edits)
                          or not np.issubdtype(np.asarray(g).dtype, np.integer) for g in groups)):
        raise ValueError("Group contains invalid edit indices")
    _, update, residual, count = _projection(lib, cur, edits, depth, n, r)
    pred, defects = [], []
    for g in groups:
        raw, err = update(g, depth)
        u = raw if offset is None else raw+np.asarray(offset).reshape(-1, 2, 2)
        pred.append([describe(u, bg, h, gap, *obsdata, False)[0] for h, gap, bg in scenarios])
        defects.append(err)
    pred = np.array(pred)
    if not pred.size or not np.isfinite(pred).all():
        raise ArithmeticError("Invalid finite-change observations")
    return pred, dict(residual=residual, projected=max(defects), columns=count, seconds=float(perf_counter()-t0))
