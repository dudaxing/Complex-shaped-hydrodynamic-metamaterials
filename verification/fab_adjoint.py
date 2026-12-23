"""Exact differential of the condensed R6 observation for discrete tile proposals."""
import numpy as np
from scipy import sparse
from .port_operator import _indices
from .tol_response import couple


def assemble(S, d, n=50, r=6):
    ids, i, j, size = _indices(n, r)
    rhs = np.zeros((size, 2))
    np.add.at(rhs, ids, d)
    a, b = ids[:, i], ids[:, j]
    upper = sparse.coo_matrix((S[:, i, j].ravel(), (np.minimum(a, b).ravel(),
                              np.maximum(a, b).ravel())), shape=(size, size)).tocsr()
    return ids, upper, rhs


def gap_factors(u, depth, gap):
    """Return P,Z such that dQ_i = D du_i P + Z_i mean(du) P."""
    eye = np.eye(2)
    if not gap:
        return eye, np.zeros_like(u)
    alpha, lam = (gap/depth)**3, 12/depth**2
    k = u.mean(axis=0)
    R = np.linalg.inv(eye-alpha*lam*k)
    c = lam*gap**3/12
    return (1-alpha)*R, (depth*u-c*k)@(alpha*lam*R)-c*eye


def describe(u, b, depth, gap, core, outer, target, gradient):
    """Seven outputs: symmetric exterior Gram, then row-major core residual."""
    U = couple(u.reshape(-1, 1, 2, 2), depth, gap).reshape(-1, 2, 2)
    B = couple(b.reshape(-1, 1, 2, 2), depth, gap).reshape(-1, 2, 2)
    bg = B[outer].reshape(-1, 2)
    eig, V = np.linalg.eigh(bg.T@bg)
    W = (V/np.sqrt(eig))@V.T
    H = np.linalg.inv(B[core].mean(axis=0))
    R = (U[outer]-B[outer])@W
    G = R.reshape(-1, 2).T@R.reshape(-1, 2)
    C = U[core].mean(axis=0)@H-target
    obs = np.r_[G[0, 0], G[0, 1], G[1, 1], C.ravel()]
    if not gradient:
        return obs, None
    # Each functional is a 2-by-2 weight per tile on the raw pressure solution.
    T = np.zeros((len(u), 7, 2, 2))
    for a, (i, j) in enumerate(((0, 0), (0, 1), (1, 1))):
        T[outer, a] = (R[:, :, i, None]*W[:, j]+R[:, :, j, None]*W[:, i])
    for a in range(4):
        i, j = divmod(a, 2)
        T[core, a+3, i, :] = H[:, j]/core.sum()
    P, Z = gap_factors(u, depth, gap)
    pull = (depth*T+np.einsum("nji,najk->aik", Z, T)[None]/len(u))@P.T
    return obs, pull


def swap_derivatives(cur, moves, lib, y, lam, T):
    """Contract local changes with the primal and seven adjoint pairs in batches."""
    S, d, B = lib
    pos, dst = moves.T
    results = []
    for start in range(0, len(pos), 160):
        cells, b = pos[start:start+160], dst[start:start+160]
        a = cur[cells]
        dy = (d[b]-d[a])
        primal = y[cells]
        # dB and dd^T y at fixed interface vector.
        du = B[b]-B[a]+dy.transpose(0, 2, 1)@primal
        rhs = dy-(S[b]-S[a])@primal
        results.append(np.einsum("naij,nij->na", T[cells], du)
                       +np.einsum("niaj,nij->na", lam[cells], rhs))
    return np.concatenate(results)


def evaluate(lib, cur, scenarios, obsdata, moves=None, offset=None, n=50, r=6):
    """One factorization, two primal columns and optional adjoint right-hand sides."""
    S, d, B = (a[cur] for a in lib)
    ids, upper, rhs = assemble(S, d, n, r)
    solver = None
    if upper.shape[0] < 4000:
        lu = sparse.linalg.splu((upper+upper.T-sparse.diags(upper.diagonal())).tocsc())

        def solve(b):
            return lu.solve(b)
    else:
        import pypardiso
        solver = pypardiso.PyPardisoSolver(mtype=-2)
        solver.factorize(upper)

        def solve(b):
            return solver.solve(upper, np.asfortranarray(b))
    diag = upper.diagonal()
    residuals = []

    def checked(b):
        x = solve(b)
        diff = upper@x+upper.T@x-diag[:, None]*x-b
        rel = np.linalg.norm(diff, axis=0)/np.maximum(np.linalg.norm(b, axis=0), 1.e-14)
        if not np.all(rel < 1.e-7):
            raise ArithmeticError(f"Bad R6 or adjoint residual {rel}")
        residuals.append(float(max(rel)))
        return x

    try:
        y = checked(rhs)[ids]
        raw = B+d.transpose(0, 2, 1)@y
        u = raw if offset is None else raw+offset
        values, directions = [], []
        for depth, gap, bg in scenarios:
            obs, T = describe(u, bg, depth, gap, *obsdata, moves is not None)
            values.append(obs)
            if moves is not None:
                L = np.zeros((len(rhs), 14))
                np.add.at(L, ids, (d@T.transpose(0, 2, 1, 3).reshape(n*n, 2, 14)))
                lam = checked(L).reshape(len(L), 7, 2)[ids]
                directions.append(swap_derivatives(cur, moves, lib, y, lam, T))
        return raw, np.stack(values), np.array(directions), max(residuals)
    finally:
        if solver is not None:
            solver.free_memory(everything=True)


def loss2(a):
    """Analytic largest eigenvalues for the two 2x2 Grams. Supports batches."""
    def largest(x, y, z):
        return .5*(x+z+np.hypot(x-z, 2*y))

    x, y, z, p, q, r, s = np.moveaxis(a, -1, 0)
    return np.maximum(largest(x, y, z), 0.)+largest(p*p+r*r, p*q+r*s, q*q+s*s)
