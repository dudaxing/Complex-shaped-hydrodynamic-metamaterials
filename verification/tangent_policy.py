"""Exactly budgeted R6 sampling using layout differences and response gradients."""
import numpy as np
from scipy.special import softmax, logsumexp

from .grid_policy import losses, risk
from .limit_search import extend, weights
from .tangent_model import kernel

POLICIES = ("flat", "secant", "active")
BUDGET = 22  # includes one uniform reference on each grid
GRIDS = (20, 25, 30)


def gram(index, z20, pilots):
    x = z20-z20[0]
    sigma2 = max(1.e-16, float((x[pilots]**2).sum()/2))
    g = np.stack([kernel(i, d, index, x, sigma2) for i, d in zip(index, x, strict=True)])
    return g-g[:1]-g[:, :1]+g[0, 0]


def transfer(k, z, known, flat=False):
    """Fit path-integrated mixed differences and return their projection residual Gram."""
    use = np.flatnonzero(known)[1:]
    base = z[0]+(z[1, 0]-z[0, 0])
    if flat:
        pred = base.copy()
        residual = np.diag((~known).astype(float))
    else:
        alpha = k[:, use]@np.linalg.pinv(k[np.ix_(use, use)], hermitian=True, rcond=1.e-12)
        pred = base+np.einsum("ij,jab->iab", alpha, z[1, use]-base[use])
        residual = k-alpha@k[use, :]
        residual = .5*(residual+residual.T)
        if residual.diagonal().min() < -1.e-8:
            raise ArithmeticError("invalid Schur variance")
        residual[known] = residual[:, known] = 0.
    pred[known] = z[1, known]
    return pred, residual


def gradients(y, goal):
    """Frobenius gradient of the two-block loss, or a fixed subgradient at a tie."""
    grad = np.empty_like(y)
    squares = np.zeros(y.shape[:2])
    for part, b in ((slice(None, -2), y[..., :-2, :]), (slice(-2, None), y[..., -2:, :]-goal)):
        val, vec = np.linalg.eigh(np.swapaxes(b, -1, -2)@b)
        top = vec[..., -1:]
        grad[..., part, :] = (b@top)@np.swapaxes(top, -1, -2)
        squares += np.maximum(val[..., -1], 0.)
    return grad/np.maximum(np.sqrt(squares), 1.e-15)[..., None, None]


def smooth(cost, tau):
    a = cost/tau
    d = a+logsumexp(-a, axis=1, keepdims=True)
    return tau*logsumexp(d, axis=0), softmax(d, axis=0), softmax(-a, axis=1)


def pullback(grad, outer, inner, g, column):
    """Sensitivity of every smooth regret to a vector observation at grid g."""
    out = 0.
    for s, coef in ((g, 1.), (3, weights()[g])):
        d = column[:, None, None]*grad[s]
        common = np.einsum("i,ijk->jk", inner[s], d)
        out = out+coef*outer[s, :, None, None]*(d-common)
    return out


def priorities(y, goal, cost, known, gram, residuals, pilots):
    """Weighted dispersion of challenger sensitivities; no MAC accuracy assumption."""
    tau = max(1.e-9, .05*float(np.median(cost)))
    risk_soft, outer, inner = smooth(cost, tau)
    pi = .9*softmax(-risk_soft[1:]/tau)+.1/(len(risk_soft)-1)
    out = np.full(known.shape, -np.inf)
    grad = gradients(y, goal)
    for g in (1, 2):
        c = residuals[g]
        a = y[g, pilots]-y[0, pilots]-(y[g, 0]-y[0, 0])
        scale2 = max(1.e-18, float((a*a).sum()/max(1.e-12, gram.diagonal()[pilots].sum())))
        for i in np.flatnonzero(~known[g]):
            v = c[i, i]
            if v <= 1.e-12:
                out[g, i] = 0.
                continue
            q = pullback(grad, outer, inner, g, c[:, i]/np.sqrt(v))[1:]
            q -= np.einsum("j,jab->ab", pi, q)
            out[g, i] = scale2*float(pi@(q*q).sum(axis=(1, 2)))
    return out


def choose(h0, goal, index, pilots, policy, fetch, budget=BUDGET):
    if policy not in POLICIES:
        raise ValueError(policy)
    n = len(index)
    if sorted(pilots)[0] != 0 or len(set(pilots)) != 3 or not n+9 <= budget <= 3*n+3:
        raise ValueError("invalid pilots or budget")
    z = np.full((3, n, *h0.shape), np.nan)
    known = np.zeros((3, n), bool)
    for g in range(3):
        for i in (range(n) if g == 0 else pilots):
            z[g, i] = fetch(g, i)
            known[g, i] = True
    k = gram(index, z[0], pilots)
    steps = []
    while True:
        hat = z.copy()
        residuals = {}
        for g in (1, 2):
            hat[g], residuals[g] = transfer(k, z[[0, g]], known[g], policy == "flat")
        y = extend(h0+(hat-z[0, 0]))
        cost = losses(y, goal)
        r = risk(cost, "robust")
        j = 1+int(r[1:].argmin())
        step = dict(count=int(known.sum())+3, j=j, losses=cost.tolist(), risk=r.tolist())
        steps.append(step)
        if step["count"] == budget:
            break
        if policy == "active":
            scores = priorities(y, goal, cost, known, k, residuals, pilots)
            g, i = map(int, np.unravel_index(scores.argmax(), known.shape))
            step["value"] = float(scores[g, i])
        else:
            i = min(np.flatnonzero(~known.all(axis=0)), key=lambda a: (r[a], a))
            pr = cost[:3, i]-cost[:3].min(axis=1)+weights()*.10*np.median(cost[:3])
            g = int(np.argmax(np.where(known[:, i], -np.inf, pr)))
            i = int(i)
        if known[g, i]:
            raise AssertionError("duplicate acquisition")
        step["query"] = [g, i]
        z[g, i] = fetch(g, i)
        known[g, i] = True
    return j, hat, steps
