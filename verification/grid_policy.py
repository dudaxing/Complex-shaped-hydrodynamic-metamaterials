"""Response-level grid transfer and two-observation decisions (no fine MAC access)."""
import numpy as np

from .neighbor_fields import norms

MESHES = (20, 25, 30)
METHODS = ("legacy", "fine", "mean", "worst", "robust")


def transport(z, h0):
    """z[mesh,candidate,observation,load], one measured M20 field h0."""
    z = np.asarray(z, dtype=float)
    if z.ndim != 4 or z.shape[0] != 3 or z.shape[1] < 2 or z.shape[-1] != 2:
        raise ValueError("expected three grids and at least two two-load fields")
    if h0.shape != z.shape[2:] or not (np.isfinite(z).all() and np.isfinite(h0).all()):
        raise ValueError("incompatible response data")
    return h0+(z-z[0, 0])


def losses(y, goal):
    return np.array([[norms(f, goal)["L"] for f in grid] for grid in y])


def regret(values):
    return values-values.min(axis=1, keepdims=True)


def risk(values, method):
    """Unnormalised additive losses and, for robust, worst grid regret."""
    if method == "legacy":
        return values[0]
    if method == "fine":
        return values[-1]
    if method == "mean":
        return values.mean(axis=0)
    if method == "worst":
        return values.max(axis=0)
    if method == "robust":
        return regret(values).max(axis=0)
    raise ValueError(method)


def propose(values, method):
    # Lower menu index breaks ties. Always challenge the incumbent once.
    return 1+int(np.argmin(risk(values, method)[1:]))


def decide(z, h0, goal, method, observe):
    """Only the proposed challenger's M20 response may be requested from observe."""
    y = transport(z, h0)
    pre = losses(y, goal)
    j = propose(pre, method)
    h1 = observe(j)
    if h1.shape != h0.shape or not np.isfinite(h1).all():
        raise ValueError("invalid M20 response")
    y[:, j] = h1+(z[:, j]-z[0, j])
    post = losses(y, goal)
    score = risk(post, method)
    i = j if score[j] <= score[0] else 0
    return dict(proposal=j, selected=i, updated=post[:, j].tolist(), scores=score.tolist(),
                predicted=post[:, i].tolist())


def box_regret(lower, upper):
    """Exact worst regret for independent loss intervals, including self ties."""
    if lower.shape != upper.shape or not np.all(lower <= upper):
        raise ValueError("inconsistent loss intervals")
    gap = upper[:, :, None]-lower[:, None, :]
    i = np.arange(lower.shape[1])
    gap[:, i, i] = 0.
    return gap.max(axis=(0, 2))
