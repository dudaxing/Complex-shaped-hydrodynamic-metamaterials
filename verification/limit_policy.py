"""Adaptive R6 proposal and post-measurement decisions, no MAC labels at fine grids."""
import numpy as np

from .grid_policy import box_regret, losses, risk
from .limit_search import extend, weights

RELATIVE = .10
CAP = 4


def intervals(y, error, goal):
    """Absolute field radii in the two block spectral norms combined in quadrature."""
    predicted = losses(extend(y), goal)
    widths = extend(error)
    return predicted, np.maximum(0., predicted-widths), predicted+widths


def enclosure(lo, hi):
    # Self comparisons are exactly zero. All row minima still include the anchor.
    n = lo.shape[1]
    diff = lo[:, :, None]-hi[:, None, :]
    diff[:, np.arange(n), np.arange(n)] = 0.
    return diff.max(axis=(0, 2)), box_regret(lo, hi)


def objective(table, mode):
    data = table[:3] if mode in ("shared", "all") else table
    return risk(data, "legacy" if mode == "legacy" else "robust")


def propose(h0, goal, fetch, mode, count=7, cap=CAP):
    """fetch(g,i) maps a grid index and row to one R6 field, including background."""
    if mode not in ("legacy", "shared", "all", "screen", "phase"):
        raise ValueError(mode)
    base = np.stack([fetch(0, i) for i in range(count)])
    if mode == "legacy":
        shift = np.zeros((3, *base[0].shape))
    else:
        shift = np.stack([fetch(g, 0)-base[0] for g in range(3)])
    z = base[None]+shift[:, None]
    scale = RELATIVE*float(np.median(losses(h0+(z-base[0]), goal)))
    error = np.full((3, count), scale)
    error[0, :], error[:, 0] = 0., 0.
    log = []
    if mode in ("all", "phase"):
        for g in (1, 2):
            for i in range(1, count):
                z[g, i] = fetch(g, i)
        error.fill(0.)
    while True:
        y = h0+(z-base[0])
        loss, lo, hi = intervals(y, error, goal)
        risks = objective(loss, mode)
        j = 1+int(risks[1:].argmin())
        if mode != "screen":
            break
        lower, upper = enclosure(lo, hi)
        keep = np.flatnonzero(lower[1:] <= upper[1:].min())+1
        step = dict(proposal=j, active=keep.tolist(), lower=lower.tolist(), upper=upper.tolist())
        log.append(step)
        if len(keep) <= 1 or len(log) > cap:
            break
        available = [int(i) for i in keep if np.any(error[:, i] > 0)]
        if not available:
            available = [int(i) for i in np.flatnonzero(error.any(axis=0))]
        if not available:
            break
        i = min(available, key=lambda a: (risks[a], a))
        priority = loss[:3, i]-loss[:3].min(axis=1)+weights()*scale
        g = int(np.argmax(np.where(error[:, i] > 0, priority, -np.inf)))
        z[g, i] = fetch(g, i)
        error[g, i] = 0.
        step["request"] = [g, i]
    return j, z, dict(proposal=j, forecast=loss.tolist(), screen=log, scale=scale,
                       remaining=error.tolist())


def update(h0, h1, goal, z, j, mode):
    y = h0+(z-z[0, 0])
    y[:, j] = h1+(z[:, j]-z[0, j])
    loss = losses(extend(y), goal)
    score = objective(loss, mode)
    i = j if score[j] <= score[0] else 0
    return i, y, loss


def pair_interval(y, error, goal):
    """The sum of the largest and smallest trial-minus-anchor losses controls a pair."""
    values, lo, hi = intervals(y, error, goal)
    low = lo[:, 1]-hi[:, 0]
    high = hi[:, 1]-lo[:, 0]
    limits = [float(low.min()+low.max()), float(high.min()+high.max())]
    upper = [max(0., float(-low.min())), max(0., float(high.max()))]
    return dict(limits=limits, upper=upper, values=values.tolist(), widths=extend(error).tolist(),
                resolved=bool(limits[0] > 0 or limits[1] < 0))


def adapt(y, j, scale, goal, lift):
    """Start from two exact M20 observations. Stop on separation or at two upgrades."""
    y = y[:, [0, j]].copy()
    error = np.full((3, 2), scale, dtype=float)
    error[0] = 0.
    history, remaining = [], [1, 2]
    while True:
        state = pair_interval(y, error, goal)
        history.append(state)
        if state["resolved"] or not remaining:
            break
        diff = np.diff(np.array(state["values"]), axis=1)[:, 0]
        g = max(remaining, key=lambda k: (abs(diff[k])+scale*weights()[k], k))
        state["request"] = g
        remaining.remove(g)
        for ii, i in enumerate((0, j)):
            y[g, ii], error[g, ii] = lift(g, i)
    i = j if state["upper"][1] <= state["upper"][0] else 0
    return i, dict(history=history, untouched=remaining), y, error
