"""Finite nominal/worst minimization, including ties and independent uncertainty boxes.

All objective arrays have shape (n, 2). Smaller is better in both columns.
Indices always refer to the input order. No tolerance is used for Pareto dominance.
"""
import argparse
import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np


def _points(points):
    a = np.asarray(points, dtype=float)
    if a.shape == (0,):
        a = a.reshape(0, 2)
    if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all():
        raise ValueError("Expected finite (nominal, worst) pairs")
    return a


def _boxes(lower, upper):
    lo, hi = _points(lower), _points(upper)
    if lo.shape != hi.shape or (lo > hi).any():
        raise ValueError("Invalid objective boxes")
    return lo, hi


def _order(a):
    ids = np.lexsort((np.arange(len(a)), a[:, 1], a[:, 0]))
    y = a[ids, 1]
    drops = np.ones(len(a), dtype=bool)
    drops[1:] = y[1:] < np.minimum.accumulate(y[:-1])
    return ids, drops


def staircase(points):
    """Input indices of the distinct steps in increasing nominal order."""
    ids, drops = _order(_points(points))
    return ids[drops]


def pareto(points):
    """Boolean mask, retaining all duplicate representatives of efficient points."""
    a = _points(points)
    ids, drops = _order(a)
    new = np.ones(len(a), dtype=bool)
    new[1:] = (a[ids[1:]] != a[ids[:-1]]).any(axis=1)
    mask = np.empty(len(a), dtype=bool)
    mask[ids] = drops[new][new.cumsum()-1]
    return mask


def select(points, cap=np.inf):
    """Return argmin (worst, nominal, index) under nominal <= cap, or None."""
    if np.ndim(cap) or np.isnan(float(cap)):
        raise ValueError("Expected a scalar nominal cap")
    a = _points(points)
    feasible = np.flatnonzero(a[:, 0] <= float(cap))
    if not len(feasible):
        return None
    f = a[feasible]
    return int(feasible[np.lexsort((feasible, f[:, 0], f[:, 1]))[0]])


def dominance(lower, upper):
    """Two Boolean matrices [i,j]: i necessarily / possibly dominates j."""
    lo, hi = _boxes(lower, upper)

    def dominates(a, b):
        value = ((a[:, None, :] <= b).all(axis=2) & (a[:, None, :] < b).any(axis=2))
        np.fill_diagonal(value, False)
        return value

    return dominates(hi, lo), dominates(lo, hi)


def front_bounds(lower, upper):
    """Masks of candidates necessarily / possibly on the front, in that order."""
    certain, possible = dominance(lower, upper)
    return ~possible.any(axis=0), ~certain.any(axis=0)


class Decision(NamedTuple):
    index: int | None
    lower_value: float
    upper_value: float
    regret_bound: float


def safe_select(lower, upper, cap=np.inf):
    """Minimize worst upper bound among definitely feasible options.

    Values bracket the optimum under the true (unknown) nominal constraint.
    Infinite upper value and regret indicate no definitely feasible option.
    """
    lo, hi = _boxes(lower, upper)
    i, j = select(hi, cap), select(lo, cap)
    floor = np.inf if j is None else float(lo[j, 1])
    if i is None:
        return Decision(None, floor, np.inf, np.inf)
    rivals = (lo[:, 0] <= float(cap)) & (np.arange(len(lo)) != i)
    bound = max(0., float(hi[i, 1]-lo[rivals, 1].min(initial=np.inf)))
    return Decision(i, floor, float(hi[i, 1]), bound)


DATA = Path(__file__).parent / "data"
HISTORY = DATA / "joint_front_history.csv"


def _previous_panel(folder):
    """Only the nine direct-supported states enter the objective comparison."""
    from .fab_panel import MESHES, ORDER, SUPPORTED, STRESS, VARIANTS, kind
    variants = (*VARIANTS, "robust")
    with (folder / "fab_panel.csv").open(encoding="utf8") as f:
        data = list(csv.DictReader(f))
    panel = {(r["device"], r["variant"], int(r["mesh"]), r["scenario"]): r for r in data}
    expected = {(d, v, m, s) for d in ORDER for v in variants for m in MESHES for s in STRESS}
    if len(panel) != len(data) or set(panel) != expected:
        raise ValueError("Missing or repeated fabrication panel rows")
    with (folder / "fab_summary.csv").open(encoding="utf8") as f:
        summary = list(csv.DictReader(f))
    recorded = {(q["device"], q["variant"]): q for q in summary}
    if len(recorded) != len(summary) or set(recorded) != {(d, v) for d in ORDER for v in variants}:
        raise ValueError("Invalid previous summary")
    results = {}
    for d in ORDER:
        for v in variants:
            ref = recorded[d, v]
            block = [panel[d, v, m, s] for m in MESHES for s in STRESS]
            if any(q["key"] != ref["key"] or q["method"] != kind(q["scenario"]) for q in block):
                raise ValueError("Previous geometry or solver method mismatch")
            selected = [panel[d, v, m, s] for m in MESHES for s in SUPPORTED]
            direct, estimate = _points([[q["L"], q["estimate_L"]] for q in selected]).T
            fixed = np.array([q["method"] == "gap_from_MAC" or q["scenario"] == "nominal"
                              for q in selected])
            nominal = max(float(panel[d, v, m, "nominal"]["L"]) for m in MESHES)
            if (not np.array_equal(direct[fixed], estimate[fixed])
                    or direct.max() != float(ref["checked_L"]) or np.min([direct, estimate]) < 0):
                raise ValueError("Nominal, gap or direct scores disagree")
            exact = direct[fixed].max()
            uncertain = estimate[~fixed].max()
            radius = abs(direct[~fixed]-estimate[~fixed]).max()
            results[d, v] = dict(device=d, variant=v, key=ref["key"],
                                 strict9=int(all(int(q["strict"]) for q in selected)),
                                 strict53=int(all(int(q["strict"]) for q in block)),
                                 nominal=nominal, worst=direct.max(), estimated=estimate.max(),
                                 known_max=exact, predicted_max=uncertain, max_error=radius,
                                 lower=max(exact, uncertain-radius), upper=max(exact, uncertain+radius))
    return results, ORDER, variants


def history(folder=DATA):
    """Replay the four historical layouts for each device, without geometry filtering.

    The error radii below use the reference solution after the fact. They do
    not provide guaranteed intervals at unobserved manufacturing conditions.
    """
    results, devices, variants = _previous_panel(folder)
    output = []
    for d in devices:
        block = [results[d, v] for v in variants]

        def points(field):
            return np.array([[q["nominal"], q[field]] for q in block])

        truth, pred, lower, upper = map(points, ("worst", "estimated", "lower", "upper"))
        have, might = front_bounds(lower, upper)
        observed, estimated = pareto(truth), pareto(pred)
        certain, possible = dominance(lower, upper)
        actual = dominance(truth, truth)[0]
        baseline = dominance(pred, pred)[0]
        if np.any(certain & ~actual) or np.any(actual & ~possible):
            raise ValueError("Direct dominance outside the a posteriori bounds")
        for i, q in enumerate(block):
            cap = q["nominal"]
            a, b = select(truth, cap), select(pred, cap)
            decision = safe_select(lower, upper, cap)
            k = decision.index
            output.append(dict(**q, front=int(observed[i]), estimate_front=int(estimated[i]),
                               certain_front=int(have[i]), possible_front=int(might[i]),
                               dominates=int(actual[i].sum()), estimate_dominates=int(baseline[i].sum()),
                               certain_dominates=int(certain[i].sum()), possible_dominates=int(possible[i].sum()),
                               pair_flips=int((actual[i] != baseline[i]).sum()), cap=cap,
                               chosen=variants[a], estimate_chosen=variants[b], safe_chosen=variants[k],
                               optimal=truth[a, 1], estimated_optimal=pred[b, 1],
                               lower_optimal=decision.lower_value, upper_optimal=decision.upper_value,
                               estimated_regret=truth[b, 1]-truth[a, 1], safe_regret=truth[k, 1]-truth[a, 1],
                               safe_regret_bound=decision.regret_bound))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HISTORY)
    args = parser.parse_args()
    rows = history()
    with args.out.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("layouts", len(rows), "absolute worst-loss error",
          np.mean([abs(q["estimated"]-q["worst"]) for q in rows]))
    for k in ("front", "estimate_front", "certain_front", "possible_front", "dominates",
              "estimate_dominates", "certain_dominates", "possible_dominates", "pair_flips"):
        print(k, sum(q[k] for q in rows))


if __name__ == "__main__":
    main()
