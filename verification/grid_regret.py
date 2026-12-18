"""Post-lock diagnostics. Separate exclusion and final choice on the same two trials."""
import numpy as np

from .collect_grid import read
from .grid_policy import risk
from .neighbor_fields import DATA
from .study_lattice_mfdco import dump

RULES = ("legacy", "robust")


def split_error(loss, pre, post, j, i):
    """Decompose observed suboptimality, bounding each stage by its error and margin."""
    if not (0 < j < loss.shape[1] and i in (0, j)):
        raise ValueError("the finalists must be the anchor and one proposal")
    score = risk(loss, "robust")
    best = score[[0, j]].min()
    missed = float(best-score.min())
    decision = float(score[i]-best)
    out = dict(selected=i, proposal=j, R=float(score[i]), mean=float(loss[:, i].mean()),
               missed=missed, choice=decision, excess=missed+decision)
    before, after = (risk(a, "robust") for a in (pre, post))
    proposal_gap = float(np.delete(before, [0, j]).min()-before[[0, j]].min())
    final_gap = float(after[j-i]-after[i])
    # Margins are signed when the policy ranks by M20 instead of regret.
    s0, s1 = (np.ptp(a-loss, axis=1).max() for a in (pre, post))
    bound0, bound1 = max(0., 2*s0-proposal_gap), max(0., 2*s1-final_gap)
    if missed > bound0+2.e-11 or decision > bound1+2.e-11:
        raise ArithmeticError("stage regret bound violated")
    return dict(**out, proposal_gap=proposal_gap, final_gap=final_gap,
                missed_bound=float(bound0), choice_bound=float(bound1))


def examine(world, truth):
    """Cross existing proposal and acceptance rules without requesting extra labels."""
    pre = np.asarray(world["lock"]["loss"])
    results = {}
    for generator in RULES:
        trial = world["methods"][generator]
        j = trial["proposal"]
        post = pre.copy()
        post[:, j] = trial["updated"]
        for gate in RULES:
            q = risk(post, gate)
            i = j if q[j] <= q[0] else 0
            if generator == gate and i != trial["selected"]:
                raise ValueError("choice inconsistent with original policy")
            results[generator+"_"+gate] = split_error(truth, pre, post, j, i)
    return results


def main():
    stats = read(DATA/"grid_statistics.json")["cases"]
    runs = read(DATA/"grid_results.json")["cases"]
    data = {n: examine(runs[n]["modes"]["world"], np.asarray(s["loss"])) for n, s in stats.items()}
    summary = {}
    for k, row in next(iter(data.values())).items():
        batch = [v[k] for v in data.values()]
        means = {f: float(np.mean([r[f] for r in batch])) for f in row if f not in ("selected", "proposal")}
        summary[k] = dict(**means, missed_count=sum(r["missed"] > 1.e-12 for r in batch),
                          choice_count=sum(r["choice"] > 1.e-12 for r in batch),
                          optimal_count=sum(r["excess"] < 1.e-12 for r in batch))
        print(k, *(f"{means[j]:.7f}" for j in ("R", "missed", "choice")))
    dump(DATA/"grid_regret.json", dict(summary=summary, cases=data))


if __name__ == "__main__":
    main()
