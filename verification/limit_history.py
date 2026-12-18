"""Leave one whole device out. Reads published observations and never runs a flow solver."""
import json
import math
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent/"data"
RESULT = DATA/"limit_history.json"
FIELDS = DATA/"limit_history.npz"
FIGURE = DATA.parent/"figures"/"limit_history.png"
DEVICES = ("circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot")
ARMS = ("free", "matched")
MESHES = (20, 25, 30)
PAIRS = ("legacy", "robust")
SOURCES = ("raw", "pre", "post")
MODELS = ("carry", "field", "loss")
TOL = 1.e-13


class Infeasible(ValueError):
    """The requested joint intervals cannot accommodate even the known observations."""


def losses(y, goal):
    """Last two axes are rows and two drives. Both blocks have their own worst axis."""
    def op(a):
        return np.linalg.svd(a, compute_uv=False)[..., 0]
    return np.hypot(op(y[..., :-2, :]), op(y[..., -2:, :]-goal))


def gaps(x):
    return x[..., :, None]-x[..., None, :]


def regret(x):
    return (x-x.min(axis=-1, keepdims=True)).max(axis=-2)


def quantile(scores, coverage):
    """Uninterpolated upper rank. Refuse a finite bound if the rank exceeds n."""
    values = np.asarray(scores, float)
    if (values.ndim != 1 or not values.size or not np.isfinite(values).all()
            or np.min(values) < 0 or not 0. < coverage <= 1.):
        raise ValueError("expected nonnegative finite scores and coverage in (0, 1]")
    k = math.ceil((len(values)+1)*coverage)
    return float(np.sort(values)[k-1]) if k <= len(values) else math.inf


def held_out(scores, device, coverage):
    """Input is already reduced to one maximum per device, not per arm."""
    return quantile([v for d, v in scores.items() if d != device], coverage)


def closure(upper):
    """Tighten L_i - L_j <= upper[..., i, j] by all directed paths on each grid."""
    u = np.array(upper, dtype=float, copy=True)
    if u.ndim != 3 or u.shape[1] != u.shape[2] or not np.isfinite(u).all():
        raise ValueError("expected a finite stack of square matrices")
    idx = np.arange(u.shape[1])
    u[:, idx, idx] = np.minimum(u[:, idx, idx], 0.)
    for k in idx:
        u = np.minimum(u, u[:, :, k, None]+u[:, None, k, :])
        if np.min(u[:, idx, idx]) < -TOL:
            raise Infeasible("infeasible pairwise intervals")
        u[:, idx, idx] = 0.
    return u


def constraints(forecasts, radius, query=None):
    """Intersect forecasts. An optional exact query is (challenger, L20_0, L20_j)."""
    if not np.isfinite(radius) or radius < 0.:
        raise ValueError("expected a nonnegative finite radius")
    upper = np.min([gaps(x) for x in forecasts], axis=0)+radius
    if query is not None:
        j, anchor, trial = query
        # Actual losses on the first row are nonnegative with fixed origin L20_0.
        upper[0, 0, :] = np.minimum(upper[0, 0, :], anchor)
        upper[0, 0, j] = min(upper[0, 0, j], anchor-trial)
        upper[0, j, 0] = min(upper[0, j, 0], trial-anchor)
    return closure(upper)


def sharp(upper):
    """Exact projected risks and robust excess on a product of closed difference sets."""
    u = upper
    hi, lo = u.max(axis=2), -u.min(axis=1)
    # At the grid witnessing R_i, R_j is at least its value there and
    # at least its minimum achievable value on every other grid.
    other = np.stack([np.delete(lo, m, axis=0).max(axis=0) for m in range(len(u))])
    by_grid = np.minimum(u, hi[:, :, None]-other[:, None, :])
    return lo.max(axis=0), hi.max(axis=0), by_grid.max(axis=0)


def weights(target=35):
    """Affine least-squares extrapolation in h=1/M. No fitted order or fine label."""
    h = 1./np.array(MESHES)
    return np.full(3, 1./3)+(1./target-h.mean())*(h-h.mean())/np.sum((h-h.mean())**2)


def extrapolate(fields, goal):
    """Return predictions for the next finite grid for a fixed set of layouts."""
    w = weights()
    scores = losses(fields, goal)
    return dict(carry=scores[-1], loss=w@scores,
                field=losses(np.tensordot(w, fields, axes=1), goal))


def archive():
    """Keep actual audit arrays separate from inputs allowed to the transferred models."""
    records = json.loads((DATA/"grid_results.json").read_text(encoding="utf8"))["cases"]
    hold = json.loads((DATA/"grid_holdout.json").read_text(encoding="utf8"))
    if hold["mesh"] != 35:
        raise ValueError("expected an M35 paired check")
    cases = {}
    with (np.load(DATA/"grid_responses.npz") as z, np.load(DATA/"band_extra_audit.npz") as audit,
          np.load(DATA/"band_extra_fields.npz") as old, np.load(DATA/"grid_trials.npz") as trials,
          np.load(DATA/"grid_holdout.npz") as obs):
        seen = set()
        for dev in DEVICES:
            for arm in ARMS:
                name = dev+"_"+arm
                rec = records[name]
                policy = rec["modes"]["world"]["methods"]
                goal, raw = old[name+"_goal"], z[name+"_Z"]
                anchor = old[name+"_anchor"]
                pre = anchor+(raw-raw[0, 0])
                j = int(1+np.argmin(regret(losses(pre, goal))[1:]))
                if j != policy["robust"]["proposal"]:
                    raise ValueError("proposal mismatch")
                trial = trials[f"{name}_{j}"]
                post = pre.copy()
                post[:, j] = trial+(raw[:, j]-raw[0, j])
                forecasts = dict(raw=raw, pre=pre, post=post)
                values = {k: losses(y, goal) for k, y in forecasts.items()}
                selected = {k: int(np.argmin(regret(x))) for k, x in values.items()}
                risk = regret(values["post"])
                selected["post"] = j if risk[j] <= risk[0] else 0
                if selected["post"] != policy["robust"]["selected"]:
                    raise ValueError("two-query replay mismatch")
                query = (j, float(losses(anchor, goal)), float(losses(trial, goal)))
                winners = [policy[k]["selected"] for k in PAIRS]
                for k, i in zip(PAIRS, winners, strict=True):
                    sample = hold["cases"][name][k]
                    if (sample["index"], sample["key"]) != (i, rec["keys"][i]):
                        raise ValueError("winner mismatch")
                predictions = {k: extrapolate(y[:, winners], goal) for k, y in forecasts.items()}
                # Validation block. No target M25, M30 or M35 field enters a prediction.
                measured = np.stack([audit[name+"_H"], z[name+"_H25"], z[name+"_H30"]])
                truth = losses(measured, goal)
                np.testing.assert_allclose(truth[0, [0, j]], query[1:], atol=2.e-11, rtol=0.)
                ids = [f"{name}_{i}" for i in winners]
                seen.update(ids)
                actual35 = losses(np.stack([obs[k] for k in ids]), goal)
                np.testing.assert_allclose(actual35, [hold["cases"][name][k]["metrics"]["L"]
                                                      for k in PAIRS], atol=2.e-11, rtol=0.)
                cases[name] = dict(device=dev, query=query, forecasts=values, selected=selected,
                                   winners=winners, predictions=predictions, truth=truth, actual35=actual35)
        if seen != set(obs.files) or len(seen) != hold["count"]:
            raise ValueError("inconsistent M35 geometry coverage")
    return cases


def inputs(case, source, scaled):
    """All target-side information for a decision interval. No audit labels."""
    options = case["forecasts"]
    used = [options["pre"], options["post"]] if source == "post" else [options[source]]
    scale = float(np.median(used[0])) if scaled else 1.
    if scale <= 0.:
        raise ValueError("relative scale must be strictly positive")
    exact = case["query"] if source == "post" else None
    return used, scale, exact


def calibration(cases, source, scaled):
    scores, details = {}, {}
    for name, case in cases.items():
        used, scale, _ = inputs(case, source, scaled)
        spread = np.stack([np.ptp(y-case["truth"], axis=1) for y in used])
        value = float(spread.max()/scale)
        dev = case["device"]
        scores[dev] = max(scores.get(dev, 0.), value)
        details[name] = dict(scale=scale, spread=spread.tolist(), score=value)
    return scores, details


def assess(cases, source, scaled, rank, arrays):
    scores, details = calibration(cases, source, scaled)
    coverage = rank/6.
    cuts = {d: held_out(scores, d, coverage) for d in scores}
    outcomes = {}
    fields = []
    for name, case in cases.items():
        used, scale, query = inputs(case, source, scaled)
        cut = cuts[case["device"]]*scale
        chosen = case["selected"][source]
        try:
            upper = constraints(used, cut, query)
        except Infeasible:
            # A small calibration sample can understate the necessary radius.
            # Report abstention rather than tuning it with the held-out labels.
            fields.append(np.full((4, 7, 7), np.nan))
            outcomes[name] = dict(radius=cut, selected=chosen, feasible=False)
            continue
        low, high, pair = sharp(upper)
        # From this point forward, use the held-out labels to evaluate the fixed intervals.
        truth = case["truth"]
        risk = regret(truth)
        declared = upper < -TOL
        wrong = declared & (gaps(truth) >= 0.)
        covered = np.all(gaps(truth) <= upper+TOL)
        inside = np.all((risk >= low-TOL) & (risk <= high+TOL))
        if covered and (not inside or wrong.any() or np.any(gaps(risk) > pair+TOL)):
            raise ArithmeticError("violated a conditional implication")
        simple = gaps(used[-1]) < -cut-TOL
        outcomes[name] = dict(radius=cut, selected=chosen, feasible=True, coverage=bool(covered),
                              declared=int(declared.sum()), wrong=int(wrong.sum()),
                              last_declared=int(simple.sum()), last_wrong=int((simple & (gaps(truth)>=0.)).sum()),
                              errors=np.argwhere(wrong).tolist(),
                              by_grid=declared.sum(axis=(1, 2)).tolist(),
                              risk_coverage=bool(inside), risk=float(risk[chosen]),
                              risk_interval=[float(low[chosen]), float(high[chosen])],
                              optimal=bool(risk[chosen] <= risk.min()+TOL),
                              excess=float(risk[chosen]-risk.min()), limit=float(pair[chosen].max()),
                              separate=float(high[chosen]-low.min()),
                              strict=bool(np.delete(pair[chosen], chosen).max() < -TOL))
        fields.append(np.concatenate([upper, pair[None]], axis=0))
    key = f"{source}_{'relative' if scaled else 'absolute'}_{rank}"
    arrays[key] = np.stack(fields)
    rows = [v for v in outcomes.values() if v["feasible"]]
    stats = {k: sum(x[k] for x in rows) for k in (
        "coverage", "risk_coverage", "declared", "wrong", "last_declared", "last_wrong",
        "strict", "optimal")}
    stats["feasible"] = len(rows)
    stats.update({k: float(np.mean([x[k] for x in rows])) for k in (
        "radius", "excess", "limit", "separate")})
    stats["group_coverage"] = sum(scores[d] <= cuts[d] for d in scores)
    return dict(scores=scores, cuts=cuts, details=details, arms=outcomes, summary=stats)


def finite_grid(cases, source, model):
    """Two distinct score families. A duplicate pair contributes only one absolute error."""
    loss_scores, gap_scores, entries = {}, {}, {}
    for name, case in cases.items():
        d = case["device"]
        pred = case["predictions"][source][model]
        actual = case["actual35"]
        changed = case["winners"][0] != case["winners"][1]
        err = pred-actual
        loss_scores[d] = max(loss_scores.get(d, 0.), float(abs(err).max()))
        if changed:
            gap_scores[d] = max(gap_scores.get(d, 0.), float(abs(err[1]-err[0])))
        entries[name] = dict(indices=case["winners"], changed=changed, actual=actual.tolist(),
                             predicted=pred.tolist(), gap=float(actual[1]-actual[0]),
                             predicted_gap=float(pred[1]-pred[0]))
    errors, diff, declared, wrong = [], [], 0, 0
    for name, row in entries.items():
        dev = cases[name]["device"]
        row["abs_radius"] = held_out(loss_scores, dev, 5/6)
        residual = np.subtract(row["predicted"], row["actual"])
        errors.extend(abs(residual[:2 if row["changed"] else 1]))
        if row["changed"]:
            row["gap_radius"] = held_out(gap_scores, dev, 4/5)
            diff.append(abs(row["gap"]-row["predicted_gap"]))
            if abs(row["predicted_gap"]) > row["gap_radius"]:
                declared += 1
                wrong += int(row["gap"]*row["predicted_gap"] <= 0.)
    return dict(loss_scores=loss_scores, gap_scores=gap_scores, arms=entries,
                summary=dict(layouts=len(errors), mae=float(np.mean(errors)), max_abs=float(max(errors)),
                             comparisons=len(diff), gap_mae=float(np.mean(diff)), max_gap=float(max(diff)),
                             sign_hits=sum(x["gap"]*x["predicted_gap"] > 0 for x in entries.values()),
                             declared=declared, wrong=wrong,
                             loss_groups=sum(v <= held_out(loss_scores, k, 5/6)
                                             for k, v in loss_scores.items()),
                             gap_groups=sum(v <= held_out(gap_scores, k, 4/5)
                                            for k, v in gap_scores.items())))


def analyze(cases):
    fields, runs = {}, {}
    for src in SOURCES:
        for scaled in (False, True):
            for k in (3, 4, 5):
                tag = f"{src}_{'relative' if scaled else 'absolute'}_{k}"
                runs[tag] = assess(cases, src, scaled, k, fields)
    ext = {src+"_"+m: finite_grid(cases, src, m) for src in SOURCES for m in MODELS}
    return dict(arms=list(cases), grids=list(MESHES), holdout=35, weights=weights().tolist(),
                intervals=runs, extrapolation=ext), fields


def plot(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    blue, red, green, ink = "#205E92", "#BF4930", "#0A7668", "#1A3548"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "ytick.color": ink, "xtick.color": ink})
    fig = plt.figure(figsize=(14.2, 9.1))
    fig.text(.042, .94, "How much confidence can six devices support?", fontsize=20, weight="bold")
    fig.text(.042, .901, "Each fold holds out both boundary conditions of one device.   "
             "The other devices set the uncertainty radius.", fontsize=11, color="#4A6378")
    a, b, c, d = [fig.add_axes([x, y, .352, .278])
                  for y in (.549, .111) for x in (.144, .611)]
    for ax, title in zip((a, b, c, d), (
            "a   Joint spread on M20, M25 and M30", "b   Upper bound on excess regret",
            "c   Predicting the 19 measured M35 layouts", "d   M35 loss gap for the seven changed layouts")):
        ax.set_title(title, loc="left", weight="bold", pad=13, fontsize=11.8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#D9E3EA", lw=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9.4)
    names = ("Circular cloak", "Circular concentrator", "Circular rotator", "Complex cloak",
             "Complex concentrator", "Complex rotator")
    y = np.arange(6)
    case = result["intervals"]["post_relative_5"]
    for ax in (a, b):
        ax.set(yticks=y, yticklabels=names, ylim=(5.52, -.5))
    a.barh(y, [case["scores"][k] for k in DEVICES], height=.46, color=blue, label="Measured")
    a.scatter([case["cuts"][k] for k in DEVICES], y, marker="|", color=red, s=190, lw=2.6,
              label="Held-out threshold")
    a.set(xlim=(0., .102), xlabel="Loss error spread / median predicted loss")
    a.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for j, arm in enumerate(ARMS):
        values = [case["arms"][k+"_"+arm]["limit"]*1.e3 for k in DEVICES]
        b.barh(y+.33*(j-.5), values, height=.29, color=(blue, green)[j], label=arm.title())
    b.set(xlim=(0, 13), xlabel="Sharp upper bound  (×10⁻³)")
    b.set_xticks(range(0, 13, 2))
    ext = result["extrapolation"]
    for j, model in enumerate(MODELS):
        values = [ext[k+"_"+model]["summary"]["mae"]*1.e3 for k in SOURCES]
        c.barh(np.arange(3)+.235*(j-1), values, height=.21, color=(green, blue, "#D78235")[j],
               label=("Carry M30", "Fit field", "Fit loss")[j])
    c.set(ylim=(2.5, -.5), yticks=range(3), yticklabels=("Raw R6", "One M20 query", "Two M20 queries"),
          xlabel="Mean absolute error in loss  (×10⁻³)")
    items = [(name.split()[0][:4]+". "+name.split()[1]+" "+arm[0].upper(), row)
             for dev, name in zip(DEVICES, names) for arm in ARMS
             if (row := ext["post_carry"]["arms"][dev+"_"+arm])["changed"]]
    pos = np.arange(len(items))
    d.axvline(0., color=ink, lw=1.)
    d.errorbar([x["predicted_gap"]*1.e3 for _, x in items], pos,
               xerr=[x["gap_radius"]*1.e3 for _, x in items], fmt="o", ms=5,
               color=blue, capsize=3, label="Carry M30 + interval")
    d.scatter([x["gap"]*1.e3 for _, x in items], pos, marker="D", s=24, color=red,
              zorder=4, label="Actual M35")
    d.set(yticks=pos, yticklabels=[k for k, _ in items], ylim=(6.55, -.55),
          xlim=(-10.3, .4), xlabel="Robust − legacy loss  (×10⁻³)")
    for ax in (a, b, c, d):
        ax.xaxis.labelpad = 7.
        ax.legend(loc="upper left", bbox_to_anchor=(0., -.21), frameon=False, ncol=3,
                  handlelength=1.45, columnspacing=1.3, fontsize=9, borderaxespad=0.)
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    result, data = analyze(archive())
    RESULT.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n", encoding="utf8")
    np.savez_compressed(FIELDS, **data)
    plot(result)
    for group in ("intervals", "extrapolation"):
        for name, item in result[group].items():
            print(name, item["summary"])
