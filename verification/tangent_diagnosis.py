"""Post-lock diagnosis of four limit experiment arms. No new field solves.

Indices in output files are zero-based within an arm's union, including
counterfactuals. Every grid list uses M20, M25, M30, then the calibrated proxy.
"""
import csv
from itertools import combinations, product
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"data"
ARMS = ("circ_rot_free", "circ_rot_matched", "comp_cloak_free", "comp_cloak_matched")
LABELS = ("Rotator F", "Rotator M", "Cloak F", "Cloak M")
GRIDS = (20, 25, 30)
STAGES = ("plain", "early")
STEPS = ("generation", "reference", "proxy", "full_R6", "screen", "acceptance")


def extend(x, weights):
    return np.concatenate([x, np.einsum("g,g...->...", weights, x)[None]])


def norm(x):
    """Leading singular value of a real two-column matrix."""
    gram = x.swapaxes(-1, -2) @ x
    return np.sqrt(np.linalg.eigvalsh(gram)[..., -1])


def loss(x, target):
    return np.hypot(norm(x[..., :-2, :]), norm(x[..., -2:, :]-target))


def regret(table):
    return (table-table.min(axis=-1, keepdims=True)).max(axis=-2)


def polar(x, target):
    """Split the squared spectral core error into three nonnegative terms."""
    c = x[..., -2:, :]
    a = (c[..., 0, 0]+c[..., 1, 1]+1j*(c[..., 1, 0]-c[..., 0, 1]))/2.
    b = (c[..., 0, 0]-c[..., 1, 1]+1j*(c[..., 1, 0]+c[..., 0, 1]))/2.
    t = target[0, 0]+1j*target[1, 0]
    np.testing.assert_allclose(target[:, 1], [-t.imag, t.real], atol=1.e-14)
    phase = np.angle(a/t)
    np.testing.assert_allclose(abs(a-t)+abs(b), norm(c-target), atol=2.e-14)
    return dict(E=norm(x[..., :-2, :]), J=abs(a-t)+abs(b), gain=abs(a),
                angle_error_deg=np.rad2deg(phase), anisotropy=abs(b),
                gain2=(abs(a)-abs(t))**2, angle2=4.*abs(a)*abs(t)*np.sin(phase/2.)**2,
                anisotropy2=abs(b)*(abs(b)+2.*abs(a-t)))


def split_loss(x, target, before, after):
    """Signed, additive change in L from replacing one measured layout by another."""
    p = polar(x[:, [before, after]], target)
    denominator = np.hypot(p["E"], p["J"]).sum(axis=1)
    terms = np.stack([p["E"]**2, p["gain2"], p["angle2"], p["anisotropy2"]], axis=-1)
    parts = (terms[:, 1]-terms[:, 0])/denominator[:, None]
    np.testing.assert_allclose(parts.sum(axis=1),
                               loss(x[:, after], target)-loss(x[:, before], target), atol=1.e-13)
    return dict(before=before, after=after, components=parts, values=p)


def options(h, z, goal, weights):
    """Precompute four possible R6 request states per row for each fixed menu.

    Bits 0 and 1 mark a measured R6 interaction at M25 and M30 respectively.
    Correction for the second MAC is kept in a separate table. Only one
    column of that table is allowed to participate in any simulated decision.
    """
    shared = z[0][None]+(z[:, 0]-z[0, 0])[:, None]
    correction = h[0]-(h[0, 0]+(z[0]-z[0, 0]))
    fields = []
    for mask in range(4):
        a = shared.copy()
        for g in (1, 2):
            if mask & (1 << (g-1)):
                a[g] = z[g]
        fields.append(extend(h[0, 0]+(a-z[0, 0]), weights))
    fields = np.stack(fields, axis=1)  # grid, mask, layout, point, load
    return fields, loss(fields, goal), loss(fields+correction, goal)


def decision(pre, post, menu, state):
    table = pre[:, state, menu]
    prior = regret(table)
    j = 1+int(np.argmin(prior[1:]))
    after = table.copy()
    after[:, j] = post[:, state[j], menu[j]]
    score = regret(after)
    return dict(proposal=menu[j], selected=menu[j] if score[j] <= score[0] else 0,
                before_second=menu[j] if prior[j] <= prior[0] else 0, prior=table, post=after)


def screen(pre, post, menu, weights):
    """Recreate the original four-request adaptive shortlist from the archive."""
    state = np.zeros(7, int)
    scale = .1*np.median(pre[:3, 0, menu])
    history = []
    for step in range(5):
        table = pre[:, state, menu]
        risk = regret(table)
        j = 1+int(np.argmin(risk[1:]))
        err = np.zeros((3, 7))
        for g in (1, 2):
            err[g, 1:] = scale*((state[1:] & (1 << (g-1))) == 0)
        width = extend(err, weights)
        lo, hi = np.maximum(0., table-width), table+width
        low, high = lo[:, :, None]-hi[:, None, :], hi[:, :, None]-lo[:, None, :]
        k = np.arange(7)
        low[:, k, k] = high[:, k, k] = 0.
        lower, upper = low.max(axis=(0, 2)), high.max(axis=(0, 2))
        active = [i for i in range(1, 7) if lower[i] <= min(upper[1:])]
        record = dict(proposal=menu[j], active=[menu[i] for i in active], risk=risk)
        history.append(record)
        unknown = [i for i in range(1, 7) if state[i] != 3]
        if len(active) <= 1 or step == 4 or not unknown:
            break
        candidates = [i for i in active if i in unknown] or unknown
        i = min(candidates, key=lambda a: (risk[a], a))
        g = max((g for g in (1, 2) if err[g, i]),
                key=lambda a: (table[a, i]-min(table[a])+weights[a]*scale, -a))
        state[i] |= 1 << (g-1)
        record["request"] = [GRIDS[g], menu[i]]
    return dict(**decision(pre, post, menu, state), state=state, history=history)


def check_screen(g, actual):
    e = g["methods"]["screen"]
    ix = g["index"]
    if (actual["proposal"], actual["selected"]) != (ix[e["proposal"]], ix[e["selected"]]):
        raise AssertionError("screen decision")
    np.testing.assert_allclose(actual["prior"], e["lock"]["forecast"], atol=1.e-12)
    np.testing.assert_allclose(actual["post"], e["post"], atol=1.e-12)
    for step, saved in zip(actual["history"], e["lock"]["screen"], strict=True):
        if step["proposal"] != ix[saved["proposal"]] or step["active"] != [ix[i] for i in saved["active"]]:
            raise AssertionError("screen history")
        if "request" in saved:
            m, i = saved["request"]
            if step["request"] != [GRIDS[m], ix[i]]:
                raise AssertionError("screen interaction")


def fixed_queries(pre, post, ix, count, r):
    """All equal-count, nonadaptive subsets. Frequencies are combinatorial."""
    requests = [(g, i) for g in (1, 2) for i in range(1, 7)]
    results = []
    for subset in combinations(requests, count):
        state = np.zeros(7, int)
        for g, i in subset:
            state[i] |= 1 << (g-1)
        item = decision(pre, post, ix, state)
        results.append((subset, item["proposal"], item["selected"]))
    def counts(col):
        return {i: sum(a[col] == i for a in results) for i in ix}
    best = min(r[o] for _, _, o in results)
    example = next((s, j, o) for s, j, o in results if r[o] == best)
    by_request = {}
    for g, i in requests:
        present = [o for s, _, o in results if (g, i) in s]
        by_request[f"{GRIDS[g]}_{ix[i]}"] = {o: present.count(o) for o in ix}
    return dict(count=len(results), proposals=counts(1), selections=counts(2), best_R=best,
                selected_when_queried=by_request,
                example=dict(requests=[[GRIDS[g], ix[i]] for g, i in example[0]],
                             proposal=example[1], selected=example[2]))


def attribution(menu, actual, truth, forecast, r):
    """Telescope excess union regret. Isolate proposal quality from the final gate."""
    def challenger(risk):
        return menu[1+int(np.argmin(risk[1:]))]
    js = [challenger(rr) for rr in (r[menu], regret(truth[:3, menu]),
                                     regret(truth[:, menu]), regret(forecast[:, menu]))]
    js.append(actual["proposal"])
    winners = [j if r[j] <= r[0] else 0 for j in js]+[actual["selected"]]
    values = r[winners]
    terms = np.diff(np.r_[min(r), values])
    return dict(challengers=js, winners=winners, values=values, terms=dict(zip(STEPS, terms)),
                excess=values[-1]-min(r), proposal_loss=values[-2]-values[0])


def generation(name, groups, layouts, h, z, goal, weights):
    """Rescore both frozen menus against the same archived generation benchmarks."""
    darcy = np.empty_like(h[0])
    for s in STAGES:
        darcy[groups[s]["index"]] = layouts[f"{s}_{name}_D"]
    for s in STAGES:
        np.testing.assert_allclose(darcy[groups[s]["index"]], layouts[f"{s}_{name}_D"], atol=1.e-13)
    runs = groups["early"]["search"]["runs"][3:]
    bench = np.array(groups["early"]["search"]["generation"]["benchmarks"])
    drift = z[:, 0]-z[0, 0]
    estimate = h[0, 0]+(darcy-darcy[0])[None]+drift[:, None]
    score = loss(extend(estimate, weights), goal)-bench[:, None]
    worst = score.max(axis=0)
    paths = [np.minimum.accumulate([np.inf if v is None else v for v in a["trace"]]) for a in runs]
    outcomes = np.array([a[-1] for a in paths])
    for s in STAGES:
        obj = groups[s]
        expected = loss(estimate[0], goal) if s == "plain" else worst
        np.testing.assert_allclose(expected[obj["index"][1:]],
                                   [r["loss"] for r in obj["search"]["rows"][1:]], atol=1.e-12)
    i = int(np.argmin(worst))
    return dict(scenario_cost=score, score=worst, best=i, minima=outcomes, running_min=paths,
                best_below_trace=min(outcomes)-worst[i],
                shell_changes_from_anchor=(layouts[name] != layouts[name][0]).sum(axis=1),
                seed_starts=[run["start"] for run in runs])


def mix(groups, pre, post, r, weights):
    """Swap the two frozen finalists of each seed, retaining their slots."""
    output = {}
    for which in product("PE", repeat=3):
        menu = [0]
        for i in range(1, 7):
            seed = (i-1) % 3
            obj = groups["plain" if which[seed] == "P" else "early"]
            row = obj["search"]["rows"][i]
            if row["seed"] != seed or row["role"] != ("best" if i <= 3 else "diverse"):
                raise AssertionError("candidate slot")
            menu.append(obj["index"][i])
        if len(set(menu)) != len(menu):
            raise AssertionError("duplicate frozen candidate")
        rec = screen(pre, post, menu, weights)
        output["".join(which)] = dict(menu=menu, proposal=rec["proposal"], selected=rec["selected"],
                                     R=r[rec["selected"]], best=min(r[menu]),
                                     requests=len(rec["history"])-1)
    return output


def compare_fields(estimate, exact, goal, menu):
    """Replace an entire observation block by MAC, leaving the other fixed."""
    with_outer = estimate.copy()
    with_outer[..., :-2, :] = exact[..., :-2, :]
    with_core = estimate.copy()
    with_core[..., -2:, :] = exact[..., -2:, :]
    records = {}
    for key, fields in (("estimate", estimate), ("exact_E", with_outer),
                        ("exact_J", with_core), ("exact", exact)):
        table = loss(fields, goal)
        r = regret(table)
        records[key] = dict(risk=r, challenger=menu[1+int(r[1:].argmin())], best=menu[int(r.argmin())])
    return records


def gate(estimate, exact, goal, j):
    """Use anchor and trial only, at each of the four scenarios."""
    out = {}
    for k, y in (("post", estimate), ("exact", exact)):
        table = loss(y, goal)
        gap = table[:, 1]-table[:, 0]
        margin = min(gap)+max(gap)
        out[k] = dict(gap=gap, margin=margin, selected=0 if margin > 0 else j,
                      decomposition=split_loss(y, goal, 0, 1)["components"])
    # Hold the anchor drift fixed or the layout-dependent increment fixed.
    anchor_error = exact[:, [0]]-estimate[:, [0]]
    relative_error = exact-estimate-anchor_error
    for k, delta in (("anchor_only", anchor_error), ("interaction_only", relative_error)):
        gap = np.diff(loss(estimate+delta, goal), axis=1)[:, 0]
        out[k] = dict(gap=gap, margin=min(gap)+max(gap))
    return out


def diagnose(name, case, layouts, h, z, weights):
    goal = np.array(case["goal"])
    groups = case["stages"]
    exact = extend(h, weights)
    t = loss(exact, goal)
    r = regret(t[:3])
    fields, pre, post = options(h, z, goal, weights)
    recs = {}
    for s, obj in groups.items():
        ix = obj["index"]
        result = screen(pre, post, ix, weights)
        check_screen(obj, result)
        actual = result["selected"]
        j = result["proposal"]
        k = ix.index(j)
        summary = attribution(ix, result, t, pre[:, 3], r)
        sparse = fields[:, result["state"], ix]
        pair = sparse[:, [0, k]].copy()
        pair[:, 1] += h[0, j]-sparse[0, k]
        np.testing.assert_allclose(loss(pair, goal), result["post"][:, [0, k]], atol=1.e-12)
        loc = regret(t[:, ix])
        treatments = {}
        for label, state in (("shared", 0), ("full", 3)):
            alt = decision(pre, post, ix, np.full(7, state, int))
            treatments[label] = dict(proposal=alt["proposal"], selected=alt["selected"], R=r[alt["selected"]])
        phase = obj["methods"]["phase"]
        if ix[phase["proposal"]] != treatments["full"]["proposal"] or (
                ix[phase["selected"]] != treatments["full"]["selected"]):
            raise AssertionError("full R6 decision")
        recs[s] = dict(menu=ix, R=r[actual], screen=result, decomposition=summary,
                       true_local_risk=loc, exact_menu_gate=j if loc[k] <= loc[0] else 0,
                       interventions=treatments, gate=gate(pair, exact[:, [0, j]], goal, j),
                       requests=fixed_queries(pre, post, ix, len(result["history"])-1, r),
                       full_compare=compare_fields(fields[:, 3, ix], exact[:, ix], goal, ix),
                       screen_compare=compare_fields(sparse, exact[:, ix], goal, ix),
                       screening_loss_error=loss(sparse, goal)-pre[:, 3, ix],
                       screening_E_error=norm(sparse[..., :-2, :])-norm(fields[:, 3, ix, :-2, :]),
                       screening_J_error=norm(sparse[..., -2:, :]-goal)-norm(fields[:, 3, ix, -2:, :]-goal))
    old, new = (recs[s]["screen"]["selected"] for s in STAGES)
    change = split_loss(exact, goal, old, new)
    regret_table = t[:3]-t[:3].min(axis=1, keepdims=True)
    active = int(np.argmax(regret_table[:, new]))
    change.update(active=GRIDS[active], slack=r[old]-regret_table[active, old],
                  delta_R=r[new]-r[old], changed=int(np.count_nonzero(layouts[name][old] != layouts[name][new])))
    e = recs["early"]
    delta = {k: e["decomposition"]["terms"][k]-recs["plain"]["decomposition"]["terms"][k]
             for k in STEPS}
    np.testing.assert_allclose(sum(delta.values()), change["delta_R"], atol=1.e-13)
    return dict(keys=case["keys"], R=r, truth=t, oracle=int(r.argmin()), change=change,
                delta=delta, stages=recs, mixes=mix(groups, pre, post, r, weights),
                generation=generation(name, groups, layouts, h, z, goal, weights),
                full_error=loss(fields[:, 3], goal)-t, full_E=norm(fields[:, 3, :, :-2]),
                full_J=norm(fields[:, 3, :, -2:]-goal), E=norm(exact[..., :-2, :]),
                J=norm(exact[..., -2:, :]-goal))


def analyze():
    report = json.loads((DATA/"limit_results.json").read_text(encoding="utf8"))
    weights = np.array(report["weights"])
    records = {}
    with (np.load(DATA/"limit_mac.npz") as mac, np.load(DATA/"limit_ports.npz") as ports,
          np.load(DATA/"limit_layouts.npz") as layouts):
        for name in ARMS:
            h, z = (np.stack([a[f"{name}_{m}"] for m in GRIDS]) for a in (mac, ports))
            records[name] = diagnose(name, report["cases"][name], layouts, h, z, weights)
    return dict(weights=weights, scenarios=(*GRIDS, "proxy"), steps=STEPS, cases=records)


def plot(records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    ink, plain, early, teal, gray = "#152f47", "#326d9e", "#c74f2e", "#007e79", "#607589"
    plt.rcParams.update({"font.size": 10, "axes.labelcolor": ink, "xtick.color": ink,
                         "ytick.color": ink, "text.color": ink, "axes.edgecolor": "#bccbd5",
                         "font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.9))
    fig.subplots_adjust(left=.115, bottom=.09, right=.975, top=.922, wspace=.42, hspace=.46)
    titles = ("A   Union regret of selected layouts", "B   Rotator F   /   early search",
              "C   Cloak F   /   early challenger scores", "D   Cloak M   /   early pair decision")
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, loc="left", pad=14, fontweight="bold", fontsize=12)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
    ax = axes[0, 0]
    ax.grid(axis="x", color="#e5ebf0")
    for k, s, color in ((0, "plain", plain), (1, "early", early)):
        heights = np.array([records[a]["stages"][s]["R"]*1000 for a in ARMS])
        y = np.arange(4)+(.16 if k else -.16)
        ax.barh(y, heights, height=.26, color=color, label=s.capitalize())
        for v, p in zip(heights, y):
            ax.text(v+.18, p, f"{v:.3f}", va="center", color=color, fontsize=9)
    ax.set_yticks(range(4), LABELS)
    ax.invert_yaxis()
    ax.set_xlim(0, 17.2)
    ax.set_xlabel(r"$10^3 R$    (lower is better)")
    ax.legend(loc="lower right")

    ax = axes[0, 1]
    info = records[ARMS[0]]["generation"]
    ax.grid(axis="y", color="#e5ebf0")
    for i, color in enumerate((early, teal, plain)):
        ax.step(range(1, 41), 1.e3*info["running_min"][i], where="post", color=color, lw=2.,
                label=f"Seed {i}")
    rescue = info["score"][4]*1.e3
    ax.axhline(rescue, ls="--", lw=1.4, color=ink)
    ax.text(2., rescue+.45, "Plain row 4 rescored under early objective", fontsize=9)
    ax.set(xlim=(1, 40), ylim=(-6.25, 17), xlabel="Second-stage objective call",
           ylabel=r"$10^3$ × best score so far")
    ax.legend(loc="upper right", ncol=1)

    ax = axes[1, 0]
    info = records[ARMS[2]]["stages"]["early"]
    ax.grid(axis="y", color="#e5ebf0")
    x = np.arange(6)
    for i, (values, label, color) in enumerate([
            (info["true_local_risk"], "MAC", ink), (info["full_compare"]["estimate"]["risk"],
                                                     "Full R6", teal),
            (info["screen_compare"]["estimate"]["risk"], "Screen", early)]):
        ax.bar(x+(i-1)*.25, 1.e3*values[1:], width=.225, label=label, color=color)
    ax.set_xticks(x, info["menu"][1:])
    ax.set(xlabel="Union row ID (anchor included in scoring)", ylabel=r"$10^3$ × menu regret",
           ylim=(0., 5.1))
    ax.legend(ncol=3, loc="upper left")

    ax = axes[1, 1]
    info = records[ARMS[3]]["stages"]["early"]["gate"]
    vals = np.array([info[k]["margin"] for k in ("post", "anchor_only", "interaction_only", "exact")])*1.e5
    ax.grid(axis="x", color="#e5ebf0")
    ax.axvline(0., color=gray, lw=1.)
    ax.barh(np.arange(4), vals, color=[early if a < 0 else plain for a in vals], height=.52)
    for i, a in enumerate(vals):
        ax.text(a+np.sign(a)*.14, i, f"{a:+.2f}", va="center", ha="right" if a < 0. else "left")
    ax.set_yticks(range(4), ("Post-M20", "Fix anchor", "Fix interaction", "MAC"))
    ax.invert_yaxis()
    ax.set(xlim=(-5., 5.5), xlabel=r"Trial wins   $\leftarrow\quad 10^5 D\quad\rightarrow$   Anchor wins")
    ax.xaxis.set_major_locator(MaxNLocator(6))
    fig.savefig(ROOT/"figures/tangent_diagnosis.png", dpi=185)
    plt.close(fig)


def main():
    result = analyze()
    cases = result["cases"]
    rows = []
    for name, c in cases.items():
        for s, p in c["stages"].items():
            a, b = p["decomposition"], p["screen"]
            rows.append(dict(arm=name, stage=s, oracle=c["oracle"], R_star=min(c["R"]),
                             best_in_menu=a["winners"][0], true_menu=a["winners"][1],
                             full_challenger=a["challengers"][3], proposal=b["proposal"],
                             selected=b["selected"], R=p["R"], excess=a["excess"], **a["terms"]))
    (DATA/"tangent_diagnosis.json").write_text(
        json.dumps(result, indent=2, allow_nan=False, default=lambda x: x.tolist())+"\n", encoding="utf8")
    with (DATA/"tangent_diagnosis.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(cases)


if __name__ == "__main__":
    main()
