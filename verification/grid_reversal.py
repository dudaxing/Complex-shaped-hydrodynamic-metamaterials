"""Two-layout, two-grid spectral loss identities using archived observations only."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from reproduction.geometry import device_region_masks, unit_centroids_mm


HERE = Path(__file__).resolve().parent
DATA = HERE/"data"
RESULT = DATA/"grid_reversal.json"
MAPS = DATA/"grid_reversal.npz"
FIGURE = HERE/"figures"/"grid_reversal.png"
MESHES = ("M20", "M25", "M30")
STEPS = ((0, 1), (0, 2), (1, 2))
RULES = {"avg": "average", "B": "band", "C": "conserve"}
TARGET = np.exp(-1.)*np.eye(2)


def spectrum(u):
    """Squared norm, squared spectral gap, principal right vector and axis angle."""
    val, vec = np.linalg.eigh(u.T@u)
    q = vec[:, 1]
    return val[1], val[1]-val[0], q, np.degrees(np.arctan2(q[1], q[0])) % 180.


def core_terms(u):
    a = (u[0, 0]+u[1, 1])/2
    b = (u[1, 0]-u[0, 1])/2
    d = np.hypot(u[0, 0]-u[1, 1], u[0, 1]+u[1, 0])/2
    return dict(bias=a, spin=b, dev=d, squared=[a*a, b*b, d*d, 2*np.hypot(a, b)*d])


def threshold(grid):
    """Unique zero for a common scalar shift if the monotonicity test succeeds."""
    a, b = grid["core"]
    lower = 2*(b["bias"]-a["bias"]-a["dev"]-b["dev"])
    if lower <= 0.:
        return None

    def value(c, t):
        return (np.hypot(c["bias"]+t, c["spin"])+c["dev"])**2

    width = abs(grid["gap"][2])/lower+1.e-12
    lo, hi = -width, width
    for _ in range(64):
        mid = (lo+hi)/2
        if grid["gap"][0]+value(b, mid)-value(a, mid) > 0.:
            hi = mid
        else:
            lo = mid
    return dict(lower_slope=lower, root=(lo+hi)/2)


def squared(u):
    return np.linalg.norm(u, 2)**2


def split(old, new):
    """Each input is [layout A, layout B] × rows × two columns, with target removed.

    The first ledger holds each layout's old maximizing axis fixed, then
    unlocks it. A separate ledger allows the axis to adapt at every vertex
    of the common/differential field parallelogram.
    """
    old, new = np.asarray(old, float), np.asarray(new, float)
    if (old.ndim != 3 or old.shape[0] != 2 or old.shape[2] != 2 or old.shape != new.shape
            or not old.shape[1] or not np.isfinite(old).all() or not np.isfinite(new).all()):
        raise ValueError("expected two finite pairs of aligned two-column matrices")
    drift = new-old
    h = drift.mean(axis=0)
    d = drift[1]-drift[0]
    maps, axes = [], []
    for i, (u, v) in enumerate(zip(old, new)):
        _, gap0, x, angle0 = spectrum(u)
        _, gap1, y, angle1 = spectrum(v)
        z = (u+v)@x
        power = (v@y)**2-(v@x)**2
        theta = np.arccos(np.clip(abs(x@y), 0., 1.))
        assert_allclose(power.sum(), gap1*np.sin(theta)**2, atol=2.e-14)
        maps.append(np.column_stack((z*(h@x), z*(d@x)*(i-.5), power)))
        axes.append(dict(deg=[angle0, angle1], turn_deg=np.degrees(theta),
                         gap=[gap0, gap1], release=power.sum()))
    rows = maps[1]-maps[0]
    terms = rows.sum(axis=0)

    def contrast(pair):
        return squared(pair[1])-squared(pair[0])

    g0, g1 = contrast(old), contrast(new)
    hc = contrast(old+h)
    dc = contrast(old+np.stack((-.5*d, .5*d)))
    common = .5*((hc-g0)+(g1-dc))
    differential = .5*((dc-g0)+(g1-hc))
    # This one-sided construction needs only layout A at the newer grid.
    trial = old[1]+drift[0]
    anchor = squared(trial)-squared(new[0])
    dn = np.linalg.norm(d, 2)
    bound = 2*np.linalg.norm(trial, 2)*dn+dn*dn
    if abs(g1-anchor) > bound+2.e-14:
        raise ArithmeticError("anchor error exceeds the spectral perturbation bound")
    actual = g1-g0
    err = max(abs(terms.sum()-actual), abs(common+differential-actual))
    assert_allclose(err, 0., atol=2.e-14, rtol=0.)
    return dict(initial=g0, final=g1, change=actual,
                common_norm=np.linalg.norm(h, 2), mismatch_norm=dn,
                frozen=terms.tolist(), axes=axes, common_only=hc, mismatch_only=dc,
                adaptive=[common, differential], anchor=anchor, bound=bound,
                closure=err), rows


def comparison(a, b, near):
    """Compare two layouts in grid order M20, M25, M30."""
    y = np.stack((a, b))
    w, c = y[:, :, :-2], y[:, :, -2:]-TARGET
    near = np.asarray(near, bool)
    if w.shape != (2, 3, 2*len(near), 2):
        raise ValueError("observation and exterior mask lengths disagree")
    grids = {}
    for k, m in enumerate(MESHES):
        e, j = [squared(x[1, k])-squared(x[0, k]) for x in (w, c)]
        core = [core_terms(x) for x in c[:, k]]
        pieces = np.subtract(core[1]["squared"], core[0]["squared"])
        assert_allclose(pieces.sum(), j, atol=2.e-14)
        grids[m] = dict(gap=[e, j, e+j], core=core, J_pieces=pieces.tolist())
    records, spatial = {}, {}
    for i, k in STEPS:
        key = MESHES[i]+"_"+MESHES[k]
        e, rows = split(w[:, i], w[:, k])
        j, _ = split(c[:, i], c[:, k])
        maps = rows.reshape(len(near), 2, 3).sum(axis=1)
        e["near"] = maps[near].sum(axis=0).tolist()
        e["far"] = maps[~near].sum(axis=0).tolist()
        spatial[key] = maps
        # Modify only the common scalar bias of the core, without changing W.
        bias = np.trace((c[:, k]-c[:, i]).mean(axis=0))/2
        a1, b1 = c[:, i]+bias*np.eye(2)
        total = {name: e[name]+j[name] for name in (
            "initial", "final", "change", "common_only", "mismatch_only", "anchor", "bound")}
        total["bias_only"] = e["initial"]+squared(b1)-squared(a1)
        total["bias_step"] = bias
        for name in ("frozen", "adaptive"):
            total[name] = np.add(e[name], j[name]).tolist()
        total["fixed_axes"] = total["initial"]+sum(total["frozen"][:2])
        total["margin"] = abs(total["anchor"])-total["bound"]
        records[key] = dict(E2=e, J2=j, L2=total)
    return dict(grids=grids, steps=records, M20_bias_threshold=threshold(grids["M20"])), spatial


def _read(stem):
    return json.loads((DATA/(stem+".json")).read_text(encoding="utf-8"))


def _check(fields, metrics):
    for y, z in zip(fields, metrics, strict=True):
        e, j = np.linalg.norm(y[:-2], 2), np.linalg.norm(y[-2:]-TARGET, 2)
        assert_allclose([e, j, np.hypot(e, j)], [z[t] for t in ("E", "J", "L")],
                        atol=1.e-12, rtol=0.)
        assert_allclose(y[-2:], z["C"], atol=1.e-12, rtol=0.)


def archives():
    fixed = _read("band_fixed_results")["cases"]
    checks = _read("band_swap_results")
    center = _read("port_mfdco_results")["cases"]
    refined = _read("port_mfdco_refinement")
    layouts, keys = {}, {}
    with (np.load(DATA/"port_mfdco_fields.npz") as old,
          np.load(DATA/"port_mfdco_M30.npz") as fine,
          np.load(DATA/"band_fixed_fields.npz") as variants,
          np.load(DATA/"band_swap_fields.npz") as swapped):
        assert_array_equal(swapped["goal"], TARGET)
        x, y = unit_centroids_mm()
        _, shell, outside = device_region_masks(x, y, "comp_cloak")
        outer = outside & (abs(x) < 1.84) & (abs(y) < 1.84)
        assert_array_equal(swapped["outer"], outer)
        s = np.pad(shell, 1)
        near = (s[2:, 1:-1] | s[:-2, 1:-1] | s[1:-1, 2:] | s[1:-1, :-2])[outer]
        assert_array_equal(swapped["first_outside"], near)
        for code in range(8):
            label = "S"+str(code)
            layouts[label] = np.stack([swapped[m][code] for m in MESHES])
            keys[label] = checks["layouts"][code]["key"]
            _check(layouts[label], [checks["analyses"][m]["rows"][code] for m in MESHES])
        for arm, case, code in (("F", "comp_cloak_free", "S0"), ("M", "comp_cloak_matched", "S7")):
            control = fixed[case]
            k = control["index"]
            row = center[case]["search"]["rows"][k]
            assert_array_equal(control["x"], row["x"])
            assert_array_equal([center[case]["validation"]["selected"]["port6"],
                                refined[case]["selected"]], [k, k])
            y0 = np.stack([old[case+"_H"][k], old[f"{case}_M25_{k}"], fine[f"{case}_M30_{k}"]])
            assert_allclose(y0, layouts[code], atol=1.e-11, rtol=0.)
            key = control["center"]["key"]
            if not key == row["key"] == refined[case]["key"] == keys[code]:
                raise ValueError("inconsistent center geometry")
            layouts[arm+"_A"], keys[arm+"_A"] = y0, key
            _check(y0, [control["center"][m] for m in MESHES])
            for letter, rule in RULES.items():
                label = arm+"_"+letter
                layouts[label] = np.stack([variants[f"{case}_{rule}_{m}"] for m in MESHES])
                keys[label] = control[rule]["key"]
                _check(layouts[label], [control[rule][m] for m in MESHES])
    cross = _read("band_diagnosis_60")
    with np.load(DATA/"band_diagnosis_60.npz") as extra:
        layouts["post60"] = np.stack([extra[m] for m in MESHES])
    keys["post60"] = cross["key"]
    _check(layouts["post60"], [cross["observations"][m] for m in MESHES])
    return layouts, keys, outer, near


def analyze():
    layouts, keys, outer, near = archives()
    comparisons = [(arm+"_A", arm+"_"+rule) for arm in "FM" for rule in RULES]
    comparisons.extend(combinations(["S"+str(i) for i in range(8)], 2))
    comparisons.append(("F_A", "post60"))
    results = dict(layouts=keys, meshes=MESHES, exterior=len(near), near=int(near.sum()),
                   gap_order=["E2", "J2", "L2"],
                   J_order=["bias2", "spin2", "dev2", "cross"],
                   frozen_order=["common", "mismatch", "axis_release"],
                   adaptive_order=["common", "mismatch"], pairs={})
    # Transfer one drift to *all* layouts, even across the free/matched arms.
    # Only F_A from the target grid enters these predictions.
    def score(y):
        return squared(y[:-2])+squared(y[-2:]-TARGET)

    global_anchor = {}
    for i, k in STEPS:
        g = layouts["F_A"][k]-layouts["F_A"][i]
        part = np.zeros_like(g)
        part[-2:] = np.eye(2)*np.trace(g[-2:])/2
        global_anchor[MESHES[i]+"_"+MESHES[k]] = {
            variant: {name: score(x[i]+offset) for name, x in layouts.items()}
            for variant, offset in (("all", g), ("bias", part))}
    results["transfer_from_F_A"] = global_anchor
    for a, b in comparisons:
        rec, spatial = comparison(layouts[a], layouts[b], near)
        results["pairs"][a+"__"+b] = rec
        if (a, b) == ("F_A", "F_B"):
            maps = dict(outer=outer, first_outside=near, **spatial)
    results["max_closure"] = max(
        step[k]["closure"] for rec in results["pairs"].values()
        for step in rec["steps"].values() for k in ("E2", "J2"))
    return results, maps


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rec = results["pairs"]["F_A__F_B"]
    step = rec["steps"]["M20_M30"]
    total = step["L2"]
    ink, blue, red, teal = "#1B3043", "#206AA5", "#BE4A2F", "#0A746B"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink})
    fig = plt.figure(figsize=(13.5, 8.6), facecolor="white")
    fig.text(.064, .947, "Why the complex cloak changes rank", weight="bold", fontsize=20)
    fig.text(.064, .904, "Fixed free mapping    /    A  centre sampling     ·     B  first-layer correction"
             "     ·     Negative B − A favours B", fontsize=11, color="#516A7B")
    a, b, c, d = [fig.add_axes([x, y, .383, .294])
                  for y in (.526, .091) for x in (.081, .582)]
    for ax, title in zip((a, b, c, d), (
            "a    The core changes the ranking", "b    Signed core bias shifts down in both layouts",
            "c    From M20 to M30 with the old axes held first", "d    Isolating the common scalar shift at M20")):
        ax.set_title(title, loc="left", pad=12, weight="bold", fontsize=12)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE6EC", lw=.8)
        ax.axhline(0., color=ink, lw=.85)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9.5)
    gaps = np.array([r["gap"] for r in rec["grids"].values()])*1.e6
    x = np.arange(3)
    for k, (color, label) in enumerate(((blue, "$E^2$"), (red, "$J^2$"), (teal, "$L^2$"))):
        a.bar(x+.245*(k-1), gaps[:, k], color=color, label=label, width=.223)
    a.set(xticks=x, xticklabels=MESHES, ylabel="B − A  (×10⁻⁶)", ylim=(-305, 560))
    a.legend(frameon=False, ncol=3, loc="upper right", handlelength=1.4, columnspacing=1.2)
    for k, (color, label) in enumerate(((blue, "A"), (red, "B"))):
        y = [v["core"][k]["bias"]*1.e3 for v in rec["grids"].values()]
        b.plot(x, y, "o-", ms=6.6, lw=2.1, color=color)
        for j in range(3):
            b.text(x[j]+.05, y[j]+.9, (label+"  " if j == 0 else "")+f"{y[j]:+.2f}",
                   color=color, fontsize=10, weight="bold" if j == 0 else "normal")
    b.set(xticks=x, xticklabels=MESHES, xlim=(-.14, 2.43), ylim=(-14, 18),
          ylabel="Half trace of core error  (×10⁻³)")
    h, diff, axis = total["frozen"]
    levels = np.array([0., total["initial"], total["initial"]+h, total["fixed_axes"],
                       total["final"], 0.])*1.e6
    for i, (col, label) in enumerate(zip((ink, blue, blue, red, teal),
            (levels[1], 1.e6*h, 1.e6*diff, 1.e6*axis, levels[-2]))):
        low, high = sorted(levels[i:i+2])
        c.bar(i, high-low, bottom=low, width=.68, color=col)
        if i < 4:
            c.plot([i+.34, i+.66], [levels[i+1]]*2, color=ink, lw=.9, ls="--")
        pos = low-26 if i in (3, 4) else high+24
        c.text(i, pos, f"{label:+.1f}", ha="center", va="top" if i in (3, 4) else "bottom",
               color=col, weight="bold", fontsize=9.5)
    c.set(xticks=np.arange(5), xticklabels=["M20", "Common", "Mismatch", "New axes", "M30"],
          ylabel="B − A in $L^2$  (×10⁻⁶)", ylim=(-338, 594))
    p, q = rec["grids"]["M20"]["core"]
    def shift(t):
        def core(z):
            return (np.hypot(z["bias"]+t, z["spin"])+z["dev"])**2
        return (gaps[0, 0]+1.e6*(core(q)-core(p)))
    t = np.linspace(-.015, .001, 300)
    d.plot(t*1.e3, shift(t), lw=2.5, color=teal)
    root = rec["M20_bias_threshold"]["root"]*1.e3
    d.axvline(root, ls="--", lw=1., color="#536F7E")
    d.text(root-.28, 470, f"Zero at {root:.2f}", ha="right", color="#536F7E", fontsize=9.5)
    for tx, label in ((0., "M20"), (rec["steps"]["M20_M25"]["L2"]["bias_step"], "M25 drift"),
                      (total["bias_step"], "M30 drift")):
        d.scatter(tx*1.e3, shift(tx), s=45, color=ink, zorder=3)
        d.annotate(label, (tx*1.e3, shift(tx)), xytext=(-7, 9), textcoords="offset points",
                   ha="right", weight="bold", fontsize=9.4)
    d.set(xlim=(-15.7, 1.2), ylim=(-249, 607), xlabel="Common core bias shift  (×10⁻³)",
          ylabel="B − A in $L^2$  (×10⁻⁶)")
    d.xaxis.labelpad = 8.
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, dpi=180)
    plt.close(fig)


def main():
    results, maps = analyze()
    RESULT.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    np.savez_compressed(MAPS, **maps)
    plot(results)
    print("Pairs", len(results["pairs"]), "maximum closure error", results["max_closure"])


if __name__ == "__main__":
    main()
