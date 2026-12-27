"""Offline complex-concentrator gain decomposition on the frozen Stop panel.

No pressure or R6 solves. All high-grid substitutions use identical layouts and
the same mesh, scenario and background for candidate and reference.
"""
import argparse
from itertools import product
from math import exp, fsum, hypot, sqrt
from pathlib import Path

import numpy as np

from .active_mac import offsets
from .reserve_select import fronts, pick
from .stop_model import (ALL, DATA, EPS, LEVELS, TOL, criterion, frozen, geometry_id,
                         load, process, report, rows, scale, values, write_table)

DEVICE = "comp_conc"
GOAL = exp(.5)
GRIDS = (30, 40, 50, 60)
SOURCES = ("minus2_background", "height1680", "height1720")
CHAIN = ("inc", "best", "hedge", "guard", "refine")
OTHER = tuple(s for m, s in LEVELS["panel"] if m == 30 and s not in SOURCES)
TAGS = dict(zip(ALL, "HBCSLGR", strict=True))
LINE = EPS + 10*TOL


def subset(label):
    return [q for q in rows(label) if q["device"] == DEVICE]


def support():
    """Use geometry identifiers to resolve historical aliases in stop_high."""
    layouts = {**frozen(), **load(DATA/"stop_shortlist.npz")}
    keys = {geometry_id(*layouts[DEVICE, v]): v for v in ALL}
    if len(keys) != len(ALL):
        raise ValueError("Duplicate geometry")
    bank = {}
    for label in ("panel", "census", "high_points", "extra_points"):
        for q in subset(label):
            m, s = int(q["mesh"]), q["scenario"]
            if label == "panel" and q["method"] != "direct":
                continue
            if label == "high_points" and m <= 40:
                continue
            tag = keys[q["key"]]
            if label != "high_points" and tag != q["variant"]:
                raise ValueError("Wrong geometry")
            if (tag, m, s) in bank:
                raise ValueError("Duplicate measurement")
            bank[tag, m, s] = q
    # New S and L have just one high-mesh source. Do not fill missing entries.
    expected = {(v, m, s) for v in ALL for m, s in LEVELS["panel"]}
    expected |= {(v, m, s) for v in CHAIN for m in GRIDS[2:] for s in SOURCES}
    expected |= {(v, m, SOURCES[0]) for v in set(ALL)-set(CHAIN) for m in GRIDS[2:]}
    if set(bank) != expected:
        raise ValueError("Wrong comparison panel")
    return bank, layouts, keys


def gap(a, q):
    """Signed H error a and signed increment q, both in micrometres per second."""
    return abs(a+q)-abs(a)


def gap_bounds(alo, ahi, qlo, qhi):
    """Sharp extrema over a Cartesian box, allowing either branch to switch."""
    if not alo <= ahi or not qlo <= qhi:
        raise ValueError("Reversed interval")
    # At fixed q, the function is monotone in a with slope 0 or +/-2.
    # At either endpoint a, the minimum in q can also be at the kink -a.
    points = [gap(a, q) for a in (alo, ahi)
              for q in (qlo, qhi, min(qhi, max(qlo, -a)))]
    return min(points), max(points)


def polar(obs):
    z = .5*complex(float(obs["Cxx"])+float(obs["Cyy"]),
                   float(obs["Cyx"])-float(obs["Cxy"]))
    w = .5*complex(float(obs["Cxx"])-float(obs["Cyy"]),
                   float(obs["Cyx"])+float(obs["Cxy"]))
    r, b = abs(z), abs(w)
    gain = sqrt((r-b)*(r+b))
    f = abs(gain-GOAL)
    j = abs(z-GOAL)+b
    e = float(obs["E"])
    out = dict(gain=gain, b=b, J=j, E=e, F=f, L=hypot(j, e))
    if max(abs(u-float(obs[name])) for name, u in out.items()) > 1.e-11:
        raise ArithmeticError("Inconsistent polar reconstruction")
    return dict(out, r=r, gain_shift=gain-r, radial=abs(r-GOAL)-f,
                angular=abs(z-GOAL)-abs(r-GOAL))


def decompose(bank):
    """Exact decomposition into gain, absolute-value fold and spectral losses."""
    for s, m in product(SOURCES, GRIDS):
        u = scale(s)
        h = polar(bank["inc", m, s])
        a = u*(h["gain"]-GOAL)
        for v in CHAIN[1:]:
            x = polar(bank[v, m, s])
            diff = {j: u*(x[j]-h[j]) for j in x}
            q = diff["gain"]
            we, wj = ((x[j]+h[j])/(x["L"]+h["L"]) for j in ("E", "J"))
            df, dl = gap(a, q), diff["L"]
            split = dict(outer=we*diff["E"], gain=wj*df,
                         radial=wj*diff["radial"], angular=wj*diff["angular"],
                         anti=wj*diff["b"])
            if (abs(fsum(split.values())-dl) > 1.e-10 or abs(df-diff["F"]) > 1.e-10
                    or abs(diff["r"]+diff["gain_shift"]-q) > 1.e-10):
                raise ArithmeticError("Decomposition did not close")
            yield dict(variant=v, key=bank[v, m, s]["key"], mesh=m, scenario=s, speed=u,
                       a=a, q=q, q_radius=diff["r"], q_anti=diff["gain_shift"],
                       fold=df-q, DL=dl, DF=df, passed=int(max(dl, df) <= LINE), **split)


def path(bank, layouts, keys):
    """Ordered finite differences. No single-cell derivative is inferred."""
    ledger = {}
    for label in ("costs", "high_costs", "extra_costs"):
        for item in subset(label):
            m = int(item["mesh"])
            if item["key"] in keys and (label == "costs" or m > 40):
                k = keys[item["key"]], m, item["source"]
                if k in ledger:
                    raise ValueError("Duplicate MAC metadata")
                ledger[k] = item
    touched = set()
    for a, v in zip(CHAIN[:-1], CHAIN[1:], strict=True):
        i, p = layouts[DEVICE, a]
        j, r = layouts[DEVICE, v]
        changed = (i != j) | (p != r).any(axis=-1)
        cells = {tuple(ij) for ij in np.argwhere(changed)}
        if not cells or touched & cells or np.any(offsets(DEVICE, SOURCES[0])[changed]):
            raise ValueError("Changed edit chain")
        touched.update(cells)
        for m, s in product(GRIDS, SOURCES):
            t = process(s)[1]
            before, after = ledger[a, m, t], ledger[v, m, t]
            edits = {k: int(after[k])-int(before[k]) for k in ("ndof", "nnz", "sealed")}
            x, h = bank[v, m, s], bank[a, m, s]
            yield dict(parent=a, variant=v, mesh=m, scenario=s, key=x["key"],
                       cells=" ".join(f"{i},{j}" for i, j in sorted(cells)), count=len(cells),
                       gain_delta=scale(s)*(float(x["gain"])-float(h["gain"])), **edits)


def transfer(bank, v, m, n, s, t):
    """Hold out the candidate on (n,s), condition on H and a different measured donor."""
    if s == t or process(s)[1] == process(t)[1] or n <= m or v == "inc":
        raise ValueError("Require a distinct donor source and forward transfer")

    def inc(i, j):
        return float(bank[v, i, j]["gain"])-float(bank["inc", i, j]["gain"])

    def ref(i, j):
        return scale(j)*(float(bank["inc", i, j]["gain"])-GOAL)

    def legacy(i, j):
        return gap(ref(i, j), scale(j)*inc(i, j))

    old, new = inc(m, s), inc(n, t)
    anchor = ref(n, s)
    u = scale(s)
    return dict(carry=legacy(m, s), folded=legacy(m, s)+legacy(n, t)-legacy(m, t),
                base=gap(anchor, u*old), donor=gap(anchor, u*new),
                signed=gap(anchor, u*(old+new-inc(m, t))))


def comparisons(bank):
    for m, n, targets, donors in (
            (30, 40, SOURCES, SOURCES), (40, 50, SOURCES, SOURCES),
            (40, 60, SOURCES, SOURCES), (50, 60, SOURCES, SOURCES),
            (30, 40, OTHER, SOURCES[:1])):
        for v, s, t in product(CHAIN[1:], targets, donors):
            if s == t:
                continue
            p = transfer(bank, v, m, n, s, t)
            y = scale(s)*(float(bank[v, n, s]["F"])-float(bank["inc", n, s]["F"]))
            yield dict(variant=v, key=bank[v, n, s]["key"], coarse=m, fine=n, scenario=s,
                       anchor=t, group="matched" if s in SOURCES else "other", actual=y, **p)


def masks(bank):
    """Retain 114 terms. Replace both candidate and H on each selected scenario."""
    for use in product((0, 1), repeat=3):
        promoted = {s for s, x in zip(SOURCES, use, strict=True) if x}
        panel = [(m+20 if s in promoted else m, s) for m, s in LEVELS["panel"]]
        scores = []
        for v in CHAIN:
            hard = 0.
            for target in (LEVELS["train"], LEVELS["direct"], panel):
                design = [bank[v, m, s] for m, s in target]
                control = [bank["inc", m, s] for m, s in target]
                l, f, _ = values(DEVICE, control)
                speed = np.array([scale(s) for m, s in target])
                q = report(criterion(DEVICE, *values(DEVICE, design), inherited=hard,
                                     reference=(l, f, speed)))
                hard = q["hard"]
            delta = speed*(values(DEVICE, design)[1]-f)
            m, s = panel[int(np.argmax(delta))]
            scores.append(dict(mask="m"+"".join(map(str, use)), variant=v, key=design[0]["key"],
                               peak_mesh=m, peak_case=s, **q))
        fronts(scores)
        winner = pick(scores)
        for q in scores:
            yield dict(q, chosen=int(q is winner))


def tables():
    bank, layouts, keys = support()
    return dict(signed=list(decompose(bank)), path=list(path(bank, layouts, keys)),
                transfer=list(comparisons(bank)), masks=list(masks(bank)))


def plot(data, path):
    """Plot the old matched geometries only. Import matplotlib on demand."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

    ink, dark, blue, green, plum = "#143044", "#597385", "#47619b", "#00796b", "#a32d58"
    colors = (dark, blue, green, plum)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": "#b4c4cc",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "xtick.color": dark, "ytick.color": dark}):
        fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.7))
        fig.subplots_adjust(top=.828, left=.092, right=.97, bottom=.145, hspace=.54, wspace=.37)
        fig.text(.046, .942, "Why three complex concentrator layouts were rejected",
                 weight="bold", fontsize=17)
        fig.text(.046, .901, "Original layouts and direct MAC solutions only. Each substitution changes both meshes of one manufacturing case.",
                 fontsize=10.5, color=dark)
        a, b, c, d = axes.flat
        for ax in (a, b):
            ax.set_xticks(GRIDS, [f"M{m}" for m in GRIDS])
            ax.grid(axis="y", color="#e4ebed")
            ax.axhline(0., lw=.9, color=dark)
            ax.set_axisbelow(True)
        a.set_title("a   Reference change at 1,680 μm depth", pad=13)
        pts = [q for q in data["signed"] if q["scenario"] == "height1680" and q["variant"] == "hedge"]
        for k, label, col, mark in (("q", "Signed C − H gain", blue, "s"),
                                     ("DF", "Absolute errors, C − H", plum, "o")):
            a.plot(GRIDS, [q[k] for q in pts], marker=mark, label=label, color=col, lw=2, ms=7)
        a.axhline(EPS, lw=1.5, ls=":", color=ink, label="Limit")
        a.set_ylim(-.029, .129)
        a.set_ylabel("Equivalent velocity (μm/s)")
        a.legend(loc="lower right", frameon=True, edgecolor="none", framealpha=1., fontsize=9)
        b.set_title("b   Each successive layout change", pad=13)
        for v, col in zip(CHAIN[1:], colors, strict=True):
            vals = [q for q in data["path"] if q["variant"] == v and q["scenario"] == SOURCES[0]]
            label = f"{TAGS[vals[0]['parent']]} → {TAGS[v]}"
            b.plot(GRIDS, [q["gain_delta"] for q in vals], label=label, color=col, marker="o", lw=2)
        b.set_ylabel("Signed gain change (μm/s)")
        b.set_ylim(-.018, .106)
        b.legend(frameon=False, loc="upper left", ncol=4, columnspacing=.9, fontsize=9)
        c.set_title("c   Margin to the 0.10 μm/s limit", pad=13)
        table = [q for q in data["masks"] if q["variant"] != "inc"]
        z = np.array([EPS-q["DF"] for q in table]).reshape(8, 4).T
        cmap = LinearSegmentedColormap.from_list("margin", ["#db7297", "#f9fbfd", "#64b5ae"])
        c.imshow(z, cmap=cmap, aspect="auto", norm=TwoSlopeNorm(vmin=-.055, vcenter=0, vmax=.05))
        c.set_yticks(range(4), ["B", "C", "G", "R"])
        c.set_xticks(range(8), [q["mask"][1:] for q in table[::4]])
        c.set_xlabel("Sources moved to M50 and M60")
        for (i, j), val in np.ndenumerate(z):
            c.text(j, i, f"{val*1000:.1f}", ha="center", va="center", fontsize=9, weight="bold")
        d.set_title("d   Transfer error by test panel", pad=13)
        for i, (tag, name, col) in enumerate((("matched", "Three critical cases", green),
                                              ("other", "Other 54 cases", plum))):
            samples = [q for q in data["transfer"] if q["group"] == tag]
            means = [np.mean([abs(q[k]-q["actual"]) for q in samples])
                     for k in ("carry", "folded", "base", "donor", "signed")]
            d.barh(np.arange(5)+(i-.5)*.33, means, height=.28, color=col, label=name)
        d.set_yticks(range(5), ("Carry", "Folded drift", "Update H", "Donor only", "Signed drift"))
        d.set_ylim(5.45, -.6)
        d.grid(axis="x", color="#e4ebed")
        d.set_axisbelow(True)
        d.set_xlabel("Mean absolute error (μm/s)")
        d.legend(loc="lower left", ncol=2, frameon=False, fontsize=9)
        fig.text(.047, .063, "Panel b uses the −2 μm offset outside the shell. Panel c reports margins in nm/s. Negative entries fail.",
                 color=dark)
        fig.text(.047, .034, "Digits in panel c denote the outside-shell offset, 1,680 μm depth and 1,720 μm depth respectively. A 1 selects the finer pair.",
                 color=dark)
        fig.savefig(path, facecolor="white", dpi=160, bbox_inches="tight")
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--plot", type=Path)
    a = p.parse_args()
    data = tables()
    if a.out:
        a.out.mkdir(exist_ok=True, parents=True)
        for k, val in data.items():
            write_table(a.out/f"restore_gain_{k}.csv", val)
    if a.plot:
        plot(data, a.plot)
    print({k: len(val) for k, val in data.items()})


if __name__ == "__main__":
    main()
