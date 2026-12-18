"""Generate the three device figures directly from the committed tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .collect_limit import read
from .neighbor_fields import DATA


FIG = Path(__file__).parent/"figures"
INK = "#182E43"
TEAL = "#007970"
ORANGE = "#C2542F"
GOLD = "#DA9836"
BLUE = "#477AA4"
LIGHT = "#DDE6EB"
MODE = ("legacy", "shared", "all", "phase", "screen", "adaptive")
LABELS = ("M20", "Shared", "All R6", "+ Proxy", "Screen", "Adaptive")
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "axes.spines.right": False, "axes.spines.top": False,
                     "axes.edgecolor": "#95A6AE", "xtick.color": INK, "ytick.color": INK,
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.titlepad": 11., "legend.frameon": False, "legend.fontsize": 9})


def table(name):
    with (DATA/("limit_"+name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG/("limit_"+name+".png"), dpi=175, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def tag(name):
    d, kind, condition = name.split("_")
    lab = dict(cloak="cloak", rot="rotator", conc="concentrator")[kind]
    return ("Circular " if d == "circ" else "Complex ")+lab+("  F" if condition == "free" else "  M")


def background():
    study = read(DATA/"limit_projection.json")
    ref = read(DATA/"limit_results.json")
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.4), layout="constrained")
    p, q, u, v = ax.flat
    bg = ref["backgrounds"]
    grid = np.array([int(k) for k in bg])
    k = np.array([bg[k]["periodic"] for k in bg])
    phase = study["phase"]
    p.axhline(0., color=INK, lw=1, ls="--")
    p.scatter(list(map(int, phase)), [(x/ref["ref"]-1.)*100 for x in phase.values()],
              marker="o", c="#A4B5C2", s=25)
    for selected, color, label in ((grid <= 30, BLUE, "Inputs"), (grid > 30, ORANGE, "Checks")):
        p.scatter(grid[selected], (k[selected]/ref["ref"]-1.)*100, color=color, label=label, s=50)
    p.set(title="a   Square background, relative to calibration",
          ylabel="Permeability offset (%)", xticks=[20, 25, 30, 33, 35, 40, 45],
          xlabel="Cells per pitch")
    p.legend(ncol=2, loc="lower right")
    methods = ("carry", "average", "cell", "linear", "quadratic", "joint")
    labels = ["M30", "Mean", "Cell", "h", "h²", "Cell+h"]
    pos = np.arange(len(labels))
    for i, (lab, values) in enumerate(study["errors"].items()):
        q.scatter(pos+(i-1)*.21, [100*values[m] for m in methods],
                  color=(BLUE, TEAL, ORANGE)[i], label=lab.title(), marker=("s", "o", "^")[i], s=40)
    q.set(title="b   Tensor prediction against fitted cells", yscale="log",
          ylabel="Frobenius error (%)", xticks=pos, xticklabels=labels)
    q.set_ylim(bottom=.011)
    q.legend(ncol=3, loc="lower center")
    data = table("anchors")
    for a, target, title in ((u, "mesh", "c   Predict a specified finite grid"),
                            (v, "limit", "d   Compare one limit estimate to each grid")):
        for i, m in enumerate((33, 35, 40)):
            sub = [r for r in data if int(r["mesh"]) == m and r["prediction"] == target]
            y = [np.mean([float(r["abs_L"]) for r in sub if r["method"] == k]) for k in methods]
            a.bar(pos+(i-1)*.25, 1000.*np.array(y), .23, label=f"M{m}",
                  color=(TEAL, BLUE, ORANGE)[i])
        a.set(title=title, xticks=pos, xticklabels=labels, ylabel="Mean absolute L gap  (×10⁻³)")
        a.legend(ncol=3, loc="upper left")
        a.margins(y=.22)
    save(fig, "transfer")


def decisions():
    db = read(DATA/"limit_statistics.json")
    summary = db["summary"]["methods"]
    cases = db["cases"]
    y = np.arange(len(cases))
    fig = plt.figure(figsize=(12, 7.6), layout="constrained")
    axes = fig.subplot_mosaic([["a", "b"], ["a", "c"]], width_ratios=[1.08, 1.15])
    a, b, c = (axes[k] for k in "abc")
    ticks = np.arange(len(MODE))
    for i, (s, title, col) in enumerate((("plain", "Original search", BLUE),
                                         ("early", "Robust search", TEAL))):
        stage = [k["stages"][s] for k in cases.values()]
        bottom = 1.e3*np.array([t["floor"] for t in stage])
        top = 1.e3*np.array([t["methods"]["adaptive"]["excess"] for t in stage])
        yy = y+(i-.5)*.29
        a.barh(yy, top, color=col, height=.26, alpha=.34)
        a.barh(yy, bottom, color=col, height=.26, label=title)
        a.scatter(top, yy, c=col, s=14)
        group = [summary[s+"_"+m] for m in MODE]
        x = ticks+(i-.5)*.36
        b.bar(x, [t["excess"]*1000 for t in group], .33, label=title, color=col)
        # Paired differences remove the device-dependent performance level.
        ref = [k["stages"]["plain"]["methods"]["legacy"] for k in cases.values()]
        means = [np.mean([q["methods"][m]["L35"]-p["L35"] for p, q in zip(ref, stage)]) for m in MODE]
        c.bar(x, np.array(means)*1000, .33, color=col)
    a.set(yticks=y, yticklabels=[tag(k) for k in cases],
          xlabel="Excess over best common candidate  (×10⁻³)",
          title="a   Adaptive decisions by device and constraint")
    a.invert_yaxis()
    for i in range(1, len(cases), 2):
        a.axhline(i+.5, color=LIGHT, lw=.9)
    a.set_ylim(len(cases)+.6, -.65)
    a.text(.015, .02, "Solid = generation    •    Pale = selection", transform=a.transAxes, fontsize=10)
    b.set(xticks=ticks, xticklabels=LABELS, title="b   Common three-grid comparison",
          ylabel="Mean excess  (×10⁻³)")
    b.legend(ncol=2, loc="upper right")
    b.margins(y=.25)
    c.axhline(0., color=INK, lw=.9)
    c.set(xticks=ticks, xticklabels=LABELS, title="c   M35 relative to original M20 selection",
          ylabel="Mean change in L  (×10⁻³)")
    save(fig, "selection")


def certificates():
    pairs = table("guard_decisions")
    vals = table("guard_bounds")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.2, 6.2), layout="constrained")
    for n, col in ((4, BLUE), (6, TEAL)):
        subset = [r for r in vals if int(r["steps"]) == n]
        if subset:
            a.scatter([float(r["field"]) for r in subset], [float(r["radius"]) for r in subset],
                      label=f"{n} iterations", s=33, c=col, alpha=.79, ec="white", lw=.35)
    a.set(xscale="log", yscale="log", xlabel="Observed field difference from MAC",
          ylabel="Residual radius for the trace system", title="a   Corrected M25 and M30 responses")
    a.axline((1.e-6, 1.e-6), (1.e-5, 1.e-5), lw=1, ls="--", c=ORANGE, label="Equality")
    a.legend(loc="upper left")
    names = list(dict.fromkeys(p["arm"] for p in pairs))
    y = np.arange(len(names))
    for i, (stage, col) in enumerate((("plain", BLUE), ("early", TEAL))):
        rr = [next(q for q in pairs if q["stage"] == stage and q["arm"] == name) for name in names]
        yy = y+(i-.5)*.31
        lo, hi, val = (np.array([float(r[k]) for r in rr])*1000 for k in ("lo", "hi", "margin"))
        b.hlines(yy, lo, hi, lw=2.3, color=col)
        b.scatter(val, yy, label="Original search" if i == 0 else "Robust search",
                  s=17, zorder=3, ec="white", lw=.5, c=col)
    b.axvline(0., color=INK, lw=1, ls="--")
    b.set(yticks=y, yticklabels=[tag(k) for k in names],
          xlabel="Signed margin  (×10⁻³, symmetric log scale)",
          title="b   Stopping intervals and MAC margins")
    b.set_xscale("symlog", linthresh=.5)
    b.set_ylim(len(names)+.7, -.64)
    b.set_xticks([-40, -10, -2, -.5, 0, .5, 2, 10], ["−40", "−10", "−2", "−0.5", "0", "0.5", "2", "10"])
    b.legend(loc="lower center", ncol=2)
    save(fig, "certificates")


if __name__ == "__main__":
    background()
    decisions()
    certificates()
