"""Circular cloak discrepancy and spatial-method diagnostics from released tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .active_model import DATA, ALL, read

INK, STEEL, TEAL, ORANGE, ROSE = "#1d3445", "#526b96", "#087867", "#ad5a23", "#ac3755"


def table(name):
    return read(DATA/f"stop_spatial_{name}.csv")


def subset(records, **kw):
    return [q for q in records if all(q[k] == str(v) for k, v in kw.items())]


def col(records, k):
    return np.array([float(r[k]) for r in records])


def plot():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#c1ced4", "axes.titlecolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(13.6, 8.6))
    fig.text(.055, .96, "Spatial uncertainty in the circular cloak", weight="bold", size=18)
    fig.text(.055, .92, "Historical paired responses in μm/s. The holdout comparisons cover all six devices.",
             size=11)
    cloak = table("cloak")
    codes = {v: label for v, label in zip(ALL[1:], "BCSLGR", strict=True)}
    for i, (mesh, source) in enumerate(((30, "minus2_random2"), (40, "minus2"))):
        r = subset(cloak, mesh=mesh, source=source)
        x = np.arange(6) + 7*i
        a.vlines(x, col(r, "low")-col(r, "predicted"), col(r, "high")-col(r, "predicted"),
                 color="#9cb5bf", lw=3)
        a.scatter(x, col(r, "residual"), c=[TEAL if int(q["covered"]) else ROSE for q in r],
                  edgecolors="white", lw=.45, s=48, zorder=3)
    a.set_xticks([i+7*j for j in range(2) for i in range(6)], list(codes.values())*2)
    a.text(.225, -.22, "M30   random 2", transform=a.transAxes, ha="center")
    a.text(.776, -.22, "M40   uniform −2 μm", transform=a.transAxes, ha="center")
    a.set_ylabel("MAC − prediction (μm/s)")
    a.axhline(0, color=INK, lw=.75)
    a.axvline(6, color="#c2cfd4", lw=1)
    a.set_title("A   Prior F intervals and selected misses", loc="left", pad=10)
    summaries = [(m, source) for m in (30, 40) for source in ("minus2_random2", "minus2", "minus2_background")]
    y = np.arange(len(summaries))
    means = [subset(cloak, mesh=m, source=s) for m, s in summaries]
    for j, (label, key, color) in enumerate((("H field", "reference", STEEL), ("Layout change", "increment", TEAL))):
        b.barh(y+(j-.5)*.30, [col(group, key).mean() for group in means], height=.28, color=color, label=label)
    b.scatter([col(group, "residual").mean() for group in means], y, s=25, c=ORANGE, zorder=4, label="Total")
    b.set_yticks(y, [f"M{m}  {name}" for m in (30, 40) for name in ("random 2", "uniform", "outside shell")])
    b.axvline(0, color=INK, lw=.7)
    b.invert_yaxis()
    b.set_title("B   Mean signed F error contributions", loc="left", pad=10)
    b.set_xlabel("Contribution (μm/s)")
    b.legend(loc="upper center", bbox_to_anchor=(.5, -.17), frameon=False, ncol=3, fontsize=9)
    summ = subset(table("summary"), device="all")
    groups = ("map", "geometry", "both")
    for j, (label, method, color) in enumerate((("R6", "raw", "#a6b7c2"), ("No map", "constant", ORANGE),
                                               ("White", "white", STEEL), ("Spatial", "spatial", TEAL))):
        mae = [float(subset(summ, split=g, model=method)[0]["mae"]) for g in groups]
        c.bar(np.arange(3)+(j-1.5)*.18, mae, width=.164, color=color, label=label)
    c.set_xticks(range(3), ["Map", "Layout", "Map + layout"])
    c.set_ylabel("Paired MAE (μm/s)")
    c.set_title("C   Error under grouped holdouts", loc="left", pad=10)
    c.legend(loc="upper center", bbox_to_anchor=(.5, -.105), frameon=False, ncol=4, fontsize=9)
    law = subset(table("law"), device="circ_cloak", variant="refine")
    for mesh, color in ((30, TEAL), (40, STEEL)):
        for method, style in (("raw", "--"), ("spatial", "-")):
            data = subset(law, mesh=mesh, model=method)
            label = f"M{mesh}  " + ("R6" if method == "raw" else "spatial")
            d.plot(col(data, "corr"), col(data, "F_sd"), ls=style, marker="o" if style == "-" else "s",
                   color=color, ms=5, lw=2, label=label)
    d.set_title("D   F spread of the feedback layout", loc="left", pad=10)
    d.set_ylabel("Predicted standard deviation (μm/s)")
    d.set_xlabel("Mean nearest-neighbour correlation")
    d.legend(loc="upper center", bbox_to_anchor=(.5, -.19), frameon=False, ncol=4, fontsize=8.7,
             columnspacing=1, handlelength=1.6, handletextpad=.5)
    for ax in (a, b, c, d):
        ax.grid(axis="x" if ax is b else "y", color="#e4ebee", lw=.8)
        ax.set_axisbelow(True)
    fig.subplots_adjust(top=.84, bottom=.17, left=.087, right=.976, wspace=.36, hspace=.64)
    fig.text(.5, .029, "Red = interval miss. B includes the background in the total. D uses 12 balanced maps at fixed 2 μm RMS.",
             size=10, ha="center")
    fig.savefig(DATA.parent / "figures" / "stop_spatial.png", dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
