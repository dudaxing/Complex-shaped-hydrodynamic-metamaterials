"""Visual summary of the ac811e7 historical replay, no new solves."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .active_model import DATA, read

INK, MUTED, GREEN, BLUE, ORANGE, RED = "#163148", "#536e80", "#007568", "#445c9b", "#b45c1e", "#9d3354"


def hist(label):
    return [q for q in read(DATA/f"stop_history_{label}.csv") if q.get("strategy") in (None, "active")]


def plot():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#bdccd5",
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ((ax, bx), (cx, dx)) = plt.subplots(2, 2, figsize=(13.6, 8.6))
    fig.text(.065, .965, "Why the first choices stabilized before the full Pareto sets",
             ha="left", size=17, weight="bold")
    fig.text(.065, .925, "Historical six-device replay    •    M30 and M40    •    192 additional MAC solves    •    Fixed acquisition path",
             ha="left", color=MUTED, size=10.5)
    for axis in (ax, bx, cx, dx):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e4ebed", lw=.7)
    steps = hist("waves")
    def values(k):
        return np.array([float(q[k]) for q in steps])
    x = values("spent")
    ax.set_title("a    Mismatches against common direct results", loc="left", pad=13)
    for label, color, data, marker in [
        ("Eligibility", BLUE, values("elig_fn")+values("elig_fp"), "o"),
        ("Pareto set", ORANGE, values("front_fn")+values("front_fp"), "s"),
        ("First choice", GREEN, 6-values("hit"), "D")
    ]:
        ax.plot(x, data, marker=marker, ms=9 if label == "Eligibility" else 5, lw=2,
                label=label, color=color, markerfacecolor="white")
    ax.set_xticks(x)
    ax.set_ylabel("Number of mismatches")
    ax.set_xlabel("Cumulative additional solves")
    ax.legend(ncol=1, frameon=False)
    bx.set_title("b    What drove each wave’s quoted benefit", loc="left", pad=13)
    bx.set_ylabel("Share of predicted benefit (%)")
    index = np.arange(6)
    bottom = np.zeros(6)
    for key, name, c in (("threshold", "Threshold", GREEN), ("excess", "Excess", ORANGE), ("spread", "Width", BLUE)):
        y = 100*values(key)[1:]/values("proxy")[1:]
        bx.bar(index, y, color=c, label=name, bottom=bottom, width=.74)
        bottom += y
    bx.set_ylim(0, 120)
    bx.set_yticks(np.arange(0, 101, 20))
    bx.set_xticks(index, x[1:].astype(int))
    bx.set_xlabel("Cumulative additional solves")
    bx.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.04))
    w = hist("witness")
    objectives = ["winner", "winner_and_front", "all"]
    cx.set_title("c    Hindsight minimum to reproduce cap decisions", loc="left", pad=13)
    idx = np.arange(3)
    for shift, code, name, c in ((-.18, "free", "Any mesh split", GREEN),
                                 (.18, "matched", "Equal mesh totals", BLUE)):
        totals = [sum(int(q["spent"]) for q in w if q["objective"] == z and q["constraint"] == code)
                  for z in objectives]
        bars = cx.bar(idx+shift, totals, width=.34, label=name, color=c)
        cx.bar_label(bars, padding=3, color=c)
    cx.set_ylim(0, 92)
    cx.set_ylabel("Additional solves")
    cx.set_xticks(idx, ["First choices", "+ Pareto sets", "+ All flags"])
    cx.legend(frameon=False, loc="upper left")
    dx.set_title("d    Premature stops across tolerance levels", loc="left", pad=13)
    rules = ["quiet1", "quiet2", "frozen"]
    t = hist("stress")
    vals = [sum(float(q["mass"])*100*int(q["early_miss"]) for q in t if q["rule"] == name and
                q["mode"] == "guarded") for name in rules]
    bars = dx.bar(idx, vals, width=.56, color=[RED, ORANGE, GREEN])
    dx.bar_label(bars, labels=[f"{z:.3f}%" for z in vals], padding=3, color=INK)
    dx.set_ylim(0, 8.5)
    dx.set_ylabel("Share of tolerance range (%)")
    dx.set_xticks(idx, ["One quiet wave", "Two quiet waves", "No challenger"])
    fig.text(.066, .045, "Panels a–c use 0.10 μm/s. In d, at least one wrong choice at the stop is corrected by the full path.",
             color=MUTED, ha="left")
    fig.text(.066, .02, "The sensitivity range is 0 to 0.20 μm/s. The fraction of this interval is not a failure probability.",
             color=MUTED, ha="left")
    fig.subplots_adjust(top=.845, bottom=.133, left=.075, right=.975, wspace=.25, hspace=.45)
    fig.savefig(DATA.parent/"figures"/"stop_history.png", dpi=165, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot()
