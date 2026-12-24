"""Display the physical distance, field interaction and nomination prediction errors."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .bridge_cloak import DATA, read

TEAL, ORANGE, RED, BLUE, INK = "#00796A", "#CD780A", "#BB4259", "#2D589A", "#22334C"


def plot():
    rows = read(DATA/"bridge_local_summary.csv")
    scores = {(r["arm"], r["start"], r["kind"]): r for r in read(DATA/"bridge_local_grades.csv")}
    labels = [r["arm"]+" / "+r["start"] for r in rows]
    y = np.arange(len(rows))

    def column(k):
        return np.array([float(r[k]) for r in rows])

    def difference(axis, x):
        def obs(r, v):
            return float(scores[r["arm"], r["start"], v][axis])
        return np.array([obs(r, x)-obs(r, "start") for r in rows])*1.e6

    plt.rcParams.update({"font.size": 8.8, "axes.titleweight": "bold", "axes.titlepad": 10,
                         "axes.titlesize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#A4B1C4", "axes.labelcolor": INK, "text.color": INK})
    fig, (a, b, c, d) = plt.subplots(1, 4, figsize=(12, 4.8), sharey=True, layout="constrained")
    for ax in (a, b, c, d):
        ax.set_yticks(y, labels)
        ax.set_ylim(len(rows)-.5, -.5)
        ax.axhspan(2.5, 5.5, fc="#EDF2F6", zorder=-5)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#DCE3EE", lw=.5)
        ax.set_axisbelow(True)
    a.barh(y, column("distance_mm"), color=[TEAL if r["distant"] == "1" else BLUE for r in rows],
           height=.52)
    a.set(xlabel="Separation (mm)", xlim=(0, 32), xticks=[0, 8, 16, 24, 32])
    a.set_title("a    First pair", loc="left")
    b.barh(y-.16, column("outer_cancel_mean")*100, label="Cancellation", color=BLUE, height=.29)
    b.barh(y+.16, column("outer_relative_cross_mean")*100, label="Mixed field", color=TEAL, height=.29)
    b.set_xlabel("Mean amplitude ratio (%)")
    b.set_title("b    Exterior field", loc="left")
    for ax, axis, title in ((c, "N", "c    Nominal peak"), (d, "W", "d    Worst case")):
        x, z = (difference(axis, k) for k in ("tangent", "pair"))
        ax.axvline(0., color=INK, lw=.6)
        ax.hlines(y, np.minimum(x, z), np.maximum(x, z), color="#78879D", lw=1.2)
        ax.scatter(x, y, marker="o", s=30, color="white", edgecolor=ORANGE, lw=1.6, label="First order", zorder=4)
        ax.scatter(z, y, marker="D", s=19, color=RED, label="Reassembled", zorder=5)
        ax.set_xlabel(r"$10^6\,\Delta "+axis+"$ vs. start")
        ax.set_title(title, loc="left")
    for ax in (b, c):
        ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(.5, -.13), frameon=False, fontsize=8,
                  handlelength=1.4, handletextpad=.45, columnspacing=.9)
    folder = DATA.parent/"figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder/"bridge_local.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
