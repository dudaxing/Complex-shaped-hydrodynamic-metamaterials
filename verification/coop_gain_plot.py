"""Plot the historical coupled gain budget, without reading the new optimization."""
import numpy as np
from .coop_gain import DATA, read


def plot():
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    def records(name):
        return [r for r in read(DATA/f"coop_gain_{name}.csv") if r["limit"] == "full"]
    main = records("budget")
    trade = records("tradeoff")
    effects = records("effects")
    navy, gray, grid = "#17334a", "#41576d", "#dce6eb"
    blue, red, green, gold, violet = "#255d9c", "#c55226", "#147768", "#cc8b20", "#775698"
    mpl.rcParams.update({"font.size": 10, "text.color": navy, "axes.labelcolor": navy,
                         "axes.edgecolor": "#8fa6b8", "xtick.color": navy, "ytick.color": navy,
                         "axes.spines.right": False, "axes.spines.top": False})
    fig, ax = plt.subplots(1, 3, figsize=(14.7, 5.8))
    fig.subplots_adjust(left=.066, right=.969, bottom=.285, top=.733, wspace=.37)
    fig.text(.04, .91, "Short-pillar gain under a fixed growth-loss limit", fontsize=17, weight="bold")
    fig.text(.04, .842, "Complex concentrator   /   Floor proposals   /   Reference limits taken from the full winner", color=gray)
    for i, (a, title) in enumerate(zip(ax, ("Direct simulations", "Gain deficit reduction", "Required exterior reduction"), strict=True)):
        a.set_title(chr(65+i)+"   "+title, weight="bold", loc="left", fontsize=11, pad=11)
        a.grid(axis="y", color=grid, zorder=0)
    a = ax[0]
    for arm, color in (("full", blue), ("free", green), ("five", red)):
        trial = [q for q in main if q["arm"] == arm and q["tag"] == "trial"]
        end = [q for q in main if q["arm"] == arm and q["tag"] == "refine"]
        X = [max(float(q["short_gap"])*1000 for q in rows) for rows in (trial, end)]
        Y = [max(float(q["realized"]) for q in rows) for rows in (trial, end)]
        a.plot(X, Y, color=color, lw=1.8, zorder=3)
        a.scatter(X[1], Y[1], s=60, color=color, edgecolor="white", zorder=5)
        a.scatter(X[0], Y[0], s=46, color="white", edgecolor=color, marker="s", zorder=4)
    a.axhline(1., ls="--", c=navy, lw=1.2)
    a.set_xlim(2.35, 3.11)
    a.set_ylim(.988, 1.008)
    a.set_yticks([.99, .995, 1., 1.005])
    a.set_xlabel("Largest gain gap to Joint × 1,000")
    a.set_ylabel("Largest growth loss ratio")
    cols = [("by_E", blue), ("by_b", green), ("by_angle", violet),
            ("drift", gold)]
    a = ax[1]
    labels = []
    for i, q in enumerate(sorted((r for r in effects if r["arm"] in ("full", "free")
                                   and r["tag"] == "refine"), key=lambda r: (r["mesh"], r["arm"] != "full"))):
        left = right = 0.
        for k, color in cols:
            v = float(q[k]) if k != "drift" else float(q["d_drift"])-float(q["d_inc"])
            v *= 1.e3
            a.bar(i, v, bottom=right if v >= 0 else left, color=color, zorder=3, width=.62)
            if v >= 0:
                right += v
            else:
                left += v
        a.scatter(i, float(q["relief"])*1.e3, color=navy, edgecolor="white", marker="D", zorder=5)
        labels.append(q["arm"]+"\nM"+q["mesh"])
    a.axhline(0., c=navy, lw=1)
    a.set_ylabel("Contribution × 1,000")
    a.set_xticks(np.arange(len(labels)), labels)
    a.set_ylim(-.165, .82)
    a = ax[2]
    for arm, tag, color in (("full", "trial", blue), ("free", "refine", green)):
        for m, ls in (("30", "-"), ("40", "--")):
            rows = [r for r in trade if r["arm"] == arm and r["tag"] == tag and r["mesh"] == m]
            a.plot([float(q["drop_b_pct"]) for q in rows], [float(q["required_E_pct"]) for q in rows],
                   c=color, ls=ls, marker="o", markersize=4, lw=2.)
    a.set_ylabel("Minimum exterior reduction (%)")
    a.set_xlabel("Anti-conformal reduction (%)")
    a.set_ylim(0, 20)
    a.set_xticks([0, 25, 50, 75, 100])
    axes_labels = [[Line2D([], [], c=color, label=tag) for tag, color in (("full", blue), ("free", green), ("five", red))],
                   [Patch(facecolor=c, label=k) for k, c in zip(("Exterior", "Distortion", "Angle", "Drifts"),
                                                                (blue, green, violet, gold), strict=True)],
                   [Line2D([], [], c=c, ls=s, label=l) for c, s, l in ((blue, "-", "Full winner"),
                                                                      (green, "-", "Free winner"),
                                                                      (navy, "--", "M40"))]]
    for i, handles in enumerate(axes_labels):
        ax[i].legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.28), frameon=False,
                     fontsize=8.6, ncol=len(handles), columnspacing=1., handlelength=1.4)
    fig.text(.043, .029, "A connects first proposals (squares) to feedback (circles).  B shows feedback relative to the common full / free start. Diamonds show totals.  C keeps angle and gain drifts fixed.",
             fontsize=9, color=gray)
    fig.savefig(DATA.parent/"figures"/"coop_gain.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot()
