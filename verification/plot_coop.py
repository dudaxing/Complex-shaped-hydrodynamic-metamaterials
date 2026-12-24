"""Render the measured pointwise trade-offs, the mixed-channel test and the local interaction."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .coop_analysis import records, ORDER, DATA, ARMS, SLOTS

NAMES = ("Complex concentrator", "Circular cloak", "Complex cloak",
         "Circular concentrator", "Circular rotator", "Complex rotator")
COLORS = ("#00786f", "#7850ac", "#d65d22")
INK, MUTED, GRID, PALE = "#102d42", "#45617a", "#d4dee6", "#e5f4ef"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
                     "axes.titleweight": "bold", "axes.spines.right": False, "axes.spines.top": False,
                     "axes.axisbelow": True, "axes.grid": True, "grid.color": "#e7eef0", "axes.titlesize": 12})


def frame(title, subtitle, h=8.5):
    fig = plt.figure(figsize=(13.6, h), facecolor="white")
    fig.text(.042, 1-.36/h, title, fontsize=18, fontweight="bold", va="center")
    fig.text(.043, 1-.71/h, subtitle, fontsize=11, color=MUTED, va="center")
    return fig


def save(fig, name):
    fig.savefig(DATA.parent/"figures"/("coop_"+name+".png"), dpi=137, facecolor="white")
    plt.close(fig)


def frontier():
    fig = frame("Which peak improvements survive pointwise screening?",
                "Change relative to the previous full design   /   Both grids, 57 scenarios, with mixed growth and shell offsets checked directly")
    grid = fig.subplots(2, 3)
    fig.subplots_adjust(left=.073, right=.97, bottom=.118, top=.788, wspace=.26, hspace=.47)
    data = records("revised")
    for j, (d, name, ax) in enumerate(zip(ORDER, NAMES, grid.flat, strict=True)):
        rows = [r for r in data if r["device"] == d and r["stage"] == "panel"]
        base = next(float(r["W"]) for r in rows if r["tag"] == "full")
        items = {}
        for r in rows:
            if r["tag"] in SLOTS:
                items.setdefault(r["key"], []).append(r)
        points = [(100*(float(g[0]["P"])-1), 100*(float(g[0]["W"])/base-1)) for g in items.values()]
        x, y = np.array([(0., 0.), *points]).T
        dx, dy = max(.001, np.ptp(x)), max(.001, np.ptp(y))
        left, bottom = x.min()-.13*dx, y.min()-.18*dy
        ax.set(xlim=(left, x.max()+.15*dx), ylim=(bottom, y.max()+.18*dy))
        ax.fill_between([left, 0], bottom, 0, color=PALE, zorder=0)
        ax.axhline(0, color="#819aad", lw=.85)
        ax.axvline(0, color="#819aad", lw=.85)
        ax.set_title(f"{chr(65+j)}   {name}", loc="left", pad=9)
        for g, point in zip(items.values(), points, strict=True):
            for i, q in enumerate(reversed(g)):
                ix = ARMS.index(q["arm"])
                ax.plot(*point, marker=("o", "s", "^")[ix], mec=COLORS[ix], mew=1.6,
                        mfc=COLORS[ix] if int(q["feasible"]) else "white", zorder=3+i,
                        ms=7+4*(len(g)-i-1))
        ax.plot(0, 0, color=INK, marker="D", ms=5, zorder=7)
        ax.locator_params(axis="both", nbins=5)
        if j in (0, 3):
            ax.set_ylabel("Peak loss change (%)")
        if j >= 3:
            ax.set_xlabel("Worst paired change (%)")
    legend = [Line2D([], [], marker=s, color=color, ls="", ms=8, label=t)
              for color, s, t in zip(COLORS, ("o", "s", "^"), ("Adaptive", "Fixed", "Peak"), strict=True)]
    legend += [Line2D([], [], marker=s, mfc=face, mec=INK, ls="", ms=6, label=t) for s, face, t in
               (("D", INK, "Floor full"), ("o", INK, "Pass"), ("o", "white", "Fail"))]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.034, .902), frameon=False, ncol=6,
               columnspacing=2.4, handletextpad=.4)
    fig.text(.044, .025, "Each arm proposes two layouts. Nested symbols denote identical layouts. "
             "Shading indicates no loss increase at any state. Pass also requires the functional limits.", color=MUTED)
    save(fig, "front")


def stress():
    fig = frame("A direct check on the mixed growth channel",
                "Change in loss relative to Floor full, in percent   /   Each point is a new nomination on one grid.", h=5.45)
    axs = fig.subplots(1, 3)
    fig.subplots_adjust(left=.067, right=.965, top=.73, bottom=.21, wspace=.30)
    rows = [q for q in records("challenge") if "_" in q["variant"] and q["metric"] == "L"]
    for j, s in enumerate(("mix_plus_1640_0", "mix_plus_1560_80")):
        ax = axs[j]
        data = [(100*float(r["delta_est"])/float(r["ref_predicted"]),
                 100*float(r["delta"])/float(r["reference"]), r["device"]) for r in rows if r["scenario"] == s]
        x, y = np.array([q[:2] for q in data]).T
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        left, right = lo-.09*(hi-lo), hi+.09*(hi-lo)
        ax.set(xlim=(left, right), ylim=(left, right))
        ax.axhline(0, lw=1, color="#91a5b7")
        ax.axvline(0, lw=1, color="#91a5b7")
        ax.plot([left, right], [left, right], ls="--", color=INK, lw=.8)
        for x0, y0, d in sorted(data, key=lambda v: v[2] == "comp_conc"):
            ax.scatter(x0, y0, s=30, color=COLORS[2] if d == "comp_conc" else COLORS[0],
                       marker="D" if d == "comp_conc" else "o", alpha=.8, ec="white", lw=.5)
        ax.set_xlabel("R6 prediction (%)")
        if j == 0:
            ax.set_ylabel("MAC-based response (%)")
        ax.set_title(("A   Full height", "B   80 μm lid gap")[j], loc="left", pad=10)
    ax = axs[2]
    ax.set_ylabel("Loss change (%)")
    ax.set_title("C   Two-step cloak change", loc="left", pad=10)
    r = [q for q in records("interaction") if q["arm"] == "coop" and q["device"] == "circ_cloak"]
    ax.axhline(0, lw=.8, color=INK)
    for i, key in enumerate(("L_first", "L_second", "L_interaction", "L_net")):
        points = [next(q for q in r if q["mesh"] == m and q["scenario"] == s) for m, s in
                  (("40", "nominal"), ("40", "plus5"), ("30", "plus5_short160"))]
        y = [100*float(q[key])/float(q["L_base"]) for q in points]
        ax.bar(np.arange(3)+(i-1.5)*.19, y, .165, color=(*COLORS, INK)[i],
               label=("A", "B", "Interaction", "Both")[i])
    ax.set_xticks(range(3), ["M40\nNominal", "M40\nGrowth", "M30\nCombined"])
    ax.legend(frameon=False, ncol=4, bbox_to_anchor=(.5, -.20), loc="upper center",
              fontsize=8.5, handlelength=1., handletextpad=.4, columnspacing=1.1)
    fig.text(.048, .046, "Orange diamonds mark the complex concentrator. The diagonal denotes exact agreement.",
             color=MUTED, fontsize=9.5)
    save(fig, "challenge")


def gap_curves():
    from .coop_gap import Family, bounds
    fig = frame("When does a smaller lid gap reduce the benefit?",
                "Feedback proposals, both grids   /   Paired loss change under a +5 μm wall offset and a fixed 1,600 μm lid",
                h=5.8)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.081, right=.964, top=.705, bottom=.192, wspace=.205)
    h = np.linspace(0., 160., 321)
    with (np.load(DATA/"floor_continuous.npz") as ref, np.load(DATA/"coop_continuous.npz") as trial,
          np.load(DATA/"coop_observations.npz") as obs):
        for j, (d, ax) in enumerate(zip(ORDER[:2], axes, strict=True)):
            def loss(coef):
                return bounds(Family(coef), d, obs[d+"__goal"], (h/160.)**3, 0.)[0][:, 0]
            ax.axhline(0., color=INK, lw=1)
            for m, style in ((30, "-"), (40, "--")):
                base = loss(ref[f"{d}_full_{m}_plus5"])
                for arm, color in zip(ARMS, COLORS, strict=True):
                    y = loss(trial[f"{d}_{arm}_refine_{m}_plus5"])
                    ax.plot(h, 100*(y/base-1), color=color, lw=2, ls=style)
            ax.set_title(f"{chr(65+j)}   {NAMES[j]}", loc="left", pad=10)
            ax.set(xlim=(0, 160), xticks=np.arange(0, 161, 20), xlabel="Lid gap (μm)")
            if j == 0:
                ax.set_ylabel("Paired loss change (%)")
    lg = [Line2D([], [], color=c, lw=2.3, label=name)
          for c, name in zip(COLORS, ("Adaptive", "Fixed", "Peak"), strict=True)]
    lg += [Line2D([], [], color=INK, lw=1.4, label="M30"), Line2D([], [], color=INK, lw=1.4, ls="--", label="M40")]
    fig.legend(handles=lg, loc="upper left", bbox_to_anchor=(.035, .842), frameon=False, ncol=5,
               columnspacing=2.4, handletextpad=.6)
    fig.text(.045, .036, "Negative values indicate lower loss than Floor full at the same gap. "
             "The interval test also examines the unshifted wall.", color=MUTED, fontsize=9.5)
    save(fig, "gap")


if __name__ == "__main__":
    frontier()
    stress()
    gap_curves()
