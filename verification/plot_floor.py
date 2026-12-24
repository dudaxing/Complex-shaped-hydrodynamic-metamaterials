"""Figures for the short-pillar study. Read only the frozen published tables."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from .floor_analysis import ORDER, ARMS, DATA, records
from .floor_probe import STEPS

NAMES = dict(circ_cloak="Circular cloak", comp_conc="Complex concentrator",
             comp_rot="Complex rotator", circ_rot="Circular rotator",
             comp_cloak="Complex cloak", circ_conc="Circular concentrator")
TITLES = dict(full="Full", free="No S", five="5 states")
INK, MUTED, PALE, GRID = "#162e43", "#51677d", "#eaf5f2", "#d7e1e7"
COLORS = {"full": "#006f64", "free": "#df682c", "five": "#6551b1"}
SYMBOL = dict(full="o", free="s", five="^")
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titleweight": "bold",
                     "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
                     "axes.grid": True, "grid.color": "#e9edf1", "axes.labelsize": 10, "axes.titlesize": 12})


def frame(w, h, title, subtitle):
    fig = plt.figure(figsize=(w, h), facecolor="white")
    fig.text(.044, 1-.37/h, title, fontsize=18, fontweight="bold", va="center")
    fig.text(.045, 1-.69/h, subtitle, fontsize=11, color=MUTED, va="center")
    return fig


def save(fig, name):
    fig.savefig(DATA.parent/"figures"/("floor_"+name+".png"), dpi=150, facecolor="white")
    plt.close(fig)


def frontiers():
    bank = records("front")
    fig = frame(13, 8.65, "Which new layouts pass all constraints?",
                "Direct evaluation on M30 and M40   /   Lower left improves both losses relative to Balance.")
    axs = fig.subplots(2, 3)
    fig.subplots_adjust(left=.078, right=.975, top=.80, bottom=.107, hspace=.48, wspace=.25)
    for j, (d, ax) in enumerate(zip(ORDER, axs.flat, strict=True)):
        rows = [q for q in bank if q["device"] == d]
        base = next(q for q in rows if q["tag"] == "local")
        unique = {}
        for r in rows:
            if r["tag"] in ("trial", "refine"):
                unique.setdefault(r["key"], []).append(r)

        def xy(q):
            return [100*(float(q[k])/float(base[k])-1) for k in ("N", "W")]

        x, y = np.array([[0., 0.], *(xy(v[0]) for v in unique.values())]).T
        dx, dy = max(.01, np.ptp(x)), max(.01, np.ptp(y))
        xmin, xmax = x.min()-.14*dx, x.max()+.14*dx
        ymin, ymax = y.min()-.16*dy, y.max()+.16*dy
        ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax))
        ax.fill_between([xmin, 0], ymin, 0, color=PALE, zorder=0)
        ax.axhline(0, color="#93a6b6", lw=.85)
        ax.axvline(0, color="#93a6b6", lw=.85)
        ax.set_title(f"{chr(65+j)}   {NAMES[d]}", loc="left", pad=10)
        for group in unique.values():
            for i, q in enumerate(reversed(group)):
                a = q["arm"]
                face = COLORS[a] if int(q["feasible"]) else "white"
                ax.plot(*xy(q), marker=SYMBOL[a], mec=COLORS[a], mew=1.6, mfc=face, ls="",
                        ms=7+4*(len(group)-1-i), zorder=4+i)
        ax.plot(0, 0, marker="D", ms=5, mfc=INK, mec="white", mew=.8, ls="", zorder=8)
        ax.locator_params(axis="both", nbins=5)
        if j in (0, 3):
            ax.set_ylabel("Worst training loss  ΔW (%)")
        if j >= 3:
            ax.set_xlabel("Nominal loss  ΔN (%)")
    handles = [Line2D([], [], marker=SYMBOL[a], color=COLORS[a], ls="", ms=8, label=TITLES[a]) for a in ARMS]
    handles += [Line2D([], [], marker=s, mfc=face, mec=INK, ls="", ms=6, label=t) for s, face, t in
                (("D", INK, "Balance"), ("o", INK, "Pass"), ("o", "white", "Fail"))]
    fig.legend(handles=handles, ncol=6, loc="upper left", bbox_to_anchor=(.037, .903), frameon=False,
               columnspacing=2.5, handletextpad=.4)
    fig.text(.045, .022, "Each arm nominates two layouts. Nested symbols denote identical layouts. "
             "The cross marks the previous design's losses.", color=MUTED, fontsize=9.5)
    save(fig, "front")


def outcomes():
    summary = {(q["device"], q["variant"]): q for q in records("summary")}
    winner = {(q["device"], q["arm"]): q for q in records("outcomes")}
    cols = ("N", "W", "S", "X", "R", "extra_L", "all57_L", "all57_F")
    keys = [(d, a) for d in ORDER for a in ARMS]
    values = np.array([[float(summary[d, a]["vs_balance_"+k]) for k in cols] for d, a in keys])
    fig = frame(13.65, 9.8, "Hydraulic change after common acceptance",
                "Percent change from Balance   /   Teal is lower, orange is higher. Values use the worse of the two grids.")
    ax = fig.add_axes((.32, .108, .641, .718))
    ax.set_axis_off()
    palette = LinearSegmentedColormap.from_list("signed", ["#00665e", "#99ccc4", "#f5f7f9", "#fac996", "#bb4c19"])
    scale = TwoSlopeNorm(vcenter=0, vmin=-5, vmax=5)
    ax.imshow(np.clip(values, -5, 5), cmap=palette, norm=scale, aspect="auto")
    for row, (d, a) in enumerate(keys):
        if row % 3 == 1:
            ax.text(-3.93, row, NAMES[d], va="center", fontweight="bold", fontsize=10.7)
        ax.text(-1.91, row, TITLES[a], color=COLORS[a], va="center", fontweight="bold")
        t = winner[d, a]["tag"]
        ax.text(-.68, row, {"local": "A", "trial": "1", "refine": "2"}.get(t, t), color=MUTED,
                ha="right", va="center")
        for j, value in enumerate(values[row]):
            label = f"{value:+.2f}" if abs(value) >= .005 else ("0" if abs(value) < 1.e-8 else "≈0")
            ax.text(j, row, label, ha="center", va="center", color="white" if abs(value) > 3.7 else INK, fontsize=10)
    for i, k in enumerate(("Nominal\nN", "Training\nW", "Short\nS", "Joint\nX", "Relative\nR", "Extra 8\nL", "All 57\nL", "All 57\nF")):
        ax.text(i, -1.27, k, ha="center", va="center", fontweight="bold", fontsize=10.4)
    for x, title in ((-3.93, "Device"), (-1.91, "Arm"), (-1.09, "Pick")):
        ax.text(x, -1.27, title, va="center", fontweight="bold")
    for i in range(1, 18):
        ax.axhline(i-.5, color="white", lw=3 if i%3 == 0 else .6)
        if not i%3:
            ax.plot([-3.93, -.54], [i-.5, i-.5], color=GRID, lw=.8, clip_on=False)
    for j in range(1, len(cols)):
        ax.axvline(j-.5, color="white", lw=2 if j in (2, 5, 6) else .6)
    ax.set_xlim(-.5, len(cols)-.5)
    fig.text(.045, .057, "A = retained Balance    1 = initial nomination    2 = feedback nomination    "
             "Extra 8 = held-out states supported by direct in-plane fields.", color=MUTED)
    fig.text(.045, .029, "All 57 includes 43 R6 predictions per grid. Ratios S, X and R are worst paired changes. "
             "Color saturates at ±5%.", color=MUTED)
    save(fig, "outcomes")

def derivatives():
    probe, ties, ladder = [records(s) for s in ("probe", "ties", "ladder")]
    fig = frame(13.5, 5.25, "Sensitivity checks and short-pillar requirements",
                "Maximum absolute derivative error over all arms and devices (A, B)   /   Fixed-lid gap limit at zero wall shift (C).")
    fig.subplots_adjust(left=.073, right=.973, top=.733, bottom=.21, wspace=.30)
    a, b, c = fig.subplots(1, 3)
    for ax, label in ((a, "A   Centered differences"), (b, "B   Active-set derivatives")):
        ax.set_title(label, loc="left", pad=10)
        ax.set_yscale("log")
        ax.set_xticks(range(4), [r"$2^{-10}$", r"$2^{-11}$", r"$2^{-12}$", r"$2^{-13}$"])
        ax.set_xlabel("Block perturbation")
        ax.set_xlim(-.2, 3.2)
        ax.tick_params(labelsize=9)
    for k, t, color in zip(("err_z", "err_L", "err_F"), ("Response", "Loss", "Function"), COLORS.values(), strict=True):
        v = [max(float(r[k]) for r in probe if float(r["step"]) == h) for h in STEPS]
        a.plot(range(4), v, "o-", color=color, label=t, ms=5)
    for name, color in zip(("S", "X"), (COLORS["full"], COLORS["free"]), strict=True):
        v = [max(float(r["error"]) for r in ties if r["risk"] == name and float(r["step"]) == h) for h in STEPS]
        b.plot(range(4), v, "o-", color=color, label=name, ms=5)
    c.set_title("C   Complex concentrator", loc="left", pad=10)
    for idx, arm in enumerate(reversed(ARMS)):
        rows = [r for r in ladder if r["arm"] == arm]
        x = [100*float(q["fraction"]) for q in rows]
        y = [float(q["limit_lo"]) for q in rows]
        c.plot(x, y, color=COLORS[arm], marker=SYMBOL[arm], ls=["-", "--", ":"][idx], ms=9-2*idx, label=TITLES[arm])
    c.set_xlabel("Recovery toward Joint (%)")
    c.set_ylabel("Largest allowed gap (μm)")
    c.set_xticks([0, 25, 50, 75, 100])
    for ax in (a, b, c):
        ax.legend(loc="lower center", bbox_to_anchor=(.5, -.395), ncol=3, frameon=False, fontsize=9,
                  columnspacing=1., handlelength=1.6, handletextpad=.45)
    save(fig, "checks")


if __name__ == "__main__":
    frontiers()
    outcomes()
    derivatives()
