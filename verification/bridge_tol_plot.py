"""Plot historical critical tolerances and the pointwise pass count."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, Patch

from .bridge_tol import DATA, ORDER, VARIANTS, LIMIT, read

NAMES = ("Complex concentrator", "Circular cloak", "Complex cloak",
         "Circular concentrator", "Circular rotator", "Complex rotator")
LABELS = ("full", "free", "five", "coop\ntrial", "coop\nrefine",
          "fixed\ntrial", "fixed\nrefine", "peak\ntrial", "peak\nrefine")
INK, TEAL, NAVY, RUST = "#1a3242", "#0a7a78", "#184567", "#ad5024"
UNIT = r"$\mathrm{\mu m\,s}^{-1}$"


def plot():
    rows = read(DATA/"bridge_tol_thresholds.csv")
    lookup = {(r["device"], r["variant"]): r for r in rows}
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "axes.edgecolor": "#a3acb1", "xtick.color": INK, "ytick.color": INK})
    fig, (ax, table) = plt.subplots(1, 2, figsize=(14.2, 5.4), gridspec_kw={"width_ratios": (1., 1.64)})
    fig.subplots_adjust(left=.055, right=.99, top=.795, bottom=.175, wspace=.44)
    ax.set(xlim=(0, .5), ylim=(0, 55), xticks=[0, .1, .2, .3, .4, .5], yticks=range(0, 51, 10),
           xlabel="Allowed increase  ("+UNIT+")", ylabel="Labels meeting both pointwise limits")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e9edef")
    ax.axvline(LIMIT, color="#6f899b", linestyle=(0, (3, 2)), lw=1)
    for key, name, color, style in (("tau_supported", "17 supported cases", NAVY, (0, (4, 3))),
                                    ("tau", "57 cases", TEAL, "solid"),
                                    ("tau_upper", "57 cases under stress", RUST, "solid")):
        values = sorted(float(r[key]) for r in rows)
        count = sum(t <= LIMIT for t in values)
        grid = sorted({0., *values})
        ax.step(grid, [sum(t <= x for t in values) for x in grid], where="post",
                label=name, color=color, ls=style, lw=1.9)
        ax.plot([LIMIT], [count], "o", ms=5, color=color, mec="white", mew=.5)
        shift = {"tau_supported": (-21, 7), "tau": (9, -3), "tau_upper": (8, -10)}
        ax.annotate(str(count), (LIMIT, count), xytext=shift[key], textcoords="offset points",
                    color=color, fontsize=10, weight="bold")
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    table.set(xlim=(0, 9), ylim=(6, 0), yticks=[i+.5 for i in range(6)], yticklabels=NAMES,
              xticks=[i+.5 for i in range(9)], xticklabels=LABELS)
    table.tick_params(length=0, pad=6)
    table.xaxis.set_ticks_position("top")
    table.spines[:].set_visible(False)
    colors = (NAVY, "#a8e0d8", "#f5d69f", "#edf0f4")
    for i, d in enumerate(ORDER):
        for j, v in enumerate(VARIANTS):
            r = lookup[d, v]
            tau = float(r["tau"])
            c = 0 if v == r["reference"] else 1 if int(r["pass_stress"]) else 2 if tau <= LIMIT else 3
            table.add_patch(Rectangle((j, i), 1, 1, fc=colors[c], ec="white", lw=2))
            table.text(j+.5, i+.5, "ref" if c == 0 else f"{tau:.3f}", ha="center", va="center",
                       color="white" if c == 0 else INK, fontsize=10)
    patches = [Patch(color=c, label=t) for c, t in zip(colors, ("Reference", "Pass under stress",
               "Pass only at estimate", "Over limit"), strict=True)]
    table.legend(handles=patches, loc="upper center", ncol=4, bbox_to_anchor=(.5, -.025), frameon=False,
                 columnspacing=1.4, handlelength=1.1, handletextpad=.45)
    fig.text(.05, .935, "a   Sensitivity to allowance", size=14, weight="bold")
    fig.text(table.get_position().x0, .935, "b   Minimum allowance  ("+UNIT+")", size=14, weight="bold")
    fig.text(.055, .027, "M30 and M40   /   54 historical labels, 53 distinct layouts   /   "
             "Colours at 0.10 "+UNIT+"   /   Pointwise tests only", color="#496577", size=10)
    path = DATA.parent/"figures"/"bridge_tol.png"
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
