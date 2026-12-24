"""Figures from the archived paired observations. No solver required."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from .balance_analysis import DATA, PRIORITY, subset, read
from .balance_model import anchor, limits

OUT = DATA.parent/"figures"
NAVY, TEAL, BLUE, ORANGE, RED = "#153149", "#00796d", "#2459a5", "#ae6600", "#b64632"
GREY, RULE = "#547184", "#d7e2e6"
TITLE = dict(comp_rot="Complex rotator", comp_conc="Complex concentrator", circ_cloak="Circular cloak",
             circ_rot="Circular rotator", comp_cloak="Complex cloak", circ_conc="Circular concentrator")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": NAVY,
                     "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#97aebb"})


def heading(fig, title, subtitle):
    fig.text(.05, .96, title, va="top", fontweight="bold", fontsize=19)
    fig.text(.05, .906, subtitle, va="top", fontsize=11, color=GREY)


def save(fig, tag):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/("balance_"+tag+".png"), dpi=175, facecolor="white")
    plt.close(fig)


def fronts():
    rows = read(DATA/"balance_front.csv")
    fig, grid = plt.subplots(2, 3, figsize=(14, 9))
    fig.subplots_adjust(left=.095, right=.978, top=.757, bottom=.166, hspace=.45, wspace=.29)
    heading(fig, "Which designs preserve the device function and nominal accuracy?",
            "Each panel compares eleven directly evaluated layouts. Changes are relative to the previous Guard design.")
    for d, ax in zip(PRIORITY, grid.flat, strict=True):
        bank = subset(rows, d)
        g = next(q for q in bank if q["tag"] == anchor(d, "guard"))
        _, n, _, _, _ = limits(d)
        cap = 100*(n/float(g["N"])-1)
        ax.grid(color=RULE, zorder=-3, lw=.7)
        ax.axhline(0., color=GREY, ls="--", lw=1)
        ax.axvline(cap, color=ORANGE, ls="--", lw=1)
        points = []
        for r in bank:
            x, y = [100*(float(r[k])/float(g[k])-1) for k in ("N", "W")]
            ok, nom, chosen = [int(r[k]) for k in ("functional", "feasible", "chosen")]
            color, shape = (TEAL, "o") if chosen else (BLUE, "s") if nom else (
                "#92aabe", "^") if ok else (RED, "X")
            if int(r["nw"]):
                points.append((x, y))
            ax.scatter(x, y, s=104 if chosen else 58, c=color, edgecolor="white",
                       marker=shape, lw=1, zorder=6 if chosen else 3)
            if r["tag"] == "joint":
                ax.scatter(x, y, s=192, facecolor="none", edgecolor=ORANGE, lw=1.4, zorder=5)
        ax.margins(x=.13, y=.14)
        ax.set_axisbelow(True)
        a, b = ax.get_xlim()
        lo, hi = ax.get_ylim()
        ax.set(xlim=(a, b), ylim=(lo, hi))
        ax.fill_between([a, cap], lo, 0, color="#def4ed", alpha=.65, zorder=-2)
        pts = sorted(points)
        ax.step([x for x, _ in pts]+[b], [y for _, y in pts]+[pts[-1][1]],
                where="post", color=BLUE, lw=1.2, alpha=.75)
        ax.set_title(TITLE[d], fontsize=12.5, loc="left", fontweight="bold", pad=10)
        ax.set_title(str(sum(int(r["feasible"]) for r in bank))+"/11 pass", fontsize=10,
                     loc="right", color=GREY, pad=10)
    legend = [Line2D([0], [0], marker=m, color=c, markerfacecolor="none" if k == "Joint" else c,
                     markersize=8, linestyle="none", label=k)
              for m, c, k in [("o", TEAL, "Selected"), ("s", BLUE, "Eligible"), ("^", "#92aabe", "Nominal limit exceeded"),
                              ("X", RED, "Device limits exceeded"), ("o", ORANGE, "Joint")]]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.041, .86), ncol=5, frameon=False)
    fig.text(.023, .47, "Six-state peak loss change (%)", rotation=90, va="center", fontsize=12)
    fig.text(.53, .094, "Nominal loss change (%)", ha="center", fontsize=12)
    fig.text(.05, .052, "Shading marks the nominal and Guard peak targets. Steps show the best function-compliant peak at each nominal limit.", color=GREY)
    fig.text(.05, .024, "The decision also uses a third objective (relative loss across competing states), so a selected point can lie above the steps.", color=GREY)
    save(fig, "front")


def chart():
    values = read(DATA/"balance_summary.csv")
    cols = ["N", "plus5_L30", "plus5_L40", "prior5", "train", "holdout", "original", "full", "max_F"]
    titles = ["Nominal", "+5 µm\nM30", "+5 µm\nM40", "Prior five\nstates", "Training\nsix", "Other 51\nstates",
              "Original\n53", "All 57\nstates", "Function\npeak"]
    X = np.array([[float(next(r for r in values if r["device"] == d and r["variant"] == v)["new_pct_"+c])
                   for c in cols] for d in PRIORITY for v in ("guard", "joint")])
    fig, ax = plt.subplots(figsize=(14, 8.5))
    fig.subplots_adjust(left=.265, top=.788, bottom=.125, right=.978)
    heading(fig, "Do gains survive the additional manufacturing tests?",
            "Change versus each reference (%). Negative values mean less error. Peaks include both meshes unless stated.")
    cmap = LinearSegmentedColormap.from_list("change", [TEAL, "#fbfaf7", RED])
    ax.imshow(X, cmap=cmap, norm=TwoSlopeNorm(0, -20, 20), aspect="auto")
    ax.set_yticks(np.arange(12), ["Guard", "Joint"]*6)
    ax.set_xticks(np.arange(len(cols)), titles)
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0, pad=7)
    for i, d in enumerate(PRIORITY):
        ax.text(-.29, 1.-(2*i+1)/12, TITLE[d], transform=ax.transAxes, va="center", ha="left",
                fontsize=10.5, fontweight="bold")
        if i:
            ax.axhline(2*i-.5, color="white", lw=4)
    for i, row in enumerate(X):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:+.2f}" if abs(v) < 1 else f"{v:+.1f}", ha="center",
                    va="center", color="white" if abs(v)>12 else NAVY, fontweight="bold" if v>0 else "normal")
    for edge in (2.5, 4.5, 7.5):
        ax.axvline(edge, color="white", lw=3)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.text(.05, .066, "The original 53 retain historical scoring. The 57-state set includes four crossed cases and a direct-channel correction.", color=GREY)
    fig.text(.05, .035, "Function peak refers to angle error, gain error or exterior disturbance. Colors saturate at ±20%.", color=GREY)
    save(fig, "change")

def switching():
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.4), gridspec_kw={"height_ratios":[1.7, 1]})
    fig.subplots_adjust(left=.095, right=.97, top=.762, bottom=.147, wspace=.22, hspace=.45)
    heading(fig, "Complex concentrator | competing loss branches after optimization",
            "Fixed plate spacing of 1,600 µm. Pillar shortening equals the top clearance.")
    curves = read(DATA/"balance_comp_curves.csv")+read(DATA/"balance_switch_curves.csv")
    bands = read(DATA/"balance_comp_bands.csv")+read(DATA/"balance_switch_bands.csv")
    for j, m in enumerate(("30", "40")):
        ax, band = axes[:, j]
        for a, arm in enumerate(("guard", "balance")):
            color, name = (GREY, "Guard") if not a else (TEAL, "New")
            for src in ("nominal", "plus5"):
                rows = [q for q in curves if (q["mesh"], q["wall"], q["arm"]) == (m, src, arm)]
                text = "unchanged walls" if src == "nominal" else "walls +5 µm"
                ax.plot([float(q["gap_um"]) for q in rows], [1000*float(q["L"]) for q in rows],
                        color=color, linewidth=2.2, ls="-" if src == "nominal" else "--",
                        label=name+", "+text)
            q, = [q for q in bands if (q["mesh"], q["arm"]) == (m, arm)]
            y = 1-a
            lo, hi = [float(q[k]) for k in ("short_lo", "plus_hi")]
            band.hlines(y+.08, 1.643, hi, color=ORANGE, linewidth=3)
            band.hlines(y-.08, lo, 1.651, color=BLUE, linewidth=3)
            band.scatter([hi, lo], [y+.08, y-.08], marker="|", s=124, color=[ORANGE, BLUE], zorder=4)
            band.fill_betweenx([y-.19, y+.19], lo, hi, color=TEAL if hi>lo else RED, alpha=.14)
            band.scatter(float(q["actual"]), y, marker="D", facecolor=NAVY, edgecolor="white", s=65, zorder=5)
            band.text(1.64315, y+.18, f"{'Overlap' if hi>lo else 'Gap'} {abs(hi-lo):.6f}",
                      fontsize=9.5, color=TEAL if hi>lo else RED)
        ax.set_title("M"+m, fontweight="bold", loc="left")
        ax.grid(color=RULE, lw=.7)
        ax.set(xlim=(0,160), xticks=np.arange(0,161,20), ylim=(13,36), xlabel="Shortening (µm)")
        if not j:
            ax.set_ylabel("Composite loss × 1,000")
        band.set(ylim=(-.47, 1.53), xlim=(1.643, 1.651), xlabel="Conditional nominal gain",
                 yticks=[1,0], yticklabels=["Guard", "New"], xticks=[1.643, 1.645, 1.647, 1.649, 1.651])
        band.grid(axis="x", color=RULE)
        band.tick_params(axis="y", length=0)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.04, .866),
               frameon=False, ncol=4)
    fig.text(.05, .065, "Orange extends to the +5 µm ceiling. Blue starts at the short-pillar floor. Diamonds show nominal gain.", color=GREY)
    fig.text(.05, .036, "Intervals are clipped for display. They hold the branch-specific external field, distortion, angle and gain shifts fixed.", color=GREY)
    save(fig, "switch")


if __name__ == "__main__":
    switching()
    fronts()
    chart()
