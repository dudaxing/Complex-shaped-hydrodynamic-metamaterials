"""Render the prior Bridge analysis from the small, portable CSV records."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
PALETTE = dict(bridge="#2475A7", plain="#C55F29", zero="#0A8069")
INK = "#233345"
SHADE = "#DCE3E9"
UNIT = r"$\mathrm{\mu m\,s^{-1}}$"
MARKS = dict(bridge="o", plain="^", zero="s")


def read(key):
    with (HERE/"data"/f"reserve_zero_{key}.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def title(ax, letter, label):
    ax.text(-.07, 1.075, letter, transform=ax.transAxes, fontweight="bold", fontsize=14)
    ax.set_title(label, fontsize=11, fontweight="bold", loc="left", pad=14)
    ax.grid(axis="y", color=SHADE, lw=.75)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)


def plot():
    raw, stress, checks = (read(k) for k in ("transfer", "stress", "checks"))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#B1C0C8", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK}):
        fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(11.4, 7.9), layout="constrained")
        fig.get_layout_engine().set(wspace=.10, hspace=.15, h_pad=.17, w_pad=.15)
        title(a, "a", "Common gate on historical nominations")
        title(b, "b", "Headroom and scenario extension")
        title(c, "c", "Sensitivity to paired forecast errors")
        title(d, "d", "Paired MAC tests of the nine reversals")
        inset = b.inset_axes([.105, .495, .35, .35])
        inset.set(xlim=(0., .055), ylim=(-.004, .085), xticks=(0., .02, .04), yticks=(0., .04, .08))
        inset.tick_params(length=2, labelsize=7, pad=1)
        inset.plot([0, .055], [0, .055], color=INK, ls=":", lw=1., zorder=0)
        for i, (arm, color) in enumerate(PALETTE.items()):
            group = [q for q in raw if q["arm"] == arm]
            counts = [sum(int(q[k+"_ok"]) for q in group) for k in ("train", "expanded", "audit19", "recheck")]
            bars = a.bar(np.arange(4)+.25*(i-1), counts, width=.23, label=arm.capitalize(), color=color)
            a.bar_label(bars, padding=2, color=color, fontweight="bold")
            group = [q for q in group if int(q["audit19_ok"])]
            b.scatter([float(q["training_margin"]) for q in group], [float(q["expansion"]) for q in group],
                      marker=MARKS[arm], s=50, facecolor=color, edgecolor="white", alpha=.9, lw=.65)
            inset.scatter([float(q["training_margin"]) for q in group], [float(q["expansion"]) for q in group],
                          marker=MARKS[arm], s=30, facecolor=color, edgecolor="white", alpha=.9, lw=.65)
            vals = [q for q in stress if q["arm"] == arm]
            x, lower, upper = (np.array([float(q[k]) for q in vals]) for k in ("eta", "guaranteed", "possible"))
            c.step(x, lower, color=color, where="pre", lw=2.)
            c.step(x, upper, color=color, where="post", lw=1.6, ls="--")
        a.set(xticks=range(4), xticklabels=("9 train", "18 direct", "19 direct", "57 mixed"),
              ylabel="Admitted nominations out of 12", ylim=(0, 13.), yticks=np.arange(0, 13, 3))
        a.legend(frameon=True, facecolor="white", edgecolor="white", framealpha=1.,
                 ncols=3, loc="upper center", columnspacing=1.4)
        b.set(xlabel=f"Training headroom  0.10 − T  ({UNIT})", ylabel=f"Increase  D − T  ({UNIT})")
        upper = max(b.get_ylim()[1], b.get_xlim()[1])
        b.plot([0, upper], [0, upper], color=INK, ls=":", lw=1.2, zorder=0)
        b.text(.03, .93, "Points above line exceed 0.10", transform=b.transAxes)
        b.text(.97, .06, "27 pass at 19 states", ha="right", transform=b.transAxes)
        b.set_xlim(-.005, upper)
        b.set_ylim(-.006, upper*1.10)
        c.set(xlabel=f"Error radius  η  ({UNIT})", ylabel="Admitted nominations out of 12",
              xlim=(0., .10), ylim=(0, 12), yticks=np.arange(0, 13, 3))
        c.legend([Line2D([0], [0], color=INK, ls=s) for s in ("-", "--")],
                 ["Guaranteed", "Possible"], ncols=2, loc="upper left", frameon=False)
        names = dict(comp_cloak="Complex cloak", circ_conc="Circular concentrator", comp_rot="Complex rotator")
        ticks = []
        idx = 0
        for device in names:
            for q in raw:
                if q["device"] != device or not int(q["audit19_ok"]) or int(q["recheck_ok"]):
                    continue
                candidates = [r for r in checks if r["device"] == device and r["key"] == q["key"]]
                y = [max(float(r[k]) for r in candidates) for k in ("predicted", "actual")]
                clr = PALETTE[q["arm"]]
                d.plot(y, [idx, idx], color=clr, lw=1.2)
                d.scatter(y, [idx, idx], s=46, zorder=3, color=["white", clr], edgecolor=clr, lw=1.5)
                ticks.append(f"{names[device]}  {q['arm'][0].upper()}{1+(q['slot']=='refine')}")
                idx += 1
        d.axvline(.10, ymax=.86, ls=":", lw=1.2, color=INK)
        d.set(yticks=range(idx), yticklabels=ticks, xlabel=f"Peak at matched challenge  ({UNIT})",
              ylim=(idx-.45, -1.8))
        d.legend([Line2D([0], [0], color=INK, marker="o", mfc=x, ls="") for x in ("white", INK)],
                 ["Predicted", "Direct"], frameon=False, loc="upper center", ncols=2)
        fig.savefig(HERE/"figures"/"reserve_zero.png", dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    plot()
