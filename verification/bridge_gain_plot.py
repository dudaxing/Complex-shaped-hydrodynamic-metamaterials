"""Publication figure for cross-process nonconformal reversal in comp_conc."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from .bridge_gain_fields import DATA, MESHES

WALL, COMB, FACE, GRID = "#176e94", "#bb4c29", "#248476", "#d4e0e5"


def records(name):
    with (DATA/f"bridge_gain_{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def main():
    fig, axes = plt.subplots(2, 3, figsize=(12.9, 7.05), gridspec_kw={"width_ratios": [1.0, 1.22, 1.]})
    fig.subplots_adjust(left=.076, right=.976, bottom=.102, top=.898, hspace=.54, wspace=.39)
    for j, m in enumerate(MESHES):
        a, b, c = axes[j]
        direct = {r["state"]: r for r in records("direct") if int(r["mesh"]) == m}
        series = {int(r["mask"]): float(r["delta_b"])*1.e6 for r in records("states")
                  if int(r["mesh"]) == m and r["method"] == "plus5"}
        control = {int(r["mask"]): [float(r[k])*1.e6 for k in ("core", "shell", "exterior", "background")]
                   for r in records("uniform_effects") if int(r["mesh"]) == m and r["feature"] == "delta_b"}
        for col, ax in enumerate(axes[j]):
            ax.spines[["right", "top"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#95aab3")
            ax.set_axisbelow(True)
            ax.grid(axis="both" if col == 0 else "y", color=GRID, linewidth=.7)
            ax.axhline(0., lw=.9, color="#728994")
            ax.tick_params(labelsize=9, length=3, color="#738c99")
            ax.text(-.16, 1.09, chr(65+j*3+col), transform=ax.transAxes, weight="bold", fontsize=13)
            ax.set_title("M%d   "%m+("MAC vectors", "Process controls", "Regional contributions")[col],
                         loc="left", fontsize=11, weight="bold", color="#203d53", pad=15)
        a.axvline(0., lw=.9, color="#728994")
        a.set_aspect("equal", adjustable="datalim")
        a.xaxis.set_major_locator(MaxNLocator(4))
        a.yaxis.set_major_locator(MaxNLocator(5))
        a.set_xlabel("Re v  (ppm)")
        a.set_ylabel("Im v  (ppm)")
        for state, color, label in [("plus5", WALL, "W"), ("mix_plus_1640_0", COMB, "WSRD")]:
            row = direct[state]
            h, x = [1.e6*np.array([float(row[key+"_"+part]) for part in ("re", "im")]) for key in ("h", "x")]
            a.plot([0, h[0]], [0, h[1]], lw=1., color=color, ls=":")
            a.plot([0, x[0]], [0, x[1]], lw=1., color=color, ls=":")
            a.scatter(*h, s=38, marker="o", color=color, zorder=4)
            a.scatter(*x, s=42, marker="s", color=color, zorder=4)
            a.annotate("", xy=x, xytext=h, arrowprops=dict(arrowstyle="-|>", lw=1.8, color=color, shrinkB=5))
            a.annotate(label, xy=h, xytext=(-9, 1), ha="right", textcoords="offset points",
                       color=color, fontsize=9, weight="bold")
        a.margins(.25)
        masks = [1, 3, 5, 7, 9, 15]
        names = ["W", "WS", "WR", "WSR", "WD", "WSRD"]
        b.bar(names, [series[k] for k in masks], width=.63, label="R6 + W anchor", color=FACE)
        b.scatter([0, 5], [float(direct[state]["delta_b"])*1.e6 for state in ("plus5", "mix_plus_1640_0")],
                  color="#203d53", marker="D", s=40, zorder=5, edgecolor="white", lw=.75, label="MAC")
        b.legend(loc="lower center", ncol=2, fontsize=8, frameon=False)
        b.set_ylabel(r"$b_X-b_H$  (ppm)")
        b.set_ylim(-1280, 530)
        x = np.arange(4)
        for shift, mask, color, name in [(-.18, 5, WALL, "W to WR"), (.18, 7, COMB, "W to WSR")]:
            c.bar(x+shift, control[mask], width=.34, color=color, label=name)
        c.set_xticks(x, ["Core", "Shell", "Exterior", "Ref."])
        c.set_ylabel(r"Change in $b_X-b_H$  (ppm)")
        c.legend(loc="upper center", fontsize=8, frameon=False, ncol=2)
        c.set_ylim(min(-90, c.get_ylim()[0]), c.get_ylim()[1]*1.25)
    fig.savefig(DATA.parent/"figures/bridge_gain.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
