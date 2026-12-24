"""Rebuild the nominal and extreme-state comparison figure from archived summaries."""
from pathlib import Path
import numpy as np
from matplotlib.lines import Line2D
from .floor_cloak import NAMES, PROBES, DATA, read, value
from .plot_joint import canvas, save, GREEN, GOLD, INK, SLATE, GREY


def main():
    fig = canvas("Circular cloak   /   nominal repair and compound exposure",
                 "Positive changes indicate higher loss. All comparisons use the same two frozen layouts.",
                 (14.6, 5.8))
    cert, = read(DATA/"floor_cloak_certificate.csv")
    contrast = read(DATA/"floor_cloak_contrasts.csv")
    effects = read(DATA/"floor_cloak_effects.csv")
    coeff = np.empty((2, 3, 2, 2, 2))
    for q in read(DATA/"floor_cloak_pencils.csv"):
        i = PROBES.index((int(q["mesh"]), q["scenario"]))
        x, y, z = [float(q[t]) for t in ("xx", "xy", "yy")]
        coeff[i, int(q["degree"]), int(q["region"] == "core")] = [[x, y], [y, z]]
    for j, (x, title) in enumerate(((.079, "A    M30 process effects"),
                                    (.407, "B    Regional contributions"),
                                    (.734, "C    Response interpolation"))):
        ax = fig.add_axes((x, .255, .231, .484))
        ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=20)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9, length=0, colors=SLATE)
        ax.spines[:].set_visible(False)
        if j < 2:
            ax.grid(axis="x", color="#DCE6EC", lw=.8)
            ax.axvline(0, color=GREY, lw=1)
            if j == 0:
                labels = ["Nominal", "Growth", "Shortfall", "Interaction", "Net"]
                keys = ("nominal", "growth", "short", "interaction", "total")
                series = [[float(q[k])*1.e6 for k in keys] for col in ("E2", "J2")
                          for q in contrast if q["mesh"] == "30" and q["metric"] == col and q["model"] == "MAC"]
                names = ("Exterior", "Core")
            else:
                labels = [k.title() for k in NAMES]
                series = [[float(q["mean"])*1.e6 for key in NAMES for q in effects
                           if (int(q["mesh"]), q["scenario"]) == pair and q["metric"] == "L2"
                           and q["anchor"] == "update" and q["region"] == key] for pair in PROBES]
                names = ("M40 nominal", "M30 combined")
            for a, c, s in zip(series, (GREEN, GOLD), (-.18, .18), strict=True):
                ax.barh(np.arange(len(labels))+s, a, height=.315, color=c)
            ax.set_yticks(np.arange(len(labels)), labels)
            ax.invert_yaxis()
            ax.set_xlabel(r"$10^6$ times change in squared loss", color=SLATE, fontsize=9, labelpad=7)
            ax.legend(handles=[Line2D([], [], color=c, ls="none", marker="s", label=k)
                               for c, k in zip((GREEN, GOLD), names, strict=True)],
                      ncol=2, frameon=False, bbox_to_anchor=(0., -.18), loc="upper left", fontsize=9,
                      handletextpad=.4, columnspacing=1.)
        else:
            ts = np.linspace(0, 1, 201)
            caps = [float(cert[k]) for k in ("nominal_cap", "joint_cap")]
            ax.grid(axis="y", color="#DCE6EC", lw=.8)
            ax.axhline(0., color=SLATE, lw=.8)
            for a, cap, c in zip(coeff, caps, (GREEN, GOLD), strict=True):
                ax.plot(ts, [100*(value(a,t)[0]/cap-1.) for t in ts], color=c, lw=2.2)
            x0, y = float(cert["t"]), 100*float(cert["upper"])
            ax.scatter([x0], [y], color=INK, zorder=5)
            ax.annotate(f"Best excess +{y:.3f}%", xy=(x0, y), xytext=(.3, 5.7), fontsize=9,
                        color=INK, arrowprops=dict(arrowstyle="->", color=SLATE))
            ax.set_xlabel("Response weight on Balance", fontsize=9, color=SLATE, labelpad=7)
            ax.set_ylabel("Excess over limit (%)", fontsize=9, color=SLATE)
            ax.set_xlim(0, 1)
            ax.set_ylim(-4.5, 10.5)
    fig.text(.043, .042, "A uses whole-array fields. B averages 24 switching orders in R6 calibrated at Guard. "
             "C interpolates the two residual fields for the conditions in B.", color=SLATE, fontsize=9)
    save(fig, Path(__file__).parent/"figures"/"floor_cloak.png")


if __name__ == "__main__":
    main()
