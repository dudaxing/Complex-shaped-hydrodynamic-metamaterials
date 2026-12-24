"""Plot the fixed mid-shell interventions, state losses, and supporting lower bound."""
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from .coop_cloak import DATA, STATES, read
from .plot_joint import canvas, save, GREEN, GOLD, INK, SLATE, GREY, BLUE, RED


def main():
    fig = canvas("Circular cloak   /   local edits can trade one exposure for another",
                 "Sixteen combinations of historical edits, evaluated with R6 anchored at Floor full.",
                 (15, 6))
    ax, mid, right = [fig.add_axes(box) for box in
                      ((.046, .226, .22, .534), (.375, .226, .278, .534), (.736, .226, .233, .534))]
    for panel, title in zip((ax, mid, right),
                            ("A    Four local edits", "B    Change in loss vs. Floor full (%)",
                             "C    Lower bound on excess"), strict=True):
        panel.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=18)
        panel.tick_params(labelsize=9, length=0, colors=SLATE)
        panel.spines[:].set_visible(False)

    region = read(DATA/"coop_cloak_region.csv")
    ax.set_aspect("equal")
    for r, col in ((18.75, "#EDF2F5"), (8.75, "white")):
        ax.add_patch(Circle((24.5, 24.5), r, color=col))
    for bit, col in zip((0, 1, 2, 4, 8), ("#CBD9E1", GREEN, BLUE, RED, GOLD), strict=True):
        points = [r for r in region if int(r["bit"]) == bit]
        ax.scatter([int(r["i"]) for r in points], [int(r["j"]) for r in points], marker="s",
                   s=32 if bit else 24, facecolor=col, linewidth=.45, edgecolor="white")
    ax.text(24.5, 24.5, "Core", color=SLATE, fontsize=10, ha="center", va="center")
    ax.set(xlim=(4, 45), ylim=(4, 45), xticks=[5, 15, 25, 35, 45], yticks=[5, 15, 25, 35, 45])
    ax.set_xlabel("Cell index i", color=SLATE, fontsize=9, labelpad=6)
    ax.set_ylabel("Cell index j", color=SLATE, fontsize=9)
    ax.legend(handles=[Line2D([], [], ls="none", marker="s", color=col, label=t)
                       for t, col in zip("ABCD", (GREEN, BLUE, RED, GOLD), strict=True)],
              ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.145),
              handletextpad=.3, columnspacing=1., fontsize=9)

    obs = {(int(r["mesh"]), r["scenario"], int(r["mask"])): float(r["L"])
           for r in read(DATA/"coop_cloak_metrics.csv")}
    ratio = np.array([[100*(obs[m,s,k]/obs[m,s,0]-1) for k in (1, 2, 4, 8, 9, 15)] for m,s in STATES])
    cmap = LinearSegmentedColormap.from_list("changes", (GREEN, "#F6F8FA", "#B04B31"))
    mid.imshow(ratio, vmin=-10, vmax=10, cmap=cmap, aspect="auto")
    mid.set_xticks(range(6), ("A", "B", "C", "D", "AD", "ABCD"))
    mid.set_yticks(range(8), [f"M{m}   {s}" for m in (30,40) for s in
                              ("Nominal", "Short", "Growth", "Both")])
    for (j, i), z in np.ndenumerate(ratio):
        mid.text(i, j, f"{z:+.2f}" if abs(z) >= .005 else "~0", ha="center", va="center",
                 color=INK if abs(z) < 5.8 else "white", fontsize=9)
    mid.axhline(3.5, color=GREY, lw=1)
    mid.text(.5, -.135, "Positive values exceed the pointwise limits", transform=mid.transAxes,
             color=SLATE, fontsize=9, ha="center")

    cert = next(q for q in read(DATA/"coop_cloak_cert.csv") if q["name"] == "guard")
    dual = [q for q in read(DATA/"coop_cloak_dual.csv") if q["name"] == "guard"]
    level, alpha = 100*(float(cert["lower"])-1.), float(cert["alpha"])
    t = np.sort(np.r_[np.linspace(.39, .83, 351), alpha])
    lines = np.array([100*(float(q["first"])*t+float(q["second"])*(1-t)-1) for q in dual])
    right.grid(axis="y", color="#E2EBEF", lw=.7)
    right.axhline(0, color=GREY, lw=.8)
    right.plot(t, lines.T, color="#B0C3CD", lw=.8)
    right.plot(t, lines.min(axis=0), color=BLUE, lw=2.3)
    right.scatter([alpha], [level], color=INK, s=28, zorder=5)
    right.annotate(f"+{level:.3f}%", xy=(alpha,level), xytext=(.641, 1.68), color=INK, weight="bold",
                   arrowprops=dict(arrowstyle="->",color=SLATE), fontsize=10)
    right.set_xlim(t.min(), t.max())
    right.set_ylim(-1.9, 2.1)
    right.set_ylabel("Excess over tightened caps (%)", color=SLATE, fontsize=9)
    right.set_xlabel("Weight on M30 combined exposure", color=SLATE, fontsize=9, labelpad=7)
    fig.text(.042, .038, "A   Blue-grey cells are within two steps of the nine seeds.     "
             "B   Growth = +5 µm. Shortfall = 160 µm.     "
             "C   Tighten the M30 combined limit to Guard. The bound applies to response mixtures only.",
             fontsize=9, color=SLATE)
    save(fig, Path(__file__).parent/"figures"/"coop_cloak.png")


if __name__ == "__main__":
    main()
