"""Gap competition and conditional gain bands of the archived complex concentrator."""
from .fab_panel import DATA, read


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    curves, switches, bands = [read(DATA/f"balance_comp_{name}.csv")
                               for name in ("curves", "switches", "bands")]
    dark, blue, red, gray = "#153449", "#126d85", "#bb502d", "#526578"
    plt.rcParams.update({"text.color": dark, "axes.labelcolor": dark, "axes.edgecolor": "#8ba1ae",
                         "xtick.color": dark, "ytick.color": dark, "font.size": 10,
                         "axes.spines.right": False, "axes.spines.top": False})
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
    fig.subplots_adjust(left=.075, right=.965, top=.795, bottom=.18, wspace=.27, hspace=.44)
    fig.text(.04, .925, "When does the short pillar govern the loss?", fontsize=17, weight="bold")
    fig.text(.04, .87, "Complex concentrator   /   Fixed lid at 1,600 µm   /   Historical layouts", color=gray)
    for row, m in enumerate(("30", "40")):
        for col, arm in enumerate(("joint", "guard")):
            ax = axes[row, col]
            ax.set_title(("Joint" if not col else "Guard")+"    ·    M"+m, loc="left", weight="bold")
            ax.grid(axis="y", color="#dee7ee", zorder=0)
            for wall, color in (("nominal", blue), ("plus5", red)):
                r = [q for q in curves if q["mesh"] == m and q["arm"] == arm and q["wall"] == wall]
                x = [int(q["gap_um"]) for q in r]
                y = [1000*float(q["L"]) for q in r]
                ax.plot(x, y, color=color, lw=2.4)
                if wall == "plus5":
                    ax.axhline(y[0], color=red, lw=1, linestyle="--")
                else:
                    ax.scatter([x[0], x[-1]], [y[0], y[-1]], color=color, s=20)
            for q in switches:
                if q["arm"] != arm or q["mesh"] != m:
                    continue
                h = float(q["switch_um"])
                is_pure = q["comparison"] == "pure_plus"
                yy = 36 if is_pure else 15.4
                ax.axvline(h, color=gray, lw=1, alpha=.6, ls=":")
                ax.text(h, yy, f"{h:.1f}", va="center", ha="center", color=gray, fontsize=9,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.3))
            ax.set_xticks([0, 40, 80, 120, 160])
            ax.set_yticks([16, 20, 24, 28, 32, 36])
            ax.set_ylim(14, 37)
            if row:
                ax.set_xlabel("Height deficit (µm)")
            if not col:
                ax.set_ylabel("Loss L × 1,000")
        ax = axes[row, 2]
        ax.set_title("Nominal gain bands    ·    M"+m, weight="bold", loc="left")
        ax.set_xlim(1.634, 1.655)
        ax.set_ylim(-.5, 2.65)
        ax.set_yticks([0, 1, 2], ["Guard", "Joint", "Fab"])
        ax.set_xticks([1.635, 1.640, 1.645, 1.650, 1.655])
        ax.grid(axis="x", color="#dee7ee", zorder=0)
        for i, arm in enumerate(("guard", "joint", "fab")):
            q, = [q for q in bands if q["mesh"] == m and q["arm"] == arm]
            lo, hi = float(q["plus_hi"]), float(q["short_lo"])
            ax.plot([float(q["plus_lo"]), lo], [i, i], color=red, lw=4, solid_capstyle="butt")
            ax.plot([hi, float(q["short_hi"])], [i, i], color=blue, lw=4, solid_capstyle="butt")
            ax.plot([lo, hi], [i, i], color=gray, ls=":", lw=1)
            ax.scatter(float(q["actual"]), i, s=36, marker="D", color=dark, edgecolor="white", zorder=5)
            ax.text((lo+hi)/2, i+.16, f"gap {hi-lo:.4f}", ha="center", fontsize=9)
        if row:
            ax.set_xlabel("Gain at zero deficit and zero offset")
    fig.legend(handles=[Line2D([0], [0], color=blue, lw=2, label="Zero offset"),
                        Line2D([0], [0], color=red, lw=2, label="+5 µm offset"),
                        Line2D([0], [0], color=red, linestyle="--", label="+5 µm at full height"),
                        Line2D([0], [0], color=dark, marker="D", lw=0, label="Computed nominal gain")],
               loc="lower left", bbox_to_anchor=(.035, .055), ncol=4, frameon=False)
    fig.text(.04, .022, "Lower labels mark equal losses at the same deficit. Upper labels compare the zero-offset curve with pure growth. "
             "Bands use frozen response increments.", color=gray, fontsize=9)
    fig.savefig(DATA.parent/"figures"/"balance_comp.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot()
