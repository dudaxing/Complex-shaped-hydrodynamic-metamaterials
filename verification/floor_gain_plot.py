"""Why the short-pillar gain remains below the historical best."""
import numpy as np
from .floor_gain import coefficients, gain, proof, TARGET, DATA, read


def plot():
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    bank = coefficients()
    levels = read(DATA/"floor_gain_steps.csv")
    dark, gray, grid = "#163247", "#496479", "#d6e2e9"
    tones = {"joint": "#0f786a", "guard": "#c66732", "balance": "#2459a1"}
    mpl.rcParams.update({"text.color": dark, "axes.labelcolor": dark, "axes.edgecolor": "#88a2ad",
                         "font.size": 10, "xtick.color": dark, "ytick.color": dark,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.3))
    fig.subplots_adjust(left=.068, right=.969, bottom=.235, top=.718, wspace=.38)
    fig.text(.035, .91, "Short-pillar gain in the complex concentrator", weight="bold", fontsize=17)
    fig.text(.035, .842, "Fixed lid at 1,600 µm    /    Zero wall offset    /    Gain target 1.64872", color=gray)
    for i, (ax, title) in enumerate(zip(axes, ("Gain relative to target", "Balance minus Joint", "Growth constraint"), strict=True)):
        ax.set_title(chr(65+i)+"   "+title, weight="bold", loc="left", fontsize=11, pad=11)
        ax.grid(axis="y", color=grid, zorder=0)
    h = np.linspace(0., 160., 150)
    for mesh, ls in [(30, "-"), (40, "--")]:
        g = {}
        for arm, color in tones.items():
            p, q, _ = proof(bank[arm, mesh, "nominal"])
            g[arm] = np.array([gain(p, q, t) for t in (h/160)**3])
            axes[0].plot(h, (g[arm]-TARGET)*1.e3, lw=1.8, color=color, ls=ls)
        axes[1].plot(h, (g["balance"]-g["joint"])*1.e3, lw=2.3, color=tones["balance"], ls=ls)
        axis = axes[2]
        data = [q for q in levels if int(q["mesh"]) == mesh]
        x = [100*float(q["fraction"]) for q in data]
        y = [1000*float(q["residual"]) for q in data]
        switch = 100*float(data[0]["conditional_fraction"])
        x.insert(2 if mesh == 30 else 4, switch)
        y.insert(2 if mesh == 30 else 4, 0.)
        axis.plot(x, y, ls=ls, lw=2.1, color=dark)
        axis.scatter([switch], [0], color=dark, s=23, zorder=4)
        axis.text(switch, -.3, f"{switch:.1f}%", fontsize=9, color=dark, ha="center")
    axes[0].axhline(0, c=gray, lw=1., ls=":")
    axes[0].set_ylabel("Signed gain error × 1,000")
    axes[1].set_ylabel("Gain difference × 1,000")
    axes[2].set_ylabel("Additional gain needed × 1,000")
    for ax in axes[:2]:
        ax.set_xlabel("Height deficit (µm)")
        ax.set_xticks([0, 40, 80, 120, 160])
    axes[2].set_xlabel("Gain deficit recovered (%)")
    axes[2].set_xticks([0, 25, 50, 75, 100])
    axes[2].set_ylim(-.4, 3.1)
    handles = [Line2D([0], [0], color=v, lw=2, label=k.title()) for k, v in tones.items()]
    handles += [Line2D([0], [0], color=dark, lw=2., ls=s, label=n) for s, n in (("-", "M30"), ("--", "M40"))]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.044, .059), frameon=False, ncol=5)
    fig.text(.055, .023, "C shows the gain still needed after shifting nominal gain up to the Fab growth limit, with other responses frozen.", color=gray, fontsize=9)
    fig.savefig(DATA.parent/"figures"/"floor_gain.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot()
