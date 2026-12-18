"""Plot the frozen-layout benchmark from its two JSON summaries."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

DATA = Path(__file__).with_name("data")
NAVY, TEAL, RUST, GOLD = "#1C3959", "#00796D", "#BB5037", "#AB741C"


def plot():
    data = json.loads((DATA/"port_benchmark_results.json").read_text(encoding="utf8"))
    base = json.loads((DATA/"port_benchmark_baselines.json").read_text(encoding="utf8"))
    scores = data["scores"]
    ranks = sorted(int(r) for r in data["timing"])
    labels = [str(r)+("*" if r == 5 else "") for r in ranks]

    fig, axes = plt.subplots(2, 2, figsize=(12.3, 8.0), layout="constrained")
    fig.get_layout_engine().set(w_pad=.12, h_pad=.15, wspace=.05, hspace=.1)
    (a, b), (c, d) = axes

    for ax, k, title in ((a, "W", "a   Exterior matrix error"),
                         (b, "abs_L", "b   Absolute loss error")):
        def val(model):
            return scores[model]["new30"][k]["mean"]*1e3
        for prefix, color, label, marker in (("Z", RUST, "Direct", "o"),
                                              ("anchor", TEAL, "One anchor", "s")):
            ax.plot(ranks, [val(prefix+str(r)) for r in ranks], lw=2, marker=marker,
                    markersize=6.5, color=color, label=label)
        for key, color, label, style in (("field", NAVY, "Fixed correction", "--"),
                                           ("coupled", GOLD, "M14 residual", ":")):
            ax.axhline(val(key), lw=1.8, ls=style, color=color, label=label)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_xticks(ranks, labels)
        ax.set_title(title, loc="left", pad=10)
        ax.set(xlabel="Normal modes per edge", ylabel="Mean error on 30 layouts  (×10⁻³)")
        ax.margins(x=.08, y=.16)
    a.legend(loc="lower left", bbox_to_anchor=(0., -.008), fontsize=8.5,
             ncols=2, frameon=False, columnspacing=1.45)
    a.set_ylim(bottom=a.get_ylim()[0]*.38)

    devices = data["devices"]
    names = ("Circular cloak", "Circular concentrator", "Circular rotator",
             "Complex cloak", "Complex concentrator", "Complex rotator")
    y = np.arange(len(names))
    for j, (model, color, label) in enumerate((("field", NAVY, "Fixed"), ("coupled", GOLD, "M14"),
                                                 ("anchor4", RUST, "r = 4"), ("anchor6", TEAL, "r = 6"))):
        values = [1e3*np.mean([r["W"] for r in dev[model]["rows"][2:]]) for dev in devices.values()]
        c.barh(y+.19*(j-1.5), values, height=.17, color=color, label=label)
    c.set_title("c   One-anchor predictions by device", loc="left", pad=10)
    c.set(yticks=y, yticklabels=names, ylim=(5.65, -.65), xlabel="Mean exterior matrix error  (×10⁻³)")
    c.legend(ncols=2, frameon=False, loc="lower right", fontsize=8.5)

    positions = np.arange(len(ranks))
    for offset, key, label, color in ((-.24, "cold", "Empty", NAVY), (0., "new", "Incremental", RUST),
                                      (.24, "hot", "Warm", TEAL)):
        values = [data["timing"][str(r)]["summary"][key]["wall_s"]["median"] for r in ranks]
        bars = d.bar(positions+offset, values, width=.22, label=label, color=color)
        d.bar_label(bars, labels=[f"{v:.2f}" for v in values], fontsize=8, padding=3)
    ref = np.median([r["wall_s"] for r in base["devices"]])
    d.axhline(ref, color="#566D84", lw=1.3, ls="--")
    d.text(.015, ref*1.02, f"M14 assembly   {ref:.2f} s", transform=d.get_yaxis_transform(),
           color="#395472", va="bottom", fontsize=9)
    d.set_title("d   Wall time for two loads", loc="left", pad=10)
    d.set(xticks=positions, xticklabels=labels, xlabel="Normal modes per edge",
          ylabel="Median seconds per layout")
    d.set_ylim(top=max(ref*1.29, d.get_ylim()[1]*1.18))
    d.legend(ncols=3, frameon=False, loc="upper center", fontsize=8.7, columnspacing=1.4)
    for ax in (a, b, c, d):
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax is c else "y", color="#DEE8EF")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(DATA.parent/"figures"/"port_benchmark.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
