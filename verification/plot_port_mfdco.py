"""Recreate both figures from archived scalar results, without solving a PDE."""
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from .neighbor_fields import DATA, DEVICES
from .port_search import label

OUT = DATA.parent/"figures"
INK = "#162E40"
GREY = "#647789"
COL = {"field": "#637685", "port": "#C46B2E", "port6": "#007677"}
NAMES = {"field": "Darcy increment", "port": "4 modes", "port6": "6 modes"}
SHORT = ["Cloak", "Concentrator", "Rotator"]*2
LABELS = ["Circular "+t.lower() for t in SHORT[:3]]+["Complex "+t.lower() for t in SHORT[3:]]
MODES = list(COL)


def style(ax, title, letter, grid="x"):
    ax.grid(axis=grid, color="#DEEAED", lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)
    ax.set_title(title, loc="left", pad=17, fontsize=12.3, fontweight="bold")
    ax.text(-.06, 1.07, letter, color="#007677", transform=ax.transAxes,
            fontsize=15, weight="bold", ha="right", va="bottom")
    for spine in ax.spines.values():
        spine.set_visible(False)


def predictions(cases):
    fig = plt.figure(figsize=(13.8, 5.85))
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 1.12]})
    fig.subplots_adjust(left=.152, right=.978, bottom=.23, top=.82, wspace=.32)
    panels = list(cases.values())
    for j, (ax, key, title) in enumerate(zip(axes[:2], ["W", "abs_L"],
                                                ["Exterior response error", "Absolute loss error"])):
        style(ax, title, "ab"[j])
        for pos, method in enumerate(MODES):
            for k, dev in enumerate(DEVICES):
                v = [item[key] for matched in (False, True)
                     for item in cases[label(dev, matched)]["evaluation"][method]["errors"]]
                x = np.array(v)*1.e3
                y = k+.23*(pos-1)
                ax.plot([min(x), max(x)], [y, y], lw=1.05, c=COL[method], alpha=.58)
                ax.scatter(np.mean(x), y, s=46, fc=COL[method], edgecolor="white", lw=.65,
                           zorder=5, label=NAMES[method] if not k else None)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_yticks(range(6), LABELS if not j else [""]*6)
        ax.set_ylim(5.55, -.55)
        ax.axhline(2.5, color="#DDE7EC", lw=.8)
        ax.set_xlabel(("Spectral norm" if not j else r"$|\hat L-L|$")+"  × 1,000", labelpad=10)
    ax = axes[2]
    style(ax, "Order of candidate pairs", "c", "y")
    for j, method in enumerate(MODES):
        rates = np.array([c["evaluation"][method]["pair_accuracy"] for c in panels])
        rates *= 100
        ax.bar(j, rates.mean(), width=.68, fc=COL[method], alpha=.18)
        ax.scatter(j+np.linspace(-.215, .215, len(rates)), np.sort(rates), color=COL[method],
                   edgecolor="white", lw=.6, s=32, zorder=4)
        ax.plot([j-.34, j+.34], [rates.mean()]*2, lw=2.3, color=COL[method])
        ax.text(j, 105, f"{rates.mean():.1f}%", ha="center", color=COL[method], weight="bold")
    ax.set_ylim(0, 113)
    ax.set_xticks([0, 1, 2], ["Darcy", "4 modes", "6 modes"])
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Correctly ordered pairs (%)")
    ax.set_xlabel("12 shortlists per method", labelpad=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower left",
               ncol=3, frameon=False, bbox_to_anchor=(.13, .035))
    fig.text(.97, .065, "a–b   Mean and range across 12 candidates per device", ha="right", color=GREY)
    fig.savefig(OUT/"port_mfdco_prediction.png", dpi=175)
    plt.close(fig)


def changes(cases, refined):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.95))
    fig.subplots_adjust(left=.154, bottom=.21, right=.982, top=.81, wspace=.23)
    colors = ("#758695", "#136571", "#D07736")
    for j, (ax, metric, title) in enumerate(zip(axes, ["E", "J", "L"],
                              ["Exterior disturbance E", "Core mismatch J", "Combined loss L"])):
        style(ax, title, "abc"[j])
        ax.axvline(0, c=INK, lw=1.)
        for k, mesh in enumerate((20, 25, 30)):
            series = []
            for dev in DEVICES:
                pair = []
                for matched in (False, True):
                    name = label(dev, matched)
                    v = cases[name]["validation"]
                    i = v["selected"]["port6"]
                    per_mesh = (v["M20"][i], v["M25"][str(i)], refined[name]["M30"])
                    pair.append(per_mesh[k][metric])
                series.append((pair[1]-pair[0])*1.e3)
            y = np.arange(6)+.24*(k-1)
            ax.barh(y, series, height=.194, color=colors[k], label="M"+str(mesh))
        ax.set_yticks(range(6), LABELS if not j else [""]*6)
        ax.set_ylim(5.55, -.55)
        ax.axhline(2.5, color="#DDE7EC", lw=.85)
        ax.set_xlabel(f"Change in {metric}  × 1,000", labelpad=10)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="lower left",
               frameon=False, bbox_to_anchor=(.14, .03))
    fig.text(.975, .058, "Matched minus free   /   Negative values favor matching   /   6-mode decisions",
             ha="right", color=GREY)
    fig.savefig(OUT/"port_mfdco.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.2, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    record = json.loads((DATA/"port_mfdco_results.json").read_text())
    predictions(record["cases"])
    changes(record["cases"], json.loads((DATA/"port_mfdco_refinement.json").read_text()))
