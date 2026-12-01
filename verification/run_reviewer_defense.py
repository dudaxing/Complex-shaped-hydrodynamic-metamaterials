"""Reviewer-Defense Benchmark Runner (Experiment R1: All-6 M25 1250x1250 Convergence +
Experiment R2: Exact SDF Isotropic +-0.5 um & +-1.0 um Fabrication Tolerance Audit).

Usage:
  C:\\ProgramData\\anaconda3\\python.exe -m verification.run_reviewer_defense
  C:\\ProgramData\\anaconda3\\python.exe -m verification.run_reviewer_defense --replot
  C:\\ProgramData\\anaconda3\\python.exe -m verification.run_reviewer_defense --force
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import hashlib
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .study_ellipse_reachability import ALL_SIX_DEVICES
from .study_reviewer_defense import run_all_reviewer_defense


DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")
CACHE_JSON = os.path.join(DATA_DIR, "reviewer_defense_results.json")

DEV_SHORT = {
    "circ_cloak": "Circ\nCloak",
    "circ_conc":  "Circ\nConc",
    "circ_rot":   "Circ\n60° Rot",
    "comp_cloak": "Comp\nCloak",
    "comp_conc":  "Comp\nConc",
    "comp_rot":   "Comp\n22.5° Rot",
}


def _fingerprint():
    h = hashlib.sha256()
    here = os.path.dirname(__file__)
    for fn in ("study_reviewer_defense.py", "run_reviewer_defense.py"):
        with open(os.path.join(here, fn), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def plot_figV38_reviewer_defense(data, out_path):
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.8), dpi=220)
    fig.subplots_adjust(left=0.06, right=0.96, top=0.895, bottom=0.075, wspace=0.25, hspace=0.32)
    fig.suptitle(
        "Reviewer-Defense Validation: M25 (1250×1250, ~3.4M DOFs) Mesh Convergence & ±0.5 / ±1.0 μm Etching Tolerance",
        fontsize=12.4, fontweight="bold", y=0.962,
    )

    x = np.arange(len(ALL_SIX_DEVICES))
    xlabels = [DEV_SHORT[dk] for dk in ALL_SIX_DEVICES]
    r1 = data["r1_m25_grid_convergence"]["devices"]
    r2 = data["r2_fabrication_tolerance"]["devices"]

    # (a) M20 vs M25 Combined Loss L & External E_worst
    ax = axes[0, 0]
    L20 = [r1[dk]["M20_ref"]["L_comb"] for dk in ALL_SIX_DEVICES]
    L25 = [r1[dk]["M25"]["L_comb"] for dk in ALL_SIX_DEVICES]
    E20 = [r1[dk]["M20_ref"]["E_worst"] for dk in ALL_SIX_DEVICES]
    E25 = [r1[dk]["M25"]["E_worst"] for dk in ALL_SIX_DEVICES]
    w = 0.20
    ax.bar(x - 1.5*w, L20, w, color="#85c1e9", edgecolor="#1f4e79", lw=0.7, label="Combined L (M20, 1000²)")
    ax.bar(x - 0.5*w, L25, w, color="#1f4e79", label="Combined L (M25, 1250²)")
    ax.bar(x + 0.5*w, E20, w, color="#a3e4d7", edgecolor="#117864", lw=0.7, label="Stealth E_worst (M20)")
    ax.bar(x + 1.5*w, E25, w, color="#117864", label="Stealth E_worst (M25)")
    for i, dk in enumerate(ALL_SIX_DEVICES):
        dL = r1[dk]["drift_M20_to_M25"]["dL_abs"]
        ax.text(x[i] - w, max(L20[i], L25[i]) + 0.004, f"{dL:+.4f}", ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color="#154360")
    ax.set_xticks(x); ax.set_xticklabels(xlabels)
    ax.set_ylabel("Omnidirectional Error Metric")
    ax.set_ylim(0, max(max(L20), max(L25)) * 1.24)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)
    ax.set_title("(a) Mesh Independence: M20 (1000×1000) vs. M25 (1250×1250, 3.4M DOFs)", pad=7)

    # (b) M20 vs M25 Core Function Fidelity (Gain & Rotator Angles)
    ax = axes[0, 1]
    g20 = [r1[dk]["M20_ref"]["polar_iso_gain"] / r1[dk]["M25"]["target_gain"] for dk in ALL_SIX_DEVICES]
    g25 = [r1[dk]["M25"]["polar_iso_gain"] / r1[dk]["M25"]["target_gain"] for dk in ALL_SIX_DEVICES]
    ax.axhspan(0.97, 1.03, color="#27ae60", alpha=0.14, label="±3% Target Band")
    ax.axhline(1.0, color="#1e8449", ls="--", lw=1.3)
    ax.plot(x - 0.1, g20, "o--", color="#5dade2", ms=6.5, lw=1.5, label="M20 Achieved / Target Gain")
    ax.plot(x + 0.1, g25, "s-",  color="#1f4e79", ms=6.5, lw=1.8, label="M25 Achieved / Target Gain")
    for i, dk in enumerate(ALL_SIX_DEVICES):
        ax.text(x[i], max(g20[i], g25[i]) + 0.009, f"{g25[i]:.3f}×", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#1f4e79")
    r_cr20 = r1["circ_rot"]["M20_ref"]["polar_rot_deg"]; r_cr25 = r1["circ_rot"]["M25"]["polar_rot_deg"]
    r_kr20 = r1["comp_rot"]["M20_ref"]["polar_rot_deg"]; r_kr25 = r1["comp_rot"]["M25"]["polar_rot_deg"]
    ax.text(0.03, 0.06,
            f"Rotator Mesh Drift (M20 → M25):\n"
            f"• Circ 60° Rot : {r_cr20:+.2f}° → {r_cr25:+.2f}° ({r_cr25-r_cr20:+.2f}°)\n"
            f"• Comp 22.5° Rot: {r_kr20:+.2f}° → {r_kr25:+.2f}° ({r_kr25-r_kr20:+.2f}°)",
            transform=ax.transAxes, va="bottom", ha="left", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.28", fc="#f8f9fa", ec="#1f4e79", lw=0.8))
    ax.set_xticks(x); ax.set_xticklabels(xlabels)
    ax.set_ylabel("Achieved / Target Core Gain (g / g*)")
    ax.set_ylim(0.92, 1.07)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)
    ax.set_title("(b) Core Function Convergence at M25 (All 6 Devices)", pad=7)

    # (c) ±0.5 um Isotropic Etching Tolerance Across ALL 6 Final Devices
    ax = axes[1, 0]
    L_p = [r2[dk]["paper_L_ref"] for dk in ALL_SIX_DEVICES]
    L_m = [r2[dk]["perturbations"]["-0.5"]["L_comb"] for dk in ALL_SIX_DEVICES]
    L_0 = [r2[dk]["perturbations"]["0.0"]["L_comb"] for dk in ALL_SIX_DEVICES]
    L_u = [r2[dk]["perturbations"]["+0.5"]["L_comb"] for dk in ALL_SIX_DEVICES]
    w2 = 0.19
    ax.bar(x - 1.5*w2, L_p, w2, color="#c0392b", alpha=0.80, label="Paper Nominal (0.0 μm)")
    ax.bar(x - 0.5*w2, L_m, w2, color="#d35400", label="Current Under-Etch (-0.5 μm/wall)")
    ax.bar(x + 0.5*w2, L_0, w2, color="#1f4e79", label="Current Nominal (0.0 μm)")
    ax.bar(x + 1.5*w2, L_u, w2, color="#16a085", label="Current Over-Etch (+0.5 μm/wall)")
    for i, dk in enumerate(ALL_SIX_DEVICES):
        bp = r2[dk]["worst_beats_paper_pct_pm0p5"]
        ax.text(x[i] + 0.5*w2, max(L_m[i], L_0[i], L_u[i]) + 0.012, f"-{bp:.0f}%\nvs Paper",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#154360")
    ax.set_xticks(x); ax.set_xticklabels(xlabels)
    ax.set_ylabel("Combined Omnidirectional Loss L")
    ax.set_ylim(0, max(L_p) * 1.18)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, fontsize=7.4)
    ax.set_title("(c) Fabrication Tolerance Audit: ±0.5 μm Isotropic Wall Bias Across All 6 Devices", pad=7)

    # (d) Extended ±1.0 um Stress Test Curves on Tightest Devices (comp_cloak & circ_rot)
    ax = axes[1, 1]
    ds = [-1.0, -0.5, 0.0, 0.5, 1.0]
    dkeys = ["-1.0", "-0.5", "0.0", "+0.5", "+1.0"]
    for dk, col, mk, lbl in [
        ("comp_cloak", "#1f4e79", "o", "Complex Cloak (nom g=8.3 μm)"),
        ("circ_rot",   "#c0392b", "s", "Circular 60° Rotator (nom g=8.1 μm)"),
    ]:
        Ls = [r2[dk]["perturbations"][k]["L_comb"] for k in dkeys]
        Es = [r2[dk]["perturbations"][k]["E_worst"] for k in dkeys]
        ax.plot(ds, Ls, f"-{mk}", color=col, lw=2.2, ms=6.2, label=f"{lbl} — L_comb")
        ax.plot(ds, Es, f"--{mk}", color=col, lw=1.4, ms=4.8, alpha=0.68, label=f"{lbl} — E_worst")
        ax.axhline(r2[dk]["paper_L_ref"], color=col, ls=":", lw=1.2, alpha=0.75)
        ax.text(1.02, r2[dk]["paper_L_ref"], f"Paper {dk.split('_')[1]}\n(L={r2[dk]['paper_L_ref']:.2f})",
                va="center", ha="left", fontsize=7.1, color=col)
    ax.axvspan(-0.5, 0.5, color="#27ae60", alpha=0.10, label="Standard Photolithography (±0.5 μm)")
    ax.set_xlim(-1.12, 1.32)
    ax.set_xticks(ds)
    ax.set_xlabel("Isotropic Wall Etch Bias δ (μm)  [− under-etch / + over-etch]")
    ax.set_ylabel("Omnidirectional Error Metric")
    ax.set_ylim(0, 0.56)
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, fontsize=7.2)
    ax.set_title("(d) Extended ±1.0 μm Etch Stress Test on Tightest Devices (Zero Channel Clogging)", pad=7)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replot", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    fp = _fingerprint()
    data = None
    if os.path.exists(CACHE_JSON) and not args.force:
        cached = json.load(open(CACHE_JSON, encoding="utf-8"))
        if args.replot or cached.get("source_fingerprint") == fp:
            print(f"[ReviewerDefense] Loaded cache (fp={cached.get('source_fingerprint')})", flush=True)
            data = cached

    if data is None:
        print(f"[ReviewerDefense] Running R1 (All-6 M25) + R2 (±0.5/±1.0 um Tolerance), fp={fp}...", flush=True)
        res = run_all_reviewer_defense(DATA_DIR)
        res["source_fingerprint"] = fp
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(CACHE_JSON, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        data = res
        print(f"[ReviewerDefense] Saved {CACHE_JSON} in {res['elapsed_total_s']:.1f}s", flush=True)

    p38 = os.path.join(FIG_DIR, "figV38_reviewer_defense_m25_and_tolerance.png")
    plot_figV38_reviewer_defense(data, p38)
    print(f"[ReviewerDefense] Saved {p38}", flush=True)


if __name__ == "__main__":
    main()
