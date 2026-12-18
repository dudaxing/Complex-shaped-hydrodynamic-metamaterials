"""Verify the archived two-state attribution and plot it without solving Stokes."""
from itertools import permutations
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import colors
import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.ndimage import distance_transform_cdt

from reproduction.geometry import device_region_masks, get_device_boundaries, unit_centroids_mm
from .band_adjoint import pullback, secant
from .neighbor_fields import DATA, geometry_id, observation
from .replay_neighbors import recover


DEV = "comp_cloak"
ZONES = ("inner1", "inner2", "central", "outer2", "outer1")
NAMES = ("Inner 1", "Inner 2", "Middle", "Outer 2", "Outer 1")
CHANNELS = ("Exterior", "Core", "Combined")
LABELS = (r"$E^2$", r"$J^2$", r"$L^2$")
INK = "#1D3349"
SERIES = ("#2873B6", "#9B509B", "#09695B")


def loss(y, goal):
    """Compute squared spectral losses by SVD, independently of the Gram formula."""
    e = np.linalg.norm(y[:-2], ord=2)**2
    j = np.linalg.norm(y[-2:]-goal, ord=2)**2
    return np.array([e, j, e+j])


def check_gradient():
    """Small analytic checks, including repeated singular values."""
    rng = np.random.default_rng(813)
    for u, v in [(np.eye(2), -2.*np.eye(2)), (np.eye(2), np.diag([2., 1.])),
                 (rng.normal(size=(12, 2)), rng.normal(size=(12, 2)))]:
        delta = np.linalg.norm(v, 2)**2-np.linalg.norm(u, 2)**2
        assert_allclose(np.vdot(secant(u, v), v-u), delta, atol=1.e-12)
        assert_array_equal(secant(u, v), secant(v, u))
    # A nonsymmetric background tests the transpose in the core pullback.
    goal = np.exp(-1.)*np.eye(2)
    mask = device_region_masks(*unit_centroids_mm(8), DEV)
    bg = np.broadcast_to([[1., .25], [-.11, .91]], (8, 8, 2, 2))
    a, b = bg+rng.normal(size=(2, *bg.shape))
    f, g = [observation(x, bg, mask[0], mask[2]) for x in (a, b)]
    G = pullback(f, g, bg, mask, goal)
    pair = [np.vdot(G[..., j:j+2], (b-a).reshape(-1, 2, 2)) for j in (0, 2)]
    assert_allclose(pair, (loss(g, goal)-loss(f, goal))[:2], atol=1.e-12)


def verify_swaps(z, h, goal):
    """Compare with the three-region experiment, keeping its estimator separate."""
    with np.load(DATA/"band_swap_fields.npz") as ar:
        assert_allclose(ar["port6"][[0, 7]], z, atol=1.e-10, rtol=0.)
        assert_allclose(ar["M20"][[0, 7]], h, atol=1.e-10, rtol=0.)
        for name in ("port6", "M20"):
            values = np.array([loss(y, goal) for y in ar[name]])
            shares = np.zeros((3, 3))
            for perm in permutations(range(3)):
                code = 0
                for j in perm:
                    nxt = code | (1 << j)
                    shares[j] += (values[nxt]-values[code])/6.
                    code = nxt
            assert_allclose(shares.sum(axis=0), values[-1]-values[0], atol=1.e-14)
            print(name, "Shapley I, O, R in 1e-6", 1.e6*shares)


def verify():
    check_gradient()
    data = json.loads((DATA/"band_adjoint.json").read_text())
    cases = json.loads((DATA/"port_mfdco_results.json").read_text())["cases"]
    goal = np.exp(-1.)*np.eye(2)
    layouts, z, h = [], [], []
    with np.load(DATA/"port_mfdco_fields.npz") as f, np.load(DATA/"port_mfdco_layouts.npz") as a:
        for j, suffix in enumerate(("free", "matched")):
            name = DEV+"_"+suffix
            k = cases[name]["validation"]["selected"]["port6"]
            layout = recover(a, name, k)
            if geometry_id(*layout) != data["keys"][j]:
                raise ValueError("Changed endpoint geometry")
            layouts.append(layout)
            z.append(f[name+"_Z6"][k])
            h.append(f[name+"_H"][k])
    y = np.stack((h[0], h[0]+(z[1]-z[0])))
    scores = np.array([loss(v, goal) for v in y])
    assert_allclose(scores, [[r[k]**2 for k in ("E", "J", "L")] for r in data["scores"]],
                    atol=1.e-12, rtol=0.)
    assert_allclose(scores[1]-scores[0], data["delta"], atol=1.e-12, rtol=0.)
    print("M20 delta in 1e-6", 1.e6*(loss(h[1], goal)-loss(h[0], goal)))
    verify_swaps(y, h, goal)
    changed = (layouts[0][0] != layouts[1][0]) | np.any(layouts[0][1] != layouts[1][1], axis=-1)
    X, Y = unit_centroids_mm()
    core, shell, outside = device_region_masks(X, Y, DEV)
    assert_array_equal(changed & ~shell, False)
    i, o = [distance_transform_cdt(~side, metric="taxicab") for side in (core, outside)]
    groups = np.stack([shell & test for test in
                       (i == 1, i == 2, (i > 2) & (o > 2), o == 2, o == 1)])
    assert_array_equal(groups.sum(axis=0), shell)
    with np.load(DATA/"band_adjoint.npz") as a:
        assert_array_equal(np.stack([a[k] for k in ZONES]), groups)
        forward, reverse = a["forward"], a["reverse"]
    symmetric = .5*(forward+reverse)
    for name, field in zip(("forward", "reverse", "symmetric"), (forward, reverse, symmetric)):
        assert_allclose(field[..., :2].sum(axis=-1), field[..., 2], atol=1.e-16, rtol=0.)
        assert_allclose(field.sum(axis=(0, 1)), data["delta"], atol=1.e-12, rtol=0.)
        assert_array_equal(field[~changed], 0.)
        for key, mask in zip(ZONES, groups):
            rec = data[name]["groups"][key]
            assert_array_equal(rec["cells"], mask.sum())
            assert_allclose(rec["net"], field[mask].sum(axis=0), atol=1.e-14, rtol=0.)
            assert_allclose(rec["absolute"], abs(field[mask]).sum(axis=0), atol=1.e-14, rtol=0.)
    th = np.arctan2(Y[shell], X[shell])
    r1, r2 = get_device_boundaries(DEV)[:2]
    s = np.log(np.hypot(X[shell], Y[shell])/r1(th))/np.log(r2(th)/r1(th))
    order = np.argsort(s)
    depth = np.r_[0., s[order], 1.]
    total = np.cumsum(symmetric[shell][order], axis=0)
    cumulative = np.vstack([np.zeros(3), total, total[-1]])
    net = np.array([symmetric[mask].sum(axis=0) for mask in groups])
    print("Changed cells", (groups & changed).sum(axis=(1, 2)), "symmetric net in 1e-6", 1.e6*net)
    print("Sum of absolute contributions in 1e-6", 1.e6*abs(symmetric).sum(axis=(0, 1)))
    print("Sum of absolute directional differences in 1e-6", 1.e6*abs(forward-reverse).sum(axis=(0, 1)))
    for cut in (.2, .5, .8, .9):
        n = np.searchsorted(depth, cut, side="right")-1
        print("s <=", cut, n, "cells, running sum in 1e-6", 1.e6*cumulative[n])
    return symmetric*1.e6, net*1.e6, depth, cumulative*1.e6


def plot():
    field, net, depth, cumulative = verify()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    fig = plt.figure(figsize=(13.4, 8.9), facecolor="white")
    fig.text(.054, .962, "Complex cloak    /    Free to matched interfaces",
             fontsize=18, weight="bold", va="top")
    fig.text(.054, .916, "Six-mode model anchored at the accepted free layout   ·   "
             "Symmetric allocation of the finite change in squared loss", fontsize=11, color="#516878")
    cmap = colors.LinearSegmentedColormap.from_list(
        "signed", ["#152E66", "#2980AF", "#A6D7E7", "#F8FAFB",
                   "#FDC69D", "#DF633C", "#931D27"], N=257)
    peak = 5.*np.ceil(np.max(abs(field))/5.)
    norm = colors.AsinhNorm(linear_width=1.2, vmin=-peak, vmax=peak)
    theta = np.linspace(0., 2.*np.pi, 1201)
    for k, x in enumerate((.049, .368, .687)):
        ax = fig.add_axes([x, .511, .267, .365])
        image = ax.imshow(field[..., k].T, extent=(-2., 2., -2., 2.), origin="lower",
                          interpolation="nearest", cmap=cmap, norm=norm)
        for boundary in get_device_boundaries(DEV)[:2]:
            r = boundary(theta)
            ax.plot(r*np.cos(theta), r*np.sin(theta), color="#41566B", lw=.65)
        ax.set(xlim=(-1.65, 1.65), ylim=(-1.65, 1.65), xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
        ax.set_title("abc"[k]+"   "+CHANNELS[k]+"   "+LABELS[k], loc="left",
                     weight="bold", pad=8, fontsize=12)
        ax.set_title(f"{net[:, k].sum():+.1f}", loc="right", pad=8, fontsize=11)
        if k == 0:
            ax.plot([-1.49, -.99], [-1.45]*2, color=INK, lw=2.)
            ax.text(-1.24, -1.38, "0.5 mm", ha="center", fontsize=8.5)
    bar = fig.add_axes([.286, .463, .428, .014])
    colorbar = fig.colorbar(image, cax=bar, orientation="horizontal", format="{x:g}",
                            ticks=[-peak, -15, -6, -2, 0, 2, 6, 15, peak])
    colorbar.outline.set_visible(False)
    bar.tick_params(length=2., labelsize=9)
    fig.text(.271, .470, "Decrease", ha="right", va="center", color="#1E6197", weight="bold")
    fig.text(.729, .470, "Increase", va="center", color="#A83228", weight="bold")
    fig.text(.5, .415, "Cell contribution  (×10⁻⁶)    ·    asinh colour scale",
             ha="center", fontsize=9.5)

    a = fig.add_axes([.069, .095, .394, .239])
    b = fig.add_axes([.554, .095, .409, .239])
    for ax, title in ((a, "d   Net contribution by grid layer"),
                      (b, "e   Cumulative change from the inner boundary")):
        ax.set_title(title, loc="left", fontsize=11.7, weight="bold", pad=11)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE6EC", lw=.8)
        ax.axhline(0., color=INK, lw=.85)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9)
    for k, (color, label) in enumerate(zip(SERIES, LABELS)):
        a.bar(np.arange(5)+.25*(k-1), net[:, k], width=.225, color=color, label=label)
        b.step(depth, cumulative[:, k], where="post", color=color, lw=1.85, label=label)
    a.set(xticks=np.arange(5), xticklabels=NAMES, ylim=(-185, 380),
          yticks=[-150, -50, 0, 100, 200, 300], ylabel="Layer sum  (×10⁻⁶)")
    a.tick_params(axis="x", pad=8)
    b.set(xlim=(0., 1.), ylim=(-12., 460.), ylabel="Running sum  (×10⁻⁶)",
          xlabel="Normalized log radius   s", xticks=np.arange(6)*.2)
    b.xaxis.labelpad = 7.
    a.legend(loc="upper right", ncol=3, frameon=False, columnspacing=1.3,
             fontsize=9.7, handlelength=1.25)
    b.legend(loc="upper left", frameon=False, ncol=3, fontsize=9.7, columnspacing=1.3)
    path = DATA.parent/"figures"/"band_adjoint.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
