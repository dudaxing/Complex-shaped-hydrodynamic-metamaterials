"""Audit the archived complex-cloak A/B reversal. Never launch device solves.

Default inputs are the checked-in raw averages and frozen layouts. Optional
--layers and --ports read old caches to refresh this snapshot. Only square
periodic cells are solved. V6 sources are unpacked in a temporary directory.
"""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    os.environ.update(MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from reproduction.em_solver import _cutcell_alpha, rect_sdf
from reproduction.geometry import (DOMAIN_SIZE_MM, DP_APPLIED, MU_WATER,
                                   device_region_masks, unit_centroids_mm)
from . import band_rule
from .neighbor_fields import DATA, REV, archived_workflow, cache_path, geometry_id, norms, velocity
from .replay_neighbors import recover
from .study_lattice_mfdco import dump, load_panel


MESHES = (20, 25, 30)
CASES = {"F": "comp_cloak_free", "M": "comp_cloak_matched"}
RULES = {"A": "center", "B": "band"}
DEV = "comp_cloak"
SNAPSHOT = DATA/"grid_geometry.npz"
OUTPUT = DATA/"grid_geometry.json"
FIGURE = DATA.parent/"figures/grid_geometry.png"
GOAL = np.eye(2)/np.e
PITCH = DOMAIN_SIZE_MM/50
WIDTH = .56


@lru_cache(maxsize=1)
def masks():
    x, y = unit_centroids_mm()
    core, shell, outer = device_region_masks(x, y, DEV)
    return core, shell, outer & (abs(x) < 1.84) & (abs(y) < 1.84)


def fixed():
    return json.loads((DATA/"band_fixed_results.json").read_text(encoding="utf-8"))["cases"]


def extract(cap, layers, ports):
    """Read-only access. Do not call cache-filling MAC functions here."""
    manifests = [json.loads((folder/"mac_manifest.json").read_text()) for folder in (layers, ports)]
    if manifests[0] != manifests[1] or manifests[0]["V6"] != REV:
        raise ValueError("incompatible input caches")
    db = load_panel(layers/"catalog", "deployed")
    data, cases = {}, fixed()
    for m in MESHES:
        with np.load(cache_path(layers, m, "background")) as ar:
            data[f"bg{m}"] = velocity(ar)
            data[f"bg{m}_ndof"] = ar["ndof"]
    for tag, name in CASES.items():
        row = cases[name]
        with np.load(DATA/"port_mfdco_layouts.npz") as old:
            a = recover(old, name, row["index"])
        f = band_rule.corrected(cap, DEV, row["x"], cost=band_rule.FACE_COST)
        des = cap.design_tomas_clearance_safe(DEV, f, db, enforce_gmin_um=8.15)
        b = des["unit_shape_id"], des["unit_params"]
        for letter, folder, geom in (("A", ports, a), ("B", layers, b)):
            prefix = tag+letter
            key = geometry_id(*geom)
            if key != row[RULES[letter]]["key"]:
                raise ValueError("unexpected geometry")
            data[prefix+"_sid"], data[prefix+"_p"] = geom
            for m in MESHES:
                with np.load(cache_path(folder, m, key)) as ar:
                    data[f"{prefix}{m}"] = velocity(ar)
                    data[f"{prefix}{m}_ndof"] = ar["ndof"]
    return data


def metrics(u, bg, *, scale=None, target=None, subtract=None):
    """Change one ingredient of the observable at a time, holding u fixed."""
    c, _, out = masks()
    denominator = bg if scale is None else scale
    subtractor = bg if subtract is None else subtract
    target_core = bg[c].mean(0) if target is None else target
    b = denominator[out].reshape(-1, 2)
    val, vec = np.linalg.eigh(b.T@b)
    w = (u[out]-subtractor[out]).reshape(-1, 2)@((vec/np.sqrt(val))@vec.T)
    h = (u[c].mean(0)-GOAL@target_core)@np.linalg.inv(denominator[c].mean(0))
    return norms(np.vstack([w, h+GOAL]), GOAL)


def verify(data):
    """Compare geometry SHA, raw-to-normalized response, loss, and dimensions."""
    from .neighbor_fields import observation
    cases = fixed()
    c, _, out = masks()
    with (np.load(DATA/"band_fixed_fields.npz") as b,
          np.load(DATA/"port_mfdco_fields.npz") as old_a,
          np.load(DATA/"port_mfdco_M30.npz") as fine_a):
        for tag, name in CASES.items():
            for letter, rule in RULES.items():
                prefix = tag+letter
                known = cases[name][rule]
                if geometry_id(data[prefix+"_sid"], data[prefix+"_p"]) != known["key"]:
                    raise ValueError("stale snapshot geometry")
                for m in MESHES:
                    u, bg = data[f"{prefix}{m}"], data[f"bg{m}"]
                    ix = cases[name]["index"]
                    if letter == "B":
                        ref = b[f"{name}_band_M{m}"]
                    elif m == 20:
                        ref = old_a[name+"_H"][ix]
                    else:
                        ref = (fine_a if m == 30 else old_a)[f"{name}_M{m}_{ix}"]
                    np.testing.assert_allclose(observation(u, bg, c, out), ref, atol=2.e-8, rtol=1.e-6)
                    old = known[f"M{m}"]
                    x = metrics(u, bg)
                    np.testing.assert_allclose([x[k] for k in "EJL"], [old[k] for k in "EJL"],
                                               atol=2.e-8, rtol=1.e-6)
                    if int(data[f"{prefix}{m}_ndof"]) != old["ndof"]:
                        raise ValueError("wrong device dimension")


def square_grid(m):
    """Reproduce the V6 arithmetic in mm, including floating-point ties."""
    n = 50*m
    dx = DOMAIN_SIZE_MM/n
    xc = (np.arange(n)+.5)*dx
    xf = np.arange(n+1)*dx

    def sign(x):
        j = np.clip((x/PITCH).astype(int), 0, 49)
        return np.abs(x-(j+.5)*PITCH)-.5*(WIDTH*PITCH)

    d, f = sign(xc), sign(xf)
    p = (d[:, None] > 0) | (d[None, :] > 0)
    u = (f[:, None] > 0) | (d[None, :] > 0)
    return xc, xf, d, (p, u, u.T.copy())


def geometry_signs(micro, sid, params, m, shell):
    """Only signs are needed. Check containment and visit each owner once."""
    xc, xf, _, (p, u, v) = square_grid(m)
    for i, j in np.argwhere(shell):
        kind, ref = int(sid[i, j]), params[i, j]
        poly = micro.shape_local_polygon(kind, ref, n_pts=80)*PITCH if kind in (4, 5) else None
        q = ref.copy()
        q[:2] *= PITCH
        ix = slice(i*m, (i+1)*m)
        iy = slice(j*m, (j+1)*m)
        # All three tensor-product samples in one call. The sign on shared
        # edges must be positive for both neighbouring cells.
        x, y = xc[ix], xc[iy]
        fx, fy = xf[i*m:(i+1)*m+1], xf[j*m:(j+1)*m+1]
        points = [np.meshgrid(a, b, indexing="ij") for a, b in ((x, y), (fx, y), (x, fy))]
        xx, yy = (np.concatenate([z[k].ravel() for z in points]) for k in (0, 1))
        d = micro.eval_shape_sdf_world(xx, yy, (i+.5)*PITCH, (j+.5)*PITCH, kind, q, poly)
        sp, su, sv = np.split(d > 0., [m*m, 2*m*m+m])
        su, sv = su.reshape(m+1, m), sv.reshape(m, m+1)
        if not su[[0, -1]].all() or not sv[:, [0, -1]].all():
            raise ArithmeticError("pillar touches a shared velocity face")
        p[ix, iy], u[ix, iy], v[ix, iy] = sp.reshape(m, m), su[:-1], sv[:, :-1]
    return p, u, v


def active(p, u, v, connected=True):
    """Replicate the open MAC masks, with no momentum matrix or RHS."""
    n = len(p)
    a, b = u.copy(), v.copy()
    a[1:-1] &= p[:-1] & p[1:]
    b[:, 1:-1] &= p[:, :-1] & p[:, 1:]
    a[[0, -1]] &= p[[0, -1]]
    b[:, [0, -1]] &= p[:, [0, -1]]
    if connected:
        x = np.flatnonzero(a[1:-1])
        i, j = np.where(b[:, 1:-1])
        y = i*n+j
        src, dst = np.r_[x, y], np.r_[x+n, y+1]
        graph = coo_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(n*n, n*n))
        _, labels = connected_components(graph, directed=False)
        labels = labels.reshape(n, n)
        opened = np.unique(np.r_[labels[0, a[0]], labels[-1, a[-1]],
                                 labels[b[:, 0], 0], labels[b[:, -1], -1]])
        p = p & np.isin(labels, opened)
        a[1:-1] &= p[:-1] & p[1:]
        b[:, 1:-1] &= p[:, :-1] & p[:, 1:]
    return p, a, b


def census(signs, m, ndof, connected=True):
    p, u, v = signs
    z, a, b = active(p, u, v, connected)
    size = int(z.sum()+a.sum()+b.sum())
    if size != ndof:
        raise ArithmeticError(f"mask count mismatch {size} vs {ndof}")

    def blocks(t):
        return t.reshape(50, m, 50, m).mean(axis=(1, 3))

    def weights(x, y):
        return .25*(blocks(x[:-1])+blocks(x[1:])+blocks(y[:, :-1])+blocks(y[:, 1:]))

    maps = dict(solid_p=blocks(~p), face_loss=weights(~a, ~b),
                blocked_fluid=weights(u & ~a, v & ~b))
    return maps, dict(ndof=size, sealed=int((p & ~z).sum()))


def polygon_area(micro, kind, ref):
    # Keep the same contour used by MAC for the two polygonal families.
    n = 80 if kind in (4, 5) else 640
    poly = micro.shape_world_polygon(kind, ref, 0., 0., n_pts=n)
    if np.max(np.abs(poly)) >= .5:
        raise ArithmeticError("uncontained pillar")
    x, y = poly.T
    return .5*abs(x@np.roll(y, 1)-y@np.roll(x, 1))


def shell_counts(micro, data):
    _, shell, _ = masks()
    inner, outer = [q[0] for q in band_rule.contacts(DEV)]
    rows = {}
    for tag in CASES:
        change = ((data[tag+"A_sid"] != data[tag+"B_sid"]) |
                  np.any(data[tag+"A_p"] != data[tag+"B_p"], axis=-1))
        if np.any(change & ~(inner | outer)):
            raise ValueError("unexpected change off the first layer")
        groups = dict(changed=change, inner=inner & change, outer=outer & change,
                      common=shell & ~change)
        for label in RULES:
            key = tag+label
            sid, params = data[key+"_sid"], data[key+"_p"]
            np.testing.assert_array_equal(sid[~shell], 0)
            np.testing.assert_array_equal(params[~shell, :2], WIDTH)
            area = np.zeros(shell.shape)
            for i, j in np.argwhere(shell):
                area[i, j] = polygon_area(micro, sid[i, j], params[i, j])
            row = rows[key] = dict(key=geometry_id(sid, params),
                                   groups={k: dict(count=int(mask.sum()), area=area[mask].mean())
                                           for k, mask in groups.items()})
            for m in MESHES:
                signs = geometry_signs(micro, sid, params, m, shell)
                maps, status = census(signs, m, int(data[f"{key}{m}_ndof"]))
                row[f"M{m}"] = status
                for k, mask in groups.items():
                    t = {z: vals[mask].mean() for z, vals in maps.items()}
                    t["area_mae"] = abs(maps["solid_p"]-area)[mask].mean()
                    status[k] = t
                print(key, m, status["ndof"], status["changed"], flush=True)
    return rows


def periodic(micro, m, width, alpha=.05):
    p = np.zeros(9)
    p[:2] = width
    k = micro.solve_periodic_tomas_stokes(0, p, N=m, k0_ref=1., alpha_min=alpha)
    if not k or k["rel_res"] > 1.e-8:
        raise ArithmeticError("periodic square solve failed")
    dc, df = (np.arange(m)+.5)*(1./m), np.arange(m)*(1./m)
    p = rect_sdf(dc[:, None], dc[None, :], .5, .5, width, width, 0.) > 0
    d = rect_sdf(df[:, None], dc[None, :], .5, .5, width, width, 0.)
    active_u = p & np.roll(p, 1, axis=0) & (d > 0.)
    if int(p.sum()+2*active_u.sum()-1) != k["ndof"]:
        raise ArithmeticError("incompatible periodic geometry")
    links = blocked = clamped = 0
    for direction in (0, 1):
        for step in (-1, 1):
            cut = active_u & ~np.roll(active_u, step, axis=direction)
            d1 = np.roll(d, step, axis=direction)[cut]
            links += int(cut.sum())
            blocked += int((d1 >= 0).sum())
            clamped += int((_cutcell_alpha(d[cut], d1, 0.) < alpha).sum())
    return dict(width=width, alpha=alpha, speed=k["Kxx_raw"]*PITCH**2*DP_APPLIED/DOMAIN_SIZE_MM/MU_WATER,
                solid_p=int((~p).sum()), wall_links_u=links, nonnegative_neighbor_u=blocked,
                limited_links_u=clamped,
                kxx=k["Kxx_raw"], kyy=k["Kyy_raw"], kxy=k["Kxy_raw"],
                ndof=k["ndof"], residual=k["rel_res"])


def background(micro, data):
    rows = {}
    c, _, out = masks()
    for m in MESHES:
        u = data[f"bg{m}"]
        _, _, d, signs = square_grid(m)
        maps, size = census(signs, m, int(data[f"bg{m}_ndof"]), connected=False)
        width = (d <= 0).reshape(50, m).sum(axis=1)
        counts = {str(j): int((width == j).sum()) for j in np.unique(width)}
        mean, outer = u[c].mean(0), u[out].mean(0)
        speed = np.trace(mean)/2
        square = {key: periodic(micro, m, WIDTH+eps)
                  for key, eps in (("narrow", -1.e-10), ("nominal", 0.), ("wide", 1.e-10))}
        # Separate a crossing-fraction sensitivity from pressure activation.
        # Use both perturbed widths even when the nominal mask has no ties.
        sweep = {key: [periodic(micro, m, square[key]["width"], alpha) for alpha in (.01, .1)]
                 for key in ("wide", "narrow")}
        ux = u[..., 0, 0]
        middle = np.zeros((50, 50), bool)
        middle[2:-2, 2:-2] = True
        tile_speed = {}
        for j in np.unique(width):
            region = middle & (width[None, :] == j)
            tile_speed[str(j)] = dict(count=int(region.sum()), mean=ux[region].mean(),
                                      sd=ux[region].std())
        rows[f"M{m}"] = dict(**size, **{k: v.mean() for k, v in maps.items()},
                             counts=counts, widths=width.tolist(), core=mean.tolist(), outer=outer.tolist(),
                             line_ties=int((abs(d) < 1.e-14).sum()), core_speed=speed,
                             core_sd=ux[c].std(), core_cv=ux[c].std()/ux[c].mean(),
                             tile_speed=tile_speed, periodic=square, alpha_sweep=sweep,
                             sensitivity=square["narrow"]["speed"]/square["wide"]["speed"]-1.,
                             periodic_ratio=square["nominal"]["speed"]/speed)
    return rows


def paired(a, b):
    return {k: b[k]-a[k] for k in "EJL"}


def boundary_check(u, bg):
    """Crop different numbers of perimeter tiles, preserving the core score."""
    core, _, outside = device_region_masks(*unit_centroids_mm(), DEV)
    c = u[core].mean(0)@np.linalg.inv(bg[core].mean(0))
    scores = {}
    for depth in (0, 1, 2, 3, 4, 5):
        use = outside.copy()
        if depth:
            use[:depth] = use[-depth:] = False
            use[:, :depth] = use[:, -depth:] = False
        if depth == 2:
            np.testing.assert_array_equal(use, masks()[2])
        w = bg[use].reshape(-1, 2)
        vals, vec = np.linalg.eigh(w.T@w)
        v = (u[use]-bg[use]).reshape(-1, 2)@((vec/np.sqrt(vals))@vec.T)
        scores[str(depth)] = norms(np.vstack([v, c]), GOAL)
    return scores


def comparisons(data):
    core = masks()[0]
    means = {m: data[f"bg{m}"][core].mean(0) for m in MESHES}
    report = {}
    for tag in CASES:
        rows = report[tag] = {}
        for m in MESHES:
            z = data[f"bg{m}"]
            a, b = (data[f"{tag}{rule}{m}"] for rule in "AB")
            raw = {name: q[core].mean(0) for name, q in zip("AB", (a, b))}
            crop_a, crop_b = boundary_check(a, z), boundary_check(b, z)
            modes = {}
            for n, target in means.items():
                new = data[f"bg{n}"]
                # All entries except the diagonal m=n are algebraic diagnostics.
                swaps = dict(denominator=dict(scale=new), core_target=dict(target=target),
                             trace_only=dict(target=means[m]+np.trace(target-means[m])/2*np.eye(2)),
                             exterior_offset=dict(subtract=new),
                             full=dict(scale=new, target=target, subtract=new))
                modes[f"M{n}"] = {k: paired(metrics(a, z, **kw), metrics(b, z, **kw))
                                 for k, kw in swaps.items()}

            def gap(t):
                ref = means[20]+t*(means[30]-means[20])
                return metrics(b, z, target=ref)["L"]-metrics(a, z, target=ref)["L"]

            root = brentq(gap, 0., 1.) if gap(0.)*gap(1.) < 0 else None
            actual = {name: metrics(v, z) for name, v in zip("AB", (a, b))}
            delta = paired(actual["A"], actual["B"])
            for trial in modes[f"M{m}"].values():
                np.testing.assert_allclose(list(trial.values()), list(delta.values()), atol=1.e-13)
            rows[f"M{m}"] = dict(core={k: v.tolist() for k, v in raw.items()}, actual=actual,
                                 delta=delta, swap=modes, target_root=root,
                                 perimeter={k: paired(crop_a[k], crop_b[k]) for k in crop_a})
    return report


def plot(report, data):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(11.6, 7.6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots(2, 2)
    ink, red, green, gold = "#1d405d", "#c24448", "#008078", "#e1a027"
    for axis, title in zip(ax.ravel(), ("a    M25   Solid pressure samples per pillar",
                                       "b    M25   Uniform reference, x drive",
                                       "c    Reference transport",
                                       "d    Change in loss, B minus A")):
        axis.set_title(title, loc="left", fontweight="bold", color=ink, pad=10)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, colors=ink)
        if axis in ax[1]:
            axis.grid(axis="y", color="#dbe5e8", linewidth=.8)
            axis.set_axisbelow(True)
    bg = report["background"]
    size = np.asarray(bg["M25"]["widths"])
    panel = ax[0, 0].imshow(np.outer(size, size), origin="lower", interpolation="nearest", cmap="viridis")
    cb = fig.colorbar(panel, ax=ax[0, 0], shrink=.85, label="Pressure sites / 625")
    cb.outline.set_visible(False)
    ux = data["bg25"][..., 0, 0]
    rel = 100*(ux/ux[2:-2, 2:-2].mean()-1.)
    cap = np.ceil(abs(rel[2:-2, 2:-2]).max())
    panel = ax[0, 1].imshow(rel[2:-2, 2:-2].T, origin="lower", extent=(1.5, 47.5, 1.5, 47.5),
                            interpolation="nearest", cmap="RdBu_r", vmin=-cap, vmax=cap)
    cb = fig.colorbar(panel, ax=ax[0, 1], shrink=.85, label="Deviation from interior mean (%)")
    cb.outline.set_visible(False)
    for axis in ax[0]:
        axis.set(xlabel="Cell index x", ylabel="Cell index y")
    u = ax[1, 0]
    for label, text, col, marker in (("wide", "Periodic, wider", red, "v"),
                                      ("narrow", "Periodic, narrower", green, "^"),
                                      (None, "Open, nominal", ink, "o")):
        q = [bg[f"M{m}"] for m in MESHES]
        y = [1.e3*(t["periodic"][label]["speed"] if label else t["core_speed"]) for t in q]
        u.plot(MESHES, y, marker=marker, color=col, ls="-" if not label else "--",
               label=text, markersize=6, linewidth=1.4)
    u.set_xticks(MESHES)
    u.margins(x=.06, y=.13)
    u.set(xlabel="Cells per pitch", ylabel=r"Speed ($10^{-3}$ mm/s)")
    u.legend(frameon=False, loc="upper left", fontsize=9)
    v = ax[1, 1]
    x = np.r_[0., 1., 2., 3.5, 4.5, 5.5]
    q = [report["cases"][c][f"M{m}"] for c in CASES for m in MESHES]
    v.bar(x, [1.e3*t["delta"]["L"] for t in q], color=ink, width=.59, label="Actual")
    for m, key, label, marker, color in ((20, "denominator", "M20 weights", "o", gold),
                                          (20, "core_target", "M20 target", "^", red),
                                          (30, "core_target", "M30 target", "v", green)):
        y = [1.e3*t["swap"][f"M{m}"][key]["L"] for t in q]
        v.scatter(x, y, marker=marker, s=45, label=label, color=color,
                  edgecolors="white", linewidths=.5, zorder=3)
    v.axhline(0., color=ink, lw=.8)
    v.set_xticks(x, [f"{tag}{m}" for tag in CASES for m in MESHES])
    v.set(ylabel=r"$10^3\,(L_B-L_A)$", xlabel="Frozen parameters and grid")
    v.set_ylim(top=v.get_ylim()[1]*1.6)
    v.yaxis.set_major_locator(MaxNLocator(nbins=6))
    v.legend(frameon=False, ncol=2, loc="upper left", fontsize=9)
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, dpi=180)


def finish(micro, data, rows):
    result = dict(revision=REV, meshes=list(MESHES), device=DEV, width=WIDTH,
                  background=background(micro, data), shell=rows, cases=comparisons(data))
    dump(OUTPUT, result)
    plot(result, data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", type=Path, help="read-only archived fixed-parameter runs")
    p.add_argument("--ports", type=Path, help="read-only archived A runs")
    args = p.parse_args()
    if bool(args.layers) != bool(args.ports):
        p.error("supply both archives, or neither to replay the published snapshot")
    with TemporaryDirectory() as folder:
        micro, _, cap = archived_workflow(Path(folder))
        if args.layers:
            data = extract(cap, args.layers, args.ports)
            verify(data)
            np.savez_compressed(SNAPSHOT, **data)
        else:
            with np.load(SNAPSHOT, allow_pickle=False) as ar:
                data = dict(ar)
            verify(data)
        finish(micro, data, shell_counts(micro, data))


if __name__ == "__main__":
    main()
