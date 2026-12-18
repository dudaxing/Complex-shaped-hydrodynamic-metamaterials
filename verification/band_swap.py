"""Frozen three-band counterfactuals of the two accepted complex cloaks.

All new solves go into a separate work directory. A pre-existing reference
workspace is optional, read-only, and used only to copy backgrounds/endpoints.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import itertools
import json
import os
from pathlib import Path
import shutil
from time import perf_counter

if __name__ == "__main__":
    os.environ.update(MKL_NUM_THREADS="3", OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1",
                      MKL_DYNAMIC="FALSE")

import numpy as np

from reproduction.geometry import device_region_masks, unit_centroids_mm
from .check_mfdco_clearance import DIRECTIONS, N_PTS, _minimum, _neighbors
from .check_port_interfaces import edge_counts
from .neighbor_fields import (DATA, REV, archived_workflow, bind, cache_path, geometry_id,
                              mac_observation, masks, norms, observation, persist, reference, target)
from .port_operator import solve
from .replay_neighbors import recover
from .study_lattice_mfdco import dump


DEVICE = "comp_cloak"
BANDS = ("inner", "outer", "rest")
TAGS = ("comp_cloak_free", "comp_cloak_matched")
ALL = tuple(range(8))
# First test both directions of the outer swap, then the other two pairs.
MIXED = (2, 5, 1, 6, 4, 3)
OUTPUT = DATA/"band_swap_results.json"
FIELDS = DATA/"band_swap_fields.npz"
FIGURE = DATA.parent/"figures/band_swap_attribution.png"


def factors():
    core, shell, outer = device_region_masks(*unit_centroids_mm(), DEVICE)
    inner = edge_counts(core, shell) > 0
    edge = edge_counts(outer, shell) > 0
    rest = shell & ~(inner | edge)
    masks3 = np.stack([inner, edge, rest])
    np.testing.assert_array_equal(masks3.sum(axis=0), shell)
    return shell, masks3


def _select(code, masks3):
    if code not in ALL:
        raise ValueError("expected a three-bit substitution code")
    return masks3[np.array([bool(code & (1 << j)) for j in range(3)])].any(axis=0)


def layouts():
    """Recover the accepted endpoints, then swap complete shape records only."""
    report = json.loads((DATA/"port_mfdco_results.json").read_text(encoding="utf-8"))
    if report["V6"] != REV:
        raise ValueError("unexpected V6 reference")
    shell, masks3 = factors()
    with np.load(DATA/"port_mfdco_layouts.npz", allow_pickle=False) as ar:
        ar = dict(ar)
    sources, endpoints, ids = [], [], []
    for name in TAGS:
        case = report["cases"][name]
        index = case["validation"]["selected"]["port6"]
        geom = recover(ar, name, index)
        key = geometry_id(*geom)
        if case["search"]["rows"][index]["key"] != key:
            raise ValueError("layout digest mismatch")
        np.testing.assert_array_equal(ar[name+"_shell"], shell)
        sources.append(dict(case=name, index=index, key=key))
        endpoints.append(geom)
        ids.append(ar[name][index])
    ids = np.array(ids)
    changed = (endpoints[0][0] != endpoints[1][0]) | np.any(endpoints[0][1] != endpoints[1][1], axis=-1)
    if np.any(changed & ~shell):
        raise ArithmeticError("fixed background changed")
    bands = {name: dict(bit=1 << i, count=int(mask.sum()), changed=int((mask & changed).sum()))
             for i, (name, mask) in enumerate(zip(BANDS, masks3))}
    geometries = {}
    for code in ALL:
        sel = _select(code, masks3)
        sid = np.where(sel, endpoints[1][0], endpoints[0][0])
        p = np.where(sel[..., None], endpoints[1][1], endpoints[0][1])
        rows = np.where(sel[shell], ids[1], ids[0])
        loc = np.searchsorted(ar["ids"], rows)
        np.testing.assert_array_equal(ar["ids"][loc], rows)
        np.testing.assert_array_equal(ar["shape_id"][loc], sid[shell])
        np.testing.assert_array_equal(ar["params"][loc], p[shell])
        geometries[code] = sid, p, rows, loc
    if len({geometry_id(*g[:2]) for g in geometries.values()}) != 8:
        raise ValueError("expected eight distinct geometries")
    return ar, sources, bands, geometries


def clearances(micro, ar, geometries, points=N_PTS):
    shell, masks3 = factors()
    pairs = _neighbors(shell.shape)
    a, b = pairs
    pitch = micro.PITCH_UM
    inside = shell[tuple(a.T)] & shell[tuple(b.T)]

    @lru_cache(maxsize=None)
    def polygon(row):
        if row < 0:
            kind, p = 0, np.zeros(9)
            p[:2] = .56
        else:
            kind, p = int(ar["shape_id"][row]), ar["params"][row]
        poly = micro.shape_world_polygon(kind, p, 0., 0., n_pts=points)
        if np.max(abs(poly)) >= .5:
            raise ValueError("outside-cell pillar")
        direction = poly@DIRECTIONS
        return poly, direction.min(axis=0), direction.max(axis=0)

    checks = []
    for code, (sid, p, _, loc) in geometries.items():
        grid = np.full(shell.shape, -1)
        grid[shell] = loc
        sel = _select(code, masks3)
        seam = inside & (sel[tuple(a.T)] != sel[tuple(b.T)])
        all_pairs = _minimum(grid, pairs, polygon, micro)
        crossing = _minimum(grid, (a[seam], b[seam]), polygon, micro) if seam.any() else None
        all_pairs["n_pts"] = points
        if crossing:
            crossing["n_pts"] = points
        thickness = float(ar["h_eff_um"][loc].min())
        valid = bool(all_pairs["pass_8um"] and thickness >= 8.-1.e-8)
        record = dict(code=code, key=geometry_id(sid, p), pitch_um=float(pitch),
                      matched_bands=[band for j, band in enumerate(BANDS) if code & (1 << j)],
                      mixed_pairs=int(seam.sum()), thickness_um=thickness, neighbors=all_pairs,
                      mixed_minimum=crossing, pass_8um=valid)
        checks.append(record)
        print("clearance", points, code, all_pairs["min_gap_um"], thickness, valid, flush=True)
    return checks


def _copy_reference(work, source, sources, meshes):
    """Reuse only exact-layout endpoints and backgrounds under an identical manifest."""
    if source is None:
        return
    manifests = [json.loads((folder/"mac_manifest.json").read_text()) for folder in (source, work)]
    if manifests[0] != manifests[1]:
        raise ValueError("incompatible reference cache")
    for m in meshes:
        for key in ("background", *(p["key"] for p in sources)):
            src, dst = cache_path(source, m, key), cache_path(work, m, key)
            if src.is_file() and not dst.exists():
                shutil.copyfile(src, dst)


def ports(work, geometries, sources):
    micro, _, cap = archived_workflow(work)
    core, _, outer = masks(cap, DEVICE)
    p0 = np.zeros((50, 50, 9))
    p0[..., :2] = .56
    cache = {}
    bg, _ = solve(micro, np.zeros((50, 50), dtype=int), p0, 20, 6, cache)
    Z, diag = [], []
    for code, (sid, p, _, _) in geometries.items():
        u, stats = solve(micro, sid, p, 20, 6, cache)
        Z.append(observation(u, bg, core, outer))
        diag.append(stats)
        print("port6", code, stats["rel_res"], "clipped", stats["altered_cells"], flush=True)
    with np.load(DATA/"port_mfdco_fields.npz") as ref:
        for code, source in zip((0, 7), sources):
            np.testing.assert_allclose(Z[code], ref[source["case"]+"_Z6"][source["index"]],
                                       atol=2.e-8, rtol=1.e-6)
    persist(work/"swap_port.npz", Z=np.array(Z), keys=np.array([geometry_id(*v[:2])
                                                               for v in geometries.values()]))
    dump(work/"swap_port.json", diag)


def _mac(job):
    work, m, code, sid, p = job
    t = perf_counter()
    _, met = mac_observation(work, DEVICE, sid, p, m)
    print("MAC", m, code, "E,J,L", *(round(met[k], 7) for k in ("E", "J", "L")),
          "elapsed", round(perf_counter()-t, 2), flush=True)
    return met["L"]


def run_mac(work, geometries, m, codes, workers):
    reference(work, m)
    tasks = [(work, m, c, *geometries[c][:2]) for c in codes]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_mac, tasks))


def ledger(values):
    """Exact three-variable Shapley values, contextual contrasts and dividends.

    Axis 0 is the substitution code 0,...,7. Remaining axes may index any
    collection of observables. The two derivations must agree to roundoff.
    """
    x = np.asarray(values, float)
    if not x.ndim or x.shape[0] != 8 or not np.isfinite(x).all():
        raise ValueError("eight finite observations are required")
    terms = x.copy()
    for bit in (1, 2, 4):
        for code in ALL:
            if code & bit:
                terms[code] -= terms[code ^ bit]
    by_term = np.array([sum(terms[k]/k.bit_count() for k in ALL if k & bit)
                        for bit in (1, 2, 4)])
    by_order = np.zeros_like(by_term)
    for order in itertools.permutations(range(3)):
        code = 0
        for j in order:
            after = code | (1 << j)
            by_order[j] += (x[after]-x[code])/6
            code = after
    np.testing.assert_allclose(by_term, by_order, atol=1.e-14, rtol=1.e-11)
    np.testing.assert_allclose(by_order.sum(axis=0), x[7]-x[0], atol=1.e-14, rtol=1.e-11)
    return by_order, terms


def _components(f, goal, first):
    """Split each squared spectral norm exactly, before assigning contributions."""
    W, H = f[:-2], f[-2:]-goal
    gram = W.T@W
    eig, vec = np.linalg.eigh(gram)
    g = vec[:, -1]
    power = ((W@g).reshape(-1, 2)**2).sum(axis=1)
    bias = np.trace(H)/2
    spin = (H[1, 0]-H[0, 1])/2
    dev = np.hypot((H[0, 0]-H[1, 1])/2, (H[0, 1]+H[1, 0])/2)
    met = norms(f, goal)
    components = dict(L2=met["L"]**2, E2=met["E"]**2, J2=met["J"]**2,
                      E_mean2=np.trace(gram)/2, E_excess2=(eig[1]-eig[0])/2,
                      E_first2=power[first].sum(), E_far2=power[~first].sum(),
                      J_bias2=bias*bias, J_spin2=spin*spin, J_dev2=dev*dev,
                      J_cross2=2*np.hypot(bias, spin)*dev)
    np.testing.assert_allclose([components["L2"], components["E2"], components["E2"], components["J2"]],
                               [components["E2"]+components["J2"],
                                components["E_mean2"]+components["E_excess2"],
                                components["E_first2"]+components["E_far2"],
                                sum(v for k, v in components.items() if k.startswith("J_"))],
                               atol=1.e-14, rtol=1.e-12)
    return dict(**met, bias=bias, spin=spin, dev=dev, squared=components)


def analyze(fields, goal, first):
    rows = [_components(f, goal, first) for f in fields]
    names = tuple(rows[0]["squared"])

    def scores(v):
        return {k: t for k, t in zip(names, v) if k in ("E2", "J2", "L2")}

    x = np.array([[r["squared"][k] for k in names] for r in rows])
    shap, terms = ledger(x)
    marginals = {}
    for j, band in enumerate(BANDS):
        bit = 1 << j
        marginals[band] = [dict(before=c, after=c | bit,
                                delta=dict(zip(names, x[c | bit]-x[c])))
                           for c in ALL if not (c & bit)]
    # Even perfectly additive field responses can interact after taking a
    # squared spectral norm. Separate that effect from nonadditive fields.
    contrasts = []
    for i, j in itertools.combinations(range(3), 2):
        for c in (0, 7 ^ (1 << i) ^ (1 << j)):
            a, b = c | (1 << i), c | (1 << j)
            both = a | b
            lin = fields[a]+fields[b]-fields[c]
            diff = fields[both]-lin
            sq = _components(lin, goal, first)["squared"]
            vals = np.array([sq[k] for k in names])
            contrasts.append(dict(pair=[BANDS[i], BANDS[j]], base=c, both=both,
                                  W_residual=np.linalg.norm(diff[:-2], 2),
                                  C_residual=np.linalg.norm(diff[-2:], 2),
                                  total=scores(x[both]-x[a]-x[b]+x[c]),
                                  additive_response=scores(vals-x[a]-x[b]+x[c]),
                                  remainder=scores(x[both]-vals)))
    return dict(rows=rows, delta=dict(zip(names, x[7]-x[0])),
                shapley={b: dict(zip(names, shap[j])) for j, b in enumerate(BANDS)},
                dividends=[dict(zip(names, row)) for row in terms], marginal=marginals,
                contrasts=contrasts)


def baseline_check(coarse, fine, goal):
    """Algebraic sensitivity of core attributions to a common response shift.

    Keep the reference response and substitution increments as separate
    factors. Hybrid matrices below are diagnostics, never extra PDE solves.
    """
    a, b = coarse[:, -2:, :], fine[:, -2:, :]
    da, db = a-a[0], b-b[0]

    def attrib(ref, delta):
        return ledger(np.linalg.norm(ref+delta-goal, ord=2, axis=(1, 2))**2)[0]

    aa, ab = attrib(a[0], da), attrib(a[0], db)
    ba, bb = attrib(b[0], da), attrib(b[0], db)
    shift = .5*((ba-aa)+(bb-ab))
    increments = .5*((ab-aa)+(bb-ba))
    np.testing.assert_allclose(shift+increments, bb-aa, atol=1.e-14, rtol=1.e-11)
    return dict(shift_C=(b[0]-a[0]).tolist(), shift_norm=np.linalg.norm(b[0]-a[0], 2),
                increment_drift=np.linalg.norm(db-da, ord=2, axis=(1, 2)).tolist(),
                phi_J2={name: dict(zip(BANDS, x)) for name, x in (
                    ("coarse", aa), ("fine", bb), ("coarse_base_fine_increments", ab),
                    ("fine_base_coarse_increments", ba), ("shift_effect", shift),
                    ("increment_effect", increments), ("total_change", bb-aa))})


def _endpoint_check(f, mesh, sources):
    filename = "port_mfdco_M30.npz" if mesh == 30 else "port_mfdco_fields.npz"
    with np.load(DATA/filename, allow_pickle=False) as ar:
        for code, source in zip((0, 7), sources):
            name, j = source["case"], source["index"]
            old = ar[name+"_H"][j] if mesh == 20 else ar[f"{name}_M{mesh}_{j}"]
            np.testing.assert_allclose(f[code], old, rtol=1.e-6, atol=2.e-8)


def plot(result, changed):
    """Plot the intervention masks and the additive, signed squared-loss effects."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch

    fig = Figure(figsize=(11, 7.1), layout="constrained")
    FigureCanvasAgg(fig)
    axs = fig.subplots(2, 2)
    ink, rule = "#19364d", "#dce4e9"
    colors = ["#af3d56", "#147d80", "#d68b29"]
    labels = ["Inner", "Outer", "Rest"]
    core, shell, _ = device_region_masks(*unit_centroids_mm(), DEVICE)
    canvas = np.ones((*core.shape, 3))
    canvas[core] = to_rgb("#e1e9ee")
    legend = []
    for b, name, col, mask in zip(BANDS, labels, colors, factors()[1]):
        canvas[mask] = .6+.4*np.array(to_rgb(col))
        canvas[mask & changed] = to_rgb(col)
        stat = result["bands"][b]
        legend.append(Patch(color=col, label=f"{name}   {stat['changed']} / {stat['count']}"))
    ax = axs[0, 0]
    ax.imshow(canvas.transpose(1, 0, 2), interpolation="nearest", origin="lower")
    xy = np.argwhere(shell)
    ax.set(xlim=(xy[:, 0].min()-3, xy[:, 0].max()+23),
           ylim=(xy[:, 1].min()-2, xy[:, 1].max()+2))
    ax.set_axis_off()
    ax.set_title("a    Swapped shell cells", loc="left", color=ink, fontweight="bold")
    ax.legend(handles=legend, title="Changed / total", frameon=False, fontsize=10,
              loc="center right", bbox_to_anchor=(1., .56))
    ax.text(.81, .27, "Pale cells retain\nthe same pillar", ha="center", va="top",
            transform=ax.transAxes, fontsize=9, color=ink)
    axes = axs[0, 1], axs[1, 0], axs[1, 1]
    for ax, metric, label in zip(axes, ("E2", "J2", "L2"),
                                 ("b    Exterior", "c    Core", "d    Combined")):
        ax.set_title(f"{label}   $\\phi({metric[0]}^2) \\; [10^{{-6}}]$", loc="left", color=ink,
                     fontweight="bold")
        x = np.arange(3)
        for i, key in enumerate(("port6", "M20", "M25", "M30")):
            if key not in result["analyses"]:
                continue
            phi = result["analyses"][key]["shapley"]
            values = [1.e6*phi[b][metric] for b in BANDS]
            t = x+(i-1.5)*.21
            if i == 0:
                ax.bar(t, values, .18, edgecolor=colors, color="white", hatch="///", linewidth=.8)
            else:
                ax.bar(t, values, .18, color=colors, alpha=(.42, .68, 1.)[i-1])
        ax.set_xticks(x, labels)
        ax.grid(axis="y", color=rule, linewidth=.8)
        ax.axhline(0, color=ink, linewidth=.9)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink)
    handles = [Patch(facecolor="white", edgecolor=ink, hatch="///", label="Anchored r6 (M20)")]
    handles.extend(Patch(color=ink, alpha=opacity, label=k)
                   for opacity, k in zip((.42, .68, 1.), ("M20", "M25", "M30"))
                   if k in result["analyses"])
    axs[0, 1].legend(handles=handles, loc="upper left", ncol=2, frameon=False, fontsize=9)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=200)


def collect(work, plan, geometries, meshes):
    """Read finished runs only. New high-fidelity solves belong in the mac stage."""
    _, _, cap = archived_workflow(work)
    shell, masks3 = factors()
    _, _, outer = masks(cap, DEVICE)
    first = (edge_counts(shell, outer) > 0)[outer]
    goal = target(cap, DEVICE)
    fields = dict(goal=goal, shell=shell, band_masks=masks3, outer=outer, first_outside=first,
                  ids=np.stack([g[2] for g in geometries.values()]))
    with np.load(work/"swap_port.npz") as data:
        np.testing.assert_array_equal(data["keys"], [x["key"] for x in plan["layouts"]])
        fields["Z6"] = data["Z"].copy()
    result = dict(plan, revision=REV, device=DEVICE, band_order=list(BANDS), target=goal.tolist(),
                  first_outside=int(first.sum()), outer_cells=int(len(first)),
                  port_diagnostics=json.loads((work/"swap_port.json").read_text()),
                  analyses={}, mac_diagnostics={})
    interfaces = json.loads((DATA/"port_interfaces.json").read_text(encoding="utf-8"))["cases"]
    for source in result["sources"]:
        row = interfaces[source["case"]]["rows"][source["index"]]
        if row["key"] != source["key"]:
            raise ValueError("first-layer audit belongs to another geometry")
        source["direct_layer_distance"] = {s: row[s]["mean"]["direct"] for s in BANDS[:2]}
    for m in sorted(set(meshes) | {20}):
        if not all(cache_path(work, m, key).exists() for key in
                   ["background", *(x["key"] for x in plan["layouts"])]):
            raise FileNotFoundError(f"run the full M{m} mac stage before collecting")
        direct = [mac_observation(work, DEVICE, *g[:2], m) for g in geometries.values()]
        f = np.stack([z[0] for z in direct])
        _endpoint_check(f, m, result["sources"])
        key = f"M{m}"
        fields[key] = f
        result["mac_diagnostics"][key] = [z[1] for z in direct]
        result["analyses"][key] = analyze(f, goal, first)
    result["core_mesh_check"] = {key: baseline_check(fields["M20"], fields[key], goal)
                                 for key in result["mac_diagnostics"] if key != "M20"}
    # The accepted free endpoint is the sole full Stokes anchor for all eight.
    fields["port6"] = fields["M20"][0] + (fields["Z6"]-fields["Z6"][0])
    result["analyses"]["port6"] = analyze(fields["port6"], goal, first)
    result["port_errors"] = [dict(W=np.linalg.norm(df[:-2], 2), C=np.linalg.norm(df[-2:], 2),
                                  L=abs(pred["L"]-obs["L"]))
                             for df, pred, obs in zip(fields["port6"]-fields["M20"],
                                                      result["analyses"]["port6"]["rows"],
                                                      result["analyses"]["M20"]["rows"])]
    for key, table in result["analyses"].items():
        print(key, "L", [round(r["L"], 7) for r in table["rows"]])
        for band, a in table["shapley"].items():
            print(band, "E2,J2,L2 x10^6", [round(float(a[k])*1.e6, 3) for k in ("E2", "J2", "L2")])
    np.savez_compressed(FIELDS, **fields)
    dump(OUTPUT, result)
    a, b = geometries[0], geometries[7]
    plot(result, (a[0] != b[0]) | np.any(a[1] != b[1], axis=-1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("--source", type=Path, help="optional read-only workspace for existing fields")
    ap.add_argument("--stage", choices=("plan", "port", "mac", "collect", "all"), default="all")
    ap.add_argument("--meshes", type=int, nargs="+", choices=(20, 25, 30), default=[20, 25, 30])
    ap.add_argument("--codes", type=int, nargs="+", choices=ALL, default=[0, 7, *MIXED])
    ap.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = ap.parse_args()
    if args.stage == "all" and (20 not in args.meshes or set(args.codes) != set(ALL)):
        ap.error("the full workflow needs M20 and all eight layouts; use --stage mac for subsets")
    if len(set(args.codes)) != len(args.codes):
        ap.error("duplicate layout code")
    work = args.work.resolve()
    source = args.source.resolve() if args.source else None
    if source is not None and (source == work or source in work.parents):
        raise ValueError("use a separate work directory outside the read-only reference")
    bind(work)
    ar, sources, bands, geometries = layouts()
    _copy_reference(work, source, sources, args.meshes)
    micro, _, _ = archived_workflow(work)
    plan_file = work/"swap_plan.json"
    if not plan_file.exists() or args.stage in ("plan", "all"):
        checks = clearances(micro, ar, geometries)
        refined = clearances(micro, ar, geometries, points=640)
        for c, fine in zip(checks, refined):
            c["refined_neighbors"] = fine["neighbors"]
            c["refined_mixed_minimum"] = fine["mixed_minimum"]
            c["refined_pass_8um"] = fine["pass_8um"]
        dump(plan_file, dict(sources=sources, bands=bands, layouts=checks))
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    if (plan["sources"] != sources or plan["bands"] != bands
            or any(plan["layouts"][k]["key"] != geometry_id(*v[:2]) for k, v in geometries.items())):
        raise ValueError("stale swap plan")
    if args.stage in ("port", "all"):
        ports(work, geometries, sources)
    if args.stage in ("mac", "all"):
        for m in args.meshes:
            run_mac(work, geometries, m, args.codes, args.workers)
    if args.stage in ("collect", "all"):
        collect(work, plan, geometries, args.meshes)


if __name__ == "__main__":
    main()
