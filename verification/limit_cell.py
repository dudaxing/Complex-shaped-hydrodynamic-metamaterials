"""Periodic MAC wall sampling, exact channel benchmark and fitted FEM controls.

Only single cells are solved. All geometry inputs are in units of one pitch.
"""
import os
if __name__ == "__main__":
    os.environ.update(MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_DYNAMIC="FALSE")

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import triu
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from reproduction.em_solver import _cutcell_alpha, rect_sdf
from . import lattice_fem
from .neighbor_schur import mac
from .study_lattice_mfdco import DATA, REV, archived_workflow, dump


WALL = 1.e-12
ALPHA = .05
WIDTH = .56
LOCKED_BACKGROUND = .008620743707167627
OUTPUT = DATA/"limit_cell.json"
FIGURE = DATA.parent/"figures/limit_cell.png"
LEVELS = (16, 19, 20, 21, 24, 25, 26, 29, 30, 31, 32, 36, 39, 40, 41,
          44, 48, 49, 50, 51, 56, 59, 60, 61, 64, 70, 75, 79, 80, 81,
          90, 96, 99, 100, 101, 110, 119, 120, 121, 128, 140, 150, 159,
          160, 161, 179, 180, 181, 199, 200, 201, 239, 240, 241, 320)
NAMES = ("square", "gielis", "diamond")
CHANNEL_LEVELS = (16, 20, 25, 30, 40, 50, 57, 66, 80, 100, 107, 116, 150, 200)
FEM_LEVELS = (1, 2, 3, 4, 5)


def snap(phi):
    """Apply the same absolute tolerance to p, u and v before all mask tests."""
    phi = np.asarray(phi, dtype=float)
    if not np.isfinite(phi).all():
        raise ValueError("invalid distance")
    return np.where(abs(phi) <= WALL, 0., phi)


def geometry(name):
    if name in ("square", "channel"):
        return 0, np.array([WIDTH, WIDTH]+[0.]*7)
    key, i, j = {"gielis": ("MB", 26, 41), "diamond": ("FB", 18, 38)}[name]
    with np.load(DATA/"grid_geometry.npz", allow_pickle=False) as z:
        kind = int(z[key+"_sid"][i, j])
        if kind != 5:
            raise ValueError("the frozen pillar changed")
        return kind, z[key+"_p"][i, j]


def cell_distances(micro, name, m, vertices=80):
    """Evaluate the same wall on every periodic cell, independent of tile origin."""
    kind, param = geometry(name)
    c = (np.arange(m)+.5)/m-.5
    f = np.arange(m)/m-.5
    coords = [np.meshgrid(x, y, indexing="ij") for x, y in ((c, c), (f, c), (c, f))]
    if name == "channel":
        return [snap(abs(y)-WIDTH/2) for x, y in coords]
    if kind == 0:
        return [snap(rect_sdf(x, y, 0., 0., WIDTH, WIDTH, 0.)) for x, y in coords]
    poly = micro.shape_world_polygon(kind, param, 0., 0., n_pts=vertices)
    if np.max(abs(poly)) >= .5:
        raise ValueError("polygon crosses a periodic seam")
    # The wall interpolation only sees a positive-fluid distance when an
    # adjacent node is blocked by a wall or by a solid pressure neighbour.
    # Its true distance is then <= 1.5 h. Clipping positive distances at
    # 2 h leaves the stencil unchanged. Use box bounds before exact segments.
    x, y = (np.concatenate([z[j].ravel() for z in coords]) for j in (0, 1))
    d = np.full_like(x, 2./m)
    lo, hi = poly.min(axis=0)-2./m, poly.max(axis=0)+2./m
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            use = np.flatnonzero((x >= lo[0]+i) & (x <= hi[0]+i) &
                                 (y >= lo[1]+j) & (y <= hi[1]+j))
            for k in range(0, len(use), 4096):
                q = use[k:k+4096]
                dist = micro.polygon_sdf_local(x[q]-i, y[q]-j, poly)
                d[q] = np.minimum(d[q], dist)
    return snap(d).reshape(3, m, m)


def linear(a, f):
    """A single gauge-fixed symmetric factorization for both force directions."""
    if len(f) < 10000:
        x = splu(a.tocsc(), diag_pivot_thresh=.01).solve(f)
    else:
        import pypardiso
        lu = pypardiso.PyPardisoSolver(mtype=-2)
        try:
            upper = triu(a, format="csr")
            # Supply explicit pressure zeros in the upper storage. No penalty.
            upper.setdiag(a.diagonal())
            upper.sort_indices()
            x = lu.solve(upper, np.asfortranarray(f))
            for _ in range(2):
                r = f-a@x
                if np.linalg.norm(r) < 1.e-8*np.linalg.norm(f):
                    break
                x += lu.solve(upper, np.asfortranarray(r))
        finally:
            lu.free_memory(everything=True)
    res = np.linalg.norm(a@x-f)/np.linalg.norm(f)
    if not res < 1.e-8:
        raise ArithmeticError(f"failed residual {res}")
    return x, float(res)


def measurements(k):
    if not np.linalg.norm(k-k.T) < 1.e-8*np.linalg.norm(k):
        raise ArithmeticError("lost reciprocity")
    return dict(K=(.5*(k+k.T)).tolist(), mean=float(np.trace(k)/2),
                reciprocity=float(np.linalg.norm(k-k.T)/np.linalg.norm(k)))


def periodic(micro, name, m, vertices=80):
    sdf = cell_distances(micro, name, m, vertices)
    system = mac(sdf, 1./m, periodic=True)
    f, a = system.F, system.A
    pin = system.pressure.max()
    div = a[np.min(system.pressure[system.pressure >= 0]):, :]
    if pin != len(f)-1 or connected_components(div@div.T, directed=False, return_labels=False) != 1:
        raise ValueError("single connected pressure component required")
    x, res = linear(a[:-1, :-1], f[:-1])
    x = np.vstack([x, np.zeros((1, 2))])
    full_res = np.linalg.norm(a@x-f)/np.linalg.norm(f)
    if not full_res < 1.e-8:
        raise ArithmeticError("inconsistent omitted mass row")
    k = f.T@x
    energy = np.linalg.norm(x.T@(a@x)-k)/np.linalg.norm(k)
    links = blocked = clamped = dropped = 0
    for face, phi in zip(system.faces, sdf[1:]):
        active = face >= 0
        dropped += int(((~active) & (phi > 0)).sum())
        for axis in (0, 1):
            for step in (-1, 1):
                cut = active & ~np.roll(active, step, axis=axis)
                adj = np.roll(phi, step, axis=axis)[cut]
                links += len(adj)
                blocked += int((adj >= 0).sum())
                clamped += int((_cutcell_alpha(phi[cut], adj, 0.) < ALPHA).sum())
    return dict(**measurements(k), m=m, h=1./m, ndof=len(f)-1, residual=float(full_res),
                reduced_residual=res, energy_defect=float(energy), ties=int((np.asarray(sdf) == 0).sum()),
                solid_p=float((sdf[0] <= 0).mean()), dropped=dropped, links=links,
                blocked=blocked, clamped=clamped)


def channel(m):
    """Closed-form discrete tangential flow in the unobstructed channel."""
    height = 1.-WIDTH
    q = snap(abs((np.arange(m)+.5)/m-.5)-WIDTH/2)
    n = int((q > 0).sum())
    a = min(1., (height*m-n+1.)/2)
    if not 0. < a <= 1. or n < 2:
        raise ValueError("channel is unresolved")
    alpha = max(a, ALPHA)
    b = 2*a-1.
    reference = height**3/12
    k = (n*(n-1)*(n-2)+6*alpha*n*n)/(12*m**3)
    e0 = ((2.-3.*b*b)*n-b**3)/(12*m**3)
    e1 = (alpha-a)*n*n/(2*m**3)
    np.testing.assert_allclose(k-reference, e0+e1, atol=1.e-16)
    return dict(m=m, n=n, a=a, alpha=alpha, exact=reference, Kxx=k, unclipped_error=e0,
                floor_error=e1, relative=k/reference-1.)


def fitted(micro, name, level, grading=None):
    """Independent Taylor-Hood mesh with the same polygon on every refinement."""
    kind, p = geometry(name)
    sides, layers = 20*level, 5*level
    _, vel, pres, (_, quad, tri) = lattice_fem.mesh(4, .2, 0., 0., sides, layers,
                                                   with_topology=True)
    corners = np.array([[1., -1.], [1., 1.], [-1., 1.], [-1., -1.]])*.5

    def split(poly, t):
        z = np.roll(poly, -1, axis=0)
        return (poly[:, None, :]+t[None, :, None]*(z-poly)[:, None, :]).reshape(-1, 2)

    t = np.arange(sides)/sides
    if name == "square":
        if grading is None:
            t = .5-.5*np.cos(np.pi*t)
        else:
            t = np.where(t <= .5, .5*(2*t)**grading, 1.-.5*(2.-2*t)**grading)
    outer = split(corners, t)
    if name == "square":
        inner = WIDTH*outer
    else:
        poly = micro.shape_world_polygon(kind, p, 0., 0., n_pts=80)
        angle = np.arctan2(poly[:, 1], poly[:, 0])
        first = np.argmax(np.cos(angle+np.pi/4))
        inner = split(np.roll(poly, -first, axis=0), np.arange(level)/level)
    radial = np.linspace(0., 1., layers+1)**(grading or 1.5)
    rings = (inner+radial[:, None, None]*(outer-inner)).reshape(-1, 2)
    xyz = np.vstack([rings, rings[quad].mean(axis=1)])[tri]
    a, f = lattice_fem.system(xyz, vel, pres)
    x, res = linear(a, f)
    area = float(.5*np.linalg.det(xyz[:, 1:]-xyz[:, :1]).sum())
    ix, iy = inner.T
    np.testing.assert_allclose(area, 1.-.5*(ix@np.roll(iy, -1)-iy@np.roll(ix, -1)), atol=1.e-12)
    return dict(**measurements(f.T@x), level=level, sides=sides, layers=layers, area=area,
                ndof=len(f), residual=res)


def graded_square():
    result = {}
    for q in (2.5, 2.):
        rows = result[str(q)] = []
        for j in FEM_LEVELS:
            z = fitted(None, "square", j, grading=q)
            rows.append(z)
            print("graded square", q, j, z["mean"], z["residual"], flush=True)
    return result


def raw_study(micro):
    data = dict(revision=REV, wall_tolerance=WALL, alpha_min=ALPHA, channel=[], cells={})
    for m in CHANNEL_LEVELS:
        z = periodic(micro, "channel", m)
        c = channel(m)
        np.testing.assert_allclose(z["K"], [[c["Kxx"], 0.], [0., 0.]], atol=1.e-10, rtol=1.e-8)
        data["channel"].append(dict(**c, mac=z))
    print("Channel verified", flush=True)
    for name in NAMES:
        sid, p = geometry(name)
        case = data["cells"][name] = dict(sid=sid, params=p.tolist(), fem=[], mac=[])
        for j in FEM_LEVELS:
            q = fitted(micro, name, j)
            case["fem"].append(q)
            print(name, "FE", j, q["ndof"], q["mean"], flush=True)
        grid = sorted(set(LEVELS) | ({125, 175, 225, 250, 275, 300, 325} if name == "square" else set()))
        for m in grid:
            z = periodic(micro, name, m)
            case["mac"].append(z)
            if m in (20, 25, 30, 40, 80, 120, 160, 200, 240, 320, grid[-1]):
                print(name, "MAC", m, z["ndof"], z["mean"], flush=True)
    return data


def compatibility(micro, cap):
    """Compare raw samples with a V6 3x3 patch and the archived periodic solver."""
    rows = []
    for name in NAMES:
        kind, param = geometry(name)
        m = 25
        sid = np.full((3, 3), kind)
        params = np.broadcast_to(param, (3, 3, 9))
        _, *samples = cap.build_assembled_tomas_sdf(sid, params, M_cell=m, L_dom=.24)
        physical = snap(np.stack([s[m:2*m, m:2*m] for s in samples])/.08)
        local = cell_distances(micro, name, m)
        err = np.max(abs(np.minimum(physical, 2./m)-np.minimum(local, 2./m)))
        np.testing.assert_array_equal(physical > 0, np.asarray(local) > 0)
        if err > 1.e-12:
            raise ArithmeticError("V6 sampling differs")
        rows.append(dict(name=name, m=m, normalized_distance_error=err))
    return rows


def diagnose(case, ref):
    """All indicators use only MAC samples. Errors against FE are kept separate."""
    by_m = {t["m"]: np.asarray(t["K"]) for t in case["mac"]}
    norm = np.linalg.norm
    rf = norm(ref)
    errors = {m: norm(v-ref)/rf for m, v in by_m.items()}
    rows = []
    for m, x in by_m.items():
        n = m*2
        if n not in by_m:
            continue
        y = by_m[n]
        diff = y-x
        row = dict(coarse=m, fine=n, fine_error=errors[n], coarse_error=errors[m],
                   h_error=norm(y+diff-ref)/rf, h2_error=norm(y+diff/3-ref)/rf,
                   step=norm(diff)/norm(y))
        if 2*n in by_m:
            next_diff = by_m[2*n]-y
            row.update(apparent_order=np.log2(norm(diff)/norm(next_diff)),
                       alignment=np.vdot(diff, next_diff)/norm(diff)/norm(next_diff))
        if all(j+b in by_m for j in (m, n) for b in (-1, 1)):
            def window(j):
                group = np.array([by_m[k] for k in (j-1, j, j+1)])
                spread = max(norm(t-by_m[j]) for t in group)
                h = np.mean(1./np.array([j-1, j, j+1]))
                return group.mean(0), spread, h

            coarse, sx, hc = window(m)
            fine, sy, hf = window(n)
            combined = (hc*fine-hf*coarse)/(hc-hf)
            row.update(local_spread=sy/norm(y), indicator=max(sx/2, sy, norm(diff))/norm(y),
                       average_error=norm(fine-ref)/rf, average_h_error=norm(combined-ref)/rf)
        rows.append(row)
    return dict(reference=ref.tolist(), pairs=rows, relative_error={str(k): v for k, v in errors.items()})


def summarize(raw, graded, micro, cap):
    raw["samples_check"] = compatibility(micro, cap)
    grid = json.loads((DATA/"grid_geometry.json").read_text(encoding="utf-8"))
    for name in NAMES:
        case = raw["cells"][name]
        if case["mac"][-1]["m"] < 320 or len(case["fem"]) != len(FEM_LEVELS):
            raise ValueError("incomplete resolution study")
        if name == "square":
            for q in case["mac"]:
                if q["m"] in (20, 25, 30):
                    old = grid["background"][f"M{q['m']}"]["periodic"]["nominal"]["kxx"]
                    np.testing.assert_allclose(q["mean"], old, atol=1.e-12)
            case["graded"] = graded
            np.testing.assert_allclose(case["fem"][-1]["mean"], LOCKED_BACKGROUND,
                                       atol=1.e-12, rtol=1.e-8)
            case["locked_background"] = LOCKED_BACKGROUND
            use = graded["2.5"]
        else:
            use = case["fem"]
        ref = np.asarray(use[-1]["K"])
        case["reference_step"] = np.linalg.norm(np.asarray(use[-2]["K"])-ref)/np.linalg.norm(ref)
        case.update(diagnose(case, ref))
        if name != "square":
            case["contour_check"] = []
            for m in (40, 80, 160):
                base = np.array(next(x for x in case["mac"] if x["m"] == m)["K"])
                z = periodic(micro, name, m, vertices=96)
                case["contour_check"].append(dict(m=m, K96=z["K"],
                                                   ratio=np.linalg.norm(z["K"]-base)/np.linalg.norm(base)))
    return raw


def plot(report):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11, 7.3), layout="constrained")
    FigureCanvasAgg(fig)
    axs = fig.subplots(2, 2)
    ink, red, teal = "#20435b", "#c54640", "#00857c"
    for ax, title in zip(axs.ravel(), ("a    Parallel plates", "b    Square, width 0.56",
                                       "c    Fixed polygons", "d    Two-grid error indicator")):
        ax.set_title(title, loc="left", color=ink, fontweight="bold")
        ax.grid(color="#dee6ea", lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors=ink, which="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Cells per pitch")

    ax = axs[0, 0]
    cuts = [channel(m) for m in range(12, 601)]
    for clamp, color, text in ((False, ink, "Interpolated wall"), (True, red, "Floor active")):
        rows = [z for z in cuts if (z["a"] < ALPHA) == clamp]
        ax.scatter([q["m"] for q in rows], [abs(q["relative"]) for q in rows],
                   color=color, label=text, s=12 if clamp else 5, alpha=1 if clamp else .6)
    ax.set(xscale="log", yscale="log", ylabel="Relative error vs exact flow")
    ax.legend(loc="lower left", frameon=False, fontsize=9)

    ax = axs[0, 1]
    square = report["cells"]["square"]
    ax.axhline(1.e3*square["reference"][0][0], color=teal, lw=1.5, label="Fitted FEM")
    for tie, col, label in ((False, ink, "Other grids"), (True, red, "Pressure ties")):
        rows = [q for q in square["mac"] if (q["m"] % 50 == 25) == tie]
        ax.scatter([q["m"] for q in rows], [q["mean"]*1.e3 for q in rows],
                   color=col, s=22, label=label)
    ax.set(xscale="log", ylabel=r"$10^3 K_{xx}$")
    ax.legend(fontsize=9, frameon=False, loc="upper right")

    ax = axs[1, 0]
    for label, color in (("gielis", teal), ("diamond", red)):
        row = report["cells"][label]
        ms = [x["m"] for x in row["mac"]]
        ax.scatter(ms, [row["relative_error"][str(n)] for n in ms], s=17,
                   color=color, label=label.capitalize())
        ax.axhline(row["reference_step"], color=color, ls=":", lw=1)
    ax.set(xscale="log", yscale="log", ylabel="Tensor error vs fitted FEM")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    ticks = [20, 30, 50, 80, 120, 200, 320]
    for axis in (axs[0, 1], axs[1, 0]):
        axis.set_xticks(ticks, [str(k) for k in ticks])

    ax = axs[1, 1]
    for color, text, field in ((ink, "Doubling only", "step"), (red, "With adjacent grids", "indicator")):
        q = [p for case in report["cells"].values() for p in case["pairs"] if "indicator" in p]
        ring = field == "indicator"
        ax.scatter([r[field] for r in q], [r["fine_error"] for r in q], edgecolors=color,
                   facecolors="none" if ring else color, s=52 if ring else 16, label=text)
    ax.set(xscale="log", yscale="log", xlabel="Indicator from MAC solutions",
           ylabel="Fine-grid error vs fitted FEM")
    ax.axline((.001, .001), (.01, .01), color=teal, lw=1., ls="--")
    ax.legend(fontsize=9, frameon=False, loc="lower right")
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, dpi=180)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--post", action="store_true", help="use existing MAC and FEM tables")
    arg = ap.parse_args()
    with TemporaryDirectory() as tmp:
        micro, _, cap = archived_workflow(Path(tmp))
        square_path = DATA/"limit_cell_graded.json"
        if arg.post:
            raw = json.loads(OUTPUT.read_text(encoding="utf8"))
            graded = json.loads(square_path.read_text(encoding="utf8"))
        else:
            raw = raw_study(micro)
            graded = graded_square()
            dump(square_path, graded)
        report = summarize(raw, graded, micro, cap)
        dump(OUTPUT, report)
        plot(report)


if __name__ == "__main__":
    main()
