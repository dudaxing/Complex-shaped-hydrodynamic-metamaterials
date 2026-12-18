"""Complex rotator counterfactuals on the frozen full V6 catalog."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "4"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

from reproduction.geometry import device_region_masks, unit_centroids_mm, get_device_boundaries
from .study_lattice_mfdco import (DATA, REV, archived_workflow, load_panel, lookup_key, identify,
                                    background)
from .check_mfdco_clearance import _neighbors, _minimum, DIRECTIONS, N_PTS

DEVICE = "comp_rot"
MODELS = {"D": "full_direct", "P": "deployed"}
X, Y = unit_centroids_mm()
CORE, SHELL, BG = device_region_masks(X, Y, DEVICE)
OUT = BG & (abs(X) < 1.84) & (abs(Y) < 1.84)


def radial():
    r1, r2, _, _ = get_device_boundaries(DEVICE)
    t = np.arctan2(Y, X)
    return np.log(np.hypot(X, Y)/r1(t))/np.log(r2(t)/r1(t))


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def parameters(x, tag):
    if tag not in ("D_Bp", "P_Bd"):
        return x[tag[0]]
    values = list(x[tag[0]])
    values[1] = x[tag[-1].upper()][1]
    return values


def make_layouts(work, scratch):
    micro, _, cap = archived_workflow(scratch)
    panel = work/"full"
    cases = json.loads((DATA/"lattice_mfdco_results.json").read_text(encoding="utf8"))["cases"]
    refs = {k: cases[DEVICE+"_"+v] for k, v in MODELS.items()}
    x = {k: c["passes"][c["selected"]-1]["x"] for k, c in refs.items()}
    rows, repairs = {}, {}
    for m, name in MODELS.items():
        db = load_panel(panel, name)
        lookup = {lookup_key(*item): i for i, item in enumerate(
            zip(*(db[key] for key in ("shape_id", "params", "Kxx", "Kxy", "Kyy"))))}
        for tag in ("D"+m, "P"+m, "D_Bp" if m == "D" else "P_Bd"):
            design = cap.design_tomas_clearance_safe(
                DEVICE, cap._make_codesign_kfunc(DEVICE, parameters(x, tag)), db, enforce_gmin_um=8.15)
            rows[tag] = identify(design, db, lookup)
            repairs[tag] = int(design["n_clearance_repaired_cells"])
            if tag == m+m:
                c = refs[m]
                if digest(rows[tag]) != c["passes"][c["selected"]-1]["layout_sha256"]:
                    raise ValueError(f"Frozen layout mismatch: {tag}")
    sid, p = db["shape_id"], db["params"]
    pairs = _neighbors(SHELL.shape)
    bg = np.zeros(9)
    bg[:2] = micro.BG_PILLAR_W

    @lru_cache(None)
    def polygon(i):
        shape, prm = (0, bg) if i == -1 else (int(sid[i]), p[i])
        poly = micro.shape_world_polygon(shape, prm, 0., 0., n_pts=N_PTS)
        if not np.all(np.abs(poly) < .5):
            raise ValueError("Contour outside cell")
        proj = poly @ DIRECTIONS
        return poly, proj.min(axis=0), proj.max(axis=0)

    def audit(idx):
        grid = np.full(SHELL.shape, -1, int)
        grid[SHELL] = idx
        info = _minimum(grid, pairs, polygon, micro)
        info["h_eff_min_um"] = float(db["h_eff_um"][idx].min())
        info["layout_sha256"] = digest(idx)
        if not info["pass_8um"] or info["h_eff_min_um"] < 8-1e-6:
            raise ValueError(info)
        return info

    safety = {tag: audit(idx) for tag, idx in rows.items()}
    rejected = []
    for cut in sorted(range(20, 81), key=lambda i: abs(i-50)):
        outer = radial()[SHELL] >= cut/100
        rows["outer_P"] = np.where(outer, rows["PP"], rows["DD"])
        rows["inner_P"] = np.where(outer, rows["DD"], rows["PP"])
        try:
            for tag in ("outer_P", "inner_P"):
                safety[tag] = audit(rows[tag])
        except ValueError as exc:
            rejected.append(dict(cut=cut/100, tag=tag, reason=exc.args[0]))
            continue
        break
    else:
        raise ValueError("No feasible radial exchange")
    print("cut", cut/100, "rejections", len(rejected), flush=True)
    print("320-point gaps", {tag: q["min_gap_um"] for tag, q in safety.items()}, flush=True)
    return rows, safety, x, repairs, refs, cut/100, rejected


def field_path(scratch, tag, m, idx):
    return scratch/f"{tag}_{digest(idx)[:16]}_M{m}.npz"


def solve_job(args):
    work, scratch, tag, m, idx = args
    start = time.perf_counter()
    path = field_path(scratch, tag, m, idx)
    if path.exists():
        return
    _, _, cap = archived_workflow(scratch)
    if tag == "bg":
        sol = background(cap, m)
    else:
        sid = np.zeros(SHELL.shape, int)
        p = np.zeros((*SHELL.shape, 9))
        p[..., :2] = cap.BG_PILLAR_W
        with np.load(work/"full"/"geometry.npz") as db:
            sid[SHELL], p[SHELL] = db["shape_id"][idx], db["params"][idx]
        sdf = cap.build_assembled_tomas_sdf(sid, p, M_cell=m)
        sol = cap.solve_stokes_mac_two_basis(*sdf)
    if not sol["rel_res"] < 1e-8:
        raise ArithmeticError((tag, m, sol["rel_res"]))
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **{k: sol[k] for k in
                        ("ux_x", "uy_x", "p_x", "ux_y", "uy_y", "p_y", "rel_res", "ndof")})
    temp.replace(path)
    print(tag, m, "residual", sol["rel_res"], "seconds", round(time.perf_counter()-start, 2), flush=True)


def fields(sol):
    """Rows are velocity components, columns are the two imposed pressure gradients."""
    return np.stack([sol["ux_x"], sol["ux_y"], sol["uy_x"], sol["uy_y"]], -1).reshape(50, 50, 2, 2)


def direct_darcy(cap, k):
    """Recover the full Darcy velocity field from the same Q1 system as V6."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    n, h, m, g, i, j, bc, free, p0 = cap._setup_darcy_two_basis(N=50)
    tensor = np.broadcast_to(np.eye(2), (n, n, 2, 2)).copy()
    tensor[SHELL] = k
    xx, xy, yy = tensor[..., 0, 0], tensor[..., 0, 1], tensor[..., 1, 1]
    val = sum(a.ravel()[:, None]*b.ravel()[None] for a, b in zip((xx, xy, yy), g))
    A = coo_matrix((val.ravel(), (i, j)), shape=(m*m, m*m)).tocsr()
    p = p0.copy()
    p[free] = splu(A[free, :][:, free].tocsc()).solve(-A[free, :][:, bc] @ p[bc])
    p = p.reshape(m, m, 2)
    dx, dy = np.diff(p, axis=0), np.diff(p, axis=1)
    grad = np.stack((dx[:, 1:] + dx[:, :-1], dy[1:] + dy[:-1]), -2) / (2*h)
    u = -cap.DOMAIN_SIZE_MM * (tensor @ grad)
    # Guard the explicit field reconstruction against drift from the archived evaluator.
    des = dict(Kxx_matched=xx, Kxy_matched=xy, Kyy_matched=yy, avg_spd=None,
               h_eff_min_um=None, shape_counts={}, n_clearance_repaired_cells=0)
    ev = cap.eval_darcy_full_tomas(des, DEVICE, cap._setup_darcy_two_basis(N=50))
    np.testing.assert_allclose(ev["C_matrix"], u[CORE].mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(ev["E_worst"], np.linalg.norm(
        (u[OUT]-np.eye(2)).reshape(-1, 2), 2)/np.sqrt(OUT.sum()), atol=1e-12)
    return u, {key: ev[key] for key in ("E_worst", "J_core_spectral", "C_matrix")}


def energy(u):
    return np.sum(u*u, axis=-1)


def factorial(q, a, b):
    """Full two-factor contrasts and symmetric path averages including interaction."""
    d, p = q["DD"], q["PP"]
    fa = .5*((q[a]-d)+(p-q[b]))
    fb = .5*((q[b]-d)+(p-q[a]))
    np.testing.assert_allclose(fa+fb, p-d, atol=1e-15)
    return {a: fa, b: fb, "interaction": p-q[a]-q[b]+d,
            a+"_first": q[a]-d, b+"_first": q[b]-d,
            a+"_last": p-q[b], b+"_last": p-q[a]}


def split(v, u, bg, darcy):
    """All velocity differences share the same incident direction and background."""
    def norm(a):
        return np.linalg.norm(a[OUT] @ v)
    e = {k: (a-bg) @ v/norm(bg) for k, a in u.items()}
    d = {k: (darcy[k]-np.eye(2)) @ v/np.sqrt(OUT.sum()) for k in u}
    r = {k: e[k]-d[k] for k in u}
    q = {k: energy(a) for k, a in e.items()}
    delta = q["PP"]-q["DD"]
    diff = e["PP"]-e["DD"]
    components = dict(macro=energy(d["PP"])-energy(d["DD"]),
                      remainder=energy(r["PP"])-energy(r["DD"]),
                      mixed=2*np.sum(d["PP"]*r["PP"]-d["DD"]*r["DD"], axis=-1))
    np.testing.assert_allclose(sum(components.values()), delta, atol=1e-15)
    def total(vals):
        return {k: float(a[OUT].sum()) for k, a in vals.items()}
    result = dict(q=total(q), delta=float(delta[OUT].sum()), darcy=total(
        {k: energy(a) for k, a in d.items()}), contribution=total(components),
        field_change=total(dict(squared=energy(diff), cross=2*np.sum(e["DD"]*diff, axis=-1))))
    if "PD" in q:
        result["factorial"] = total(factorial(q, "PD", "DP"))
        result["exchange"] = total(factorial(q, "outer_P", "inner_P"))
        result["B_exchange"] = total(factorial(q, "D_Bp", "P_Bd"))
    return result, q


def breakdown(q):
    """Absolute energy and signed differences, split by distance and polar angle."""
    from scipy.ndimage import distance_transform_edt
    shell_distance = distance_transform_edt(~SHELL)
    radial_bins = np.digitize(shell_distance, [1, 2, 4], right=True)
    theta = np.mod(np.degrees(np.arctan2(Y, X)), 360.)
    delta = q["PP"]-q["DD"]
    def bins(index, n):
        rows = []
        for j in range(n):
            mask = OUT & (index == j)
            rows.append(dict(cells=int(mask.sum()), DD=float(q["DD"][mask].sum()),
                             PP=float(q["PP"][mask].sum()), delta=float(delta[mask].sum()),
                             positive=float(np.maximum(delta[mask], 0.).sum()),
                             negative=float(np.minimum(delta[mask], 0.).sum())))
        np.testing.assert_allclose(sum(r["delta"] for r in rows), delta[OUT].sum())
        return rows
    return dict(distance=bins(radial_bins, 4), sector_45deg=bins(theta//45, 8))


def angular_bounds(solutions, bg):
    """Exact extrema over a continuous half turn; common denominator cancels in ratios."""
    from scipy.linalg import eigvalsh
    from scipy.ndimage import distance_transform_edt
    def gram(field, mask=OUT):
        a = field[mask].reshape(-1, 2)
        return a.T @ a
    q = {k: gram(a-bg) for k, a in solutions.items()}
    delta = q["PP"]-q["DD"]
    extremes = eigvalsh(delta, gram(bg))
    if extremes[0] <= 0.:
        raise ValueError("Changing sign precludes a global relative decomposition")
    touch = OUT & (distance_transform_edt(~SHELL) <= 1.)
    def share(diff):
        return eigvalsh(diff, delta).tolist()
    near = gram(solutions["PP"]-bg, touch)-gram(solutions["DD"]-bg, touch)
    result = dict(delta=extremes.tolist(), face_neighbors=share(near))
    if "PD" in solutions:
        for name, a, b in (("parameters", "PD", "DP"), ("outer", "outer_P", "inner_P"),
                           ("B", "D_Bp", "P_Bd")):
            result[name] = share((q[a]-q[b]+delta)/2)
    return result


def summarize_em(cap, scratch, work, rows, m, refs, darcy, archive):
    tags = list(rows) if m == 25 else ["DD", "PP"]
    bgfile = work/"bg25.npz" if m == 25 else field_path(scratch, "bg", m, np.empty(0, int))
    with np.load(bgfile) as f:
        bg = dict(f)
    if not bg["rel_res"] < 1e-8:
        raise ArithmeticError("bad reference solution")
    archive[f"M{m}_bg"] = fields(bg)
    solutions, records = {}, {}
    for tag in tags:
        with np.load(field_path(scratch, tag, m, rows[tag])) as f:
            sol = dict(f)
        archive[f"M{m}_{tag}"] = solutions[tag] = fields(sol)
        ev = cap.evaluate_continuous_omnidirectional(sol, bg, DEVICE)
        speed = np.linalg.norm(solutions[tag][CORE], axis=1)
        ev.update(L_comb=float(np.hypot(ev["E_worst"], ev["J_core_spectral"])),
                  core_vel_cv=float(np.mean(speed.std(axis=0)/speed.mean(axis=0))),
                  ndof=int(sol["ndof"]), rel_res=float(sol["rel_res"]))
        if not ev["rel_res"] < 1e-8:
            raise ArithmeticError("bad device solution")
        if m == 25 and tag in ("DD", "PP"):
            expected = refs[tag[0]]["M25"]
            for k in ("E_worst", "J_core_spectral", "L_comb", "core_vel_cv", "C_matrix"):
                np.testing.assert_allclose(ev[k], expected[k], atol=1e-7, rtol=1e-6, err_msg=k)
        records[tag] = ev
    directions = {}
    # Freeze both original M25 directions even for the M30 sensitivity check.
    for key, alpha in (("P", refs["P"]["M25"]["alpha_worst_deg"]),
                       ("D", refs["D"]["M25"]["alpha_worst_deg"]), ("x", 0.), ("y", 90.)):
        a = np.radians(alpha)
        result, q = split(np.array([np.cos(a), np.sin(a)]), solutions, fields(bg), darcy)
        result["alpha_deg"] = alpha
        result.update(breakdown(q))
        directions[key] = result
    delta_max = records["PP"]["E_worst"]**2-records["DD"]["E_worst"]**2
    return dict(cases=records, directions=directions, bg_residual=float(bg["rel_res"]),
                angular_bounds=angular_bounds(solutions, fields(bg)),
                delta_max_squared=delta_max, direction_shift=delta_max-directions["P"]["delta"])


def analyze(work, scratch, rows, safety, x, repairs, refs, cut, rejected, m30):
    from .lattice_coupling import matrices, distance
    from .study_lattice_mfdco import dump
    _, _, cap = archived_workflow(scratch)
    panel = work/"full"
    direct, pred = (np.load(panel/name) for name in ("direct.npy", "deployed.npy"))
    with np.load(panel/"geometry.npz") as f:
        sid, params, stencil = (f[key] for key in ("shape_id", "params", "stencil"))
    darcy, effective, archive = {}, {}, {}
    outer = radial()[SHELL] >= cut
    # Weight by actual shell-to-background faces. Corner contacts do not count.
    a, b = _neighbors(SHELL.shape)
    face = ((np.abs(a-b).sum(axis=1) == 1) &
            ((SHELL[tuple(a.T)] & BG[tuple(b.T)]) | (SHELL[tuple(b.T)] & BG[tuple(a.T)])))
    interface = np.where(SHELL[tuple(a[face].T)][:, None], a[face], b[face])
    on_shell = np.full(SHELL.shape, -1, dtype=int)
    on_shell[SHELL] = np.arange(SHELL.sum())
    edge = on_shell[tuple(interface.T)]
    if not np.all(edge >= 0):
        raise ValueError("Not a shell face")
    def jump(tensors):
        return float(np.linalg.norm(np.log(np.linalg.eigvalsh(tensors[edge])), axis=-1).mean())
    for tag, idx in rows.items():
        archive["idx_"+tag] = idx
        darcy[tag], effective[tag] = direct_darcy(cap, direct[idx])
        archive["darcy_"+tag] = darcy[tag]
        effective[tag]["face_jump"] = jump(direct[idx])
        if tag in repairs:
            par = parameters(x, tag)
            target = matrices(*cap._make_codesign_kfunc(DEVICE, par)(X, Y))[SHELL]
            dist = distance(direct[idx], target)
            effective[tag].update(mean_true_d=float(dist.mean()),
                                  target_face_jump=jump(target), P_outer=1.+par[0]+par[1],
                                  mean_pred_error=float(distance(direct[idx], pred[idx]).mean()),
                                  n_beta=int((stencil[idx] == 1).sum()), repairs=repairs[tag])
    differences = {}
    for a, b in (("DD","PP"), ("DD","DP"), ("PD","PP"), ("DD","PD"), ("DP","PP"),
                 ("DD","D_Bp"), ("P_Bd","PP")):
        i, j = rows[a], rows[b]
        changed = (sid[i] != sid[j]) | (params[i] != params[j]).any(axis=1)
        differences[a+"_"+b] = dict(changed=int(changed.sum()), outer=int(changed[outer].sum()),
                                      inner=int(changed[~outer].sum()),
                                      mean_tensor_change=float(distance(direct[i], direct[j]).mean()))
    result = dict(revision=REV, target=DEVICE, selected_x=x, cut=cut, rejected_seams=rejected,
                  shell_count=int(SHELL.sum()), outer_count=int(outer.sum()), external_count=int(OUT.sum()),
                  face_count=len(edge), interface_cells=len(np.unique(edge)),
                  safety=safety, darcy=effective, differences=differences)
    for m in ([25, 30] if m30 else [25]):
        result[f"M{m}"] = summarize_em(cap, scratch, work, rows, m, refs, darcy, archive)
    np.savez_compressed(DATA/"rotator_diagnosis_fields.npz", **archive)
    dump(DATA/"rotator_diagnosis_results.json", result)
    print(json.dumps(result["M25"]["directions"]["P"], indent=2), flush=True)


def plot():
    """Regenerate the figure from the committed fields and summary only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
    from matplotlib.ticker import PercentFormatter

    raw = json.loads((DATA/"rotator_diagnosis_results.json").read_text(encoding="utf8"))
    cases = raw["M25"]["cases"]
    angle = raw["M25"]["directions"]["P"]["alpha_deg"]
    t = np.radians(angle)
    v = np.array([np.cos(t), np.sin(t)])
    with np.load(DATA/"rotator_diagnosis_fields.npz") as files:
        bg = files["M25_bg"]
        norm = energy(bg[OUT] @ v).sum()
        difference = (energy((files["M25_PP"]-bg) @ v)-energy((files["M25_DD"]-bg) @ v))/norm
    delta = raw["M25"]["directions"]["P"]["delta"]
    np.testing.assert_allclose(difference[OUT].sum(), delta)

    navy, teal, rust, plum = "#193752", "#00796D", "#BD5037", "#7957A3"
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.1), layout="constrained")
    fig.get_layout_engine().set(w_pad=.15, h_pad=.12, wspace=.06, hspace=.09)
    (a, b), (c, d) = axes
    order = ["DD", "DP", "PD", "PP", "outer_P", "inner_P", "D_Bp", "P_Bd"]
    y = np.arange(len(order))
    for k, label, color, pad in (("E_worst", "Exterior E", navy, -.17),
                                 ("J_core_spectral", "Core J", teal, .17)):
        bar = a.barh(y+pad, [cases[name][k] for name in order], height=.30, label=label, color=color)
        a.bar_label(bar, fmt="%.4f", padding=3, fontsize=8.5)
    a.set(yticks=y, yticklabels=["DD", "DP", "PD", "PP", "P outside", "P inside",
                                 "D with P's B", "P with D's B"],
          ylim=(7.7, -.65), xlim=(0, 1.22*max(max(x["E_worst"], x["J_core_spectral"])
                                           for x in cases.values())))
    a.set_title("a   Eight physical layouts at M25", loc="left")
    a.legend(frameon=False, ncols=2, loc="upper left", bbox_to_anchor=(0,-.07))

    for name, color, style in (("DD", navy, "-"), ("DP", teal, "--"),
                               ("PD", plum, "--"), ("PP", rust, "-")):
        row = cases[name]
        b.plot(row["angles_deg"][:37], row["E_out_curve"][:37], style, color=color,
               lw=2., label=name)
    b.axvline(angle, color="#6B7785", ls=":", lw=1.5, ymax=.89, label=f"{angle:.1f}°")
    b.set(xlim=(0, 180), xticks=np.arange(0,181,30), xlabel="Incident direction (degrees)",
          ylabel="Exterior velocity error")
    b.yaxis.set_major_formatter(PercentFormatter(1, 1))
    b.set_title("b   Same angle, different layouts", loc="left")
    b.legend(frameon=False, ncols=5, loc="upper center", fontsize=9, columnspacing=1.1)
    b.margins(y=.24)

    cmap = LinearSegmentedColormap.from_list("signed", ["#155990", "#F7F8F7", "#BD4128"])
    scaled = 1.e6*difference
    vmax = np.max(abs(scaled[OUT]))
    heat = c.imshow(np.where(OUT, scaled, np.nan).T, origin="lower", extent=(-2, 2, -2, 2),
                    interpolation="none", norm=SymLogNorm(.05, vmin=-vmax, vmax=vmax), cmap=cmap)
    c.contour(X.T, Y.T, (CORE|SHELL).T, levels=[.5], colors=[navy], linewidths=.65)
    c.set_facecolor("#DFE6EC")
    c.annotate("", xy=.4*v, xytext=-.4*v, arrowprops=dict(arrowstyle="-|>", color=navy, lw=1.8))
    c.text(.18, 0., f"{angle:.1f}°", color=navy, fontsize=9)
    c.set(xlabel="x (mm)", ylabel="y (mm)", xlim=(-1.84,1.84), ylim=(-1.84,1.84))
    c.set_title("c   Local energy change, PP − DD", loc="left")
    fig.colorbar(heat, ax=c, shrink=.86, pad=.015, panchor=(.5, .5),
                 ticks=[-10., -1., -.1, 0., .1, 1., 10.], format="%g",
                 label="Cell contribution  (×10⁻⁶, symmetric log)")

    rows = raw["M25"]["directions"]["P"]["distance"]
    y = np.arange(4)
    for k, color, offset, label in (("DD", navy, -.18, "DD"), ("PP", rust, .18, "PP")):
        bar = d.barh(y+offset, [1.e4*row[k] for row in rows], height=.32, color=color, label=label)
        d.bar_label(bar, fmt="%.2f", fontsize=9, padding=4)
    d.set(ylim=(3.62,-.60), yticks=y, yticklabels=["≤ 1", "1 to 2", "2 to 4", "> 4"],
          ylabel="Distance to closest shell cell (pitches)", xlabel="Exterior energy  (×10⁻⁴)")
    d.set_xlim(0, d.get_xlim()[1]*1.13)
    d.set_title(f"d   Exterior energy by distance at {angle:.1f}°", loc="left")
    d.legend(frameon=False, loc="lower right")
    for ax in (a, b, d):
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax is b else "x", color="#E3EBF0")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(DATA.parent/"figures"/"rotator_diagnosis.png", dpi=180)
    plt.close(fig)


def run(work, m30, workers):
    scratch = work/"rotator_diagnosis"
    scratch.mkdir(parents=True, exist_ok=True)
    if not (work/"full"/"geometry.npz").exists():
        # Allow replay without the temporary MF-DCO optimizer checkpoints.
        from .study_lattice_mfdco import prepare_background, prepare_deployment
        prepare_background(scratch)
        if not (scratch/"full"/"beta.json").exists():
            prepare_deployment(scratch)
        work = scratch
    from .study_lattice_mfdco import dump
    inputs = {str(f.relative_to(work)): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in [work/"bg25.npz", *(work/"full"/name for name in
                        ("geometry.npz", "direct.npy", "deployed.npy"))]}
    inputs["revision"] = REV
    for name in ("study_v2.py", "../reproduction/geometry.py", "../reproduction/em_solver.py"):
        inputs[name] = hashlib.sha256((DATA.parent/name).read_bytes()).hexdigest()
    stamp = scratch/"input_digests.json"
    if stamp.exists() and json.loads(stamp.read_text()) != inputs:
        raise ValueError("Inputs changed. Use a fresh workspace.")
    dump(stamp, inputs)
    rows, safety, x, repairs, refs, cut, rejected = make_layouts(work, scratch)
    jobs = [(work, scratch, k, 25, rows[k]) for k in rows]
    if m30:
        jobs.extend((work, scratch, k, 30, rows.get(k, np.empty(0, int))) for k in ("bg", "DD", "PP"))
    jobs = [job for job in jobs if not field_path(*job[1:]).exists()]
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(solve_job, jobs))
    analyze(work, scratch, rows, safety, x, repairs, refs, cut, rejected, m30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", nargs="?", type=Path)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--m30", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if not args.plot_only:
        if args.workspace is None:
            parser.error("provide a workspace or use --plot-only")
        run(args.workspace.resolve(), args.m30, args.workers)
    plot()
