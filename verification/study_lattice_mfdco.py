"""Causal angular-model comparison inside the pinned TOMAS MF-DCO loop.

Run from the repository root. No checkout, training or V6 source edits required.
Working files (cached reference fields, panels, per-case checkpoints) are separate
from the committed layout archive and summary. See LATTICE_MFDCO_ZH.md.
"""
import argparse
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types
import zipfile

import numpy as np

import verification
from .lattice_coupling import angular_interpolant, coordinates, distance, matrices, permeability, predict
from .study_lattice_coupling import DATA, REV, TAGS, cohort


DEVICES = ("circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot")
MODELS = ("rigid", "two", "three", "five", "direct", "hybrid", "zero_beta")
FULL_MODELS = ("full_direct", "deployed")
V6FILES = ("study_v6_tomas_micro", "study_v6_tomas_macro", "study_ellipse_reachability",
           "study_capstone_paper_vs_current")
V6_FROZEN = Path(__file__).resolve().parent / "_v6_frozen"
V6_SHA256 = {
    "study_v6_tomas_micro": "374fa122a34779fd7904442fbb9c10ce276efea44b59532a2ec2c4f2c69ffd07",
    "study_v6_tomas_macro": "291820eba945c6d87c4bcd686657f637d27d58aa1cfa113561161799e8207693",
    "study_ellipse_reachability": "e567861ed81f5e0ec93e03bf75695e3b0a76af394e5d7dde79b26946242e48ee",
    "study_capstone_paper_vs_current": "4d05178d49fbb570d74f488978f2570ce417d33b851e7391bdecbbd8378bba4e",
}
PANEL = np.arange(0., 46., 5.)
DEGREES = np.arange(-85, 91, 5)
SHA_FIELDS = ("shape_id", "params", "h_eff_um", "g_per_um", "max_box", "bbox4")
TENSOR_KEYS = ("Kxx", "Kxy", "Kyy")


def dump(p, blob):
    tmp = p.with_suffix(".pending")
    tmp.write_text(json.dumps(blob, allow_nan=False, indent=2)+"\n", encoding="utf8")
    tmp.replace(p)


def read_v6_sources():
    """Return {module_name: bytes} from vendored _v6_frozen (SHA-256 verified) or Git REV."""
    local = {name: V6_FROZEN / f"{name}.py" for name in V6FILES}
    if all(p.is_file() for p in local.values()):
        sources = {}
        for name, p in local.items():
            code = p.read_bytes()
            if hashlib.sha256(code).hexdigest() != V6_SHA256[name]:
                raise RuntimeError(f"Checksum mismatch in frozen V6 module: {p}")
            sources[name] = code
        return sources
    names = [f"verification/{name}.py" for name in V6FILES]
    try:
        raw = subprocess.check_output(["git", "archive", "--format=zip", REV, *names], cwd=DATA.parents[1])
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            f"Frozen V6 modules not found in {V6_FROZEN} and Git object {REV[:7]} is unavailable. "
            "Run 'git fetch origin v6-tomas-supershapes' or restore verification/_v6_frozen/."
        ) from exc
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return {name: z.read(f"verification/{name}.py") for name in V6FILES}


def _git_v6_output(args, cwd):
    try:
        return subprocess.check_output(args, cwd=cwd)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            f"V6 catalog Git object {REV[:7]} is not available locally. "
            "Run 'git fetch origin v6-tomas-supershapes' before rebuilding the raw 100,741-row V6 catalog."
        ) from exc


class _MissingPyPardiso(types.ModuleType):
    """Placeholder allowing geometry-only imports from frozen V6 modules without Intel MKL."""

    def __getattr__(self, attr):
        raise ModuleNotFoundError(
            f"pypardiso (Intel MKL) is required for '{attr}' in large-scale Stokes solves. "
            "Install optional dependency 'pypardiso' (see pyproject.toml / README.md)."
        )


@lru_cache(maxsize=1)
def archived_workflow(work):
    """Load exactly the four V6 modules, verified against their pinned SHA-256 digests."""
    base = work / REV
    base.mkdir(exist_ok=True, parents=True)
    for name, code in read_v6_sources().items():
        p = base / f"{name}.py"
        if not p.is_file() or p.read_bytes() != code:
            p.write_bytes(code)
    if str(base) not in verification.__path__:
        verification.__path__.append(str(base))
    injected_stub = False
    if "pypardiso" not in sys.modules and importlib.util.find_spec("pypardiso") is None:
        sys.modules["pypardiso"] = _MissingPyPardiso("pypardiso")
        injected_stub = True
    try:
        modules = [importlib.import_module(f"verification.{name}") for name in V6FILES]
    finally:
        if injected_stub and isinstance(sys.modules.get("pypardiso"), _MissingPyPardiso):
            sys.modules.pop("pypardiso", None)
    for mod in modules:
        if Path(mod.__file__).parent.resolve() != base.resolve():
            raise RuntimeError("run from main, without local V6 module overrides")
    return modules[0], modules[1], modules[-1]


def background(cap, m):
    params = np.zeros((50, 50, 9))
    params[:, :, :2] = cap.BG_PILLAR_W
    sdf = cap.build_assembled_tomas_sdf(np.zeros((50, 50), dtype=int), params, M_cell=m)
    result = cap.solve_stokes_mac_two_basis(*sdf)
    return {k: v for k, v in result.items() if k in
            ("ux_x", "uy_x", "p_x", "ux_y", "uy_y", "p_y", "rel_res", "ndof")}


def prepare_background(work):
    for m in (20, 25):
        file = work / f"bg{m}.npz"
        if not file.exists():
            _, _, cap = archived_workflow(work)
            start = time.perf_counter()
            bg = background(cap, m)
            np.savez_compressed(file, **bg)
            print("background", m, round(time.perf_counter()-start, 1), bg["rel_res"], flush=True)


def predict_panel(model, k, beta_correction=None):
    """Return (G,10,2,2) tensors. Read only the prescribed angular anchors."""
    t = np.radians(PANEL)
    if model == "direct":
        return k.copy()
    if model == "rigid":
        return permeability(coordinates(k[:, :1]), t)
    if model == "two":
        # Middle placeholder does not carry a measured interior angle.
        return predict(k[:, [0, 0, 9]], t, middle=t[4])["two"]
    if model == "five":
        i = [0, 2, 4, 7, 9]
        return angular_interpolant(k[:, i], t[i], t)
    if model == "three":
        return predict(k[:, [0, 4, 9]], t, middle=t[4])["three"]
    if model not in ("hybrid", "zero_beta") or beta_correction is None:
        raise ValueError(model)
    near = np.isfinite(beta_correction)
    out = np.empty_like(k)
    out[~near] = predict_panel("three", k[~near])
    # q(theta)-q(0) = beta*s*(exp(-4i*theta)-1) + O(s^3)
    # m(theta)-m(0) = O(s^2). Use only the measured zero-angle tensor.
    base = coordinates(k[near, :1])
    phase = np.column_stack((np.zeros_like(t), np.cos(4*t)-1, -np.sin(4*t)))
    amplitude = beta_correction[near, None, None] if model == "hybrid" else 0.
    out[near] = permeability(base+amplitude*phase, t)
    return out


def expand(k):
    """D4 images of 10 canonical angles, in the actual signed pillar orientations."""
    a = np.abs(DEGREES)
    i = np.minimum(a, 90-a)//5
    u = k[:, i, 0, 0]
    v = k[:, i, 1, 1]
    w = k[:, i, 0, 1]
    return matrices(np.where(a <= 45, u, v), np.where(DEGREES < 0, -w, w),
                    np.where(a <= 45, v, u))


def prepare_panel(work):
    """Bind all angular models to identical rows, geometry, masks and orientation order."""
    micro, _, _ = archived_workflow(work)
    files = [f"verification/data/stokes_full_tensor_{tag}_N40.npz" for tag in TAGS[:6]]
    raw = _git_v6_output(["git", "archive", "--format=zip", REV, *files], cwd=DATA.parents[1])
    keys = []
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for sid, file in enumerate(files):
            with np.load(io.BytesIO(z.read(file)), allow_pickle=False) as db:
                # Restrict to numeric table fields to avoid importing metadata objects.
                d = {key: db[key] for key in TENSOR_KEYS + SHA_FIELDS + ("w", "h", "theta") if key in db}
            angles, k, shapes = cohort(d, sid, 4)
            assert np.array_equal(angles, PANEL)
            if sid == 5:
                mask = np.all(np.isclose(shapes[:, 2:], [1., 1., 4., .7, 1.4, 1.4]), axis=1)
                k, shapes = k[mask], shapes[mask]
            if sid:
                table = {tuple(np.delete(p, 2))+(round(float(np.degrees(p[2])), 5),): i
                         for i, p in enumerate(d["params"])}
            for group, truth in zip(shapes, k):
                row = np.zeros((len(DEGREES), 9))
                row[:, :2] = group[:2]
                row[:, 2] = np.radians(DEGREES)
                if sid:
                    row[:, 3:] = group[2:]
                    idx = [table[tuple(group)+(float(t),)] for t in PANEL]
                    heff, gap = d["h_eff_um"][idx], d["g_per_um"][idx]
                else:
                    w, h = group
                    heff = np.full(10, h*80.)
                    c, s = np.cos(np.radians(PANEL)), np.sin(np.radians(PANEL))
                    gap = 80*np.minimum.reduce([
                        np.hypot(np.maximum(0, abs(i*c+j*s)-w), np.maximum(0, abs(-i*s+j*c)-h))
                        for i, j in [(1, 0), (0, 1), (1, 1), (1, -1)]])
                keys.append((sid, row, heff, gap, truth))
    assert len(keys) == 1289
    sid, row, heff, gap, truth = map(np.asarray, zip(*keys))
    a = np.abs(DEGREES)
    j = np.minimum(a, 90-a)//5
    params = row.reshape(-1, 9)
    ids = np.repeat(sid, len(a))
    # Use signed orientation, including head-tail asymmetric Fish shapes.
    boxes = []
    for shape, p in zip(ids, params):
        poly = micro.shape_world_polygon(int(shape), p, .5, .5, n_pts=320)
        boxes.append([poly[:, 0].min(), poly[:, 0].max(), poly[:, 1].min(), poly[:, 1].max()])
    boxes = np.asarray(boxes)
    max_box = 2*np.max(abs(boxes-.5), axis=1)
    # Sufficient clearance rule: each pillar stays 4.10 um inside every edge.
    safe = max_box <= 1-8.2/80
    geometry = dict(params=params, shape_id=ids, h_eff_um=heff[:, j].ravel(),
                    g_per_um=gap[:, j].ravel(), max_box=max_box, bbox4=boxes)
    for name in ("rigid", "two", "three", "five", "direct"):
        np.save(work/f"{name}.npy", expand(predict_panel(name, truth)).reshape(-1, 2, 2)[safe])
    np.savez(work/"geometry.npz", **{key: val[safe] for key, val in geometry.items()},
             panel_id=np.flatnonzero(safe))
    np.savez(work/"canonical.npz", sid=sid, wh=row[:, 0, :2], truth=truth, safe=safe)
    print(f"Panel {len(keys)} groups, {safe.sum()}/{len(safe)} rows after guard", flush=True)


def prepare_beta(work):
    from .lattice_shape_derivative import beta
    with np.load(work/"canonical.npz") as x:
        sid, wh, k, safe = (x[j] for j in ("sid", "wh", "truth", "safe"))
    phi = np.pi*wh[:, 0]*wh[:, 1]/4
    s = .5*np.log(wh[:, 0]/wh[:, 1])
    near = (sid == 1) & (s <= .16) & (phi <= .45)
    correction = np.full(len(k), np.nan)
    coef = {}
    for i in np.flatnonzero(near):
        frac = round(float(phi[i]), 12)
        if frac not in coef:
            coef[frac] = float(beta(4, frac, level=16))
        correction[i] = s[i]*coef[frac]
    for model in ("hybrid", "zero_beta"):
        val = expand(predict_panel(model, k, correction)).reshape(-1, 2, 2)[safe]
        np.save(work/f"{model}.npy", val)
    np.save(work/"beta_site.npy", np.repeat(near, len(DEGREES))[safe])
    dump(work/"beta.json", dict(groups=int(near.sum()), coefficients=coef))
    print("beta groups", near.sum(), "fractions", len(coef), flush=True)


def v6_catalog(work):
    """The full original V6 panel, including truncated angle families."""
    _, _, cap = archived_workflow(work.parent)
    tags = ("v6_tomas_enriched", "ellipse_dense", "s4_fish_dense", "gielis_active9d")
    files = [f"verification/data/stokes_full_tensor_{tag}_N40.npz" for tag in tags]
    raw = _git_v6_output(["git", "archive", "--format=zip", REV, *files], cwd=DATA.parents[1])
    folder = work / REV
    folder.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in files:
            (folder / Path(name).name).write_bytes(z.read(name))
    db = cap.build_unified_current_strict8_db(str(folder))
    assert len(db["shape_id"]) == 100741
    return db


def deployed_surrogate(sids, params, k, beta_fn):
    """Choose interpolation stencils solely by shape metadata and available angles."""
    angles = params[:, 2]
    sector = np.round(np.abs((angles+np.pi/4) % (np.pi/2)-np.pi/4), 10)
    groups = {}
    for i, (sid, prm) in enumerate(zip(sids, params)):
        key = (int(sid), *np.delete(prm, 2))
        groups.setdefault(key, []).append(i)
    ko = np.empty_like(k)
    count = np.zeros(len(k), np.int8)
    observed = np.zeros(len(k), bool)
    coefficients = {}
    for key, ids in groups.items():
        sid, w, h = key[:3]
        # Measure canonical directions only. Ignore generated labels outside the sector.
        lookup = {sector[i]: i for i in ids if -1e-9 <= angles[i] <= np.pi/4+1e-9}
        knots = np.array(sorted(lookup))
        t = angles[ids]
        phi = np.pi*w*h/4
        s = .5*np.log(w/h)
        if sid == 1 and 0 < s <= .16 and phi <= .45 and 0. in lookup:
            frac = round(float(phi), 12)
            if frac not in coefficients:
                coefficients[frac] = float(beta_fn(4, frac, level=16))
            j = lookup[0.]
            phase = np.column_stack((np.zeros_like(t), np.cos(4*t)-1, -np.sin(4*t)))
            ko[ids] = permeability(coordinates(k[j])+coefficients[frac]*s*phase, t)
            observed[j] = True
            count[ids] = 1
            continue
        # A coarse or truncated panel is not extrapolated beyond measured orientations.
        if len(knots) >= 4 and knots[0] == 0. and abs(knots[-1]-np.pi/4) < 1e-8:
            for m in (5, 3):
                if len(knots) <= m:
                    continue
                ideal = np.linspace(0, np.pi/4, m)
                nodes = knots[np.argmin(abs(knots[:, None]-ideal), axis=0)]
                if np.max(abs(nodes-ideal)) > np.radians(4.5 if m == 5 else 8.):
                    continue
                idx = [lookup[a] for a in nodes]
                ko[ids] = angular_interpolant(k[idx], angles[idx], t)
                observed[idx] = True
                count[ids] = m
                break
            if count[ids[0]]:
                continue
        ko[ids] = k[ids]
        observed[ids] = True
    if not np.isfinite(ko).all():
        raise ArithmeticError("Missing calibration labels")
    return ko, count, observed, coefficients


def prepare_deployment(work):
    from .lattice_shape_derivative import beta
    import shutil
    full = work/"full"
    full.mkdir(exist_ok=True)
    for m in (20, 25):
        shutil.copyfile(work/f"bg{m}.npz", full/f"bg{m}.npz")
    db = v6_catalog(full)
    k = matrices(*(db[key] for key in TENSOR_KEYS))
    ko, count, obs, coefficients = deployed_surrogate(db["shape_id"], db["params"], k, beta)
    np.savez(full/"geometry.npz", **{key: db[key] for key in SHA_FIELDS}, stencil=count, seen=obs)
    np.save(full/"direct.npy", k)
    np.save(full/"deployed.npy", ko)
    np.save(full/"beta_site.npy", count == 1)
    dump(full/"beta.json", dict(coefficients=coefficients))
    print("full panel", np.unique(count, return_counts=True), "withheld", (~obs).sum(), flush=True)


def lookup_key(sid, params, a, b, c):
    # Different source tables in V6 occasionally have coincident geometries.
    return int(sid), params.tobytes(), float(a), float(b), float(c)


def load_panel(work, model):
    with np.load(work/"geometry.npz") as f:
        db = {key: f[key] for key in SHA_FIELDS}
    k = np.load(work/("direct.npy" if model == "full_direct" else f"{model}.npy"))
    if not np.isfinite(k).all() or np.min(np.linalg.eigvalsh(k)) <= 0.:
        raise ValueError("Invalid panel")
    db.update(Kxx=k[:, 0, 0], Kxy=k[:, 0, 1], Kyy=k[:, 1, 1])
    return db


def compact_em(cap, key, des, m, work):
    with np.load(work/f"bg{m}.npz") as f:
        bg = dict(f)
    ev, _ = cap._eval_full_m20_em(key, des, bg, *cap.unit_centroids_mm(), M_cell=m)
    if not ev["dual_8um_pass"] or ev["rel_res"] > 1.e-8 or not np.isfinite(ev["L_comb"]):
        raise ArithmeticError((key, m, ev["min_clearance_um"], ev["rel_res"]))
    return {k: v for k, v in ev.items() if k not in ("angles_deg", "solve_time_s")}


def identify(des, db, by_key):
    sh = des["shell_mask"]
    idx = [by_key[lookup_key(*args)] for args in
           zip(des["unit_shape_id"][sh], des["unit_params"][sh],
               *(des[k+"_matched"][sh] for k in TENSOR_KEYS))]
    idx = np.array(idx, dtype=np.int32)
    for name in TENSOR_KEYS:
        np.testing.assert_array_equal(des[name+"_matched"][sh], db[name][idx])
    return idx


def optimize(cap, key, db, setup, x0, target, correction):
    """Same objective, budget and tolerances as capstone, with a visible trace."""
    from scipy.optimize import minimize
    trace = []
    best = [np.inf, None]
    def objective(x):
        try:
            kfn = cap._make_codesign_kfunc(key, x)
            des = cap.design_tomas_clearance_safe(key, kfn, db, enforce_gmin_um=8.15)
        except ValueError:
            trace.append(None)
            return 10.
        ev = cap.eval_darcy_full_tomas(des, key, setup)
        diff = np.asarray(ev["C_matrix"]) + correction - target
        value = float(np.hypot(1.02*ev["E_worst"], np.linalg.norm(diff, ord=2)))
        if not np.isfinite(value):
            raise FloatingPointError(key)
        trace.append(value)
        if value < best[0]:
            best[:] = value, x.copy()
        return value
    minimize(objective, x0, method="Nelder-Mead",
             options=dict(maxfev=150, xatol=2e-3, fatol=5e-4))
    if best[1] is None:
        raise ValueError(f"No valid trial for {key}")
    return best[1], dict(nfev=len(trace), invalid=trace.count(None), objective=best[0],
                         trace=trace)


def run_case(work, key, mode):
    start = time.perf_counter()
    _, _, cap = archived_workflow(work.parent if mode in FULL_MODELS else work)
    tag = f"{key}_{mode}"
    db = load_panel(work, mode)
    lookup = {lookup_key(*args): i for i, args in enumerate(
        zip(db["shape_id"], db["params"], *(db[k] for k in TENSOR_KEYS)))}
    if mode in MODELS:
        assert len(lookup) == len(db["shape_id"])
    setup = cap._setup_darcy_two_basis(N=50)
    gain, angle = cap._target_specs(key)
    c, s = np.cos(angle), np.sin(angle)
    target = gain*np.array([[c, -s], [s, c]])
    x = cap._initial_codesign_vec(key)
    correction = np.zeros((2, 2))
    records, designs, indices = [], [], []
    for stage in (1, 2):
        checkpoint = work / f"{tag}_pass{stage}.json"
        if checkpoint.exists():
            record = json.loads(checkpoint.read_text())
            x = np.array(record["x"])
            des = cap.design_tomas_clearance_safe(key, cap._make_codesign_kfunc(key, x), db,
                                                  enforce_gmin_um=8.15)
            idx = identify(des, db, lookup)
            assert hashlib.sha256(idx.tobytes()).hexdigest() == record["layout_sha256"]
        else:
            x, meta = optimize(cap, key, db, setup, x, target, correction)
            des = cap.design_tomas_clearance_safe(key, cap._make_codesign_kfunc(key, x), db,
                                                  enforce_gmin_um=8.15)
            idx = identify(des, db, lookup)
            darcy = cap.eval_darcy_full_tomas(des, key, setup)
            em = compact_em(cap, key, des, 20, work)
            record = dict(x=x.tolist(), optimizer=meta, correction=correction.tolist(), darcy=darcy,
                          M20=em, layout_sha256=hashlib.sha256(idx.tobytes()).hexdigest())
            dump(checkpoint, record)
        e = record["M20"]
        correction = np.array(e["C_matrix"])-np.array(record["darcy"]["C_matrix"])
        records.append(record)
        indices.append(idx)
        designs.append(des)
        print(tag, stage, "L", round(e["L_comb"], 6), "nfev", record["optimizer"]["nfev"],
              "elapsed", round(time.perf_counter()-start, 1), flush=True)
    winner = int(records[1]["M20"]["L_comb"] <= records[0]["M20"]["L_comb"])
    ver = compact_em(cap, key, designs[winner], 25, work)
    # The direct periodic labels are used for audit only after M25 validation.
    true_k = np.load(work/"direct.npy")
    near = np.load(work/"beta_site.npy")
    for record, idx, des in zip(records, indices, designs):
        kfn = cap._make_codesign_kfunc(key, record["x"])
        desired = matrices(*kfn(*cap.unit_centroids_mm()))[des["shell_mask"]]
        model_k = matrices(*(db[k][idx] for k in TENSOR_KEYS))
        record["local"] = dict(true_d=float(distance(true_k[idx], desired).mean()),
                               model_d=float(distance(model_k, desired).mean()),
                               prediction_error=float(distance(true_k[idx], model_k).mean()),
                               beta_eligible=int(near[idx].sum()),
                               shell_count=len(idx))
    np.save(work/f"{tag}_layout.npy", np.stack(indices))
    result = dict(device=key, model=mode, passes=records, selected=winner+1, M25=ver)
    dump(work/f"{tag}_final.json", result)
    print(tag, "winner", winner+1, "M25", round(ver["L_comb"], 6), "elapsed",
          round(time.perf_counter()-start, 1), flush=True)


def run_all(work, jobs, models):
    tasks = [(key, mode) for key in DEVICES for mode in models
             if not (work/f"{key}_{mode}_final.json").exists()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pending = [pool.submit(run_case, work, key, mode) for key, mode in tasks]
        for f in as_completed(pending):
            f.result()


def bind_workspace(work):
    """Avoid reusing background, panel and pass files after changing an input."""
    import scipy
    base = DATA.parents[1]
    files = [Path(__file__), DATA/"stokes_full_tensor_3d_N40.npz",
             *sorted((base/"reproduction").glob("*.py")),
             *(DATA.parent/name for name in
               ("study_v2.py", "study_v3.py", "study_v4.py", "study_theory.py",
                "study_microscale.py", "study_lattice_coupling.py", "lattice_fem.py",
                "lattice_coupling.py", "lattice_shape_derivative.py"))]
    signature = dict(revision=REV, numpy=np.__version__, scipy=scipy.__version__,
                     inputs={str(f.relative_to(base)): hashlib.sha256(f.read_bytes()).hexdigest()
                             for f in files})
    path = work/"manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != signature:
            raise ValueError("inputs changed; use a fresh workspace")
    elif any(work.iterdir()):
        raise ValueError("unversioned checkpoints; use a fresh workspace")
    else:
        dump(path, signature)


def seal_inputs(folder):
    """Bind each batch to its exact angular predictions and reference fields."""
    inputs = [*sorted(folder.glob("*.npz")), *sorted(p for p in folder.glob("*.npy")
              if not p.name.endswith("_layout.npy")), folder/"beta.json"]
    book = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}
    path = folder/"inputs.json"
    if path.exists():
        if book != json.loads(path.read_text()):
            raise ValueError("changed cached arrays; use a new workspace")
    else:
        dump(path, book)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--deployment", action="store_true")
    args = parser.parse_args()
    work = args.workspace.resolve()
    work.mkdir(parents=True, exist_ok=True)
    bind_workspace(work)
    for name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    prepare_background(work)
    if not (work/"canonical.npz").exists():
        prepare_panel(work)
    if not (work/"beta.json").exists():
        prepare_beta(work)
    seal_inputs(work)
    if args.deployment:
        if not (work/"full"/"beta.json").exists():
            prepare_deployment(work)
        seal_inputs(work/"full")
        run_all(work/"full", args.workers, FULL_MODELS)
    else:
        run_all(work, args.workers, args.models)


if __name__ == "__main__":
    main()
