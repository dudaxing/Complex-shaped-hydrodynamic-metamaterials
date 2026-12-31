"""Generate constrained concentrator proposals on the archived finite-depth R6 operator.

Run generate() inside the 01f3a33 source bundle, with conc_inputs and inputs.npz.
The sizing and beam helpers are also usable in a shallow main checkout.
"""
from pathlib import Path
from time import perf_counter
import math

import numpy as np

from reproduction import geometry
from .conc_inputs import DEVICES, case
from .neighbor_fields import geometry_id, masks

ORDER = 6
DIM = 8*ORDER+5
RADII = {1: (4,), 2: (2, 10), 3: (1, 4, 12), 4: (1, 4, 10, 20)}
WIDTH = 6


def _check(ok, label):
    if not ok:
        raise ValueError(f"R6 proposal failure: {label}")


def controls(device):
    """Resolve the immutable source arrays, allowing edits in the shell only."""
    _check(device in DEVICES, device)
    layouts = {tag: case(device, tag) for tag in ("bg", "cad", "fab")}
    _, shell, _ = masks(geometry, device)
    for tag in ("cad", "fab"):
        for x, y in zip(layouts[tag], layouts["bg"], strict=True):
            _check(np.array_equal(x[~shell], y[~shell]), "changed protected cell")
    return layouts, shell


def _sites(shell):
    """Spread 96 orientation proposals over the shell, oversampling the inner rim."""
    from scipy.ndimage import binary_erosion
    rim = shell & ~binary_erosion(shell)

    def sample(mask, n):
        selected = np.flatnonzero(mask)
        i, j = np.unravel_index(selected, shell.shape)
        order = np.lexsort((selected, np.arctan2(j-24.5, i-24.5)))
        return selected[order[np.linspace(0, len(selected)-1, min(n, len(selected)), dtype=int)]]

    return np.column_stack((sample(rim, 48), sample(shell & ~rim, 48))).ravel()


def options(pair, shell):
    """Perturb only the angle or the two section scales, retaining the shape family."""
    sid, params = pair
    for i, pos in enumerate(_sites(shell)):
        p, k = params.reshape(-1, 9)[pos], int(sid.flat[pos])
        for sign in (-1, 1):
            x = p.copy()
            x[2] += sign*math.radians(2.5)
            yield int(pos), k, x, "angle"
            if i % 3 == 0:
                x = p.copy()
                x[:2] *= 1+sign*.0125
                yield int(pos), k, x, "size"


def _catalogue(micro, layouts, shell):
    """Union of the CAD, historical fab and exploratory tile libraries."""
    from .fab_generate import Filter, EXTENT, WIDTH as width_limit
    from .fab_search import adjacency
    gate = Filter(micro)
    keys, index, ids = [], {}, {}
    for name, (sid, params) in layouts.items():
        order = []
        for k, p in zip(sid.flat, params.reshape(-1, 9), strict=True):
            key = gate.register(int(k), p)
            if key not in index:
                index[key] = len(keys)
                keys.append(key)
            order.append(index[key])
        ids[name] = np.array(order, dtype=np.int32)
    cad, fab = ids["cad"], ids["fab"]
    moves = {(int(pos), int(fab[pos])): "fab" for pos in np.flatnonzero(cad != fab)}
    for pos, kind, par, mode in options(layouts["cad"], shell):
        key = gate.register(kind, par)
        if np.abs(gate.bounds[key]).max() > EXTENT:
            continue
        if mode == "size":
            try:
                if gate.minimum(kind, par) < width_limit:
                    continue
            except ValueError:
                continue
        if key not in index:
            index[key] = len(keys)
            keys.append(key)
        if index[key] != cad[pos]:
            moves.setdefault((pos, index[key]), mode)
    kinds = np.array([k for k, _ in keys], dtype=np.int32)
    parameters = np.stack([np.frombuffer(b, dtype="<f8") for _, b in keys])
    changes = sorted(moves)
    _check(all(shell.flat[pos] for pos, _ in changes), "non-shell proposal")
    safe = adjacency(gate, keys)

    def permitted(cur, pos, dst):
        return (np.abs(gate.bounds[keys[dst]]).max() <= EXTENT and
                safe(cur, pos, dst) and gate.minimum(int(kinds[dst]), parameters[dst]) >= width_limit)

    return kinds, parameters, ids, np.array(changes), [moves[x] for x in changes], permitted


def _library(micro, mesh, kinds, parameters):
    from . import port_operator as op
    from .tol_geometry import ProcessWall
    wall = ProcessWall(micro, samples=2880)
    blocks, flags = [], []
    for j, (k, p) in enumerate(zip(kinds, parameters, strict=True)):
        sdf, changed = op.distances(wall, int(k), p, mesh)
        _check(not any(changed[:2]), f"trace clipped M{mesh} tile {j}")
        block = op.condense_tile(sdf, changed, mesh, ORDER, drag=3.)
        _check(0 <= block[4] < 1e-8, "local reciprocity")
        blocks.append(block[:3])
        flags.append(changed[2])
        if (j+1) % 200 == 0:
            print("R6 local", j+1, "/", len(kinds), flush=True)
    return tuple(np.stack(q) for q in zip(*blocks, strict=True)), np.asarray(flags)


def _forward(lib, ids):
    from .fab_adjoint import assemble
    from .lid_full import solve
    begin = perf_counter()
    s, d, base = (a[ids] for a in lib)
    indices, upper, rhs = assemble(s, d, n=50, r=ORDER)
    state, rel, peak, it = solve(upper, rhs)
    residual = upper@state + upper.T@state-upper.diagonal()[:, None]*state-rhs
    flux = np.linalg.norm(residual[-2500:])/np.linalg.norm(state[:-2500])
    y = state[indices]
    x = (base + d.transpose(0, 2, 1)@y).reshape(50, 50, 2, 2)
    k = x.mean((0, 1))
    symmetry = np.linalg.norm(k-k.T)/np.linalg.norm(k)
    _check(np.linalg.eigvalsh(k)[0] > 0 and max(symmetry, flux, *rel) < 1e-7, "global response")
    diag = dict(ndof=len(state), residual=float(max(rel)), flux=float(flux),
                symmetry=float(symmetry), seconds=perf_counter()-begin, peak_mib=float(peak),
                refinements=int(it))
    return x, diag, (indices, upper, d, y)


def _describe(device, x, bg, gradient):
    from .fab_adjoint import describe
    core, _, ext = masks(geometry, device)
    return describe(x.reshape(-1, 2, 2), bg.reshape(-1, 2, 2), 2., 0.,
                    core.ravel(), ext.ravel(), np.zeros((2, 2)), gradient)


def _adjoint(lib, ids, state, moves, pull):
    from .fab_adjoint import swap_derivatives
    from .lid_full import solve
    indices, upper, d, y = state
    rhs = np.zeros((upper.shape[0], 14))
    np.add.at(rhs, indices, d@pull.transpose(0, 2, 1, 3).reshape(2500, 2, 14))
    # Symmetry may yield a zero column. Solve only actual nonzero loads.
    sizes = np.linalg.norm(rhs, axis=0)
    keep = sizes > 0
    lam = np.zeros_like(rhs)
    x, res, peak, it = solve(upper, rhs[:, keep]/sizes[keep])
    lam[:, keep] = x*sizes[keep]
    local = lam.reshape(-1, 7, 2)[indices]
    delta = swap_derivatives(ids, moves, lib, y, local, pull)
    _check(np.isfinite(delta).all(), "nonfinite adjoint response")
    return delta, dict(adj_residual=float(max(res)), adj_columns=int(keep.sum()),
                       adj_refinements=int(it), adj_peak_mib=float(peak))


def default_score(device, center, trial, arm):
    """Uncorrected fallback for ablations. Prefer the external physical score in generate()."""
    xx, xy, yy, a, b, c, d = trial.T
    outer = np.sqrt(np.maximum(0, .5*(xx+yy+np.hypot(xx-yy, 2*xy))))
    target = 1.5 if device == "circ_conc" else math.exp(.5)
    gain = np.sqrt(np.maximum(a*d-b*c, 0))
    anti = .5*np.hypot(a-d, b+c)
    return abs(gain-target) + (1., .25, 2., 1.)[arm]*anti + (.25, 1., .25, .5)[arm]*outer


def propose(device, cur, moves, center, delta, permitted, score, budget):
    """A four-arm beam search. Re-price every trial BEFORE retaining beam members."""
    _check(1 <= budget <= 16, "budget")
    _check(delta.shape == (len(moves), 7) and center.shape == (7,), "response dimensions")
    used, selected = set(), []
    for arm in range(4):
        quota = budget//4 + int(arm < budget % 4)
        if not quota:
            continue
        radii = RADII[quota]
        beam = [((), cur, center)]
        count = 0
        for radius in range(1, max(radii)+1):
            pool = {}
            for path, ids, value in beam:
                subset = np.flatnonzero(~np.isin(moves[:, 0], moves[list(path), 0]))
                trial = value + delta[subset]
                cost = np.asarray(score(device, center.copy(), trial.copy(), arm), dtype=float)
                _check(cost.shape == (len(trial),) and not np.isnan(cost).any(), "score")
                count += len(cost)
                kept = 0
                for idx in np.argsort(cost, kind="stable"):
                    j = int(subset[idx])
                    pos, dst = map(int, moves[j])
                    key = tuple(sorted((*path, j)))
                    if key in pool or not np.isfinite(cost[idx]) or not permitted(ids, pos, dst):
                        continue
                    new = ids.copy()
                    new[pos] = dst
                    pool[key] = float(cost[idx]), new, trial[idx]
                    kept += 1
                    if kept >= WIDTH:
                        break
            _check(pool, f"empty beam at arm {arm} radius {radius}")
            order = sorted(pool, key=lambda path: (pool[path][0], path))
            beam = [(key, *pool[key][1:]) for key in order[:WIDTH]]
            if radius in radii:
                key = next((key for key in order if key not in used), None)
                _check(key is not None, "no unique proposal")
                used.add(key)
                loss, new, predicted = pool[key]
                selected.append((new, key, arm, predicted, loss, count))
                count = 0
    _check(len(used) == len(selected) == budget, "candidate budget")
    return selected


def generate(root, device, mesh=30, budget=12, score=None, anchor=None):
    """Build actual candidate arrays and raw R6 channel fields on the pinned source bundle.

    score(device, center[7], trial[N,7], arm) -> N costs, smaller is better.
    Columns are Gxx,Gxy,Gyy,Cxx,Cxy,Cyx,Cyy. G is the exterior Gram, C the
    normalized core. Optional anchor=(CAD, blank) consists of raw channel fields.
    The returned fields are always unanchored, before depth integration.
    """
    from .fab_qa import _scan, STATES
    from .fab_search import unpack
    from .tol_flow import GEOMETRY
    from .study_lattice_mfdco import archived_workflow
    _check(isinstance(mesh, int) and mesh >= ORDER and 1 <= budget <= 16, "mesh/budget")
    start = perf_counter()
    micro = archived_workflow(Path(root).resolve())[0]
    layouts, shell = controls(device)
    kinds, pars, ids, moves, types, safe = _catalogue(micro, layouts, shell)
    print("R6", device, mesh, len(kinds), "tiles", len(moves), "moves", flush=True)
    lib, sealed = _library(micro, mesh, kinds, pars)
    setup = perf_counter()-start
    fields, stats = {}, {}

    def forward(tag):
        x, diag, state = _forward(lib, ids[tag])
        fields[tag] = x
        stats[tag] = diag
        return state

    forward("bg")
    forward("fab")
    state = forward("cad")
    t = perf_counter()
    base, blank = (fields["cad"], fields["bg"]) if anchor is None else anchor
    for x in (base, blank):
        _check(x.shape == (50, 50, 2, 2) and np.isfinite(x).all(), "anchor array")
    center, pull = _describe(device, base, blank, True)
    delta, adj = _adjoint(lib, ids["cad"], state, moves, pull)
    del state
    adj["adj_seconds"] = perf_counter()-t
    stats["cad"].update(adj)
    t = perf_counter()
    score = default_score if score is None else score
    proposals = propose(device, ids["cad"], moves, center, delta, safe, score, budget)
    metadata = {}
    for j, (new, path, arm, predicted, loss, count) in enumerate(proposals):
        tag = f"c{j:02d}"
        _check((new != ids["cad"]).sum() == len(path), "edit count")
        ids[tag] = new
        layouts[tag] = unpack(new, kinds, pars)
        labels = [types[i] for i in path]
        metadata[tag] = dict(arm=arm, radius=len(path), score_evals=count, linear_score=loss,
                             fab_count=labels.count("fab"), angle_count=labels.count("angle"),
                             size_count=labels.count("size"), tangent=predicted.tolist())
    beam_seconds = perf_counter()-t
    t = perf_counter()
    # Recheck all uniform and spatial cases on the edited layouts, before reassembly.
    tests = _scan(micro, {(device, k): pair for k, pair in layouts.items() if k != "bg"},
                  list(GEOMETRY), True)
    qa_seconds = perf_counter()-t
    print("R6", device, len(tests), "geometry checks", round(qa_seconds, 2), "s", flush=True)
    for tag, pair in layouts.items():
        if tag == "bg":
            continue
        rows = [r for r in tests if r["variant"] == tag]
        key = geometry_id(*pair)
        _check(len(rows) == 30 and {r["geometry"] for r in rows} == set(STATES) and
               all(r["strict_ok"] and r["layout_sha256"] == key for r in rows), f"QA {tag}")
        metadata.setdefault(tag, {}).update(qa_states=len(rows),
                                            h_min_um=float(min(r["h_min_um"] for r in rows)),
                                            g_min_um=float(min(r["g_min_um"] for r in rows)))
    for tag in layouts:
        if tag not in fields:
            forward(tag)
    out = []
    for tag, pair in layouts.items():
        q = dict(device=device, tag=tag, key=geometry_id(*pair), mesh=mesh, order=ORDER,
                 columns=2, sealed=int(sealed[ids[tag]].sum()), **stats[tag], **metadata.get(tag, {}))
        if tag == "cad":
            q.update(tiles=len(kinds), moves=len(moves), setup_seconds=setup, qa_seconds=qa_seconds,
                     beam_seconds=beam_seconds, center=center.tolist())
        if tag.startswith("c") and tag != "cad":
            z, _ = _describe(device, base + (fields[tag]-fields["cad"]), blank, False)
            q.update(actual=z.tolist(), reassembled_score=float(score(device, center, z[None], q["arm"])[0]))
        out.append(q)
    _check(len({r["key"] for r in out}) == len(layouts), "repeated geometry")
    return layouts, {tag: fields[tag] for tag in layouts}, out
