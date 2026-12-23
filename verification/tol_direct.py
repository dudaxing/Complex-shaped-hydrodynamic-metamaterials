"""Independent, full-grid Brinkman MAC checks of the reduced R6 traces."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import os
from pathlib import Path
import sys
from time import perf_counter

if __name__ == "__main__":
    for name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
from scipy import sparse

from .limit_wall import assemble, uniform
from .neighbor_fields import geometry_id, masks, norms, observation, persist, target
from .neighbor_schur import _means, mac
from .study_lattice_mfdco import archived_workflow
from .tol_layouts import load_layouts


BG = ("bg", "uniform")
BIASES = {"nominal": 0., "minus2": -2., "plus2": 2., "minus5": -5., "plus5": 5.}
DRAG = 3.
EXAMPLES = (("comp_cloak", "matched"), ("comp_rot", "free"), ("circ_rot", "free"))


def _connected(grids):
    """Keep the open component using all face connections on the full staggered grid."""
    p, u, v = grids
    fluid = p > 0
    if not (fluid[[0, -1]].all() and fluid[:, [0, -1]].all()):
        raise ValueError("Closed exterior pressure cell")
    nx, ny = p.shape
    a = np.flatnonzero(fluid[1:] & fluid[:-1] & (u[1:-1] > 0))
    b = np.flatnonzero(np.pad(fluid[:, 1:] & fluid[:, :-1] & (v[:, 1:-1] > 0), ((0, 0), (0, 1))))
    g = sparse.coo_matrix((np.ones(len(a)+len(b), dtype=np.int8),
                           (np.r_[a, b], np.r_[a+ny, b+1])), shape=(nx*ny, nx*ny))
    _, labels = sparse.csgraph.connected_components(g, directed=False)
    sealed = fluid & (labels.reshape(p.shape) != labels[0])
    if sealed[[0, -1]].any() or sealed[:, [0, -1]].any():
        raise ValueError("Disconnected open boundary")
    p[sealed] = 0.
    return int(sealed.sum())


def _peak_mb():
    if sys.platform == "win32":
        import ctypes
        # PROCESS_MEMORY_COUNTERS after cb and PageFaultCount.
        buf = ctypes.create_string_buffer(8 + 8*ctypes.sizeof(ctypes.c_size_t))
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.c_void_p(-1), buf, ctypes.sizeof(buf)):
            raise OSError("GetProcessMemoryInfo")
        return ctypes.c_size_t.from_buffer(buf, 8).value/2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def solve(grids, mesh, drag=DRAG):
    """Use the body-force RHS on both open axes. Retain all pressure unknowns."""
    import pypardiso
    system = mac(grids, 1./mesh, False)
    system.A += sparse.diags(drag * system.F.sum(axis=1), format="csc")
    A, rhs = system.A, system.F
    upper = sparse.triu(A, format="csr")
    upper.setdiag(A.diagonal())  # PARDISO requires stored diagonal zeros for pressure.
    upper.sort_indices()
    print("assembled", A.shape[0], A.nnz, round(_peak_mb()), flush=True)
    solver = pypardiso.PyPardisoSolver(mtype=-2)
    try:
        x = solver.solve(upper, np.asfortranarray(rhs))
        peak = _peak_mb()
    finally:
        solver.free_memory(everything=True)
    del upper
    residual = np.linalg.norm(A@x-rhs, axis=0)/np.linalg.norm(rhs, axis=0)
    print("residuals", residual, round(peak), flush=True)
    if not np.all(residual < 1.e-7):
        raise ArithmeticError(f"Full MAC solve failed: {residual}")
    system.A = None
    ndof, nnz = A.shape[0], A.nnz
    del A
    return dict(fields=_means(system.fields(x), mesh), residuals=residual, ndof=ndof,
                nnz=nnz, peak_mib=max(peak, _peak_mb()), pardiso=pypardiso.__version__)


def location(root, mesh, state, case):
    return Path(root)/f"M{mesh}_{state}_{case[0]}_{case[1]}.npz"


def run(root, mesh, state, case, pair, micro):
    from .tol_geometry import ProcessWall
    path = location(root, mesh, state, case)
    start = perf_counter()
    wall = ProcessWall(micro, BIASES[state], samples=2880)
    grids = assemble(wall, *pair, mesh)
    sealed = _connected(grids)
    print("grid", path.name, round(perf_counter()-start, 2), flush=True)
    data = solve(grids, mesh)
    sec = perf_counter()-start
    persist(path, **data, mesh=mesh, state=state, case=case, seconds=sec, key=geometry_id(*pair),
            drag=DRAG, samples=2880, bias_um=BIASES[state], sealed=sealed)
    print("done", path.name, round(sec, 1), round(data["peak_mib"]), flush=True)


def _task(args):
    root, mesh, state, case, pair = args
    run(root, mesh, state, case, pair, archived_workflow(root)[0])


def schedule(root, mesh, workers, states):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    archived_workflow(root)
    layouts = {BG: uniform(), **load_layouts()}
    tasks = []
    for state in states:
        cases = [BG, *EXAMPLES]
        cases.extend(k for k in layouts if k not in cases)
        tasks.extend((root, mesh, state, key, layouts[key]) for key in cases)
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(_task, tasks))


def _metric(u, bg, cap, device):
    k = u.mean(axis=(0, 1))
    symmetry = np.linalg.norm(k-k.T)/np.linalg.norm(k)
    if not (symmetry < 1e-7 and np.linalg.eigvalsh(k)[0] > 0):
        raise ArithmeticError("Loss of reciprocity or positive definiteness")
    # 40 mm square, 1.6 mm depth. Equivalent flow per pascal, 20 C water.
    factor = 2.*(.0008**3)/1.002e-3 * 60.e6
    mean = np.trace(k)/2.
    row = dict(k_xx=k[0, 0], k_mean=mean, Q_x=factor*k[0, 0], Q_mean=factor*mean)
    if device != BG[0]:
        core, _, outer = masks(cap, device)
        score = norms(observation(u, bg, core, outer), target(cap, device))
        row.update({key: score[key] for key in ("E", "J", "L")})
    return row, symmetry


def _hash(array):
    return hashlib.sha256(np.asarray(array, dtype="<f8").tobytes()).hexdigest()


def _mobility_drop(u, v):
    """Eigenvalues of sym(K_MAC - K_R6), an energy check for every forcing direction."""
    d = (u-v).mean(axis=(0, 1))
    lo, hi = np.linalg.eigvalsh((d+d.T)/2.)
    if not (np.isfinite(hi) and lo >= -1.e-10):
        raise ArithmeticError("Reduced admissible space increased the directional mobility")
    return lo, hi


def _direct(root, mesh, state, case, key, edits):
    with np.load(location(root, mesh, state, case), allow_pickle=False) as f:
        data = dict(f)
    if (tuple(data["case"]) != case or data["key"].item() != key or data["mesh"] != mesh
            or data["state"].item() != state or data["drag"] != DRAG or data["samples"] != 2880
            or data["bias_um"] != BIASES[state] or tuple(edits) != (0, 0, int(data["sealed"]))
            or data["fields"].shape != (50, 50, 2, 2) or not np.isfinite(data["fields"]).all()
            or data["residuals"].shape != (2,) or not np.all(data["residuals"] < 1.e-7)):
        raise ValueError(f"Inconsistent or incompatible direct run {case} {mesh} {state}")
    return data


def _r6(folder, mesh, state, layouts):
    from .tol_flow import identity, run_path
    with np.load(run_path(folder, mesh, 6, state), allow_pickle=False) as f:
        if (f["identity"].item() != identity() or f["mesh"] != mesh or f["order"] != 6
                or f["state"].item() != state or f["names"].tolist() != list(map(list, layouts))
                or f["keys"].tolist() != [geometry_id(*layout) for layout in layouts.values()]
                or f["fields"].shape != (len(layouts), 50, 50, 2, 2)
                or not np.isfinite(f["fields"]).all() or not np.all(f["residuals"] < 1.e-7)
                or not np.all(f["flux"] < 1.e-7)):
            raise ValueError(f"Stale or incompatible R6 run {mesh} {state}")
        return {k: f[k] for k in ("fields", "residuals", "keys", "edits", "ndof", "identity", "flags")}


def _sealed_points(micro, pair, mesh, bias, flags, count):
    """Audit every marked R6 tile against a 3x3 patch assembled without traces.

    A point isolated from the open perimeter of its patch cannot connect to
    the global exterior. Equality to the independently counted global total
    then proves equality of the isolated-point sets, not just their sizes.
    """
    from .port_operator import distances
    from .tol_geometry import ProcessWall
    if flags.shape != (2500, 3) or np.any(flags[:, :2]) or flags[:, 2].sum() != count:
        raise ValueError("Different cut or sealed point counts")
    sid, params = pair
    wall = ProcessWall(micro, bias, samples=2880)
    isolated = set()
    for i, j in np.argwhere(flags[:, 2].reshape(50, 50)):
        if i in (0, 49) or j in (0, 49):
            raise ValueError("Expected interior sealed points")
        patch = np.s_[i-1:i+2, j-1:j+2]
        center = np.s_[mesh:2*mesh, mesh:2*mesh]
        grids = assemble(wall, sid[patch], params[patch], mesh)
        before = grids[0][center] > 0
        _connected(grids)
        after = grids[0][center] > 0
        (p, _, _), changed = distances(wall, int(sid[i, j]), params[i, j], mesh)
        removed = np.argwhere(before & ~after)
        if (not np.array_equal(after, p > 0) or tuple(flags[i*50+j]) != changed
                or len(removed) != changed[2] or np.any(p[before & ~after] != 0)):
            raise ValueError("R6 and open patch pressure masks differ")
        isolated.update((i*mesh+x, j*mesh+y) for x, y in removed)
    if len(isolated) != count:
        raise ValueError("Incomplete sealed pressure set")
    return " ".join(f"{i}:{j}" for i, j in sorted(isolated))


def _rank(rows):
    """Ascending L within each state and device, using unrounded values."""
    for row in rows:
        for key in ("L", "r6_L"):
            row["rank_"+key] = None
            if row["device"] != BG[0]:
                group = [q[key] for q in rows if (q["state"], q["device"]) == (row["state"], row["device"])]
                if len(group) != 3 or not np.isfinite(group).all():
                    raise ValueError("Incomplete same-state comparison")
                row["rank_"+key] = 1 + sum(q < row[key] for q in group)


def compare(root, folder, mesh, states):
    """Pair every device with the background computed at its own offset and fidelity."""
    from .tol_flow import layout_ids
    layouts = {BG: uniform(), **load_layouts()}
    _, ids = layout_ids(layouts)
    micro, _, cap = archived_workflow(Path(root).resolve())
    rows, baseline = [], {}
    for state in states:
        reduced = _r6(folder, mesh, state, layouts)
        for i, case in enumerate(layouts):
            key = reduced["keys"][i]
            direct = _direct(root, mesh, state, case, key, reduced["edits"][i])
            points = _sealed_points(micro, layouts[case], mesh, BIASES[state],
                                    reduced["flags"][ids[case]], int(direct["sealed"]))
            u, v = direct["fields"], reduced["fields"][i]
            if case == BG:
                bg, bg6 = u, v
            observed, reciprocity = _metric(u, bg, cap, case[0])
            predicted, _ = _metric(v, bg6, cap, case[0])
            lo, hi = _mobility_drop(u, v)
            relative_change = None
            if state == "nominal":
                baseline[case] = observed, predicted, u, v
            else:
                du, dv = u-baseline[case][2], v-baseline[case][3]
                if np.linalg.norm(du) > 0:
                    relative_change = np.linalg.norm(dv-du)/np.linalg.norm(du)
            row = dict(mesh=mesh, state=state, bias_um=BIASES[state], device=case[0], variant=case[1],
                       layout_sha256=key, ndof=int(direct["ndof"]), r6_ndof=int(reduced["ndof"]),
                       nnz=int(direct["nnz"]), sealed=int(direct["sealed"]), sealed_ij=points,
                       residual_x=direct["residuals"][0], residual_y=direct["residuals"][1],
                       reciprocity=reciprocity, r6_residual=reduced["residuals"][i],
                       field_rel=np.linalg.norm(v-u)/np.linalg.norm(u), delta_field_rel=relative_change,
                       mobility_drop_min=lo, mobility_drop_max=hi,
                       seconds=direct["seconds"].item(), peak_mib=direct["peak_mib"].item(),
                       pypardiso=direct["pardiso"].item(), field_sha256=_hash(u),
                       r6_field_sha256=_hash(v), r6_identity=reduced["identity"].item())
            for name in ("E", "J", "L", "k_xx", "k_mean", "Q_x", "Q_mean"):
                if name not in observed:
                    row[name] = row["r6_"+name] = row["diff_"+name] = None
                else:
                    row[name] = observed[name]
                    row["r6_"+name] = predicted[name]
                    row["diff_"+name] = predicted[name]-observed[name]
                if name in ("L", "Q_mean"):
                    delta = estimate = None
                    if state != "nominal" and name in observed:
                        delta = observed[name]-baseline[case][0][name]
                        estimate = predicted[name]-baseline[case][1][name]
                    row["delta_"+name], row["r6_delta_"+name] = delta, estimate
            rows.append(row)
    _rank(rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("output/Tol_direct"))
    p.add_argument("--reference", type=Path, default=Path("output/Tol_v1"))
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--mesh", type=int, default=30)
    p.add_argument("--states", nargs="+", default=["nominal", "minus5", "plus5"], choices=BIASES)
    p.add_argument("--compare-only", action="store_true")
    p.add_argument("--output", type=Path, default=Path(__file__).parent/"data"/"tol_direct.csv")
    args = p.parse_args()
    if args.states[0] != "nominal" or len(set(args.states)) != len(args.states):
        p.error("Expected unique states beginning with nominal")
    if not args.compare_only:
        schedule(args.root, args.mesh, args.workers, args.states)
    rows = compare(args.root, args.reference, args.mesh, args.states)
    with args.output.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} direct vs R6 pairs to {args.output}")


if __name__ == "__main__":
    main()
