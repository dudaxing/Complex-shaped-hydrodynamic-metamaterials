"""Offline full-array R6 tangent verification. No search or MAC calls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ in ("__main__", "__mp_main__"):
    for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np
from scipy.sparse import csr_matrix

import verification
from . import port_operator as op
from .limit_wall import uniform, Wall
from .neighbor_fields import geometry_id, masks, observation
from .study_lattice_mfdco import REV, V6FILES
from .tangent_schur import (DATA, MICRO_SHA256, boundary_load, field_norm, loss, loss_gradient, norm)

MESHES = (20, 25, 30)
ORDER = 6
STEPS = (1.e-3, 1.e-4)
DIRECTIONS = {"circ_rot_free": 4, "circ_rot_matched": 2,
              "comp_cloak_free": 12, "comp_cloak_matched": 8}
RESULTS = DATA/"tangent_global.json"
FIELDS = DATA/"tangent_global.npz"


def read_modules(work):
    base = work/REV
    sha = hashlib.sha256((base/(V6FILES[0]+".py")).read_bytes()).hexdigest()
    if sha != MICRO_SHA256:
        raise ValueError("wrong V6 geometry module")
    if str(base) not in verification.__path__:
        verification.__path__.append(str(base))
    modules = [importlib.import_module("verification."+k) for k in V6FILES]
    if any(Path(module.__file__).resolve().parent != base.resolve() for module in modules):
        raise ValueError("V6 module mismatch")
    return Wall(modules[0]), modules[-1]


def background(work, m, wall):
    key = geometry_id(*uniform())
    path = work/f"port_{m}_6_{key}.npz"
    if not path.is_file():
        return op.solve(wall, *uniform(), m, ORDER, {})[0]
    with np.load(path, allow_pickle=False) as f:
        info = json.loads(f["info"].item())
        if (info["key"], info["mesh"], info["order"]) != (key, m, ORDER):
            raise ValueError("background mismatch")
        return f["y"]


def layouts(catalog, case, name):
    out = []
    ids, kind, params = (catalog[k] for k in ("ids", "shape_id", "params"))
    shell = catalog[name+"_shell"]
    for rank in (0, DIRECTIONS.get(name, 1)):
        row = catalog[name][rank]
        ix = np.searchsorted(ids, row)
        np.testing.assert_array_equal(ids[ix], row)
        sid, p = uniform()
        sid[shell], p[shell] = kind[ix], params[ix]
        if geometry_id(sid, p) != case["keys"][rank]:
            raise ValueError("wrong layout")
        labels = np.full((50, 50), -1, dtype=int)
        labels[shell] = row
        out.append((labels.ravel(), sid.ravel(), p.reshape(-1, 9)))
    return out


def pattern(n=50, r=ORDER):
    """Fixed upper-triangle pattern. Keep exactly op._global's pressure couplings."""
    ids, i, j, size = op._indices(n, r)
    a, b = ids[:, i].astype(np.int64), ids[:, j]
    key, inverse = np.unique(np.minimum(a, b)*size+np.maximum(a, b), return_inverse=True)
    ptr = np.r_[0, np.bincount(key//size, minlength=size).cumsum()].astype(np.int32)
    return ids, i, j, (key % size).astype(np.int32), ptr, inverse.ravel()


def assemble(wall, layout, m, cache, pat):
    labels, kind, params = layout
    ids, i, j, col, ptr, inv = pat
    reference = boundary_load(m)
    for cell in np.unique(labels, return_index=True)[1]:
        key = m, int(labels[cell])
        if key not in cache:
            S, d, h, flags, _ = op._block(wall, int(kind[cell]), params[cell], m, ORDER)
            if norm(d-reference) > 1.e-10 or norm(h) > 1.e-10:
                raise ArithmeticError("boundary load discrepancy")
            cache[key] = S[i, j], d, h, flags
    vals, d, h, changes = map(np.stack, zip(*(cache[m, int(k)] for k in labels)))
    upper = csr_matrix((np.bincount(inv, weights=vals.ravel()), col, ptr),
                       shape=(len(ptr)-1, len(ptr)-1))
    rhs = np.zeros((len(ptr)-1, 2))
    np.add.at(rhs, ids, d)
    return upper, rhs, d, h, changes.sum(axis=0).tolist()


def action(A, x):
    return A @ x+A.T @ x-A.diagonal()[:, None]*x


def evaluate(A, rhs, d, h, ids, bg, core, outer, tangent=None):
    """Factor A once. The state and JVP share factors. FD uses fresh A(t)."""
    import pypardiso
    solve = pypardiso.PyPardisoSolver(mtype=-2)
    try:
        solve.factorize(A)
        x = solve.solve(A, np.asfortranarray(rhs))
        u = h+d.transpose(0, 2, 1) @ x[ids]
        z = observation(u.reshape(50, 50, 2, 2), bg, core, outer)
        error = norm(action(A, x)-rhs)/norm(rhs)
        dz = None
        if tangent is not None:
            da, df, dd, dh = tangent
            load = df-action(da, x)
            y = solve.solve(A, np.asfortranarray(load))
            dy = dh+dd.transpose(0, 2, 1) @ x[ids]+d.transpose(0, 2, 1) @ y[ids]
            dz = observation(dy.reshape(50, 50, 2, 2), bg, core, outer)
            dz[:-2] -= observation(np.zeros_like(bg), bg, core, outer)[:-2]
            error = max(error, norm(action(A, y)-load)/norm(load))
        if not error < 1.e-7:
            raise ArithmeticError("inaccurate interface solve")
        return z, dz, error
    finally:
        solve.free_memory(everything=True)


def direction(anchor, endpoint, pat, bg, core, outer):
    A, rhs, d, h, flags = anchor
    da = A.copy()
    da.data = endpoint[0].data-A.data
    df, dd, dh = (b-a for a, b in zip(anchor[1:4], endpoint[1:4]))
    common = (pat[0], bg, core, outer)
    z, dz, error = evaluate(A, rhs, d, h, *common, tangent=(da, df, dd, dh))
    out = dict(z=z, dz=dz, flags=np.array([flags, endpoint[-1]]))
    for j, t in enumerate(STEPS):
        perturbed = A.copy()
        perturbed.data = A.data+t*da.data
        out[f"plus{j}"], _, res = evaluate(perturbed, rhs+t*df, d+t*dd, h+t*dh, *common)
        error = max(error, res)
    return dict(**out, residual=error)


def run_batch(job):
    work, scratch, names = job
    wall, cap = read_modules(work)
    cases = json.loads((DATA/"limit_results.json").read_text(encoding="utf8"))["cases"]
    pat = pattern()
    with np.load(DATA/"limit_layouts.npz") as catalog:
        for m in MESHES:
            bg = background(work, m, wall)
            cache = {}
            for name in names:
                file = scratch/f"{name}_{m}.npz"
                if file.exists():
                    continue
                start = perf_counter()
                core, shell, outer = masks(cap, name.rsplit("_", 1)[0])
                np.testing.assert_array_equal(shell, catalog[name+"_shell"])
                pair = layouts(catalog, cases[name], name)
                a, b = (assemble(wall, row, m, cache, pat) for row in pair)
                result = direction(a, b, pat, bg, core, outer)
                walltime = perf_counter()-start
                changed = int(np.count_nonzero(pair[0][0] != pair[1][0]))
                np.savez(file, **result, elapsed=walltime, changed=changed,
                         keys=np.array(cases[name]["keys"])[[0, DIRECTIONS.get(name, 1)]])
                print(m, name, round(walltime, 2), len(cache), flush=True)



def read_case(data, name, m, ports):
    rank = DIRECTIONS.get(name, 1)
    start, end = ports[f"{name}_{m}"][[0, rank]]
    z = data["z"]
    if norm(z-start) > 5.e-8:
        raise ValueError("anchor disagrees with archived R6")
    return dict(z=z, dz=data["dz"], delta=end-start, start=start, end=end,
                small=[data[f"plus{j}"]-z for j in range(len(STEPS))],
                anchor_error=norm(z-start), residual=float(data["residual"]),
                flags=data["flags"].tolist(), changed=int(data["changed"]))


def assess(trial, goal, base=None):
    """Single grid, or mixed finite difference with the independent M20 result."""
    grad, gaps = loss_gradient(trial["z"], goal)
    L0 = loss(trial["z"], goal)

    def inc(b, perturb):
        return loss(b["z"]+perturb, goal)-loss(b["z"], goal)

    def archived(b):
        return loss(b["end"], goal)-loss(b["start"], goal)

    dl = np.sum(grad*trial["dz"])
    dz = trial["dz"].copy()
    delta = trial["delta"].copy()
    endpoint = archived(trial)
    small = np.stack(trial["small"])
    diffl = np.array([inc(trial, p) for p in small])
    if base is not None:
        dz -= base["dz"]
        delta -= base["delta"]
        dl -= np.sum(loss_gradient(base["z"], goal)[0]*base["dz"])
        endpoint -= archived(base)
        small -= np.stack(base["small"])
        diffl -= np.array([inc(base, p) for p in base["small"]])
    dcal = np.sum(grad*dz)
    cal = loss(trial["start"]+delta, goal)-loss(trial["start"], goal)
    h0, h1 = STEPS
    fd = []
    q = small/np.array(STEPS)[:, None, None]
    ql, qc = diffl/np.array(STEPS), np.array([inc(trial, p) for p in small])/np.array(STEPS)

    def check(a, b, c):
        return dict(absolute=field_norm(a-dz), relative=field_norm(a-dz)/field_norm(dz),
                    loss=float(abs(b-dl)), calibrated=float(abs(c-dcal)))
    for j, t in enumerate(STEPS):
        fd.append(dict(h=t, **check(q[j], ql[j], qc[j])))
    def rich(x):
        return (h0*x[1]-h1*x[0])/(h0-h1)
    richardson = check(rich(q), rich(ql), rich(qc))
    return dict(L0=L0, gaps=gaps, JVP=field_norm(dz), increment=field_norm(delta),
                absolute=field_norm(dz-delta), relative=field_norm(dz-delta)/field_norm(delta),
                cosine=float(np.sum(dz*delta)/(norm(dz)*norm(delta))),
                dL=float(dl), delta_L=endpoint, d_cal=float(dcal), delta_cal=cal,
                delta_linear_field=inc(trial, dz), fd=fd, richardson=richardson)


def summarize(rows):
    def span(a):
        return [float(np.min(a)), float(np.median(a)), float(np.max(a))]
    result = dict(count=len(rows), wrong_L=sum(r["dL"]*r["delta_L"] < 0. for r in rows),
                  wrong_cal=sum(r["d_cal"]*r["delta_cal"] < 0. for r in rows),
                  wrong_field_first=sum(r["delta_linear_field"]*r["delta_cal"] < 0. for r in rows),
                  worse_than_zero=sum(r["relative"] > 1. for r in rows))
    for k in ("JVP", "increment", "absolute", "relative", "cosine"):
        result[k] = span([r[k] for r in rows])
    for label, diagnostics in [("fd0", [r["fd"][0] for r in rows]),
                                ("fd1", [r["fd"][1] for r in rows]),
                                ("richardson", [r["richardson"] for r in rows])]:
        result[label] = {k: span([f[k] for f in diagnostics])
                         for k in ("absolute", "relative", "loss", "calibrated")}
    return result


def collect(scratch):
    """Join only after all tangent calculations. Endpoints never enter solve workers."""
    cases = json.loads((DATA/"limit_results.json").read_text(encoding="utf8"))["cases"]
    directions, fields, direct, mixed = {}, {}, {}, {}
    with np.load(DATA/"limit_ports.npz") as ports:
        for name, case in cases.items():
            j = DIRECTIONS.get(name, 1)
            goal = np.array(case["goal"])
            keys = [case["keys"][0], case["keys"][j]]
            directions[name] = dict(rank=j, keys=keys)
            base = None
            for m in MESHES:
                tag = f"{name}_{m}"
                with np.load(scratch/(tag+".npz")) as f:
                    np.testing.assert_array_equal(f["keys"], keys)
                    row = read_case(f, name, m, ports)
                    for key in ("z", "dz", "plus0", "plus1"):
                        fields[tag+"_"+key] = f[key]
                    direct[tag] = assess(row, goal)
                    direct[tag].update({k: row[k] for k in ("residual", "anchor_error", "changed", "flags")})
                if m == 20:
                    base = row
                else:
                    mixed[tag] = assess(row, goal, base)
    summary = {}
    for label, group in (("direct", direct), ("mixed", mixed)):
        aggregate = dict(all=summarize(list(group.values())))
        for m in MESHES:
            subset = [r for k, r in group.items() if k.endswith("_"+str(m))]
            if subset:
                aggregate[str(m)] = summarize(subset)
        summary[label] = aggregate
        print(label, aggregate["all"], flush=True)
    result = dict(meshes=MESHES, r=ORDER, v6=REV, steps=STEPS, directions=directions,
                  direct=direct, mixed=mixed, summary=summary)
    np.savez_compressed(FIELDS, **fields)
    RESULTS.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--workers", choices=(1, 2), type=int, default=2)
    args = parser.parse_args()
    if args.work:
        args.scratch.mkdir(parents=True, exist_ok=True)
        names = list(json.loads((DATA/"limit_results.json").read_text(encoding="utf8"))["cases"])
        tasks = [(args.work.resolve(), args.scratch, names[k::args.workers]) for k in range(args.workers)]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(run_batch, tasks))
    else:
        collect(args.scratch)


if __name__ == "__main__":
    main()
