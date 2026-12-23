"""Three-start, feasible, adjoint-driven discrete MF-DCO refinement.

An accepted step uses nonlinear R6 fields. Never accept from the tangent alone.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
from reproduction import geometry
from .fab_adjoint import evaluate, loss2
from .fab_catalog import TRAIN, MESHES, library, blockfile, signature
from .fab_generate import P0, ORDER, VARIANTS, Filter, persist
from .fab_mac import pending
from .neighbor_fields import archived_workflow, geometry_id, masks, target
from .port_operator import _global
from .tol_direct import location, BG
from .tol_flow import identity, run_path
from .tol_response import SCENARIOS, ALL_STATES

LABELS = {"nominal": ("nominal", "short160"),
          "mix_minus_1640": ("mix_minus_1560_80", "mix_minus_1640_0"),
          "plus5": ("plus5",)}
RADII = (8, 24, 64, 128)
STAGES = 2


def unpack(ids, sid, params):
    return sid[ids].reshape(50, 50), params[ids].reshape(50, 50, 9)


def surroundings(root, dev):
    return root if dev in P0 else root/"others"


def reference(folder, mesh, source):
    ref = folder/("Tol_direct" if mesh == 30 else "Tol_cloak40")
    with np.load(location(ref, mesh, "nominal", BG)) as f:
        bg = f["fields"]
    if source != "nominal":
        def read(s):
            with np.load(run_path(folder/"Tol_v1", mesh, 6, s)) as f:
                if (f["identity"].item() != identity() or tuple(f["names"][0]) != BG or
                        f["state"] != s or f["mesh"] != mesh):
                    raise ValueError("Inconsistent original background")
                return f["fields"][0]
        bg += read(source)-read("nominal")
    scenarios = []
    for name in LABELS[source]:
        _, src, h, g, scale = SCENARIOS[name]
        if src != source or ALL_STATES[source][1] != h+g or scale != 1.:
            raise ValueError("Incompatible channel")
        scenarios.append(((h+g)/800, g/800, bg))
    return scenarios


def loadlib(directory, dev, mesh, state, digest):
    with np.load(blockfile(directory, dev, mesh, state)) as f:
        if (f["key"].item() != digest or f["state"] != state
                or f["m"] != mesh or np.any(f["flags"][:, :2])):
            raise ValueError("Library mismatch")
        return tuple(f[k] for k in ("S", "d", "B"))


def moves_for(cur, choices):
    cells, to = np.nonzero((choices != cur[None]).T)
    moves = np.unique(np.column_stack((cells, choices[to, cells])), axis=0)
    if len(moves) < max(RADII):
        raise ValueError("Insufficient design variables")
    return moves


def feasible_paths(cur, moves, values, deriv, safe, radii=RADII):
    """Update the minimax score after each group of four distinct substitutions."""
    selected = cur.copy()
    fit = values.copy()
    alive = np.ones(len(moves), dtype=bool)
    count, conflicts = 0, 0
    path = []
    for radius in radii:
        while count < radius:
            subset = np.flatnonzero(alive)
            if len(subset) == 0:
                raise ValueError("Exhausted feasible moves")
            scores = loss2(fit[:, None]+deriv[:, subset]).max(axis=0)
            end = min(count+4, radius)
            for k in subset[np.argsort(scores, kind="stable")]:
                if not alive[k]:
                    continue
                i, dest = moves[k]
                if not safe(selected, i, dest):
                    alive[k] = False
                    conflicts += 1
                    continue
                selected[i] = dest
                fit += deriv[:, k]
                alive[moves[:, 0] == i] = False
                count += 1
                if count == end:
                    break
        path.append((selected.copy(), np.sqrt(loss2(fit)), conflicts))
    return path


def adjacency(gate, keys, n=50):
    def safe(cur, i, dest):
        x, y = divmod(int(i), n)
        for a in range(max(x-1, 0), min(n, x+2)):
            for b in range(max(y-1, 0), min(n, y+2)):
                if (a != x or b != y) and not gate.safe(keys[dest], keys[cur[a*n+b]], a-x, b-y):
                    return False
        return True
    return safe


def run(task):
    root, dev, variant = task
    t0 = perf_counter()
    directory = surroundings(root, dev)
    micro, _, cap = archived_workflow(root)
    core, shell, outer = masks(geometry, dev)
    obsdata = (core.ravel(), outer.ravel(), target(cap, dev))
    with np.load(library(directory, dev)) as f:
        sid, params = f["sid"], f["params"]
        choices = f["choices"]
        if np.min(f["width"]) < 80.2 or np.any(choices[:, ~shell.ravel()] != int(f["bg"])):
            raise ValueError("Feature gate or background violation")
    digest = signature(sid, params)
    cur = choices[VARIANTS.index(variant)].copy()
    pair = unpack(cur, sid, params)
    start_key = geometry_id(*pair)
    gate = Filter(micro)
    keys = [gate.register(int(k), x) for k, x in zip(sid, params, strict=True)]
    safe = adjacency(gate, keys)
    references, offsets = {}, {}
    anchor = root/"anchors"
    if pending(anchor, {(dev, variant): pair}, MESHES, ("nominal",)):
        raise ValueError("Missing nominal MAC anchor")
    tsetup = perf_counter()-t0
    systems = [(m, s) for m in MESHES for s in TRAIN]
    labels = [f"M{m}/{l}" for m, s in systems for l in LABELS[s]]
    rows = []
    grids = []
    diagnostics = []
    libraries = {}
    for m, state in systems:
        lib = libraries[m, state] = loadlib(directory, dev, m, state, digest)
        references[m, state] = reference(root.parent, m, state)
        if state == "nominal":
            with np.load(location(anchor, m, state, (dev, variant))) as f:
                truth = f["fields"].reshape(-1, 2, 2)
            t = perf_counter()
            raw, diag = _global(list(zip(*(a[cur] for a in lib))), 50, 6)
            offsets[m] = truth-raw.reshape(-1, 2, 2)
            diagnostics.append((m, state, "anchor", diag["rel_res"], perf_counter()-t))

    def predict(ids, moves=None):
        values, tangent = [], []
        for m, s in systems:
            t = perf_counter()
            _, obs, der, residual = evaluate(libraries[m, s], ids, references[m, s], obsdata,
                                              moves=moves, offset=offsets[m])
            diagnostics.append((m, s, "adjoint" if moves is not None else "trial",
                                residual, perf_counter()-t))
            values.extend(obs)
            tangent.extend(der)
        return np.stack(values), np.array(tangent)

    for level in range(STAGES):
        start = perf_counter()
        moves = moves_for(cur, choices)
        values, deriv = predict(cur, moves)
        initial = np.sqrt(loss2(values))
        path = feasible_paths(cur, moves, values, deriv, safe)
        proposal_time = perf_counter()-start
        options = []
        for radius, (ids, estimate, clashes) in zip((0, *RADII), [(cur, initial, 0), *path], strict=True):
            actual = initial if radius == 0 else np.sqrt(loss2(predict(ids)[0]))
            key = geometry_id(*unpack(ids, sid, params))
            grids.append(ids)
            rows.append(dict(stage=level, moves=len(moves), radius=radius, key=key,
                             conflicts=clashes, tangent=estimate.tolist(), L=actual.tolist(),
                             worst=float(actual.max()), generation_seconds=proposal_time if radius == 0 else 0.))
            options.append((float(actual.max()), radius, ids))
        winner, radius, cur = min(options, key=lambda t: (t[0], t[1]))
        for row in rows[-len(options):]:
            row["chosen"] = row["radius"] == radius
        print(dev, variant, level, round(max(initial), 6), radius, round(winner, 6),
              round(perf_counter()-t0, 1), flush=True)
    result = unpack(cur, sid, params)
    output = root/f"search_{dev}_{variant}"
    meta = dict(device=dev, variant=variant, library=digest, start=start_key,
                final=geometry_id(*result), labels=labels, rows=rows, solves=diagnostics,
                seconds=perf_counter()-t0, setup_seconds=tsetup)
    persist(output.with_suffix(".npz"), sid=result[0], params=result[1], indices=grids)
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--devices", nargs="+", choices=ORDER, default=ORDER)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    root = args.root.resolve()
    archived_workflow(root)
    tasks = [(root, dev, v) for dev in args.devices for v in VARIANTS]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run, tasks))


if __name__ == "__main__":
    main()
