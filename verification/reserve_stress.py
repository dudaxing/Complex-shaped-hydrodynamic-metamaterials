"""Post-selection stress tests of the two active predicted constraints per device."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
import time
import numpy as np
from reproduction import geometry
from .reserve_critical import (designs, BG, masks, fp, geometry_id, archived_workflow, task, pattern,
                               GEOMETRY, SAMPLES, map_digest, specification, location, assemble,
                               _connected, solve, _hash, persist, validate, fingerprint, function)
from .reserve_analysis import ORDER, DATA, MESHES, records, write_table, VARIANTS

# Each pair was locked using reserve_checked (20 supported plus 37 predicted).
ACTIVE = dict(comp_conc=("mix_minus_1640_80", "mix_outer"),
              circ_cloak=("mix_minus_1640_80", "mix_inner"),
              comp_cloak=("minus2_random2", "shrink50"),
              circ_conc=("minus2_random0", "height1640"),
              circ_rot=("plus2_random2", "mix_minus"),
              comp_rot=("mix_inner", "plus2_random3"))
# Separate falsification of two rejections. Never feed this partial test to either front.
EXTRA = dict(comp_conc=(BG, "inc", "elite", "adaptive_trial"),
             comp_cloak=(BG, "inc", "elite", "adaptive_refine", "tangent_refine"))


def spatial(s):
    return fp.SCENARIOS[s][0] == "spatial"


def offsets(d, s):
    if spatial(s):
        sign, mode = s.split("_")
        if sign not in ("plus2", "minus2") or not mode.startswith("random"):
            raise ValueError(s)
        return (2 if sign == "plus2" else -2)*pattern(mode, d)
    return np.full((50, 50), specification(s)["geometry"][0], int)


def metadata(d, tag, s, m, pair):
    identity = fingerprint()
    h, g = fp.SCENARIOS[s][2:4]
    if spatial(s):
        if (h, g) != (1600, 0) or set(np.unique(offsets(d, s))) != {-2, 2}:
            raise ValueError("Changed spatial geometry")
        spec = dict(height_um=h, gap_um=g, samples=SAMPLES, drag=3.)
        digest = hashlib.sha256(identity.encode())
        for f in (__file__, Path(__file__).with_name("tol_extra.py"), Path(__file__).with_name("coop_shell.py")):
            digest.update(Path(f).read_bytes().replace(b"\r\n", b"\n"))
        identity = digest.hexdigest()
    else:
        spec = specification(s)
        if (spec["height_um"], spec["gap_um"]) != (h,g):
            raise ValueError("Depth changed")
    return dict(device=d, tag=tag, mesh=m, state=s, key=geometry_id(*pair), identity=identity,
                map_sha256=map_digest(offsets(d, s)), **spec)


def check_active():
    winners = {q["device"]: q["variant"] for q in records("outcomes")
               if q["stage"] == "panel" and q["arm"] == "union"}
    checked = records("checked")
    for d in ORDER:
        pool = [q for q in checked if q["device"] == d and q["variant"] == winners[d]
                and q["method"] == "prediction"]
        tests = tuple(max(pool, key=lambda q: float(q[k]))["scenario"] for k in ("upper_L", "upper_F"))
        if tests != ACTIVE[d] or len(pool) != 74 or "expand50" in tests:
            raise ValueError("Unexpected ranking of unverified conditions")


def cases(base):
    root = base.with_name(base.name+"_stress")
    check_active()
    for d, states in ACTIVE.items():
        pairs = {**designs(base, d, True), **designs(base, d, False)}
        for s in (*states, *(("expand50",) if d in EXTRA else ())):
            for tag in (EXTRA[d] if s == "expand50" else (BG, *VARIANTS)):
                pair = pairs[d, tag]
                for m in reversed(MESHES):
                    meta = metadata(d, tag, s, m, pair)
                    yield location(root, m, s, (d, tag)), pair, meta


def random_map(job):
    from .tol_geometry import ProcessWall
    path, pair, meta = job
    micro = archived_workflow(path.parent)[0]
    start = time.perf_counter()
    walls = {i: ProcessWall(micro, *GEOMETRY[name], samples=SAMPLES)
             for i, name in enumerate(("minus2", "plus2"))}
    raw = offsets(meta["device"], meta["state"])
    grids = assemble(walls, pair, meta["mesh"], (raw == 2).astype(int))
    sealed = _connected(grids)
    result = solve(grids, meta["mesh"], meta["drag"])
    if meta != metadata(meta["device"], meta["tag"], meta["state"], meta["mesh"], pair):
        raise ValueError("Inputs changed")
    result.update(meta, seconds=time.perf_counter()-start, sealed=sealed, field_sha256=_hash(result["fields"]))
    validate(result, meta)
    persist(path, **result)
    print("done", path.name, round(result["seconds"], 2), result["ndof"], flush=True)


def compute(base, workers):
    jobs = list(cases(base))
    if len({j[0] for j in jobs}) != len(jobs) or len(jobs) != 258:
        raise ValueError("Unbalanced post-selection checks")
    archived_workflow(jobs[0][0].parent)
    with ProcessPoolExecutor(workers) as pool:
        queue = []
        for job in jobs:
            path, _, meta = job
            if path.exists():
                with np.load(path) as f:
                    validate(f, meta)
            else:
                queue.append(pool.submit(random_map if spatial(meta["state"]) else task, job))
        for future in as_completed(queue):
            future.result()


def publish(base):
    rows, calls, bg = [], [], {}
    nominal = {m: fp.control(base.parent, m, "nominal") for m in MESHES}
    with np.load(DATA/"bridge_observations.npz") as z:
        goals = {d: z[d+"__goal"] for d in ORDER}
    for path, _, meta in cases(base):
        d, tag, m, s = (meta[k] for k in ("device", "tag", "mesh", "state"))
        h, g = meta["height_um"], meta["gap_um"]
        with np.load(path) as f:
            validate(f, meta)
            calls.append(dict(device=d, variant=tag, mesh=m, key=meta["key"], state=s,
                              residual=max(f["residuals"]), **{k: f[k].item() for k in
                              ("seconds", "sealed", "ndof", "nnz", "peak_mib", "field_sha256",
                               "identity", "map_sha256", "height_um", "gap_um", "drag", "samples")}))
            u = fp.couple(f["fields"], (h+g)/800., g/800.)
        if tag == BG:
            bg[d, m, s] = u
            continue
        core, _, ext = masks(geometry, d)
        row = fp.metrics(u, bg[d, m, s], 2*nominal[m], core, ext, goals[d])
        rows.append(dict(device=d, variant=tag, mesh=m, key=meta["key"], scenario=s,
                         b=.5*np.hypot(row["Cxx"]-row["Cyy"], row["Cxy"]+row["Cyx"]),
                         F=function(d, row["E"], row["angle_deg"], row["gain"]),
                         **{k: row[k] for k in (*fp.MODEL_DATA, "Cxx", "Cxy", "Cyx", "Cyy")}))
    if (len(rows), len(calls), len(bg)) != (230, 258, 28):
        raise ValueError("Incomplete follow-up")
    write_table(DATA/"reserve_stress.csv", rows)
    write_table(DATA/"reserve_stress_mac.csv", calls)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--phase", choices=("solve", "publish", "all"), default="all")
    args = p.parse_args()
    if args.phase != "publish":
        compute(args.base.resolve(), args.workers)
    if args.phase != "solve":
        publish(args.base.resolve())
