"""Exact two-grid R6 replay and matched 53-state evaluation of functional designs.

Each selected layout lives in ROOT/best_DEVICE.npz under the robust tag.
Use --phase archive after the full MAC checks and geometry audit have finished.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np
from . import fab_panel as fp
from . import fab_replay as fr
from . import joint_replay as jr
from .fab_qa import STATES, FLOOR, STRICT_EPS_UM
from .joint_panel import ALIAS, TRAIN, OBS, normalize
from .joint_select import PAIRED


HISTORY = {"Joint1": ("joint_winners", "joint_replay"),
           "JointB": ("joint_secondary", "joint_secondary_replay"),
           "Fab1": ("fab_winners", "fab_replay")}
COUNTS = ("joint_main", "joint_secondary", "joint_catalog")
SOURCES = (*fr.UNIFORM, *fr.SPATIAL)


@lru_cache(maxsize=None)
def previous(origin):
    archive, log = HISTORY[origin]
    layouts = fr.winners(fp.DATA/(archive+".npz"))
    rows = fp.read(fp.DATA/(log+".csv"))
    index = {(q["device"], int(q["mesh"]), q["source"]): q for q in rows}
    expected = {(dev, m, s) for dev, _ in layouts for m in fr.MESHES for s in SOURCES}
    if len(index) != len(rows) or set(index) != expected:
        raise ValueError("Incomplete predecessor replay")
    for (dev, _), pair in layouts.items():
        key = fr.geometry_id(*pair)
        if any(q["key"] != key for q in rows if q["device"] == dev):
            raise ValueError("Inconsistent predecessor archive")
    return layouts, index


def previous_path(job, origin):
    return fr.path_for(job.fab.parent/origin/job.root.name, job.mesh, job.state)


def matching(job, key):
    for origin in HISTORY:
        if previous_path(job, origin).is_file():
            row = previous(origin)[1][job.dev, job.mesh, job.state]
            if row["key"] == key:
                return origin
    return ""


def signed(job, origin):
    layouts, records = previous(origin)
    name = job.dev, "robust"
    old = {name: layouts[name]}
    keys = fr.layout_ids(old)[0]
    with np.load(previous_path(job, origin), allow_pickle=False) as f:
        data = dict(f)
    fr.validate(data, fr.metadata(job.mesh, job.state, old, len(keys), job.digest))
    if data["sha256"].item() != records[job.dev, job.mesh, job.state]["checksum"]:
        raise ValueError("Published channel checksum mismatch")
    return keys, data


def initial_blocks(job, keys):
    """Feed exact previous blocks to joint_replay.assemble in the requested key order."""
    slots = [None]*len(keys)
    counts = dict.fromkeys(COUNTS, 0)
    if job.state in fr.KEEP:
        for origin, column in zip(HISTORY, (*COUNTS[:2], "fab"), strict=True):
            if None in slots and previous_path(job, origin).is_file():
                n = jr.take(keys, slots, *signed(job, origin))
                if column != "fab":
                    counts[column] = n
    base = job.fab.parent/"Joint1"
    file = jr.blockfile(base, job.dev, job.mesh, job.state)
    if None in slots and job.state in jr.TRAIN and file.is_file():
        with np.load(jr.library(base, job.dev), allow_pickle=False) as cat:
            sid, params = cat["sid"], cat["params"]
        row, = [q for q in fp.read(fp.DATA/"joint_domains.csv") if q["device"] == job.dev]
        signature = jr.signature(sid, params)
        with np.load(file, allow_pickle=False) as f:
            if (row["digest"] != signature or f["key"].item() != signature
                    or f["state"].item() != job.state or int(f["m"]) != job.mesh):
                raise ValueError("Stale Joint1 library")
            domain = [(int(k), p.tobytes()) for k, p in zip(sid, params, strict=True)]
            counts["joint_catalog"] = jr.take(keys, slots, domain, f, ("S", "d", "B", "flags"))
    indices = [i for i, block in enumerate(slots) if block is not None]
    if not indices:
        return None, counts
    cache = {k: np.stack([slots[i][j] for i in indices]) for j, k in enumerate(fr.LIBRARY)}
    return ([keys[i] for i in indices], cache), counts


def validate(data, meta):
    jr.validate(data, meta)
    if any(int(data[k]) < 0 or data[k] != int(data[k]) for k in (*COUNTS, *OBS)):
        raise ValueError("Invalid replay counts")
    if (sum(int(data[k]) for k in COUNTS) > int(data["reused_domain"])
            or int(data["shared_wall"]) > int(data["fresh_solves"])):
        raise ValueError("Incorrect replay accounting")
    origin = str(data["origin"])
    if origin:
        if origin not in HISTORY:
            raise ValueError("Unexpected whole-field source")
        dev = meta["names"][0][0]
        row = previous(origin)[1][dev, meta["mesh"], meta["state"]]
        if row["key"] != meta["keys"][0] or row["checksum"] != data["sha256"]:
            raise ValueError("Incorrect whole-field provenance")
    if int(data["reused_whole"]) != int(bool(origin)):
        raise ValueError("Missing whole-field provenance")


def run(job, shared=False):
    t = perf_counter()
    keys, ids = fr.layout_ids(job.layouts)
    meta = fr.metadata(job.mesh, job.state, job.layouts, len(keys), job.digest)
    if job.file.is_file():
        with np.load(job.file, allow_pickle=False) as f:
            validate(dict(f), meta)
        return
    origin = matching(job, meta["keys"][0])
    if origin:
        _, data = signed(job, origin)
        data.update(dict.fromkeys((*OBS, *COUNTS), 0))
        data["reused_whole"] = 1
    else:
        old, counts = initial_blocks(job, keys)
        data = jr.assemble(job, meta, keys, ids, old, shared)
        # The inherited assembler counts all injected blocks as Fab1.
        data["reused_fab"] -= sum(counts.values())
        data["reused_domain"] += sum(counts.values())
        data.update(counts)
    data.update(origin=origin, seconds=perf_counter()-t)
    validate(data, meta)
    if fr.fingerprint() != job.digest:
        raise ValueError("Replay operator changed during execution")
    fr.persist(job.file, **data)
    print(job.dev, job.file.name, origin or "solve", "new", data["new_blocks"],
          round(data["seconds"], 3), flush=True)


def initialize(folder):
    # A worker only ever imports one pinned V6 package for one device.
    fr.archived_workflow(folder)


def replay(root, dev, workers, phase="both"):
    folder = root/f"replay_{dev}"
    folder.mkdir(exist_ok=True, parents=True)
    layouts = fr.winners(root/f"best_{dev}.npz", [dev])
    key = fr.geometry_id(*layouts[dev, "robust"])
    digest = fr.fingerprint()
    groups, singles, spatial = {}, [], []
    sources = {"uniform": fr.UNIFORM, "spatial": fr.SPATIAL, "both": SOURCES}[phase]
    for s in sources:
        for m in reversed(fr.MESHES):
            j = jr.Job(folder, root.parent/"Fab1", root.parent/"Tol_v1", layouts, m, s, digest)
            if j.file.is_file() or matching(j, key):
                run(j)
            elif s in fr.SPATIAL:
                spatial.append(j)
            elif s in jr.TRAIN or s in fr.KEEP:
                singles.append(j)
            else:
                groups.setdefault(jr.wall_file(j), []).append(j)
    if not (singles or spatial or groups):
        return
    with ProcessPoolExecutor(workers) as pool:
        pool.submit(initialize, folder).result()
        waiting = {pool.submit(jr.prepare_wall, g[0]): g for g in groups.values() if len(g) > 1}
        singles.extend(g[0] for g in groups.values() if len(g) == 1)
        pending = [pool.submit(run, j) for j in singles]
        for task in as_completed(waiting):
            task.result()
            pending.extend(pool.submit(run, j, True) for j in waiting[task])
        for task in pending:
            task.result()
        list(pool.map(run, spatial))


def annotate(root, traces, devices):
    digest = fr.fingerprint()
    by_name = {}
    for dev in devices:
        layouts = fr.winners(root/f"best_{dev}.npz", [dev])
        by_name[dev] = layouts, len(fr.layout_ids(layouts)[0])
    seen = set()
    for q in traces:
        d, m, s = q["device"], q["mesh"], q["source"]
        layouts, n = by_name[d]
        job = jr.Job(root/f"replay_{d}", root.parent/"Fab1", root.parent/"Tol_v1", layouts, m, s, digest)
        with np.load(job.file, allow_pickle=False) as f:
            data = dict(f)
        validate(data, fr.metadata(m, s, layouts, n, digest))
        if q["checksum"] != data["sha256"].item():
            raise ValueError("Source changed while assembling the panel")
        q.update({k: int(data[k]) for k in (*OBS, *COUNTS)})
        q.update(origin=str(data["origin"]), wall_s=0.)
        if q["shared_wall"] and jr.wall_file(job) not in seen:
            q["wall_s"] = float(jr.read_wall(job)["seconds"])
            seen.add(jr.wall_file(job))


def check_qa(rows, keys):
    qa = {}
    for q in rows:
        d = q["device"]
        if d not in keys or q["layout_sha256"] != keys[d]:
            continue
        name = d, "robust", q["geometry"]
        widths = [float(q[k]) for k in ("h_min_um", "g_min_um")]
        if (not np.isfinite(widths).all() or int(q["qa_ok"]) != 1 or int(q["strict_ok"]) != 1
                or min(widths) < FLOOR-STRICT_EPS_UM):
            raise ValueError("Infeasible layout")
        if name in qa and any(qa[name][k] != q[k] for k in ("h_min_um", "g_min_um")):
            raise ValueError("Conflicting geometry records")
        qa[name] = q
    if set(qa) != {(d, "robust", g) for d in keys for g in STATES}:
        raise ValueError("Missing signed geometry checks")
    return qa


def extend(rows, direct, keys):
    """Preserve the historical nine supported states. Add a ten-state sensitivity view."""
    lookup = {}
    for q in direct:
        d, m, s = q["device"], int(q["mesh"]), q["scenario"]
        if d not in keys or q["key"] != keys[d] or s not in TRAIN:
            continue
        plane = fp.SCENARIOS[s][1]
        if "source" in q and (q["source"] not in fp.DIRECT or fp.SCENARIOS[q["source"]][1] != plane):
            raise ValueError("Inconsistent direct source")
        vals = {k: float(q[k]) for k in fp.MODEL_DATA}
        if not np.isfinite(list(vals.values())).all() or lookup.setdefault((d, m, s), vals) != vals:
            raise ValueError("Invalid or conflicting direct measurements")
    if set(lookup) != {(d, m, s) for d in keys for m in fr.MESHES for s in TRAIN}:
        raise ValueError("Incomplete training channels")
    table = {(r["device"], int(r["mesh"]), r["scenario"]): normalize(r) for r in rows}
    if len(rows) != len(table) or set(table) != {(d, m, s) for d in keys for m in fr.MESHES for s in fp.STRESS}:
        raise ValueError("Incomplete guarded panel")
    for (d, m, s), q in table.items():
        group, src, h, g, _ = fp.SCENARIOS[s]
        profile = src if src in fr.SPATIAL else fr.ALL_STATES[src][0]
        if ((q["group"], q["geometry"], q["height_um"], q["gap_um"]) != (group, profile, h, g)
                or q["key"] != keys[d] or not q["strict"] or not q["qa"] or q["method"] != fp.kind(s)
                or not np.isfinite([q[a+k] for k in fp.MODEL_DATA for a in ("", "estimate_")]).all()):
            raise ValueError("Invalid observation")
        nominal = table[d, m, "nominal"]
        q.update(variant="guard", dP_pct=100*(q["dP_Pa"]/nominal["dP_Pa"]-1), delta_L=q["L"]-nominal["L"])
        for k in fp.MODEL_DATA:
            if s in TRAIN and s != ALIAS and abs(lookup[d, m, s][k]-q[k]) > 1.e-9:
                raise ArithmeticError("Direct metrics disagree")
            q[k+"_extra"] = lookup[d, m, s][k] if s == ALIAS else q[k]
    return list(table.values())


def archive(root, devices, out, qa_path=None, direct_path=None):
    keys = {d: fr.geometry_id(*fr.winners(root/f"best_{d}.npz", [d])[d, "robust"]) for d in devices}
    qa = check_qa(fp.read(qa_path or out/"guard_winner_qa.csv"), keys)
    cap = fr.archived_workflow(root/"trials")[2]
    raw, traces = fp.winner_panel(root, cap, devices, qa)
    annotate(root, traces, devices)
    rows = extend(raw, fp.read(direct_path or out/"guard_direct.csv"), keys)
    # Recompute the additional supported state from its own full-array plane.
    _, plane, h, gap, _ = fp.SCENARIOS[ALIAS]
    other = fp.SCENARIOS[PAIRED]
    if plane != other[1] or h+gap != sum(other[2:4]):
        raise ValueError("Incompatible channel alias")
    for q in rows:
        if q["scenario"] != ALIAS:
            continue
        d, m = q["device"], q["mesh"]
        core, _, outer = fp.masks(fp.geometry, d)
        with np.load(fp.location(root/"checks", m, PAIRED, (d, "robust")), allow_pickle=False) as f:
            u, b = (fp.couple(x, (h+gap)/800., gap/800.) for x in (f["fields"], fp.control(root.parent, m, PAIRED)))
        confirm = fp.metrics(u, b, 2*fp.control(root.parent, m, "nominal"), core, outer, fp.target(cap, d))
        if any(abs(confirm[k]-q[k+"_extra"]) > 1.e-9 for k in fp.MODEL_DATA):
            raise ArithmeticError("Additional supported state differs from the full-array plane")
    out.mkdir(exist_ok=True, parents=True)
    fp.write_table(out/"guard_panel.csv", rows)
    fp.write_table(out/"guard_replay.csv", traces)
    print("observations", len(rows), "channels", len(traces), "new", sum(q["fresh_solves"] for q in traces))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--devices", nargs="+", choices=fp.ORDER, default=fp.ORDER)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--phase", choices=("both", "uniform", "spatial", "archive"), default="both")
    p.add_argument("--out", type=Path, default=fp.DATA)
    p.add_argument("--qa", type=Path)
    p.add_argument("--direct", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    if len(set(args.devices)) != len(args.devices) or args.workers < 1:
        p.error("Expected unique device names and positive workers")
    if root.name.lower() in {k.lower() for k in (*HISTORY, "Tol_v1", "Tol_direct", "Tol_cloak40", "Tol_joint")}:
        p.error("Select a separate output directory")
    if args.phase == "archive":
        archive(root, args.devices, args.out, args.qa, args.direct)
    else:
        for dev in args.devices:
            replay(root, dev, args.workers, args.phase)


if __name__ == "__main__":
    main()
