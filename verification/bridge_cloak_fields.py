"""Four independently switched edits of the frozen circular cloak. No MAC solves."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from . import fab_replay as fr
from .coop_model import DATA, MESHES, frozen, load
from .floor_cloak_fields import fingerprint
from .joint_replay import Job, recover, take
from .neighbor_fields import archived_workflow, geometry_id, persist
from .tol_flow import layout_ids

DEVICE = "circ_cloak"
ROOT = Path("output/BridgeCloak")
BITS = {1: (563,), 2: (1936,), 4: (1783, 1784), 8: (632, 682)}
ANCHORS = {0: "full", 3: "fixed_refine", 4: "coop_trial", 12: "coop_refine"}
CHANNELS = ("nominal", "plus5", "mix_plus_1640", "plus2_shell",
            "minus5", "mix_minus_1560", "mix_minus_1640")


def layouts():
    full = frozen()[DEVICE, "full"]
    proposals = load(DATA/"coop_shortlist.npz")
    cases = {}
    for mask in range(16):
        a, b = (x.copy() for x in full)
        for bit, cells in BITS.items():
            if mask & bit:
                src = proposals[DEVICE, ANCHORS[3 if bit < 4 else 12]]
                for c in cells:
                    i = divmod(c, 50)
                    a[i], b[i] = src[0][i], src[1][i]
        cases[mask] = a, b
    if len({geometry_id(*p) for p in cases.values()}) != 16:
        raise ArithmeticError("Duplicate intervention")
    for bit, name in ANCHORS.items():
        if bit and geometry_id(*cases[bit]) != geometry_id(*proposals[DEVICE, name]):
            raise ValueError("Frozen edit changed")
    return cases


def setup(root, mesh, channel, specs, keys, ids):
    corrected = dict(ids)
    if channel == "plus2_shell":
        # Previously saved replay libraries contain exact per-tile arrays.
        old = load(DATA/"coop_shortlist.npz")
        group = {(DEVICE, a+"_"+t): old[DEVICE, a+"_"+t] for a in ("coop", "fixed", "peak")
                 for t in ("trial", "refine")}
        old_keys = layout_ids(group)[0]
        sets = []
        for name in ("nominal", "plus2"):
            with np.load(fr.path_for(root.parent/"Coop1"/("replay_"+DEVICE), mesh, name)) as f:
                data = dict(f)
            fr.validate(data, fr.metadata(mesh, name, group, len(old_keys), fr.fingerprint()))
            slots = [None]*len(keys)
            if take(keys, slots, old_keys, data) != len(keys):
                raise ValueError("Incomplete mixed-wall library")
            sets.extend(slots)
        offsets = fr.pattern("shell", DEVICE).ravel()*len(keys)
        corrected = {i: v+offsets for i, v in ids.items()}
        return sets, corrected, 0
    job = Job(root.parent/"Joint1"/("replay_"+DEVICE), root.parent/"Fab1", root.parent/"Tol_v1",
              {(DEVICE, "robust"): specs[0]}, mesh, channel, "")
    blocks, _ = recover(job, keys)
    missing = [i for i, v in enumerate(blocks) if v is None]
    if missing:
        meta = fr.metadata(mesh, channel, job.layouts, len(keys), fr.fingerprint())
        micro = archived_workflow(root)[0]
        new, _ = fr.uniform_blocks(micro, [keys[i] for i in missing], meta)
        for i, block in zip(missing, new, strict=True):
            blocks[i] = block
    return blocks, corrected, len(missing)


def run(job):
    root, mesh = job
    specs = layouts()
    keys, ids = layout_ids(specs)
    for src in CHANNELS:
        path = root/f"{DEVICE}_{mesh}_{src}.npz"
        signature = fingerprint(DEVICE, mesh, src, specs)
        if path.is_file():
            with np.load(path) as f:
                if f["signature"].item() != signature:
                    raise ValueError("Stale field cache")
            continue
        start = perf_counter()
        blocks, indices, fresh = setup(root, mesh, src, specs, keys, ids)
        flags = np.stack([p[3] for p in blocks])
        if np.any(flags[:, :2]):
            raise ValueError("Clipped trace")
        load_s = perf_counter()-start
        rows = []
        for k, code in indices.items():
            t = perf_counter()
            u, q = fr.op._global([blocks[i] for i in code], 50, 6)
            rows.append((u, q["rel_res"], q["flux_res"], q["reciprocity"],
                         flags[code, 2].sum(), perf_counter()-t))
        values = dict(zip(("fields", "residual", "flux", "reciprocity", "sealed", "seconds"),
                          zip(*rows), strict=True))
        persist(path, **values, read_s=load_s, nblocks=len(blocks), fresh=fresh,
                field_sha=hashlib.sha256(np.stack(values["fields"]).tobytes()).hexdigest(),
                signature=signature)
        print(mesh, src, len(blocks), fresh, round(perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = p.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run, [(args.root.resolve(), m) for m in MESHES]))
