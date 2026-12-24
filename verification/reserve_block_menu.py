"""Exact R6 reference for every single and pair at the three adaptive cloak starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter
import time

if __name__ == "__main__":
    for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from .reserve_block_study import D, GOAL, TRAIN, SYSTEMS, GROUPS, GROUP, green, bl, describe
from .reserve_model import STARTS, folder, frozen, DATA, write_table
from .reserve_fields import field

SUBSETS = GROUP[:21]


def run(job):
    base, m, s = job
    origin = base.parent/"Bridge1"
    sid, params, _, menu, sig = bl.domain(base.parent/"Joint1", D)
    core, shell, outer = bl.masks(bl.geometry, D)
    obs = core.ravel(), outer.ravel(), GOAL
    refs = bl.refs(bl.background(base.parent, D, m, s), s)
    lib = bl.library(origin, D, m, s, sig, bl.signature(sid, params))
    index = [TRAIN.index((m, t)) for t in GROUPS[s]]
    results, costs = {}, []
    for name in STARTS:
        path = folder(base, "adaptive")
        x = path/f"run_{D}_{name}"
        meta = json.loads(x.with_suffix(".json").read_text(encoding="utf8"))
        np.testing.assert_allclose(meta["goal"], GOAL, atol=1.e-14, rtol=0.)
        with np.load(x.with_suffix(".npz")) as raw:
            anchor = raw["indices"][0]
        edits = np.asarray(meta["batch"]["edits"])
        if (len(set(edits[:, 0])) != 6 or any(t not in menu[:, p] or anchor[p] == t for p, t in edits)
                or meta["rows"][0]["key"] != bl.geometry_id(*bl.unpack(anchor, sid, params))
                or meta["rows"][0]["key"] != bl.geometry_id(*frozen()[D, name])):
            raise ValueError("Stale center or edits")
        truth = field(path, D, name, frozen()[D, name], m, s).reshape(-1, 2, 2)
        cur = bl.ids_for(anchor, s, shell.ravel(), len(sid))
        start = perf_counter()
        u, update, residual, columns = green(lib, cur, edits)
        z, rel = [], []
        for seq in SUBSETS:
            value, _, info = update(seq)
            rel.append(info["joint_residual"])
            z.append([describe(truth+(value-u), bg, h, gap, *obs, False)[0] for h, gap, bg in refs])
        z = np.asarray(z)
        duration = perf_counter()-start
        for j, chosen in enumerate(meta["batch"]["picked"]):
            direct = np.asarray(meta["rows"][8+j]["z"])[index]
            np.testing.assert_allclose(z[chosen], direct, atol=1.e-9, rtol=0.)
        results[name] = z, edits
        costs.append(dict(mesh=m, wall=s, start=name, key=meta["rows"][0]["key"], columns=columns,
                          residual=residual, joint_residual=max(rel), seconds=duration))
        print(m, s, name, duration, flush=True)
        del update
    return index, results, costs


def solve(base, workers, wait):
    for name in STARTS:
        marker = folder(base, "adaptive")/f"run_{D}_{name}.json"
        while not marker.exists():
            if not wait:
                raise FileNotFoundError(marker)
            time.sleep(10)
    bank = {v: np.empty((21, len(TRAIN), 7)) for v in STARTS}
    seen, ledger = [], []
    with ProcessPoolExecutor(workers) as pool:
        for ix, results, costs in pool.map(run, [(base, m, s) for m, s in SYSTEMS]):
            for v in STARTS:
                z, edits = results[v]
                bank[v][:, ix] = z
                np.testing.assert_equal(edits, bank.setdefault("edits_"+v, edits))
            ledger.extend(costs)
            seen.extend(ix)
    if sorted(seen) != list(range(len(TRAIN))) or len(ledger) != 30:
        raise ArithmeticError("Incomplete reference")
    np.savez_compressed(DATA/"reserve_block_menu.npz", **bank)
    write_table(DATA/"reserve_block_menu.csv", ledger)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("output/Reserve1"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    solve(args.base.resolve(), args.workers, args.wait)
