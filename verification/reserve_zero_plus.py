"""Post-hoc check of the second limiting branch for the Bridge complex-cloak plain trial.

The first matched challenge (plus2_random3) did not confirm that rejection.
Solve plus2 on the three historical trial designs. The two backgrounds and
incumbents already belong to the primary four-block verification plan.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from . import reserve_zero_mac as mac
from . import reserve_zero as z

DEVICE = "comp_cloak"
STATE = "plus2"


def cases(base):
    pairs = mac.load(mac.DATA/"bridge_shortlist.npz")
    root = base.with_name(base.name+"_zero")
    for arm in mac.ARMS:
        tag = arm+"_trial"
        pair = pairs[DEVICE, tag]
        for m in reversed(mac.MESHES):
            meta = mac.crit.meta_for(DEVICE, tag, m, pair)
            if meta["state"] != STATE or meta["geometry"] != (2., 0., 0.):
                raise ValueError("Unexpected supplementary process")
            yield mac.location(root, m, STATE, (DEVICE, tag)), pair, meta


def compute(base, workers):
    jobs = list(cases(base))
    if len(jobs) != 6:
        raise ValueError("Unexpected supplementary budget")
    with ProcessPoolExecutor(workers) as pool:
        tasks = []
        for path, pair, meta in jobs:
            if path.is_file():
                with np.load(path) as f:
                    mac.validate(f, meta)
            else:
                tasks.append(pool.submit(mac.crit.task, (path, pair, meta)))
        for task in tasks:
            task.result()


def publish(base):
    inputs, _ = z.inputs()
    refs = {}
    for (tag, _), (path, _, meta) in mac.cases(base):
        if meta["device"] == DEVICE and meta["state"] == STATE and tag in (mac.BG, "inc"):
            with np.load(path) as f:
                mac.validate(f, meta)
                refs[tag, meta["mesh"]] = 2*f["fields"]
    core, _, ext = mac.masks(mac.geometry, DEVICE)
    with np.load(mac.DATA/"bridge_observations.npz") as q:
        target = q[DEVICE+"__goal"]
    rows, costs = [], []
    for path, _, meta in cases(base):
        m, v = meta["mesh"], meta["tag"]
        pred = inputs[DEVICE, v, m, STATE]
        if pred["method"] != "prediction" or pred["key"] != meta["key"]:
            raise ValueError("Unmatched historical proposal")
        with np.load(path) as f:
            mac.validate(f, meta)
            u = 2*f["fields"]
            repeat, diff = "", ""
            if v == "zero_trial":
                # Its full-plate field is also present in the independent historical controls.
                root = base.with_name(base.name+"_critical")
                control = mac.location(root, m, STATE, (DEVICE, "buffer"))
                with np.load(control) as ref:
                    mac.validate(ref, dict(meta, tag="buffer"))
                    repeat = ref["field_sha256"].item()
                    diff = np.max(abs(f["fields"]-ref["fields"]))
                    if not diff < 1.e-10:
                        raise ArithmeticError("Inconsistent historical repeat")
            costs.append(dict(device=DEVICE, variant=v, mesh=m, key=meta["key"], state=STATE,
                              repeat_control_sha256=repeat, repeat_max_abs=diff,
                              residual=max(f["residuals"]), **{k: f[k].item() for k in
                              ("seconds", "sealed", "ndof", "nnz", "peak_mib", "field_sha256",
                               "identity", "map_sha256", "height_um", "gap_um", "drag", "samples")}))
        nominal = 2*mac.crit.fp.control(base.parent, m, "nominal")
        x, h = [mac.crit.fp.metrics(y, refs[mac.BG, m], nominal, core, ext, target)
                for y in (u, refs["inc", m])]
        # The complex cloak's F is its exterior error E.
        for q in (x, h):
            q["F"] = mac.function(DEVICE, q["E"], q["angle_deg"], q["gain"])
            z.response(DEVICE, q)
        dl, df = [z.velocity(STATE)*(x[k]-h[k]) for k in ("L", "F")]
        rows.append(dict(device=DEVICE, variant=v, mesh=m, key=pred["key"], scenario=STATE,
                         predicted_L=pred["DL"], predicted_F=pred["DF"], actual_L=dl, actual_F=df,
                         **{k: x[k] for k in (*mac.crit.fp.MODEL_DATA, "F", "Cxx", "Cxy", "Cyx", "Cyy")}))
    if len(rows) != 6 or len(costs) != 6:
        raise ValueError("Incomplete supplement")
    mac.write_table(mac.DATA/"reserve_zero_plus_direct.csv", rows)
    mac.write_table(mac.DATA/"reserve_zero_plus_mac.csv", costs)
    print("verified 6 supplementary MAC fields", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = p.parse_args()
    compute(args.base.resolve(), args.workers)
    publish(args.base.resolve())
