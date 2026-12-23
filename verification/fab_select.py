"""Reanchor each finalist on both meshes before comparing to the feasible starts."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from reproduction import geometry
from .fab_adjoint import evaluate, loss2
from .fab_catalog import TRAIN, MESHES, library, signature
from .fab_generate import ORDER, VARIANTS, load, save
from .fab_mac import pending
from .fab_search import surroundings, unpack, reference, loadlib, LABELS
from .neighbor_fields import archived_workflow, geometry_id, masks, target
from .tol_direct import location
from .tol_response import write_table


def pack(root, devices):
    layouts = {}
    for dev in devices:
        for variant in VARIANTS:
            path = root/f"search_{dev}_{variant}"
            trace = json.loads(path.with_suffix(".json").read_text())
            with np.load(path.with_suffix(".npz")) as f:
                pair = f["sid"], f["params"]
            if geometry_id(*pair) != trace["final"]:
                raise ValueError("Stale finalist")
            layouts[dev, variant] = pair
    return layouts


def rerank(root, dev, layouts):
    directory = surroundings(root, dev)
    starts = load(directory/"project.npz")
    cap = archived_workflow(root)[2]
    core, _, outer = masks(geometry, dev)
    obsdata = (core.ravel(), outer.ravel(), target(cap, dev))
    with np.load(library(directory, dev)) as f:
        sid, params = f["sid"], f["params"]
        choices = f["choices"]
    stamp = signature(sid, params)
    if pending(root/"trials", {(dev, v): layouts[dev, v] for v in VARIANTS}, MESHES, ("nominal",)):
        raise ValueError("Missing refreshed anchors")
    pool, rows = {}, []
    inputs = {}
    for v in VARIANTS:
        path = root/f"search_{dev}_{v}"
        info = json.loads(path.with_suffix(".json").read_text())
        win = [q for q, row in enumerate(info["rows"]) if row["chosen"]][-1]
        with np.load(path.with_suffix(".npz")) as f:
            cur = f["indices"][win]
        if geometry_id(*unpack(cur, sid, params)) != info["final"] or stamp != info["library"]:
            raise ValueError("Changed search result")
        inputs[v] = info, cur, info["rows"][win]["L"]
    for m in MESHES:
        offsets = {}
        for s in TRAIN:
            lib = loadlib(directory, dev, m, s, stamp)
            ref = reference(root.parent, m, s)
            for v in VARIANTS:
                info, cur, priori = inputs[v]
                t = perf_counter()
                raw, _, _, res = evaluate(lib, cur, ref, obsdata)
                if s == "nominal":
                    with np.load(location(root/"trials", m, s, (dev, v))) as f:
                        offsets[v] = f["fields"].reshape(-1, 2, 2)-raw
                from .fab_adjoint import describe
                vals = [describe(raw+offsets[v], bg, depth, gap, *obsdata, False)[0]
                        for depth, gap, bg in ref]
                elapsed = perf_counter()-t
                for j, label in enumerate(LABELS[s]):
                    i = info["labels"].index(f"M{m}/{label}")
                    initial = float(info["rows"][0]["L"][i])
                    loss = float(np.sqrt(loss2(vals[j])))
                    for phase, x in (("project", initial), ("trial", loss)):
                        pool[phase, v] = max(pool.get((phase, v), 0.), x)
                    rows.append(dict(device=dev, variant=v, mesh=m, scenario=label, key=info["final"],
                                     initial_key=info["start"], project=initial, predicted=priori[i],
                                     refreshed=loss, seconds=elapsed if j == 0 else 0., residual=res))
            del lib
    phase, variant = min(pool, key=lambda k: (pool[k], k))
    for row in rows:
        row["selected_phase"], row["selected_variant"] = phase, variant
    final = (starts if phase == "project" else layouts)[dev, variant]
    print(dev, phase, variant, pool[phase, variant], sorted(pool.items(), key=lambda x:x[1]), flush=True)
    return final, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=("pack", "rank"))
    p.add_argument("--devices", nargs="+", choices=ORDER, default=ORDER)
    args = p.parse_args()
    root = args.root.resolve()
    layouts = pack(root, args.devices)
    for d in args.devices:
        if args.phase == "pack":
            save(root/f"trial_{d}.npz", {k: x for k, x in layouts.items() if k[0] == d})
        else:
            final, table = rerank(root, d, layouts)
            save(root/f"best_{d}.npz", {(d, "robust"): final})
            write_table(root/f"rank_{d}.csv", table)


if __name__ == "__main__":
    main()
