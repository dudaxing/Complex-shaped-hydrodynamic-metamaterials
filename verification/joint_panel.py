"""Pair each frozen joint winner with its predecessor and old paper layouts.

Selection uses three direct sources. The main 53-case metric retains the old
five-direct, four-gap and 44-prediction protocol. The additional direct alias
is included in the ten-supported-case sensitivity column for both new arms.
"""
import argparse
from pathlib import Path
import numpy as np
from .fab_panel import (winner_panel, read, DIRECT, SUPPORTED, MODEL_DATA,
                        STRESS, MILD, DATA, archived_workflow, MESHES, path_for)
from .fab_generate import ORDER, VARIANTS
from .joint_search import CASES
from .joint_replay import validate
from .fab_replay import metadata, fingerprint
from .fab_generate import load
from .tol_flow import layout_ids
from .tol_response import write_table

TRAIN = tuple(dict.fromkeys(s for _, s in CASES))
ALIAS = "mix_minus_1640_0"
OBS = ("new_blocks", "reused_fab", "reused_domain", "reused_tol", "reused_whole", "fresh_solves", "shared_wall")


def annotate(root, traces, devs):
    digest = fingerprint()
    for d in devs:
        layouts = load(root/f"best_{d}.npz")
        n = len(layout_ids(layouts)[0])
        folder = root/f"replay_{d}"
        seen = set()
        for q in traces:
            if q["device"] != d:
                continue
            m, src = q["mesh"], q["source"]
            with np.load(path_for(folder, m, src), allow_pickle=False) as f:
                data = dict(f)
            validate(data, metadata(m, src, layouts, n, digest))
            q.update({k: int(data[k]) for k in OBS})
            q["wall_s"] = 0.
            if q["shared_wall"]:
                from .tol_response import ALL_STATES
                profile = ALL_STATES[src][0]
                if (m, profile) not in seen:
                    with np.load(folder/"walls"/f"M{m}_{profile}.npz") as f:
                        q["wall_s"] = float(f["seconds"])
                    seen.add((m, profile))


def normalize(q):
    return dict(**{k: q[k] for k in ("device", "variant", "scenario", "key", "group", "geometry", "method")},
                **{k: int(q[k]) for k in ("mesh", "qa", "strict", "height_um", "gap_um")},
                **{k: float(q[k]) for k in ("width_um", "clearance_um", *MODEL_DATA,
                                            *["estimate_"+t for t in MODEL_DATA])})


def report(new, direct, devices):
    history = [normalize(q) for q in read(DATA/"fab_panel.csv") if q["device"] in devices]
    panel = [*history, *[dict(normalize(q), variant="joint") for q in new]]
    ref = {(q["device"], q["key"], int(q["mesh"]), q["scenario"]): q for q in direct}
    if len(ref) != len(devices)*40:
        raise ValueError("Incomplete four-arm direct scores")
    table = {(q["device"], q["variant"], q["mesh"], q["scenario"]): q for q in panel}
    if len(table) != len(devices)*5*2*len(STRESS) or len(table) != len(panel):
        raise ValueError("Invalid matched panel")
    summaries, families = [], []
    for dev in devices:
        for variant in (*VARIANTS, "robust", "joint"):
            rows = [table[dev, variant, m, s] for m in MESHES for s in STRESS]
            if len({q["key"] for q in rows}) != 1:
                raise ValueError("Inconsistent layout digest")
            for q in rows:
                base = table[dev, variant, q["mesh"], "nominal"]
                q["dP_pct"] = 100*(q["dP_Pa"]/base["dP_Pa"]-1)
                q["delta_L"] = q["L"]-base["L"]
                q["L_extra"] = q["L"]
                if variant in ("robust", "joint") and q["scenario"] in TRAIN:
                    exact = ref[dev, q["key"], q["mesh"], q["scenario"]]
                    if q["scenario"] != ALIAS and any(abs(q[k]-float(exact[k])) > 1.e-9 for k in MODEL_DATA):
                        raise ArithmeticError("Matched training state differs")
                    q["L_extra"] = float(exact["L"])
            item = dict(device=dev, variant=variant, key=rows[0]["key"])
            for m in MESHES:
                for k in MODEL_DATA:
                    item[f"{k}_nom{m}"] = table[dev, variant, m, "nominal"][k]
                item[f"W{m}"] = max(x["L"] for x in rows if x["mesh"] == m)
            item["N"] = max(item[f"L_nom{m}"] for m in MESHES)
            for label, cases in (("W", STRESS), ("direct", DIRECT), ("nine", SUPPORTED),
                                 ("mild", MILD), ("holdout", tuple(s for s in STRESS if s not in TRAIN))):
                worst = max((q for q in rows if q["scenario"] in cases), key=lambda q: q["L"])
                item[label] = worst["L"]
                item[label+"_case"] = f"M{worst['mesh']}/"+worst["scenario"]
            for label, cases in (("ten", (*SUPPORTED, ALIAS)), ("train", TRAIN), ("enhanced", STRESS)):
                item[label] = (max(q["L_extra"] for q in rows if q["scenario"] in cases)
                               if variant in ("robust", "joint") else "")
            item["grid_gap"] = max(abs(table[dev, variant, 30, s]["L"]-table[dev, variant, 40, s]["L"])
                                   for s in STRESS)
            for k in ("E", "J", "dP_pct", "angle_deg", "gain", "width_um", "clearance_um"):
                item["min_"+k] = min(q[k] for q in rows)
                item["max_"+k] = max(q[k] for q in rows)
            item["passes"] = sum(q["strict"] for q in rows if q["mesh"] == 40)
            if variant in ("joint", "robust") and item["passes"] != 53:
                raise ValueError("Failed robust geometry")
            summaries.append(item)
            for group in dict.fromkeys(q["group"] for q in rows):
                sample = [q for q in rows if q["group"] == group]
                peak = max(sample, key=lambda q: q["L"])
                families.append(dict(device=dev, variant=variant, group=group, n=len(sample)//2,
                                     W=peak["L"], case=f"M{peak['mesh']}/"+peak["scenario"],
                                     method=peak["method"], max_E=max(x["E"] for x in sample),
                                     max_J=max(x["J"] for x in sample),
                                     min_dp_pct=min(x["dP_pct"] for x in sample),
                                     max_dp_pct=max(x["dP_pct"] for x in sample)))
    return [q for q in panel if q["variant"] == "joint"], summaries, families


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--devices", choices=ORDER, nargs="+", default=ORDER)
    p.add_argument("--out", type=Path, default=DATA)
    args = p.parse_args()
    root = args.root.resolve()
    out = args.out
    qa = {(q["device"], q["variant"], q["geometry"]): q for q in read(out/"joint_winner_qa.csv")}
    cap = archived_workflow(root)[2]
    records, jobs = winner_panel(root, cap, args.devices, qa)
    annotate(root, jobs, args.devices)
    rows, summary, grouped = report(records, read(out/"joint_direct.csv"), args.devices)
    for name, table in (("panel", rows), ("summary", summary), ("groups", grouped), ("replay", jobs)):
        write_table(out/f"joint_{name}.csv", table)
    for r in summary:
        if r["variant"] in ("robust", "joint"):
            print(r["device"], r["variant"], r["N"], r["W"], r["ten"], r["passes"])


if __name__ == "__main__":
    main()
