"""Offline cross-check of the 40 mm research specimens against the pinned git archive.

Run python -B -m verification.cad_reconfirm [--write] with the archive fetched.
This verifies historical observations, it does not run any new flow solves.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from .neighbor_fields import geometry_id


DATA = Path(__file__).resolve().parent / "data"
ARCHIVE = "01f3a33964ae525ebc73c81ea287bb025a0222b6"
PANELS = {30: 57, 40: 57, 50: 16, 60: 16}


def require(condition, description):
    if not condition:
        raise ValueError(f"Archive inconsistency: {description}")


def one(rows, **match):
    found = [r for r in rows if all(r[k] == str(v) for k, v in match.items())]
    require(len(found) == 1, match)
    return found[0]


def same(a, b):
    require(math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12), (a, b))


def function(dev, row):
    """Recover nominal F from the signed angle, gain or exterior loss."""
    if dev.endswith("_rot"):
        target = 60 if dev == "circ_rot" else 22.5
        f = abs((float(row["angle_deg"]) - target + 180) % 360 - 180)
    elif dev.endswith("_conc"):
        f = abs(float(row["gain"]) - (1.5 if dev == "circ_conc" else math.exp(.5)))
    else:
        f = float(row["E"])
    same(f, row["F"])
    return float(row["F"])


def confirm(dev, entry, tables):
    key = entry["key"]
    variant = entry["source_variant"]
    stop = one(tables["stop_truth"], device=dev, chosen=1)
    require((stop["key"], stop["variant"], stop["feasible"]) == (key, variant, "1"), dev)
    fh = entry["finite_height_1p6mm"]
    same(stop["W"], fh["W_worst_57_L"])
    same(stop["N"], fh["N_nominal_max_L"])
    qa = [r for r in tables["stop_qa"] if r["device"] == dev and r["layout_sha256"] == key]
    require(len({q["geometry"] for q in qa}) == 30 and all(q["strict_ok"] == "1" for q in qa), dev)
    for field in ("h_min_um", "g_min_um"):
        same(min(float(q[field]) for q in qa), fh["worst_30case_" + field])
        nominal, = {q[field] for q in qa if q["geometry"] == "nominal"}
        same(nominal, fh["nominal_" + field])

    points = [r for r in tables["restore_direct"] if r["device"] == dev and r["key"] == key]
    require(Counter(int(p["mesh"]) for p in points) == PANELS and
            len({(p["mesh"], p["scenario"]) for p in points}) == 146, dev)
    same(max(float(p["L"]) for p in points if p["mesh"] in ("30", "40")), stop["W"])
    for m in (30, 40):
        row = one(points, mesh=m, scenario="nominal")
        for field in ("L", "E", "J", "gain", "angle_deg", "dP_Pa"):
            same(row[field], fh[f"M{m}_nominal"][field])

    strict = one(tables["restore_truth"], device=dev, key=key, mode="strict", arm="coupled", size=146)
    lid = one(tables["lid_truth"], device=dev, key=key, lateral=key, mode="strict", arm="adaptive",
              size=146, space="joint", gap=0, height=1600)
    fields = {"rot": "angle_error_deg", "conc": "gain_error", "cloak": "E"}
    digest = hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(",", ":"),
                                      allow_nan=False).encode("utf8")).hexdigest()
    result = dict(key=key, source_variant=variant, entry_sha256=digest,
                  function=fields[dev.split("_")[1]])
    fine = True
    for m in (50, 60):
        f = function(dev, one(points, mesh=m, scenario="nominal"))
        fab = one(tables["restore_controls"], device=dev, mesh=m, variant="fab", scenario="nominal")
        cap = function(dev, fab)
        same(f, lid[f"F{m}"])
        result[f"M{m}"] = dict(F=f, fab_F=cap)
        fine &= f <= cap
    require(int(strict["fine_pass"]) == fine and strict["other_pass"] == "1" and
            int(strict["feasible"]) == int(lid["feasible"]) == fine, dev)
    return dict(result, strict_pass=fine, status="screen_pass" if fine else "hold")


def rotator(tables, guard_key):
    """Check 1.60 mm, zero-gap controls and both candidates by the actual ledger keys."""
    keys = dict(guard=guard_key,
                coupled0=one(tables["restore_accepted"], device="comp_rot", variant="coupled0")["key"],
                fab=one(tables["restore_controls"], device="comp_rot", mesh=60)["key"])
    panel = [r for r in tables["lid_limit_panel"] if r["depth_um"] == r["height_um"] == "1600"
             and r["gap_um"] == "0"]
    gates = {}
    for method, mesh in sorted({(r["method"], int(r["mesh"])) for r in panel}):
        errors = {}
        for variant, key in keys.items():
            one(tables["lid_limit_ledger"], device="comp_rot", method=method, mesh=mesh,
                depth_um=1600, variant=variant, key=key)
            r = one(panel, method=method, mesh=mesh, variant=variant)
            errors[variant] = function("comp_rot", r)
        gates[f"{method}{mesh}"] = {v: errors[v] <= errors["fab"] for v in ("guard", "coupled0")}
    require(len(gates) == 14, "expected 6 MAC and 8 fitted discretizations")
    return dict(keys=keys, nominal_pass=gates)


def build():
    def read(name):
        return subprocess.check_output(["git", "show", f"{ARCHIVE}:verification/data/{name}"],
                                       cwd=DATA.parents[1])

    meta = json.loads((DATA / "robust_40mm_metrics.json").read_bytes())
    require(meta["archive_commit"] == ARCHIVE and len(meta["devices"]) == 6, ARCHIVE)
    names = ("stop_truth", "stop_qa", "restore_direct", "restore_truth", "restore_controls",
             "restore_accepted", "lid_truth", "lid_summary", "lid_limit_panel", "lid_limit_ledger",
             "lid_full_costs")
    tables = {n: list(csv.DictReader(io.StringIO(read(n + ".csv").decode("utf-8-sig")))) for n in names}
    devices, pools = {}, {}
    with np.load(io.BytesIO(read("stop_verified.npz")), allow_pickle=False) as winners, \
            np.load(DATA / "robust_40mm_layouts.npz", allow_pickle=False) as layouts:
        for dev, entry in meta["devices"].items():
            for array in ("sid", "params"):
                require(np.array_equal(winners[f"{dev}__winner__{array}"], layouts[f"{dev}__{array}"]), dev)
            require(geometry_id(layouts[f"{dev}__sid"], layouts[f"{dev}__params"]) == entry["key"], dev)
            devices[dev] = confirm(dev, entry, tables)
            pool = one(tables["lid_summary"], device=dev, mode="strict", arm="adaptive", space="joint")
            pools[dev] = dict(n=int(pool["n"]), passed=int(pool["passed"]))
    matches = {dev: sum(r["device"] == dev and r["key"] == d["key"] and r["depth_um"] == "1600"
                        for r in tables["lid_full_costs"]) for dev, d in devices.items() if dev.endswith("_conc")}
    evidence = dict(points_per_grid=PANELS, adaptive_joint=pools, concentrator_3d_ledger_matches=matches,
                    comp_rot=rotator(tables, devices["comp_rot"]["key"]))
    return dict(schema="cad-reconfirm-v1", archive_commit=ARCHIVE, devices=devices, evidence=evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update only the derived reconfirmation file")
    path = DATA / "cad_reconfirm.json"
    args = parser.parse_args()
    text = json.dumps(build(), sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.write:
        path.write_bytes(text.encode("utf8"))
    else:
        require(text == path.read_text(encoding="utf8"), path)
    print("Verified six STOP layouts, 876 archived states and 14 rotator discretizations.")
