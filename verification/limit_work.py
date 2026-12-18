"""Replay the logical work of each locked design from the two public archives.

Each row starts with empty, independent R6 and lift caches. A global request
is one two-load response at one mesh for one layout, counted once within a
method. Candidate columns include the anchor. Background columns charge one
reference per mesh used by that operator, including the M20 MAC reference.

Local work counts distinct blocks with the production cache keys. Charge the
background block first on each mesh, including when it occurs in the device.
Candidate blocks are the additional blocks in the union of the requested
layouts. R6 and the full local trace blocks for lifts have separate caches.
MAC has no such local block factorization.

Times are proxies from the original cache population order and concurrent
workload. In particular port_logged_misses need not equal port_blocks. No
time is inferred for unobserved cold misses. Search excludes the full anchor
callback, which is charged through the response logs instead. Catalog setup,
policy overhead, post-lock audits and external validation are excluded.

Run from the project root with python -B -m verification.limit_work.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
MESHES = (20, 25, 30)
STAGES = ("plain", "early")
METHODS = ("legacy", "shared", "all", "phase", "screen", "adaptive")


def geometry_id(sid, params):
    return hashlib.sha256(sid.astype("<i4").tobytes()+params.astype("<f8").tobytes()).hexdigest()


def blocks_for_arm(name, keys, layouts):
    """Map geometry hashes to sets of local (kind, parameter bytes) keys."""
    sid = np.zeros((50, 50), dtype=np.int32)
    params = np.zeros((50, 50, 9), dtype=np.float64)
    params[..., :2] = .56
    bg = geometry_id(sid, params)
    blocks = {bg: {(0, params[0, 0].tobytes())}}
    shell = layouts[name+"_shell"]
    if shell.dtype != bool or shell.shape != sid.shape or shell.all():
        raise ValueError(f"invalid shell for {name}")
    ids = layouts["ids"]
    for key, indices in zip(keys, layouts[name], strict=True):
        loc = np.searchsorted(ids, indices)
        if not np.array_equal(ids[loc], indices):
            raise ValueError(f"missing catalog rows for {name}")
        sid[shell] = layouts["shape_id"][loc]
        params[shell] = layouts["params"][loc]
        if geometry_id(sid, params) != key or key in blocks:
            raise ValueError(f"wrong or duplicate geometry for {name}")
        cells = zip(sid[shell], params[shell], strict=True)
        blocks[key] = blocks[bg] | {(int(k), p.tobytes()) for k, p in cells}
    return bg, blocks


def charge(row, operator, calls, bg, blocks):
    """Charge a method's unique global requests and independent local builds."""
    unique = {}
    for call in calls:
        m, key = call["mesh"], call["key"]
        if m not in MESHES or key not in blocks:
            raise ValueError(f"unrecognized {operator} request {(m, key)}")
        if operator == "port" and call["order"] != 6:
            raise ValueError("unexpected port order")
        if operator == "lift" and (m == 20 or call["steps"] != 6
                                   or call["unique_blocks"] != len(blocks[key])):
            raise ValueError("inconsistent lift diagnostics")
        if (m, key) in unique and unique[m, key] != call:
            raise ValueError("inconsistent repeated request")
        unique[m, key] = call
    for m in {m for m, _ in unique}:
        if (m, bg) not in unique:
            raise ValueError(f"missing {operator} background at M{m}")

    def store(field, candidate, background):
        row[f"{operator}_candidate_{field}"] = candidate
        row[f"{operator}_background_{field}"] = background
        row[f"{operator}_{field}"] = candidate+background

    devices = [c for (_, k), c in unique.items() if k != bg]
    reference = [c for (_, k), c in unique.items() if k == bg]
    store("calls", len(devices), len(reference))
    if operator != "mac":
        # n=50, r=6, wall convention and operator are fixed within this cache.
        total = 0
        for m in MESHES:
            cells = set()
            for grid, k in unique:
                if grid == m:
                    cells.update(blocks[k])
            row[f"{operator}_M{m}_blocks"] = len(cells)
            total += len(cells)
        store("blocks", total-len(reference), len(reference))
    if operator == "port":
        row["port_logged_misses"] = sum(c["cache_misses"] for c in unique.values())
    store("proxy_sec", sum(c["sec"] for c in devices), sum(c["sec"] for c in reference))


def arm_rows(name, rec, layouts, background_sec):
    keys = rec["keys"]
    bg, blocks = blocks_for_arm(name, keys, layouts)
    mac = {a["i"]: a for a in rec["metrics"]["20"]}
    for stage in STAGES:
        obj = rec["stages"][stage]
        indices = obj["index"]
        search = obj["search"]
        timing = search["timing"]
        if indices[0] != 0 or len(set(indices)) != 7 or set(obj["methods"]) != set(METHODS):
            raise ValueError(f"invalid menu for {stage} {name}")
        for method in METHODS:
            e = obj["methods"][method]
            j = e["proposal"]
            if not (0 < j < 7 and e["queries"] == [[20, 0], [20, j]]
                    and e["selected"] in (0, j) and e["key"] == keys[indices[e["selected"]]]
                    and e["lock"]["keys"] == [keys[i] for i in indices]):
                raise ValueError(f"invalid decision for {stage} {name} {method}")
            row = dict(arm=name, stage=stage, method=method, proposal=indices[j],
                       selected=indices[e["selected"]], key=e["key"],
                       search_evaluations=sum(len(r["trace"]) for r in search["runs"]),
                       darcy_solves=search["unique"],
                       search_proxy_sec=timing["search"]-timing["anchor"])
            calls = [mac[indices[i]] for _, i in e["queries"]]
            if [(a["mesh"], a["key"]) for a in calls] != [(20, keys[0]), (20, keys[indices[j]])]:
                raise ValueError("M20 response does not match decision")
            charge(row, "mac", calls+[dict(mesh=20, key=bg, sec=background_sec)], bg, blocks)
            if any(c["key"] not in [bg, *e["lock"]["keys"]] for c in e["calls"]):
                raise ValueError("R6 request outside the selected menu")
            charge(row, "port", e["calls"], bg, blocks)
            corrections = []
            for request in e.get("lifted", []):
                i, g = request["i"], request["g"]
                if method != "adaptive" or i not in (0, j) or g not in (1, 2):
                    raise ValueError("unexpected correction")
                pair = [(a["mesh"], a["key"]) for a in request["info"]]
                if pair != [(MESHES[g], keys[indices[i]]), (MESHES[g], bg)]:
                    raise ValueError("correction does not match decision")
                corrections.extend(request["info"])
            charge(row, "lift", corrections, bg, blocks)
            if row["lift_candidate_calls"] != 2*row["lift_background_calls"]:
                raise ValueError("incomplete pair correction")
            row["total_proxy_sec"] = sum(row[k+"_proxy_sec"] for k in ("search", "mac", "port", "lift"))
            yield row


def main():
    report = json.loads((DATA/"limit_results.json").read_text(encoding="utf8"))
    reference_sec = report["backgrounds"]["20"]["sec"]
    with np.load(DATA/"limit_layouts.npz", allow_pickle=False) as f:
        layouts = dict(f)
    rows = [row for name, rec in report["cases"].items()
            for row in arm_rows(name, rec, layouts, reference_sec)]
    if len(rows) != 12*len(STAGES)*len(METHODS):
        raise ValueError("incomplete decision archive")
    with (DATA/"limit_work.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("limit_work.csv", len(rows), "method runs")


if __name__ == "__main__":
    main()
