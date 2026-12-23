"""Diagnostic second arm using the direct shortlist, without changing the primary pick."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .joint_select import (direct_fields, TAGS, SOURCES, MESHES, EXTRA, fingerprint,
                           validate, specification, location, persist)
from .joint_analysis import function_error
from .joint_panel import annotate, winner_panel, report
from .joint_catalog import ORDER
from .fab_archive import write_npz, mac_controls
from .fab_mac import pending, task
from .fab_generate import load, save
from .fab_panel import DATA, read, archived_workflow, geometry_id, write_table


def pick_secondary(dev, front, obs):
    """Prefer simultaneous nominal improvements, then nominal loss at equal guard level."""
    selected, = [q["tag"] for q in front if int(q["chosen"])]
    table = {(q["tag"], int(q["mesh"])): q for q in obs if q["scenario"] == "nominal"}

    def grade(r):
        pairs = [(table[r["tag"], m], table["prior", m]) for m in MESHES]
        each = all(float(a["L"]) <= float(b["L"]) for a, b in pairs)
        function = each and all(function_error(dev, a) <= function_error(dev, b) for a, b in pairs)
        components = function and all(float(a[k]) <= float(b[k]) for a, b in pairs for k in ("E", "J"))
        level = sum([int(r["feasible"]), each, function, components])
        return -level, float(r["nominal"]), float(r["worst"]), r["tag"]

    best = min(grade(r) for r in front if r["tag"] in TAGS and r["tag"] != selected)
    return best[-1], -best[0]


def prepare(root, other, dev):
    front = read(root/f"front_{dev}.csv")
    obs = read(root/f"direct_{dev}.csv")
    tag, level = pick_secondary(dev, front, obs)
    pair = load(root/f"short_{dev}.npz")[dev, tag]
    key = geometry_id(*pair)
    item, = [r for r in front if r["tag"] == tag and r["key"] == key]
    for folder in ("trials", "checks"):
        (other/folder).mkdir(parents=True, exist_ok=True)
    for m in MESHES:
        for source in SOURCES:
            raw = direct_fields(root, dev, tag, pair, m, source)
            dest = other/("trials" if source == "nominal" else "checks")
            raw["tag"] = "robust"
            meta = dict(device=dev, tag="robust", key=key, mesh=m, state=source,
                        identity=fingerprint(), **specification(source))
            validate(raw, meta)
            persist(location(dest, m, source, (dev, "robust")), **raw)
    write_table(other/f"rank_{dev}.csv", [dict(selected_phase="trial", selected_variant="robust",
                                             source=tag, level=level, key=key)])
    save(other/f"best_{dev}.npz", {(dev, "robust"): pair})
    print(dev, tag, level, item["nominal"], item["worst"], flush=True)


def checks(other, devices, workers):
    folder = other/"checks"
    jobs = []
    for dev in devices:
        pair = load(other/f"best_{dev}.npz")
        jobs.extend(pending(folder, pair, MESHES, EXTRA))
    if jobs:
        archived_workflow(folder)
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(task, jobs))


def archive(root, other, devices, out):
    layouts, runs, choices, qa = {}, [], [], {}
    index = {(q["device"], q["layout_sha256"], q["geometry"]): q
             for q in read(out/"joint_candidates_qa.csv")}
    for dev in devices:
        f = read(root/f"front_{dev}.csv")
        tag, level = pick_secondary(dev, f, read(root/f"direct_{dev}.csv"))
        pair = load(other/f"best_{dev}.npz")
        key = geometry_id(*pair[dev, "robust"])
        r, = [x for x in f if x["tag"] == tag and x["key"] == key]
        choices.append(dict(device=dev, tag=tag, level=level, key=key, nominal=r["nominal"], worst=r["worst"]))
        for d, k, state in index:
            if d == dev and k == key:
                qa[d, "robust", state] = index[d, k, state]
        layouts.update(pair)
        runs.extend(mac_controls(other, "checks", pair, EXTRA))
    if len(qa) != 30*len(devices):
        raise ValueError("QA count")
    cap = archived_workflow(other)[2]
    records, jobs = winner_panel(other, cap, devices, qa)
    annotate(other, jobs, devices)
    direct = [q for q in read(out/"joint_direct.csv") if q["device"] in devices]
    rows, summary, _ = report(records, direct, devices)
    write_npz(out/"joint_secondary.npz", layouts)
    for table in (rows, summary):
        for q in table:
            if q["variant"] == "joint":
                q["variant"] = "secondary"
    summary = [q for q in summary if q["variant"] == "secondary"]
    for name, contents in (("selection", choices), ("mac", runs), ("panel", rows),
                           ("summary", summary), ("replay", jobs)):
        write_table(out/f"joint_secondary_{name}.csv", contents)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("other", type=Path)
    p.add_argument("phase", choices=("prepare", "checks", "archive"))
    p.add_argument("--devices", nargs="+", choices=ORDER, default=ORDER)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path, default=DATA)
    args = p.parse_args()
    root, other = args.root.resolve(), args.other.resolve()
    if other == root or other.parent != root.parent:
        p.error("Expected distinct sibling directories")
    if args.phase == "prepare":
        for d in args.devices:
            prepare(root, other, d)
    elif args.phase == "checks":
        checks(other, args.devices, args.workers)
    else:
        archive(root, other, args.devices, args.out)
