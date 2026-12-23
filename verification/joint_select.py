"""Freeze a three-point shortlist, then measure its nominal-constrained direct front."""
import argparse
from pathlib import Path
import json
import numpy as np
from reproduction import geometry
from .joint_catalog import domain, previous, ORDER, VARIANTS, MESHES
from .joint_search import CASES, limits
from .joint_front import pareto, select
from .fab_generate import save, load
from .fab_mac import pending, validate, specification, fingerprint
from .fab_search import unpack
from .fab_panel import nominal_folder, control, location
from .neighbor_fields import geometry_id, DATA, archived_workflow, masks, target, persist
from .tol_response import couple, metrics, SCENARIOS, write_table

PAIRED = "mix_minus_1560_80"
SOURCES = ("nominal", PAIRED, "plus5")
EXTRA = ("minus5", "mix_minus_1560_0")
TAGS = ("cap", "nom", "risk")


def records(root, dev):
    sid, params = domain(root, dev)[:2]
    layouts, rows, factors, steps = {}, [], [], []
    for v in VARIANTS:
        prefix = root/f"run_{dev}_{v}"
        with np.load(prefix.with_suffix(".npz")) as f:
            codes = f["indices"]
        info = json.loads(prefix.with_suffix(".json").read_text(encoding="utf8"))
        if (info["device"], info["variant"]) != (dev, v) or tuple(info["caps"]) != limits(dev):
            raise ValueError("Mismatched search")
        for i, (ids, r) in enumerate(zip(codes, info["rows"], strict=True)):
            pair = unpack(ids, sid, params)
            label = f"{v}_{i:02d}"
            key = geometry_id(*pair)
            if key != r["key"]:
                raise ValueError("Stale candidate")
            layouts[dev, label] = pair
            groups = r["history"]
            q = dict(device=dev, label=label, variant=v, record=i, stage=r["level"], rule=r["tag"],
                     radius=r["radius"], key=key, nominal=r["nominal"], worst=r["worst"],
                     merit=r["merit"], chosen=int(r.get("chosen", False)), rejected=r["rejected"],
                     atoms=len(groups), grouped=sum(len(a) for a in groups if len(a) > 1),
                     task_s=info["seconds"] if not i else 0.)
            for j, (m, s) in enumerate(CASES):
                for k, field in (("L", "L"), ("linear", "prediction")):
                    q[f"{k}_{m}_{s}"] = r[field][j]
            rows.append(q)
            for j, atom in enumerate(groups):
                for c, dst in atom:
                    steps.append(dict(device=dev, label=label, atom=j, cell=c, dest=dst))
        for i, tag, m, s, res, seconds in info["factors"]:
            factors.append(dict(device=dev, variant=v, record=i, rule=tag, mesh=m, source=s,
                                residual=res, seconds=seconds))
    return layouts, rows, factors, steps


def short_ids(rows, cap):
    """Three distinct new designs. Remove each pick before screening the next endpoint."""
    seen = {r["key"] for r in rows if r["record"] == 0}
    ids = []
    for i, r in enumerate(rows):
        if r["key"] not in seen:
            ids.append(i)
            seen.add(r["key"])
    if len(ids) < 3:
        raise ValueError("Need three distinct new layouts")
    pool = {i: (rows[i]["nominal"], rows[i]["worst"]) for i in ids}
    # Minimum cap violation is only a screening criterion. Enforce the hard limit on MAC.
    first = min(ids, key=lambda i: (max(0., pool[i][0]-cap), pool[i][1], pool[i][0], i))
    ids.remove(first)
    second = min(ids, key=lambda i: (*pool[i], i))
    ids.remove(second)
    third = min(ids, key=lambda i: (*pool[i][::-1], i))
    return [first, second, third]


def pack(root, dev):
    layouts, rows, _, _ = records(root, dev)
    ids = short_ids(rows, limits(dev)[0])
    short = {(dev, tag): layouts[dev, rows[i]["label"]] for tag, i in zip(TAGS, ids, strict=True)}
    save(root/f"short_{dev}.npz", short)
    print(dev, [(rows[i]["label"], rows[i]["nominal"], rows[i]["worst"]) for i in ids], flush=True)


def direct_fields(root, dev, tag, pair, m, source):
    if tag == "prior":
        if source == "nominal":
            path, name = nominal_folder(previous(root), dev)
        else:
            path, name = previous(root)/"checks", (dev, "robust")
    else:
        path, name = root/"trials", (dev, tag)
    if pending(path, {name: pair}, (m,), (source,)):
        raise ValueError(f"Missing direct result {name} M{m} {source}")
    with np.load(location(path, m, source, name)) as f:
        return dict(f)


def measure(root, dev):
    short = load(root/f"short_{dev}.npz")
    short[dev, "prior"] = load(DATA/"fab_winners.npz")[dev, "robust"]
    core, _, outer = masks(geometry, dev)
    goal = target(archived_workflow(root/"trials")[2], dev)
    controls = {(m, s): control(root.parent, m, s) for m in MESHES for s in SOURCES}
    samples, front = [], []
    for tag in ("prior", *TAGS):
        pair = short[dev, tag]
        key = geometry_id(*pair)
        scores = []
        for m, name in CASES:
            _, src, h, g, _ = SCENARIOS[name]
            source = PAIRED if src == "mix_minus_1640" else src
            if SCENARIOS[source][1] != src or sum(SCENARIOS[source][2:4]) != h+g:
                raise ValueError("Channel alias mismatch")
            raw = direct_fields(root, dev, tag, pair, m, source)["fields"]
            U, B = (couple(a, (h+g)/800, g/800) for a in (raw, controls[m, source]))
            result = metrics(U, B, 2*controls[m, "nominal"], core, outer, goal)
            samples.append(dict(device=dev, tag=tag, mesh=m, scenario=name, source=source, key=key,
                                **{k: result[k] for k in ("L", "E", "J", "gain", "angle_deg", "dP_Pa")}))
            scores.append(result["L"])
        N = max(s for s, (_, name) in zip(scores, CASES, strict=True) if name == "nominal")
        front.append(dict(device=dev, tag=tag, key=key, nominal=N, worst=max(scores)))
    pts = np.array([[q["nominal"], q["worst"]] for q in front])
    cap = pts[0, 0]
    if abs(cap-limits(dev)[0]) > 1.e-11:
        raise ValueError("Inconsistent prior")
    winner = select(pts, cap)
    for i, (r, efficient) in enumerate(zip(front, pareto(pts), strict=True)):
        r.update(cap=cap, feasible=int(r["nominal"] <= cap), efficient=int(efficient), chosen=int(i == winner))
    return short, samples, front


def rank(root, dev):
    short, samples, front = measure(root, dev)
    tag, = [q["tag"] for q in front if q["chosen"]]
    pair = short[dev, tag]
    (root/"checks").mkdir(exist_ok=True)
    # Relabel a validated observation for the existing fab_panel reader. No new solve.
    for m in MESHES:
        for source in SOURCES:
            raw = direct_fields(root, dev, tag, pair, m, source)
            dest = root/("trials" if source == "nominal" else "checks")
            raw["tag"] = "robust"
            meta = dict(device=dev, tag="robust", key=geometry_id(*pair), mesh=m, state=source,
                        identity=fingerprint(), **specification(source))
            validate(raw, meta)
            persist(location(dest, m, source, (dev, "robust")), **raw)
    write_table(root/f"front_{dev}.csv", front)
    write_table(root/f"direct_{dev}.csv", samples)
    write_table(root/f"rank_{dev}.csv", [dict(selected_phase="trial", selected_variant="robust", source=tag)])
    save(root/f"best_{dev}.npz", {(dev, "robust"): pair})
    print(dev, tag, [(r["nominal"], r["worst"]) for r in front], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("pack", "rank"))
    parser.add_argument("--devices", choices=ORDER, nargs="+", default=ORDER)
    args = parser.parse_args()
    for dev in args.devices:
        (pack if args.phase == "pack" else rank)(args.root.resolve(), dev)
