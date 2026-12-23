"""Matched direct/anchored comparisons of the locked arms and the manufacturing winners."""
import argparse
import csv
from pathlib import Path

import numpy as np
from reproduction import geometry
from .fab_generate import load, ORDER, VARIANTS
from .fab_mac import pending
from .fab_replay import validate, path_for, metadata, fingerprint, UNIFORM, SPATIAL
from .fab_search import MESHES
from .neighbor_fields import archived_workflow, geometry_id, masks, target, DATA
from .tol_compare import STRESS, MILD, index
from .tol_direct import BG, location, _mobility_drop
from .tol_flow import layout_ids, identity
from .tol_layouts import load_layouts
from .tol_response import SCENARIOS, ALL_STATES, write_table, metrics, couple, read as baseline
from .tol_validation import direct, uniform

DIRECT = ("nominal", "minus5", "plus5", "mix_minus_1560_80", "mix_minus_1560_0")
SUPPORTED = (*DIRECT, "short20", "short40", "short80", "short160")
MODEL_DATA = ("L", "E", "J", "gain", "angle_deg", "dP_Pa")


def read(file):
    with file.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def old_match():
    table = {m: index("transfer"+("" if m == 30 else "40"), ("device", "variant", "scenario"))
             for m in MESHES}
    for m in MESHES:
        for name in ("joint", "contact"):
            table[m].update(index(f"{name}{m}", ("device", "variant", "scenario")))
    return table


def kind(s):
    return "MAC" if s in DIRECT else "gap_from_MAC" if s in SUPPORTED else "prediction"


def assemble_row(dev, v, m, s, key, observation, estimate, qa):
    group, source, h, g, _ = SCENARIOS[s]
    xy = source if source in SPATIAL else ALL_STATES[source][0]
    z = qa[dev, v, xy]
    if z["layout_sha256"] != key:
        raise ValueError("Unmatched QA row")
    return dict(device=dev, variant=v, mesh=m, scenario=s, key=key, group=group, geometry=xy,
                height_um=h, gap_um=g, method=kind(s), width_um=float(z["h_min_um"]),
                clearance_um=float(z["g_min_um"]), qa=int(z["qa_ok"]),
                strict=int(min(float(z[t]) for t in ("h_min_um", "g_min_um")) >= 80.-1e-8),
                **{t: float(observation[t]) for t in MODEL_DATA},
                **{"estimate_"+t: float(estimate[t]) for t in MODEL_DATA})


def old_panel(devices):
    qa = {**index("clearance", ("device", "variant", "geometry")),
          **index("spatialqa", ("device", "variant", "geometry"))}
    original = index("anchor", ("device", "variant", "mesh", "scenario"))
    held = old_match()
    for d in devices:
        for v in VARIANTS:
            for m in MESHES:
                for s in STRESS:
                    a = original[d, v, str(m), s]
                    result = dict(a)
                    if s in DIRECT[1:]:
                        b = held[m][d, v, s]
                        if b["key"] != a["key"]:
                            raise ValueError("Unmatched baseline MAC key")
                        for k in MODEL_DATA:
                            name = k+"_mac"
                            if k == "dP_Pa":
                                name = "dP_mac_Pa" if s in ("minus5", "plus5") else "dP_Pa_mac"
                            if k == "angle_deg" and s in ("minus5", "plus5"):
                                name = "angle_mac"
                            result[k] = b[name]
                    yield assemble_row(d, v, m, s, a["key"], result, a, qa)


def nominal_folder(root, dev):
    first = read(root/f"rank_{dev}.csv")[0]
    tag = first["selected_variant"]
    phase = first["selected_phase"]
    folder = root/("anchors" if phase == "project" else "trials")
    return folder, (dev, tag)


def replay(root, dev, layout):
    folder = root/f"replay_{dev}"
    total = len(layout_ids(layout)[0])
    digest = fingerprint()
    fields, trace = {}, []
    for m in MESHES:
        for source in (*UNIFORM, *SPATIAL):
            with np.load(path_for(folder, m, source), allow_pickle=False) as f:
                data = dict(f)
            validate(data, metadata(m, source, layout, total, digest))
            fields[m, source] = data["fields"][0]
            trace.append(dict(device=dev, mesh=m, source=source, key=str(data["keys"][0]),
                              seconds=float(data["seconds"]), blocks=int(data["unique"]),
                              residual=float(data["residuals"][0]), flux=float(data["flux"][0]),
                              symmetry=float(data["symmetry"][0]), sealed=int(data["edits"][0, 2]),
                              checksum=data["sha256"].item()))
    return fields, trace


def control(base, m, s):
    folder = base/("Tol_direct" if m == 30 else "Tol_cloak40")
    if s in ("nominal", "minus5", "plus5"):
        return direct(folder, s, BG, uniform(), m)
    with np.load(location(base/"Tol_joint", m, s, BG)) as f:
        if (f["identity"].item() != identity() or f["label"] != s or int(f["mesh"]) != m
                or f["key"] != geometry_id(*uniform()) or not np.max(f["residuals"]) < 1e-7):
            raise ValueError("Stale direct reference")
        return f["fields"]


def winner_panel(root, cap, devices, qa):
    old = load_layouts()
    digest = identity()
    out, trace = [], []
    # Reuse the same location-matched controls from the 18-layout study.
    controls = {(m, s): control(root.parent, m, s) for m in MESHES for s in DIRECT}
    refs = {}
    for m in MESHES:
        for source in (*UNIFORM, *SPATIAL):
            fields, _ = baseline(root.parent/"Tol_v1", m, source, old, digest)
            for dev in devices:
                refs[m, source, dev] = fields[dev, "free"][1]
    for dev in devices:
        winner = load(root/f"best_{dev}.npz")
        k = (dev, "robust")
        pair = winner[k]
        key = geometry_id(*pair)
        R, work = replay(root, dev, winner)
        trace.extend(work)
        folder, selection = nominal_folder(root, dev)
        if (pending(folder, {selection: pair}, MESHES, ("nominal",))
                or pending(root/"checks", winner, MESHES, DIRECT[1:])):
            raise ValueError("Incomplete MAC panel")
        core, _, outer = masks(geometry, dev)
        goal = target(cap, dev)
        for m in MESHES:
            with np.load(location(folder, m, "nominal", selection)) as f:
                anchor = f["fields"]
            bg0 = controls[m, "nominal"]
            for s in STRESS:
                _, src, h, g, scale = SCENARIOS[s]
                if scale != 1:
                    raise ValueError("Invalid scenario")
                def assess(u, b):
                    U, B = (couple(x, (h+g)/800., g/800.) for x in (u, b))
                    return metrics(U, B, 2*bg0, core, outer, goal)
                raw = R[m, src]
                estimate = assess(anchor+(raw-R[m, "nominal"]),
                                  bg0+(refs[m, src, dev]-refs[m, "nominal", dev]))
                observation = estimate
                if s in DIRECT:
                    if s == "nominal":
                        u = anchor
                    else:
                        with np.load(location(root/"checks", m, s, k)) as f:
                            u = f["fields"]
                    _mobility_drop(u, raw)
                    observation = assess(u, controls[m, s])
                out.append(assemble_row(dev, k[1], m, s, key, observation, estimate, qa))
    return out, trace


def summarize(panel, devices):
    summary = []
    table = {(q["device"], q["variant"], q["mesh"], q["scenario"]): q for q in panel}
    if len(table) != len(panel) or len(panel) != len(devices)*4*2*len(STRESS):
        raise ValueError("Incomplete study")
    for dev in devices:
        for v in (*VARIANTS, "robust"):
            def row(m, s):
                return table[dev, v, m, s]

            baseline40 = row(40, "nominal")
            item = dict(device=dev, variant=v, key=baseline40["key"])
            for k in MODEL_DATA:
                item[k+"_nom40"] = baseline40[k]
            block = []
            for m in MESHES:
                baseline0 = row(m, "nominal")
                for s in STRESS:
                    q = row(m, s)
                    q["dP_pct"] = 100*(q["dP_Pa"]/baseline0["dP_Pa"]-1)
                    q["delta_L"] = q["L"]-baseline0["L"]
                    q["regret"] = q["L"]-min(table[dev, b, m, s]["L"] for b in (*VARIANTS, "robust"))
                    block.append(q)
            for label, cases in (("full", STRESS), ("checked", SUPPORTED), ("direct", DIRECT),
                                 ("mild", MILD), ("wall", DIRECT[:3]), ("unseen", tuple(
                                     s for s in STRESS if s not in ("nominal", "short160", "plus5",
                                                                    "mix_minus_1560_80", "mix_minus_1640_0")))):
                chosen = [x for x in block if x["scenario"] in cases]
                val = max(chosen, key=lambda x: x["L"])
                item[label+"_L"] = val["L"]
                item[label+"_worst"] = "M"+str(val["mesh"])+"/"+val["scenario"]
            for m in MESHES:
                item[f"full{m}_L"] = max(row(m, s)["L"] for s in STRESS)
            for k in ("E", "J", "L", "gain", "angle_deg", "dP_pct", "regret"):
                item["max_"+k], item["min_"+k] = max(x[k] for x in block), min(x[k] for x in block)
            item["max_pred_error"] = max(abs(x["estimate_L"]-x["L"]) for x in block)
            item["h_min"] = min(q["width_um"] for q in block)
            item["g_min"] = min(q["clearance_um"] for q in block)
            item["passes"] = sum(row(40, s)["qa"] for s in STRESS)
            item["strict"] = sum(row(40, s)["strict"] for s in STRESS)
            summary.append(item)
    return summary


def compare_old(summary):
    history = index("decision", ("device", "variant"))
    for r in summary:
        if r["variant"] == "robust":
            if r["strict"] != len(STRESS):
                raise ValueError("New winner failed geometry")
            continue
        q = history[r["device"], r["variant"]]
        for name in ("full_L", "checked_L", "mild_L", "full30_L", "full40_L"):
            if abs(r[name]-float(q[name])) > 1.e-10:
                raise ValueError(f"Old decision mismatch {name}")
        if r["passes"] != int(q["qa_pass_count"]):
            raise ValueError("Baseline geometry mismatch")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--devices", nargs="+", choices=ORDER, default=ORDER)
    p.add_argument("--out", type=Path, default=DATA)
    p.add_argument("--qa", type=Path, default=DATA/"fab_winner_qa.csv")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = args.root.resolve()
    cap = archived_workflow(root)[2]
    qa = {(r["device"], r["variant"], r["geometry"]): r for r in read(args.qa)}
    robust, trace = winner_panel(root, cap, args.devices, qa)
    panel = [*old_panel(args.devices), *robust]
    summary = summarize(panel, args.devices)
    compare_old(summary)
    for name, data in (("panel", panel), ("summary", summary), ("replay", trace)):
        write_table(args.out/f"fab_{name}.csv", data)
    for r in summary:
        if r["variant"] == "robust":
            print(r["device"], r["full_L"], r["checked_L"], r["full_worst"], r["strict"])


if __name__ == "__main__":
    main()
