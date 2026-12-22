"""Recheck complete 40 mm common/free + matched + V6 CAD runs and write compact evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from .limit_work import DATA, geometry_id
from .paper_design import inspect_arm
from .neighbor_fields import DEVICES
from .study_lattice_mfdco import REV


def digest(stream):
    h = hashlib.sha256()
    for data in iter(lambda: stream.read(1 << 20), b""):
        h.update(data)
    return h.hexdigest()


def verify_delivery(folder):
    """Re-hash raw inputs, full CAD archive and all included review files."""
    report = json.loads((folder / "QA_Verification_Report.json").read_bytes())
    if not (report["complete"] and report["all_devices_pass"] and report["pinned_v6_commit"] == REV):
        raise ValueError("A complete, successful export is required")
    if report["parameters"] != dict(scale_mm=40., pitch_mm=.8, pillar_height_mm=1.6,
                                    base_margin_mm=2., base_thickness_mm=2., chamfer_mm=2.):
        raise ValueError("Unexpected test dimensions")
    hashes = {}
    for row in report["devices"]:
        s = row["stem"]
        expected = {f"layouts/{s}.npz", f"DXF/{s}.dxf", f"STL/{s}_plugin_insert_with_base.stl",
                    f"STEP/{s}_pillars_only_compound.step", f"STEP/{s}_plugin_insert_with_base.step"}
        if expected != row["sha256"].keys() or expected.intersection(hashes):
            raise ValueError(f"Missing or repeated files for {s}")
        hashes.update(row["sha256"])
    for name in ("QA_Verification_Report.json", "QA_Verification_Report.md", "README_40mm实验样件CAD与水力参数说明.md"):
        hashes[name] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    for name, h in hashes.items():
        with (folder / name).open("rb") as stream:
            if digest(stream) != h:
                raise ValueError(f"File changed since QA: {name}")
    for bundle in ("CAD", "Review"):
        archive = folder.parent / f"{folder.name}_{bundle}.zip"
        with zipfile.ZipFile(archive) as z:
            members = z.namelist()
            if len(set(members)) != len(members) or any(not m.startswith(folder.name + "/") for m in members):
                raise ValueError(f"Ambiguous ZIP entries: {archive}")
            seen = set()
            for member in members:
                name = member.split("/", 1)[1]
                with z.open(member) as stream:
                    h = digest(stream)
                if name in hashes:
                    if h != hashes[name]:
                        raise ValueError(f"Archive mismatch: {member}")
                    seen.add(name)
                elif not name.startswith("previews/"):
                    raise ValueError(f"Unexpected file: {member}")
            missing = hashes.keys() - seen
            if any(bundle == "CAD" or not m.startswith(("STEP/", "STL/")) for m in missing):
                raise ValueError(f"Incomplete ZIP: {archive}")
    return report


def verified_layout(folder, row, controls):
    p = row["provenance"]
    device = row["device_key"]
    with np.load(folder / "layouts" / (row["stem"] + ".npz"), allow_pickle=False) as data:
        sid, params, shell = data["unit_shape_id"], data["unit_params"], data["shell"]
        key = geometry_id(sid, params)
        a = p["source"]
        if a == "paper_design":
            arm = p["arm"]
            expected, _, meta = inspect_arm(arm, policy="common")
            if (p["policy"] != "common" or not arm.startswith(device + "_")
                    or any(not np.array_equal(data[k], v) for k, v in expected.items())):
                raise ValueError(f"Paper layout mismatch for {arm}")
            pinned, variant = meta["key"], arm.rsplit("_", 1)[1]
        elif a == "Current_Full_CoDesign":
            pinned, variant = controls["v6"][device]["key"], "v6"
        elif a == "Paper_Original" and device == "circ_rot":
            pinned, variant = controls["baseline"]["key"], "rect"
        else:
            raise ValueError("Unrecognized CAD source")
        if not key == row["layout_sha256"] == p["key"] == data["key"].item() == pinned:
            raise ValueError(f"Source SHA-256 mismatch for {device} {variant}")
    return (device, variant), (sid, params, shell)


def summarize(folder):
    r = verify_delivery(folder)
    controls = json.loads((DATA / "cad_controls.json").read_bytes())
    rows, layouts = {}, {}
    for item in r["devices"]:
        k, layout = verified_layout(folder, item, controls)
        if k in layouts or not all(item[x] for x in (
                "complete", "overall_qa_pass", "files_match", "layout_match",
                "chirality_ok", "core_bbox_inside_domain_ok")):
            raise ValueError(f"Incomplete or duplicate case {k}")
        layouts[k] = layout
        formats = {"dxf": item["dxf_qa"]["readback"], "stl": item["stl_qa"]["readback"],
                   "pillars": item["step_pillars_qa"], "insert": item["step_insert_qa"]}
        stl = item["stl_qa"]
        if not (stl["watertight_manifold_ok"] and stl["euler_number"] == 2 and stl["body_count"] == 1
                and item["n_overlaps_shapely"] == item["n_overlaps_repo"] == item["n_self_intersections"] == 0):
            raise ValueError(f"Defective surfaces {k}")
        summary = dict(gmsh=r["gmsh_version"], device=k[0], variant=k[1], key=item["layout_sha256"],
                       shell_cells=item["n_pillars_shell"], h_dense_um=item["h_dense_um"],
                       gap_dense_um=item["g_min_shapely_um"], h_min_um=item["min_width_all_checks_um"],
                       gap_min_um=item["min_gap_all_checks_um"], stl_volume_mm3=stl["volume_mm3"],
                       stl_volume_error_pct=stl["volume_rel_err_pct"])
        for label, f in formats.items():
            if not (f["ok"] and f["checked_cells"] == 2500 and f["overlaps"] == f["profile_failures"] == 0
                    and f["max_profile_error_um"] <= (1 if label == "stl" else .5)):
                raise ValueError(f"Failed geometry check {k} {label}")
            if k[1] != "rect" and min(f["h_eff_min_um"], f["g_min_um"]) < 79.95:
                raise ValueError(f"Failed nominal floor {k} {label}")
            if label in ("pillars", "insert"):
                if not (f["ap214_ok"] and f["unit_mm_ok"] and f["cap_extrusion_ok"]
                        and f["manifold_solid_brep_count"] == 2500 + (label == "insert")
                        and f["gmsh_version"] == r["gmsh_version"]):
                    raise ValueError(f"STEP protocol or placement mismatch {k}")
                summary[label + "_schema"] = f["schema_action"]
            for metric in ("max_profile_error_um", "h_eff_min_um", "g_min_um"):
                summary[label + "_" + metric] = f[metric]
        rows[k] = summary

    expected = {(d, v) for d in DEVICES for v in ("free", "matched", "v6")} | {("circ_rot", "rect")}
    if set(rows) != expected:
        raise ValueError(f"Unexpected case set: {set(rows) ^ expected}")
    for (device, variant), out in rows.items():
        ids, params, mask = layouts[device, variant]
        a, b, m = layouts[device, "v6"]
        delta = (ids != a) | (np.abs(params - b) > 1e-10).any(axis=2)
        if not np.array_equal(mask, m) or delta[~mask].any():
            raise ValueError(f"Shell or background mismatch {device}")
        out.update(changed_shape_vs_v6=int((ids != a).sum()), changed_cells_vs_v6=int(delta.sum()))
    return rows


def plot_audit(folder, runs, output):
    """Show changed shell cells and worst measurements across the two CAD writers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    controls = json.loads((DATA / "cad_controls.json").read_bytes())
    items = json.loads((folder / "QA_Verification_Report.json").read_bytes())["devices"]
    layouts = dict(verified_layout(folder, q, controls) for q in items)
    fig = plt.figure(figsize=(13, 8.6), facecolor="white")
    grid = fig.add_gridspec(3, 6, left=.092, right=.985, top=.826, bottom=.09,
                             height_ratios=[1, 1, 1.36], hspace=.29, wspace=.18)
    ink, gray, blue, rust = "#182E44", "#D8E1E9", "#007E83", "#CE6637"
    fig.text(.03, .944, "40 mm arrays   /   MF-DCO and V6", color=ink, weight="bold", size=19)
    fig.text(.03, .895, "A    Shell changes relative to V6", color=ink, size=12, weight="bold")
    palette = ["#FAFCFD", gray, blue, rust]
    fig.legend(handles=[Patch(color=v, label=t) for v, t in zip(
        palette[1:], ("Unchanged", "Parameters only", "Shape family"))],
        loc="upper right", bbox_to_anchor=(.972, .925), ncol=3, frameon=False)
    titles = ["Circular cloak", "Circular concentrator", "Circular rotator",
              "Complex cloak", "Complex concentrator", "Complex rotator"]
    for col, dev in enumerate(DEVICES):
        sid, params, mask = layouts[dev, "v6"]
        for row, variant in enumerate(("free", "matched")):
            ax = fig.add_subplot(grid[row, col])
            a, p, _ = layouts[dev, variant]
            cells = mask.astype(int)
            cells[np.any(np.abs(p-params) > 1e-10, axis=2)] = 2
            cells[a != sid] = 3
            ax.imshow(cells.T, origin="lower", cmap=ListedColormap(palette),
                      vmin=0, vmax=3, interpolation="nearest")
            n = runs[0][dev, variant]["changed_cells_vs_v6"]
            ax.text(.5, -.05, f"{n} / {mask.sum()}", ha="center", va="top", fontsize=9,
                    color=ink, transform=ax.transAxes)
            if not row:
                ax.set_title(titles[col], color=ink, size=10, weight="bold")
            if not col:
                ax.set_ylabel(variant.title(), fontsize=11, color=ink, weight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

    # Compare worst-case readback across runs, with identical units for all points.
    fig.text(.03, .347, "B    Smallest gap (µm)", weight="bold", color=ink, size=12)
    fig.text(.51, .347, "C    Largest sampled profile error (µm)", weight="bold", color=ink, size=12)
    gap = fig.add_axes([.17, .079, .305, .220])
    err = fig.add_axes([.66, .079, .301, .220])
    tags = ["Circular cloak", "Circular concentrator", "Circular rotator",
            "Complex cloak", "Complex concentrator", "Complex rotator"]
    for i, (variant, color) in enumerate(zip(("v6", "free", "matched"), ("#8394A5", blue, rust))):
        vals = [min(run[dev, variant]["gap_min_um"] for run in runs) for dev in DEVICES]
        gap.scatter(vals, np.arange(6) + .2 * (i-1), s=25, color=color,
                    label={"v6":"V6", "free":"Free", "matched":"Matched"}[variant], zorder=3)
    gap.set_yticks(range(6), tags)
    gap.set_xlim(75, 173)
    gap.axvline(80, color=ink, lw=1, ls="--")
    gap.legend(loc="upper center", ncol=3, bbox_to_anchor=(.48, 1.22), frameon=False,
               handletextpad=.3, fontsize=9)
    labels = ["DXF", "STEP pillars", "STEP insert", "STL"]
    for j, fmt in enumerate(("dxf", "pillars", "insert", "stl")):
        e = max(q[fmt+"_max_profile_error_um"] for run in runs for q in run.values())
        limit = 1. if fmt == "stl" else .5
        err.barh(j, limit, height=.46, color=gray)
        err.barh(j, e, height=.46, color=blue)
        err.text(e+.017, j, f"{e:.3f}", va="center", fontsize=9, color=ink)
    err.set_yticks(range(4), labels)
    err.legend(handles=[Patch(color=blue, label="Observed"), Patch(color=gray, label="Tolerance")],
               loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.22), frameon=False, fontsize=9)
    for ax in (gap, err):
        ax.invert_yaxis()
        ax.tick_params(length=0, labelsize=9, pad=6, colors=ink)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=gray, lw=.65)
    fig.savefig(output, dpi=190)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=DATA / "cad_matrix.csv")
    parser.add_argument("--figure", type=Path, help="Optional comparison PNG")
    args = parser.parse_args(argv)
    runs = [summarize(f) for f in args.folders]
    records = []
    for run in runs:
        for k in sorted(run):
            if run[k]["key"] != runs[0][k]["key"]:
                raise ValueError(f"Version-dependent layout {k}")
            records.append(run[k])
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    if args.figure:
        plot_audit(args.folders[0], runs, args.figure)
    print(f"Verified {len(records)} records, {len(records)*10000:,} serialized profiles, {args.output}")


if __name__ == "__main__":
    main()
