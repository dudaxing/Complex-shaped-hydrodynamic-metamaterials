"""Recheck complete 40 mm CAD runs, optionally paired with the robust deliveries."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from .cad_delivery import MANIFEST, REPORT, _digest, _readme, verify_archive, verify_delivery, zip_paths
from .cad_partner import compute_hydraulic_table
from .cad_provenance import _file
from .limit_work import DATA, geometry_id
from .paper_design import inspect_arm
from .neighbor_fields import DEVICES


STEP_LIMITS = dict(max_section_error_um=1e-4, max_volume_rel_error=1e-6,
                   max_side_area_rel_error=1e-6, max_refinement_rel_error=5e-4)
STEP_DIAGNOSTICS = ("max_occ_raw_volume_rel_error", "max_occ_cap_vs_refined_rel_error",
                    "max_occ_volume_vs_refined_rel_error")
RECT = ("circ_rot", "rect")


def expected_cases(source):
    variants = {"both": ("free", "matched", "v6"), "robust": ("robust",)}[source]
    return {(d, v) for d in DEVICES for v in variants} | {RECT}


def _prisms(item):
    """Audit each file and independently recover the chamfered base from their difference."""
    pair = []
    for role, solids in (("pillars", 2500), ("insert", 2501)):
        step = item[f"step_{role}_qa"]
        p = step["prism_qa"]
        if not (step["prism_ok"] and p["solids_checked"] == solids
                and p["section_levels"] == [.25, .5, .75] and p["side_faces"] >= solids
                and all(0 <= p[k] <= t for k, t in STEP_LIMITS.items())
                and all(0 <= p[k] < math.inf for k in STEP_DIAGNOSTICS)
                and all(0 < p[k] < math.inf for k in ("volume_mm3", "side_area_mm2"))
                and 0 <= p["occ_raw_over_1pct"] <= solids):
            raise ValueError(f"STEP prism evidence failed for {item['stem']} {role}")
        pair.append(p)
    a, b = pair
    volume = (44**2 - 2**2/2)*2
    lateral = (4*44 + (math.sqrt(2)-2)*2)*2
    v_err = abs((b["volume_mm3"] - a["volume_mm3"])/volume - 1)
    s_err = abs((b["side_area_mm2"] - a["side_area_mm2"])/lateral - 1)
    if b["side_faces"] - a["side_faces"] != 5 or not max(v_err, s_err) <= 1e-8:
        raise ValueError(f"STEP chamfered base mismatch for {item['stem']}")
    row = dict(base_volume_rel_error=v_err, base_side_area_rel_error=s_err)
    for label, p in zip(("pillars", "insert"), pair):
        row.update({f"{label}_{key}": p[key] for key in (
            "solids_checked", "side_faces", "volume_mm3", "side_area_mm2", "occ_raw_over_1pct",
            *STEP_LIMITS, *STEP_DIAGNOSTICS)})
    return row


def _screen(item, layout, device, variant):
    """Rebuild warning sets from all four readbacks and the dense input."""
    m = item["manufacturing"]
    sid, params, shell = layout
    row = dict(device=device, variant=variant, key=item["layout_sha256"])
    if not (m["checked_cells"] == 2500 and m["floor_um"] == 80 and m["quad_segs"] == 48
            and m["gielis_stations"] == [65, 33] and m["process_qualification"] == "unverified"
            and [p["radius_um"] for p in m["probes"]] == [20, 40]
            and math.isclose(m["bilateral_gap_margin_um"], (item["min_gap_all_checks_um"]-80)/2,
                             abs_tol=1.e-10)):
        raise ValueError(f"Inconsistent manufacturing protocol for {device} {variant}")
    row.update({k: m[k] for k in ("bilateral_gap_margin_um", "wall_clearance_um",
                                  "requires_geometry_review", "process_qualification")})
    if variant != "rect" and not (item["min_width_all_checks_um"] >= 79.95
                                  and item["min_gap_all_checks_um"] >= 79.95):
        raise ValueError("Combined width or gap is below the prescribed floor")
    collapsed = {}
    for p in m["probes"]:
        prefix = "r%d_" % p["radius_um"]
        for what in ("empty", "split", "degenerate"):
            cells = p[f"eroded_{what}_cells"]
            unique = set(map(tuple, cells))
            if len(unique) != len(cells) or len(unique) != p[f"eroded_{what}_count"]:
                raise ValueError("Inconsistent erosion counts")
            row[prefix+what] = len(unique)
        collapsed[prefix] = set(map(tuple, p["eroded_degenerate_cells"]))
        diameter = 2*p["radius_um"]
        narrow = 800.*np.min(params[:, :, :2], axis=-1)
        limiting = np.isin(sid, (0, 2)) & np.isclose(narrow, diameter, atol=1e-10, rtol=0.)
        if set(map(tuple, np.argwhere(limiting))) != collapsed[prefix]:
            raise ValueError("Mismatch with analytic rectangle/capsule erosion limit")
        if not (math.isclose(p["pair_gap_remaining_um"], item["min_gap_all_checks_um"]-diameter,
                             rel_tol=0., abs_tol=1e-10)
                and math.isclose(p["wall_gap_remaining_um"], m["wall_clearance_um"]-diameter,
                                 rel_tol=0., abs_tol=1e-10)):
            raise ValueError("Inconsistent disk probe clearance")
        if not (p["topology_ok"] and p["fluid_connected"] is True
                and p["pair_gap_remaining_um"] > 0 and p["wall_gap_remaining_um"] > 0
                and not (p["dilated_cavity_cells"] or p["eroded_empty_cells"] or p["eroded_split_cells"])
                and p["positive_area_core_ok"] == (not collapsed[prefix])
                and 0 <= p["max_opening_loss_pct"] <= 100 and 0 <= p["max_opening_deviation_um"] < math.inf):
            raise ValueError(f"Probe topology or measurements need investigation for {device} {variant}")
        for field in ("max_opening_loss_pct", "max_opening_deviation_um", "pair_gap_remaining_um",
                      "wall_gap_remaining_um", "fluid_connected"):
            row[prefix+field] = p[field]
        for field in ("max_opening_loss_cell", "max_opening_deviation_cell"):
            row[prefix+field] = ",".join(map(str, p[field]))
    formats = dict(source=m, dxf=item["dxf_qa"]["readback"], pillars=item["step_pillars_qa"],
                   insert=item["step_insert_qa"], stl=item["stl_qa"]["readback"])
    short = {}
    for label, f in formats.items():
        short[label] = {tuple(w["cell"]): w for w in f["gielis_short_cells"]}
        if (len(short[label]) != len(f["gielis_short_cells"])
                or any(not 0 <= v["chord_um"] < 79.95 for v in short[label].values())
                or (min((v["chord_um"] for v in short[label].values()), default=None)
                    != (f["gielis_min_chord_um"] if short[label] else None))
                or (not short[label] and f["gielis_min_chord_um"] is not None
                    and f["gielis_min_chord_um"] < 79.95)):
            raise ValueError(f"Inconsistent short chord data for {label}")
        row[label+"_min_chord_um"] = f["gielis_min_chord_um"]
        row[label+"_short"] = len(short[label])
    union = set().union(*short.values())
    flags = union.union(*collapsed.values())
    if not (m["probe_topology_ok"] and m["gielis_short_count"] == row["source_short"]
            and sorted(union) == list(map(tuple, m["all_short_cells"]))
            and m["requires_geometry_review"] == bool(flags)):
        raise ValueError(f"Inconsistent review flags for {device} {variant}")
    row["short_union"] = len(union)
    details = []
    for i, j in sorted(flags):
        k = i, j
        if not (0 <= i < 50 and 0 <= j < 50 and shell[k]
                and (sid[k] == 5 if k in union else sid[k] in (0, 2))):
            raise ValueError("Unexpected flagged cell")
        src = short["source"].get(k, {})
        # Local profiles agree up to rigid rotation exactly when these parameters agree.
        local = np.delete(params[k], 2).tolist()
        cell = dict(device=device, variant=variant, i=i, j=j, shape=int(sid[k]),
                    angle_rad=params[i, j, 2], local_parameters=json.dumps(local, separators=(",", ":")),
                    short=k in union,
                    **{prefix+"degenerate": k in cells for prefix, cells in collapsed.items()})
        cell.update({name: src.get(name) for name in (
            "prescribed_um", "station_axis", "station_fraction", "station_um", "crossings",
            "opening_loss_pct", "opening_deviation_um")})
        cell.update({name+"_chord_um": group.get(k, {}).get("chord_um") for name, group in short.items()})
        if sid[k] in (0, 2):
            cell["prescribed_um"] = min(local[:2])*800.
            if not math.isclose(cell["prescribed_um"], 80., abs_tol=1.e-10):
                raise ValueError("Unexpected limiting rectangle or capsule")
        details.append(cell)
    return row, details


def verified_layout(folder, row, controls):
    p = row["provenance"]
    device = row["device_key"]
    with np.load(folder / "layouts" / (row["stem"] + ".npz"), allow_pickle=False) as data:
        sid, params, shell = data["unit_shape_id"], data["unit_params"], data["shell"]
        key = geometry_id(sid, params)
        a = p["source"]
        if a == "paper_design":
            arm = p["arm"]
            expected, metrics, meta = inspect_arm(arm, policy="common")
            if (p["policy"] != "common" or not arm.startswith(device + "_")
                    or p["metrics"] != metrics
                    or any(not np.array_equal(data[k], v) for k, v in expected.items())):
                raise ValueError(f"Paper layout mismatch for {arm}")
            pinned, variant = meta["key"], arm.rsplit("_", 1)[1]
        elif a == "robust_40mm":
            from types import SimpleNamespace
            from .cad_layout import load_robust_layout

            # Only the six IDs are needed to count shapes. Do not import the
            # V6 solver from a temporary directory during an offline file audit.
            expected, ref = load_robust_layout(device, SimpleNamespace(SHAPE_NAMES=range(6)))
            pinned, variant = expected["key"], "robust"
            if row["mode"] != "robust_locked" or p != ref["provenance"]:
                raise ValueError(f"Robust decision or performance mismatch for {device}")
            fields = {k: p[k] for k in ("source", "archive_commit", "source_variant",
                                        "target_scale_mm", "target_height_mm", "tolerance_um")}
            fields.update(unit_shape_id=expected["unit_shape_id"], unit_params=expected["unit_params"],
                          shell=expected["shell_mask"],
                          metrics_sha256=p["archive_sha256"]["robust_40mm_metrics.json"],
                          reconfirm_sha256=p["archive_sha256"]["cad_reconfirm.json"])
            if any(k not in data or not np.array_equal(data[k], v) for k, v in fields.items()):
                raise ValueError(f"Robust frozen layout mismatch for {device}")
            fh = p["finite_height_1p6mm"]
            if (row["reference_side_mm"] != 40.
                    or row["h_eff_ref_scaled_um"] != round(fh["nominal_h_min_um"], 4)
                    or row["g_min_ref_scaled_um"] != round(fh["nominal_g_min_um"], 4)):
                raise ValueError(f"Wrong 40 mm reference dimensions for {device}")
        elif a == "Current_Full_CoDesign":
            pinned, variant = controls["v6"][device]["key"], "v6"
        elif a == "Paper_Original" and device == "circ_rot":
            pinned, variant = controls["baseline"]["key"], "rect"
        else:
            raise ValueError("Unrecognized CAD source")
        if variant in ("v6", "rect"):
            pin = controls["baseline"] if variant == "rect" else controls["v6"][device]
            expected = dict(mesh=20, C=pin["C_matrix"], **{k: pin[k] for k in (
                "E_worst", "J_core_spectral", "polar_iso_gain", "polar_rot_deg")})
            if p["metrics"] != [expected]:
                raise ValueError(f"Inconsistent control performance for {device} {variant}")
        if not key == row["layout_sha256"] == p["key"] == data["key"].item() == pinned:
            raise ValueError(f"Source SHA-256 mismatch for {device} {variant}")
    return (device, variant), (sid, params, shell)


def _check_operating_conditions(actual, controls):
    """Allow round-off across sparse solver builds, including in the residual."""
    expected = compute_hydraulic_table(40., 1.6, {
        "a1_micro_brinkman_depth": {"by_depth": {"160um": controls["track_a_160um"]}}})

    def same(a, b):
        if isinstance(b, str):
            return a == b
        if isinstance(b, list):
            return isinstance(a, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if isinstance(b, dict):
            return isinstance(a, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in b)
        return type(a) in (int, float) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)

    values = actual.copy()
    residual = values.pop("cell_relative_residual")
    expected.pop("cell_relative_residual")
    if not 0 <= residual < 1e-8 or not same(values, expected):
        raise ValueError("Hydraulic table disagrees with the 40 mm background cell")


def _check_guide(folder, report):
    """Compare rendered partner tables to the audited rows, independent of their file hashes."""
    text = (folder / _readme(40.)).read_text(encoding="utf8")
    tables = [line.strip("|").strip().split(" | ") for line in text.splitlines() if line.startswith("| ")]
    if not all(phrase in text for phrase in ("40 × 40 mm", "节距 0.8 mm", "柱高 1.6 mm",
                                            "1.624–4.873 mL/min", "11.74–35.21 Pa")):
        raise ValueError("Experimental dimensions or background window missing")
    if report["source"] == "robust" and (
            not all(t in text for t in ("标称顶隙为零", "标称和 29 种", "2.5D Brinkman"))
            or any(t in text for t in ("精准命中", "全面更低", "抗 ±5", "--scale-mm"))):
        raise ValueError("Out-of-scope robust performance or resizing claims")
    for item in report["devices"]:
        p = item["provenance"]
        rows = [r for r in tables if r[0] == f"`{item['stem']}`"]
        robust = item["mode"] == "robust_locked"
        if len(rows) != (5 if robust else 3):
            raise ValueError(f"Missing or repeated partner record for {item['stem']}")
        dimensions, process, response = rows[:3]
        m = item["manufacturing"]
        if (dimensions[2:5] != [f"{item['min_width_all_checks_um']:.4f}", f"{item['min_gap_all_checks_um']:.4f}",
                                f"`{item['layout_sha256'][:16]}`"]
                or ("复查轮廓" in dimensions[-1]) != m["requires_geometry_review"]
                or int(process[-1]) != len(m["all_short_cells"])):
            raise ValueError(f"Guide scale or profile warnings disagree for {item['stem']}")
        grids = {r["mesh"]: r for r in p["metrics"]}
        for grid, col in ((20, 2), (35, 5)):
            r = grids.get(grid)
            expected = ["N/A"]*3
            if r is not None:
                e = r.get("E", r.get("E_worst"))
                j = r.get("J", r.get("J_core_spectral"))
                x, y = r["C"][0][0], r["C"][1][0]
                expected = [f"{math.hypot(e, j):.4f}",
                            f"{r['polar_iso_gain']:.4f} / {r['polar_rot_deg']:+.2f}°",
                            f"{math.hypot(x, y):.4f} / {math.degrees(math.atan2(y, x)):+.2f}°"]
            if response[col:col+3] != expected:
                raise ValueError(f"Guide M{grid} loss, polar or +X projection differs for {item['stem']}")
        if robust:
            depth, fine = rows[3:]
            fh, high = p["finite_height_1p6mm"], p["high_grid"]
            r = fh["M40_nominal"]
            if (p["archive_commit"] not in text or fine[1] != p["source_variant"]
                    or depth[1:] != [f"{r['L']:.4f} ({r['E']:.4f} / {r['J']:.4f})",
                                     f"{r['gain']:.4f} / {r['angle_deg']:+.2f}°", f"{fh['W_worst_57_L']:.4f}",
                                     f"{fh['worst_30case_h_min_um']:.2f} / {fh['worst_30case_g_min_um']:.2f}"]
                    or fine[3:5] != [f"{high[g]['F']:.7f} / {high[g]['fab_F']:.7f}" for g in ("M50", "M60")]
                    or fine[-1] != dimensions[-1] or ("暂缓" in fine[-1]) != (high["status"] == "hold")):
                raise ValueError(f"Guide model result or high-grid hold differs for {item['stem']}")


def _delivery_rows(folder, source, paired):
    r = verify_delivery(folder)
    if r["source"] != source or r["parameters"] != dict(
            scale_mm=40., pitch_mm=.8, pillar_height_mm=1.6, base_margin_mm=2.,
            base_thickness_mm=2., chamfer_mm=2.):
        raise ValueError("Unexpected test source or dimensions")
    controls = json.loads((DATA / "cad_controls.json").read_bytes())
    _check_operating_conditions(r["hydraulics_reference"], controls)
    if paired:
        _check_guide(folder, r)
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
        if paired:
            p = item["provenance"]
            if k[1] != "robust":
                if k[1] in ("matched", "free"):
                    h, g = p["thickness_um"], p["clearance"]["min_gap_um"]
                else:
                    pin = controls["baseline"] if k == RECT else controls["v6"][k[0]]
                    h, g = pin["h_eff_min_um"], pin["min_clearance_um"]
                if (item["reference_side_mm"] != 4. or item["h_eff_ref_scaled_um"] != round(h*10, 4)
                        or item["g_min_ref_scaled_um"] != round(g*10, 4)):
                    raise ValueError(f"Incorrect 4 mm prototype reference scaling for {k}")
            summary.update({key: item[key] for key in ("reference_side_mm", "h_eff_ref_scaled_um",
                                                       "g_min_ref_scaled_um")})
            summary.update(source_variant=p.get("source_variant"),
                           high_grid_status=p.get("high_grid", {}).get("status"),
                           requires_geometry_review=item["manufacturing"]["requires_geometry_review"])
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

    expected = expected_cases(source)
    if set(rows) != expected:
        raise ValueError(f"Unexpected case set: {set(rows) ^ expected}")
    return rows, layouts


def summarize(folder, robust=None):
    """Validate both controls before counting the shared rectangle only once."""
    rows, layouts = _delivery_rows(folder, "both", robust is not None)
    if robust is not None:
        extra, arrays = _delivery_rows(robust, "robust", True)
        if extra.pop(RECT) != rows[RECT] or not all(
                np.array_equal(a, b) for a, b in zip(arrays.pop(RECT), layouts[RECT], strict=True)):
            raise ValueError("Paired deliveries disagree on the shared rectangle or Gmsh version")
        rows.update(extra)
        layouts.update(arrays)
    for (device, variant), out in rows.items():
        ids, params, mask = layouts[device, variant]
        a, b, m = layouts[device, "v6"]
        delta = (ids != a) | (np.abs(params - b) > 1e-10).any(axis=2)
        if not np.array_equal(mask, m) or delta[~mask].any():
            raise ValueError(f"Shell or background mismatch {device}")
        out.update(changed_shape_vs_v6=int((ids != a).sum()), changed_cells_vs_v6=int(delta.sum()))
    return rows


def plot_audit(folder, runs, output, robust=None):
    """Show changed shell cells and worst measurements across the two CAD writers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    controls = json.loads((DATA / "cad_controls.json").read_bytes())
    items = json.loads((folder / "QA_Verification_Report.json").read_bytes())["devices"]
    layouts = dict(verified_layout(folder, q, controls) for q in items)
    variants = ["free", "matched"]
    if robust:
        items = json.loads((robust / REPORT).read_bytes())["devices"]
        layouts.update(verified_layout(robust, q, controls) for q in items)
        variants.append("robust")
    fig = plt.figure(figsize=(13, 10.8 if robust else 8.6), facecolor="white")
    grid = fig.add_gridspec(len(variants), 6, left=.092, right=.985, top=.826, bottom=.395,
                           hspace=.29, wspace=.18)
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
        for row, variant in enumerate(variants):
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
    for i, (variant, color) in enumerate(zip(["v6", *variants], ("#8394A5", blue, rust, "#725899"))):
        vals = [min(run[dev, variant]["gap_min_um"] for run in runs) for dev in DEVICES]
        gap.scatter(vals, np.arange(6) + .2 * (i-len(variants)/2), s=25, color=color,
                    label=variant.title(), zorder=3)
    gap.set_yticks(range(6), tags)
    gap.set_xlim(75, 173)
    gap.axvline(80, color=ink, lw=1, ls="--")
    gap.legend(loc="upper center", ncol=len(variants)+1, bbox_to_anchor=(.48, 1.22), frameon=False,
               handletextpad=.3, columnspacing=1., fontsize=9)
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


def plot_manufacturing(table, output):
    """Plot each layout once after cross-writer agreement on the flagged cells."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    with table.open(encoding="utf8") as stream:
        records = {(q["device"], q["variant"]): q for q in csv.DictReader(stream)
                   if q["gmsh"] == "4.15.2"}
    devices = ("circ_cloak", "circ_conc", "circ_rot", "comp_cloak", "comp_conc", "comp_rot")
    labels = ("Circular cloak", "Circular concentrator", "Circular rotator",
              "Complex cloak", "Complex concentrator", "Complex rotator")
    variants = ["free", "matched", "v6"]
    if ("circ_rot", "robust") in records:
        variants.insert(2, "robust")
    ink, teal, amber, plum = "#19354B", "#066E74", "#AA4721", "#60468F"
    fig = plt.figure(figsize=(12.4, 5.65), facecolor="white")
    fig.text(.033, .91, "40 mm arrays    /    geometric screening", color=ink, weight="bold", size=18)
    fig.text(.034, .85, "Each entry covers 2,500 pillars. The two STEP writers agree on which cells to review.",
             color=ink, size=11)
    fields = [("r40_degenerate", "A    Zero-margin cores", teal),
              ("short_union", "B    Short chords", amber),
              ("r40_max_opening_loss_pct", "C    Peak area loss (%)", plum)]
    for col, (field, title, color) in enumerate(fields):
        matrix = np.array([[float(records[d, v][field]) for v in variants]
                           for d in devices])
        ax = fig.add_axes([.193+col*.27, .173, .237, .535])
        if col == 0:
            # Retain the full count range without washing out smaller entries.
            shaded = np.sqrt(matrix)
        else:
            shaded = matrix
        cmap = LinearSegmentedColormap.from_list("scale", ["#F0F4F7", color])
        ax.imshow(shaded, vmin=0, cmap=cmap, aspect="auto", interpolation="nearest")
        ax.set_title(title, color=ink, loc="left", pad=13, size=12, weight="bold")
        ax.set_xticks(range(len(variants)), [v.title() for v in variants])
        ax.set_yticks(range(6), labels if col == 0 else [""]*6)
        ax.tick_params(length=0, pad=8, colors=ink, labelsize=10.5)
        ax.spines[:].set_visible(False)
        for i, j in np.ndindex(matrix.shape):
            value = matrix[i, j]
            ax.text(j, i, f"{value:.2f}" if col == 2 else str(int(value)),
                    color="white" if shaded[i, j] > .60*shaded.max() else ink,
                    ha="center", va="center", fontsize=11, weight="bold" if value > 0 else "normal")
        for x in np.arange(len(variants)-1) + .5:
            ax.axvline(x, color="white", lw=2)
        for y in np.arange(.5, 5., 1.):
            ax.axhline(y, color="white", lw=4 if y == 2.5 else 2)
    fig.text(.034, .048, "A and C use a 40 µm disk on source profiles. B counts unique cells flagged by the source or any readback at 65 + 33 cuts.",
             color=ink, size=10)
    fig.savefig(output, dpi=190)
    plt.close(fig)


def _archive(path, version, kind, source_sha256):
    audit = verify_archive(path)
    if (audit["gmsh"], audit["kind"], audit["source_sha256"]) != (version, kind, source_sha256):
        raise ValueError(f"Independent archive check failed for {path.name}")
    with ZipFile(path) as z:
        types = Counter(Path(n).suffix for n in z.namelist())
    return dict(name=path.name, bytes=path.stat().st_size, sha256=audit["sha256"],
                members_by_extension=dict(sorted(types.items())))


def _step_summary(rows):
    totals = {key: sum(q[f"{f}_{key}"] for q in rows for f in ("pillars", "insert"))
              for key in ("solids_checked", "side_faces", "occ_raw_over_1pct")}
    for key in (*STEP_LIMITS, *STEP_DIAGNOSTICS):
        totals[key] = max(q[f"{f}_{key}"] for q in rows for f in ("pillars", "insert"))
    for key in ("base_volume_rel_error", "base_side_area_rel_error"):
        totals["max_"+key] = max(q[key] for q in rows)
    return totals


def _screen_summary(rows, cells):
    summary = dict(checked_cells=2500*len(rows), review_layouts=sum(q["requires_geometry_review"] for q in rows),
                   short_layouts=sum(q["short_union"] > 0 for q in rows),
                   zero_margin_layouts=sum(q["r40_degenerate"] > 0 for q in rows),
                   flagged_by_shape=dict(Counter(q["shape"] for q in cells)),
                   short_union=sum(q["short_union"] for q in rows),
                   short_profiles=len({q["local_parameters"] for q in cells if q["short"]}))
    for prefix in ("r20_", "r40_"):
        for key in ("degenerate", "empty", "split", "fluid_connected"):
            summary[prefix+key] = sum(q[prefix+key] for q in rows)
        for key in ("max_opening_loss_pct", "max_opening_deviation_um"):
            summary[prefix+key] = max(q[prefix+key] for q in rows)
    for fmt in ("source", "dxf", "pillars", "insert", "stl"):
        key = fmt+"_min_chord_um"
        summary[key] = min(q[key] for q in rows if q[key] is not None)
        summary[fmt+"_short"] = sum(q[fmt+"_short"] for q in rows)
    return summary


def _compare_details(first, second):
    """Match per-cell flags and per-format short chords."""
    lengths = {}
    for row, other in zip(first, second, strict=True):
        if row.keys() != other.keys():
            raise ValueError("Mismatched evidence fields")
        for key, a in row.items():
            b = other[key]
            if key.endswith("_chord_um") and a is not None and b is not None:
                lengths[key] = max(lengths.get(key, 0.), abs(a-b))
            elif key != "gmsh" and a != b:
                raise ValueError(f"Writer-dependent manufacturing evidence for {key}")
    if not all(value <= .01 for value in lengths.values()):
        raise ValueError("Short chord discrepancy exceeds 0.01 um")
    return lengths


def _save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with path.open("rb") as file:
        return _digest(file)


def _verify_snapshot(snapshot):
    """Compare the recorded production tree and inputs to Git, including absent files."""
    import hashlib
    import shutil
    import subprocess
    from .cad_provenance import INPUTS, ROBUST_INPUTS, ROOT

    exe = shutil.which("git")
    if exe is None:
        raise ValueError("Git is required for the independent source comparison")
    head = snapshot["git"]["head"]
    tree = subprocess.check_output([exe, "ls-tree", "-r", "-z", "--name-only", head, "--",
                                    "verification", "reproduction", "scripts"], cwd=ROOT)
    paths = {p for p in tree.decode("utf8").split("\0") if p.endswith(".py")
             and not Path(p).name.startswith("test_")
             and Path(p).name not in ("cad_regression.py", "cad_matrix.py")}
    if paths != set(snapshot["sources"]) or "external/layout.npz" in snapshot["inputs"]:
        raise ValueError("Incomplete Git source tree or external input in the CAD matrix")
    inputs = INPUTS + (ROBUST_INPUTS if snapshot.get("include_robust") else ())
    selected = {**snapshot["sources"], **{p: snapshot["inputs"][p] for p in inputs}}
    batch = "".join(f"{head}:{path}\n" for path in selected)
    data = subprocess.check_output([exe, "cat-file", "--batch"], cwd=ROOT, input=batch.encode("utf8"))
    offset = 0
    for name, digest in selected.items():
        end = data.index(b"\n", offset)
        _, kind, size = data[offset:end].split()
        offset = end + 1 + int(size)
        raw = data[end+1:offset]
        offset += 1
        if name.endswith((".py", ".json")):
            raw = raw.replace(b"\r\n", b"\n")
        if kind != b"blob" or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Production snapshot differs from the Git commit at {name}")


def _cohort_evidence(folder, source, version, controls, identities):
    """Bind one delivery to its pinned inputs and the other writer's selection."""
    report = json.loads((folder / REPORT).read_bytes())
    recipe = json.loads((folder / "replay.json").read_bytes())
    snapshot = report["run_provenance"]
    identity = {k: snapshot[k] for k in ("source_sha256", "inputs_sha256", "git", "pinned_v6_commit")}
    if (report["source"] != source or report["gmsh_version"] != version
            or snapshot["include_v6"] != (source == "both")
            or snapshot.get("include_robust", False) != (source == "robust")
            or not identity["git"]["head"] or identity["git"]["dirty_paths"] != []):
        raise ValueError("Expected a clean, versioned export of the requested source and Gmsh")
    identity.update(source_files=len(snapshot["sources"]), input_files=len(snapshot["inputs"]))
    if source not in identities:
        _verify_snapshot(snapshot)
        identities[source] = identity, recipe["designs"]
    if identities[source] != (identity, recipe["designs"]):
        raise ValueError("Writer runs disagree on designs, sources or inputs")
    items, hashes = {}, {}
    for item in report["devices"]:
        key, layout = verified_layout(folder, item, controls)
        if key in items:
            raise ValueError(f"Duplicate layout {key}")
        items[key] = item, layout
        for role, suffix in (("pillars", "pillars_only_compound"), ("insert", "plugin_insert_with_base")):
            name = f"STEP/{item['stem']}_{suffix}.step"
            hashes["/".join((*key, role))] = item["sha256"][name]
    if set(items) != expected_cases(source):
        raise ValueError(f"Unexpected case set for {source}")
    single, full, *parts = zip_paths(folder)
    with (folder / MANIFEST).open("rb") as stream:
        manifest_digest = _digest(stream)
    record = dict(
        generated_utc=report["generated_utc"], runtime=snapshot["runtime"],
        started_utc=snapshot["started_utc"], run_sha256=snapshot["run_sha256"],
        manifest_sha256=manifest_digest, step_sha256=hashes,
        cell_relative_residual=report["hydraulics_reference"]["cell_relative_residual"],
        full=_archive(full, version, "CAD", identity["source_sha256"]),
        review=[_archive(p, version, "Review", identity["source_sha256"]) for p in (parts or [single])])
    return record, report, items


def dual_evidence(folders, runs, details_dir=None, robust=None):
    """Record the audited artifacts and reject two copies of one writer."""
    expected = {"4.15.2": "native-ap214", "5.0.0": "recovered-occt8-ap214"}
    versions = [next(iter(r.values()))["gmsh"] for r in runs]
    if len(versions) != 2 or set(versions) != expected.keys():
        raise ValueError("Expected one Gmsh 4.15.2 and one Gmsh 5.0.0 run")
    evidence, detail, flagged, identities = {}, {}, {}, {}
    controls = json.loads((DATA / "cad_controls.json").read_bytes())
    for index, (folder, run, version) in enumerate(zip(folders, runs, versions, strict=True)):
        primary, report, items = _cohort_evidence(folder, "both", version, controls, identities)
        base = identities["both"][0]
        if index == 0:
            exporter, hyd = report["exporter_sha256"], report["hydraulics_reference"]
        if robust is not None:
            companion, other, layouts = _cohort_evidence(
                robust[index], "robust", version, controls, identities)
            if (any(base[k] != identities["robust"][0][k] for k in ("source_sha256", "git", "pinned_v6_commit"))
                    or primary["runtime"] != companion["runtime"] or report["parameters"] != other["parameters"]):
                raise ValueError("Mismatched production snapshots in paired deliveries")
            # Both rectangles are audited. Keep the primary copy for unique-case statistics.
            duplicate, array = layouts.pop(RECT)
            original, layout = items[RECT]
            if (_prisms(duplicate) != _prisms(original)
                    or _screen(duplicate, array, *RECT) != _screen(original, layout, *RECT)):
                raise ValueError("Shared rectangle STEP or manufacturing results differ")
            items.update(layouts)
            primary["robust_delivery"] = companion
            primary["step_sha256"].update({k: v for k, v in companion["step_sha256"].items()
                                           if "/robust/" in k})
        if items.keys() != run.keys() or any(run[k]["key"] != item["layout_sha256"]
                                             for k, (item, _) in items.items()):
            raise ValueError("Matrix and delivery layouts disagree")
        if any(r[f + "_schema"] != expected[version] for r in run.values() for f in ("insert", "pillars")):
            raise ValueError(f"Unexpected STEP schema action for {version}")
        rows, cells = [], []
        for key in sorted(run):
            item, layout = items[key]
            m, c = _screen(item, layout, *key)
            rows.append(dict(gmsh=version, **m, **_prisms(item)))
            cells.extend(c)
        detail[version], flagged[version] = rows, cells
        raw, role, worst = max(((d["step_"+f+"_qa"]["prism_qa"]["max_occ_raw_volume_rel_error"], f, k)
                                for k, (d, _) in items.items() for f in ("pillars", "insert")))
        witness = items[worst][0]["step_"+role+"_qa"]["prism_qa"]["worst_occ_raw"]
        evidence[version] = dict(
            **primary, cases=dict(Counter(r["variant"] for r in run.values())),
            step=_step_summary(rows), manufacturing=_screen_summary(rows, cells),
            worst_occ_raw=dict(device=worst[0], variant=worst[1], role=role, relative_error=raw, **witness),
            serialized_profiles=len(run)*4*2500, step_action=expected[version], step_files=2*len(run),
        )
    a, b = expected
    screening = [{k: v for k, v in row.items() if not k.startswith(("base_", "insert_", "pillars_"))
                  or k.endswith(("_chord_um", "_short"))} for row in detail[a]+detail[b]]
    n = len(detail[a])
    chord = _compare_details(screening[:n], screening[n:])
    cell_chord = _compare_details(flagged[a], flagged[b])
    diffs = {}
    for field in ("volume_mm3", "side_area_mm2"):
        diffs[field] = max(abs(u[f+"_"+field]/v[f+"_"+field]-1)
                           for u, v in zip(detail[a], detail[b], strict=True) for f in ("insert", "pillars"))
    if not all(v <= 1e-8 for v in diffs.values()) or any(
            evidence[a]["step"][k] != evidence[b]["step"][k] for k in ("solids_checked", "side_faces")):
        raise ValueError("Cross-writer STEP integrals or topology disagree")
    measures = ("max_profile_error_um", "h_eff_min_um", "g_min_um")
    formats = ("dxf", "pillars", "insert", "stl")
    changes = {m: max(abs(a[f+"_"+m] - runs[1][key][f+"_"+m])
                      for key, a in runs[0].items() for f in formats) for m in measures}
    if max(changes.values()) > .01:
        raise ValueError(f"Cross-writer readback difference exceeds 0.01 um: {changes}")
    maxima = {f: max(r[f+"_max_profile_error_um"] for run in runs for r in run.values()) for f in formats}
    digests = {}
    if details_dir:
        for name, records in (("cad_prism_matrix.csv", detail[a]+detail[b]),
                              ("cad_manufacturing_cells.csv", flagged[a])):
            digests[name] = _save_csv(details_dir / name, records)
    extra = {} if robust is None else dict(
        robust_snapshot=identities["robust"][0],
        cohorts_per_writer={"both": 19, "robust": 7, "shared_rect": 1, "unique": 25})
    return dict(**extra, exporter_sha256=exporter, parameters=report["parameters"], versions=evidence,
                snapshot=base, csv_sha256=digests, max_relative_step_writer_difference=diffs,
                max_chord_writer_difference_um=chord, max_flagged_chord_writer_difference_um=cell_chord,
                max_abs_writer_difference=changes, max_profile_error_um=maxima,
                hydraulics_reference=hyd)


def _occ_files(evidence, inputs, counts, destination):
    """Require a matched re-read of every STEP, including zero-flag files and shared controls."""
    pending = {}
    for version, record in evidence["versions"].items():
        for source, delivery in (("both", record), ("robust", record["robust_delivery"])):
            for device, variant in expected_cases(source):
                for role in ("pillars", "insert"):
                    sha = delivery["step_sha256"]["/".join((device, variant, role))]
                    pending[version, source, device, variant, role] = sha
    rows = []
    for path in inputs:
        with path.with_suffix(".files.csv").open(encoding="utf8") as stream:
            for row in csv.DictReader(stream):
                k = tuple(row[name] for name in ("gmsh", "source", "device", "variant", "role"))
                if (pending.pop(k, None) != row["step_sha256"]
                        or int(row["solids_checked"]) != 2500 + (row["role"] == "insert")
                        or int(row["outliers"]) != counts[(k[0], *k[2:])]):
                    raise ValueError(f"Independent OCC file inventory mismatch at {k}")
                rows.append(row)
    if pending:
        raise ValueError(f"Missing independent OCC files: {sorted(pending)}")
    name = "cad_occ_files.csv"
    evidence["csv_sha256"][name] = _save_csv(destination / name, rows)


def _occ_recheck(evidence, inputs, destination):
    """Require both reruns to account for every >1% diagnostic in every STEP file."""
    with (destination / "cad_prism_matrix.csv").open(encoding="utf8") as stream:
        cases = list(csv.DictReader(stream))
    counts, maxima, expected_maxima = Counter(), Counter(), {}
    for q in cases:
        for f in ("pillars", "insert"):
            k = q["gmsh"], q["device"], q["variant"], f
            counts[k] = int(q[f+"_occ_raw_over_1pct"])
            if counts[k]:
                expected_maxima[k] = float(q[f+"_max_occ_raw_volume_rel_error"])
    if "robust_snapshot" in evidence:
        _occ_files(evidence, inputs, counts, destination)
    lookup, rows = {}, []
    for path in inputs:
        with path.open(encoding="utf8") as stream:
            for q in csv.DictReader(stream):
                k = q["gmsh"], q["device"], q["variant"], q["role"]
                ij = int(q["i"]), int(q["j"])
                if (k not in counts or (k, ij) in lookup or not (0 <= min(ij) <= max(ij) < 50)
                        or not .01 < float(q["raw_rel"]) < math.inf):
                    raise ValueError(f"Unexpected or duplicate OCC control {k} {ij}")
                expected = evidence["versions"][k[0]]["step_sha256"]["/".join(k[1:])]
                if q["step_sha256"] != expected:
                    raise ValueError("Independent quadrature refers to another STEP artifact")

                def relative(a, b):
                    x, y = float(q[a]), float(q[b])
                    if not (0 < x < math.inf and 0 < y < math.inf):
                        raise ValueError("Nonpositive or nonfinite integral")
                    return abs(x/y - 1)

                for measure, units in (("volume", "mm3"), ("side_area", "mm2")):
                    metric = f"{measure}_{units}"
                    ref = "gauss1024_"+metric
                    native = relative("native_"+metric, ref)
                    if not math.isclose(native, float(q["native_vs_gauss_"+measure+"_rel"]), abs_tol=1e-14):
                        raise ValueError("Incorrect OCC to quadrature comparison")
                    for name, label in (("gauss256_", "gauss_delta_"), ("refined_", "refined_vs_gauss_")):
                        error = relative(name+metric, ref)
                        if (not math.isclose(error, float(q[label+measure+"_rel"]), abs_tol=1e-14)
                                or not error < 1e-5):
                            raise ValueError(f"Independent STEP integration failed for {k} {ij}")
                if not math.isclose(relative("native_volume_mm3", "native_area_times_height_mm3"),
                                    float(q["raw_rel"]), abs_tol=1e-12):
                    raise ValueError("Incorrect native volume difference")
                maxima[k] = max(maxima[k], float(q["raw_rel"]))
                counts[k] -= 1
                lookup[k, ij] = q
                rows.append(q)
    if any(counts.values()):
        raise ValueError("Missing or extra independent OCC checks")
    if any(not math.isclose(maxima[k], x, rel_tol=0., abs_tol=1e-12) for k, x in expected_maxima.items()):
        raise ValueError("Per-file native mass discrepancy disagrees with STEP report")
    for version, report in evidence["versions"].items():
        current = [r for r in rows if r["gmsh"] == version]
        if not math.isclose(max(float(r["raw_rel"]) for r in current),
                            report["step"]["max_occ_raw_volume_rel_error"], abs_tol=1e-12):
            raise ValueError("Maximum native mass discrepancy disagrees with export")
        for q in current:
            for v in evidence["versions"]:
                for role in ("pillars", "insert"):
                    if ((v, q["device"], q["variant"], role), (int(q["i"]), int(q["j"]))) not in lookup:
                        raise ValueError("Mismatch between affected STEP cells")
        report["gauss"] = dict(occurrences=len(current), max_relative_errors={
            name: max(float(r[name]) for r in current) for name in
            ("gauss_delta_volume_rel", "gauss_delta_side_area_rel",
             "refined_vs_gauss_volume_rel", "refined_vs_gauss_side_area_rel")})
    name = "cad_occ_quadrature.csv"
    evidence["csv_sha256"][name] = _save_csv(destination / name, rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--robust", type=Path, nargs="+", help="Paired robust directories in the same writer order")
    parser.add_argument("--output", type=Path, default=DATA / "cad_matrix.csv")
    parser.add_argument("--figure", type=Path, help="Optional comparison PNG")
    parser.add_argument("--evidence", type=Path, help="Require both supported writers and record ZIP digests")
    parser.add_argument("--screen-figure", type=Path, help="Optional manufacturing screen PNG")
    parser.add_argument("--occ", type=Path, nargs=2, help="Per-writer independent integration CSVs")
    args = parser.parse_args(argv)
    if (args.occ or args.screen_figure) and not args.evidence:
        parser.error("--occ and --screen-figure require --evidence")
    if args.robust and len(args.robust) != len(args.folders):
        parser.error("Supply one --robust directory per primary delivery")
    companions = args.robust or [None]*len(args.folders)
    runs = [summarize(f, r) for f, r in zip(args.folders, companions, strict=True)]
    records = []
    for run in runs:
        for k in sorted(run):
            if run[k]["key"] != runs[0][k]["key"]:
                raise ValueError(f"Version-dependent layout {k}")
            records.append(run[k])
    if not args.evidence:
        _save_csv(args.output, records)
        if args.figure:
            plot_audit(args.folders[0], runs, args.figure, companions[0])
    else:
        # Keep an existing published bundle intact if a later check rejects the inputs.
        folder = args.evidence.parent
        with TemporaryDirectory(dir=folder) as temp:
            stage = Path(temp)
            evidence = dual_evidence(args.folders, runs, stage, args.robust)
            if args.occ:
                _occ_recheck(evidence, args.occ, stage)
            targets = {stage / name: folder / name for name in evidence["csv_sha256"]}
            evidence["analysis_sources"] = {
                f"verification/{name}": _file(Path(__file__).with_name(name)) for name in
                ("cad_matrix.py", "cad_regression.py", "test_cad_chord.py")}
            for name in ("cad_probe_convergence.csv", "cad_chord_refinement.csv"):
                with (DATA / name).open("rb") as stream:
                    evidence["csv_sha256"][name] = _digest(stream)
            if args.output.name in evidence["csv_sha256"]:
                parser.error("--output conflicts with an evidence table")
            evidence["csv_sha256"][args.output.name] = _save_csv(stage / "geometry.csv", records)
            targets[stage / "geometry.csv"] = args.output
            if args.screen_figure:
                plot_manufacturing(stage / "cad_prism_matrix.csv", stage / "screen.png")
                targets[stage / "screen.png"] = args.screen_figure
            if args.figure:
                plot_audit(args.folders[0], runs, stage / "geometry.png", companions[0])
                targets[stage / "geometry.png"] = args.figure
            proof = stage / "evidence.json"
            proof.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                             encoding="utf8", newline="\n")
            targets[proof] = args.evidence
            if len({p.resolve() for p in targets.values()}) != len(targets):
                parser.error("Regression artifacts need distinct output paths")
            for artifact, target in targets.items():
                with TemporaryDirectory(dir=target.parent) as tmp:
                    dest = Path(tmp) / target.name
                    dest.write_bytes(artifact.read_bytes())
                    dest.replace(target)
    print(f"Verified {len(records)} records, {len(records)*10000:,} serialized profiles, {args.output}")


if __name__ == "__main__":
    main()
