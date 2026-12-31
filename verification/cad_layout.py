"""Read a locked paper design for CAD without re-matching or re-solving it."""
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from reproduction.geometry import BG_PILLAR_N, DOMAIN_SIZE_MM, device_region_masks, unit_centroids_mm
from .limit_work import DATA
from .neighbor_fields import geometry_id
from .paper_design import inspect_arm
from .port_search import label
from .study_lattice_mfdco import REV


ROBUST_SIDE_MM = 40.0
ROBUST_HEIGHT_MM = 1.6
ROBUST_ARCHIVE = "01f3a33964ae525ebc73c81ea287bb025a0222b6"
# LF-normalized JSON, exact binary NPZ. A new experiment requires an explicit
# re-lock after checking the historical selection and measured error tables.
ROBUST_DIGESTS = {
    "robust_40mm_metrics.json": "987c85a4621691da7acde82da36481ad7062ae695a077798fb4a565411ad5527",
    "robust_40mm_layouts.npz": "c84351ee5710d0ffca6159cfd23c3926ed45c0cf516d285b87fe1f8cb48c682c",
    "cad_reconfirm.json": "5c87684b0bb014f539f0b8320a51f902113b658b72e27b6731999abbb8875351",
}


def reference_dimensions(ref, side_mm):
    """Reference lengths are in micrometres at the *source* array side."""
    side = ref.get("reference_side_mm", DOMAIN_SIZE_MM)
    ratio = side_mm / side
    return dict(reference_side_mm=side,
                h_eff_ref_scaled_um=round(ref["h_eff_min_um"] * ratio, 4),
                g_min_ref_scaled_um=round(ref["min_clearance_um"] * ratio, 4))


def _checked_json(name):
    raw = (DATA / name).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != ROBUST_DIGESTS[name]:
        raise ValueError(f"{name} differs from the locked CAD archive")
    return json.loads(raw)


def validate_robust_metrics(device, key, p):
    """Validate a self-contained specimen record, including its high-grid decision."""
    high = p["high_grid"]
    fh = p["finite_height_1p6mm"]
    metrics = p["metrics"]
    if (p["source"] != "robust_40mm" or p["V6"] != REV or p["device"] != device
            or p["key"] != key or high["key"] != key or high["source_variant"] != p["source_variant"]
            or p["archive_commit"] != ROBUST_ARCHIVE or p["archive_sha256"] != ROBUST_DIGESTS
            or p["target_scale_mm"] != ROBUST_SIDE_MM
            or not p["target_height_mm"] == fh["target_height_mm"] == ROBUST_HEIGHT_MM
            or not p["tolerance_um"] == fh["tolerance_um"] == 5.
            or fh["scenarios_evaluated"] != 57):
        raise ValueError("Robust CAD identity or experimental conditions disagree")
    if len(metrics) != 2 or {r["mesh"] for r in metrics} != {20, 35}:
        raise ValueError("Expected exactly one M20 and M35 record")

    def near(x, y):
        return math.isclose(x, y, rel_tol=1.e-10, abs_tol=1.e-12)

    nominal = [fh["M30_nominal"], fh["M40_nominal"]]
    for r in [*metrics, *nominal]:
        if min(r["E"], r["J"]) < 0 or not near(math.hypot(r["E"], r["J"]), r["L"]):
            raise ValueError("Inconsistent robust loss")
    for r in metrics:
        c = np.asarray(r["C"], dtype=float)
        if (r["key"] != key or c.shape != (2, 2) or not np.isfinite(c).all()
                or not 0 <= r["rel_res"] < 1e-8 or not np.linalg.det(c) > 0
                or not near(math.sqrt(np.linalg.det(c)), r["polar_iso_gain"])
                or not near(math.degrees(math.atan2(c[1, 0]-c[0, 1], np.trace(c))), r["polar_rot_deg"])):
            raise ValueError("Invalid 2D geometry, polar decomposition or residual")
    if (not near(max(r["L"] for r in nominal), fh["N_nominal_max_L"])
            or fh["W_worst_57_L"] < fh["N_nominal_max_L"]
            or any(not 80 <= fh["worst_30case_" + k] <= fh["nominal_" + k]
                   for k in ("h_min_um", "g_min_um"))):
        raise ValueError("Inconsistent 2.5D or manufacturing envelope")
    entry = dict(key=key, source_variant=p["source_variant"], metrics_2d=metrics, finite_height_1p6mm=fh)
    raw = json.dumps(entry, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")
    if hashlib.sha256(raw).hexdigest() != high["entry_sha256"]:
        raise ValueError("Robust metrics do not match the reconfirmed specimen")
    for mesh in ("M50", "M60"):
        if not all(math.isfinite(high[mesh][k]) and high[mesh][k] >= 0 for k in ("F", "fab_F")):
            raise ValueError("Invalid high-grid response")
    if (type(high["strict_pass"]) is not bool
            or high["status"] != ("screen_pass" if high["strict_pass"] else "hold")
            or (high["strict_pass"] and any(high[m]["F"] > high[m]["fab_F"] for m in ("M50", "M60")))):
        raise ValueError("Inconsistent high-grid disposition")


def _decision(meta, device, matched):
    """Check the proposal, the measured pair and the selected archived search row."""
    raw = (DATA / "limit_results.json").read_bytes()
    archive = json.loads(raw)
    case = archive["cases"][meta["arm"]]
    stage = case["stages"]["plain"]
    search = stage["search"]
    choice = stage["methods"][meta["limit_method"]]
    lock = choice["lock"]
    selected, proposal = choice["selected"], choice["proposal"]
    keys = [case["keys"][i] for i in stage["index"]]
    if (archive["V6"] != REV or (search["device"], search["matched"]) != (device, matched)
            or lock["stage"] != "plain" or lock["mode"] != meta["limit_method"]
            or lock["keys"] != keys or keys != [r["key"] for r in search["rows"]]
            or not 0 < proposal < len(keys) or lock["proposal"] != proposal
            or choice["queries"] != [[20, 0], [20, proposal]] or selected not in (0, proposal)
            or keys[selected] != meta["key"] or choice["key"] != meta["key"]):
        raise ValueError("paper CAD source does not match the archived MF-DCO decision")
    meta.update(
        device=device, matched=matched, selected=selected, proposal=proposal, V6=REV,
        archive_sha256={
            "limit_results.json": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
            "limit_layouts.npz": hashlib.sha256((DATA / "limit_layouts.npz").read_bytes()).hexdigest(),
        },
    )
    return search["rows"][selected]


def _read_npz(path, expected, meta):
    """Use supplied arrays only after verifying them against the specified paper arm."""
    path = Path(path)
    raw = path.read_bytes()
    fields = ("unit_shape_id", "unit_params", "idx", "key")
    with np.load(io.BytesIO(raw), allow_pickle=False) as bundle:
        if not all(field in bundle for field in fields):
            raise ValueError("paper CAD layout requires unit_shape_id, unit_params, idx and key")
        sid, params, idx, key = (bundle[field] for field in fields)
        # geometry_id converts to int32 and float64. Reject nonintegral IDs and
        # compare arrays before conversion to avoid accepting lossy hash aliases.
        if (sid.dtype.kind not in "iu" or params.dtype.kind != "f" or idx.dtype.kind not in "iu"
                or key.shape != () or key.item() != meta["key"]
                or not np.array_equal(sid, expected["unit_shape_id"])
                or not np.array_equal(params, expected["unit_params"])
                or not np.array_equal(idx, expected["idx"])):
            raise ValueError(f"{path.name} differs from locked {meta['arm']}/{meta['policy']} layout")
        for field in ("shell", "arm", "stage", "policy", "limit_method"):
            if field in bundle and not np.array_equal(bundle[field], expected[field]):
                raise ValueError(f"{path.name} has inconsistent {field}")

    meta["layout_file"] = dict(name=path.name, sha256=hashlib.sha256(raw).hexdigest())
    # The run CLI stores arm/policy in a companion JSON, whereas inspect
    # embeds them in the NPZ itself. Some policies select the same geometry.
    if path.name.endswith("_layout.npz"):
        decision = path.with_name(path.name.removesuffix("_layout.npz") + "_decision.json")
        if decision.is_file():
            sidecar = decision.read_bytes()
            record = json.loads(sidecar)
            certified = meta["policy"] == "certified"
            if (record.get("policy") != ("screen" if certified else meta["policy"])
                    or record.get("certified") is not certified
                    or any(record.get(k) != meta[k] for k in
                           ("key", "device", "matched", "arm", "stage", "selected", "proposal"))):
                raise ValueError(f"{decision.name} differs from the requested paper decision")
            meta["decision_file"] = dict(name=decision.name, sha256=hashlib.sha256(sidecar).hexdigest())
    return sid, params, idx


def _boxes(sid, params):
    """Conservative bounds for V6 polygon pruning, in local unit-pitch coordinates."""
    w, h, theta = np.moveaxis(params[..., :3], -1, 0)
    # A capsule with w < h reduces to a circle of diameter h in the frozen model.
    w = np.where(sid == 2, np.maximum(w, h), w)
    c, s = np.abs(np.cos(theta)), np.abs(np.sin(theta))
    dx, dy = 0.5 * (w*c + h*s), 0.5 * (h*c + w*s)
    return np.stack((.5-dx, .5+dx, .5-dy, .5+dy), axis=-1)


def load_paper_layout(device, micro, *, matched=False, policy="common", layout_path=None):
    """Return CAD design and reference data from one archived mainline selection.

    If supplied, layout_path is the NPZ from paper_design inspect or run.
    The archived decision remains authoritative even for a self-consistent NPZ.
    Coordinates are [x, y], widths are in pitches and angles are in radians.
    """
    arrays, metrics, meta = inspect_arm(label(device, matched), policy)
    row = _decision(meta, device, matched)
    shell = arrays["shell"]
    expected_shell = device_region_masks(*unit_centroids_mm(), device)[1]
    if shell.dtype != bool or not np.array_equal(shell, expected_shell):
        raise ValueError("paper CAD shell does not match the requested device")
    if layout_path is None:
        sid, params, idx = arrays["unit_shape_id"], arrays["unit_params"], arrays["idx"]
    else:
        sid, params, idx = _read_npz(layout_path, arrays, meta)
    if (geometry_id(sid, params) != meta["key"] or idx.shape != (shell.sum(),)
            or not np.isin(sid, np.arange(6)).all() or not np.isfinite(params).all()
            or np.any(params[..., :2] <= 0)):
        raise ValueError("invalid locked CAD geometry")
    by_mesh = {r["mesh"]: r for r in metrics}
    if (len(by_mesh) != len(metrics) or not {20, 25, 30, 35}.issubset(by_mesh)
            or any(r["key"] != meta["key"] for r in metrics)):
        raise ValueError("archived performance does not match the locked CAD geometry")

    des = dict(device_key=device, unit_shape_id=sid, unit_params=params, idx=idx,
               shell_mask=shell, unit_bbox4=_boxes(sid, params), key=meta["key"])
    meta.update(source="paper_design", metrics=metrics, clearance=row["clearance"],
                thickness_um=row["thickness"])
    m20 = by_mesh[20]
    ref = dict(
        provenance=meta,
        shape_counts={micro.SHAPE_NAMES[k]: int(np.sum(arrays["unit_shape_id"][shell] == k))
                      for k in range(6)},
        h_eff_min_um=row["thickness"], min_clearance_um=row["clearance"]["min_gap_um"],
        E_worst=m20["E"], J_core_spectral=m20["J"], polar_iso_gain=m20["polar_iso_gain"],
        polar_rot_deg=m20["polar_rot_deg"],
    )
    return des, ref


def load_robust_layout(device, micro):
    """Return a research specimen and its scope, including any high-grid hold."""
    archive = _checked_json("robust_40mm_metrics.json")
    audit = _checked_json("cad_reconfirm.json")
    if audit["schema"] != "cad-reconfirm-v1" or audit["archive_commit"] != ROBUST_ARCHIVE:
        raise ValueError("Invalid high-grid evidence")
    if archive.get("schema") != "robust-40mm-v1" or archive.get("pinned_v6_commit") != REV:
        raise ValueError("robust 40 mm archive schema or pinned V6 commit mismatch")
    if device not in archive["devices"]:
        raise ValueError(f"unknown robust CAD device {device!r}")
    npz_path = DATA / "robust_40mm_layouts.npz"
    npz_raw = npz_path.read_bytes()
    npz_sha = hashlib.sha256(npz_raw).hexdigest()
    if not npz_sha == archive["layouts_npz_sha256"] == ROBUST_DIGESTS[npz_path.name]:
        raise ValueError("robust_40mm_layouts.npz SHA-256 mismatch")

    entry = archive["devices"][device]
    expected_shell = device_region_masks(*unit_centroids_mm(), device)[1]
    bg_w = BG_PILLAR_N / 50.0
    with np.load(io.BytesIO(npz_raw), allow_pickle=False) as bundle:
        sid = np.asarray(bundle[f"{device}__sid"])
        params = np.asarray(bundle[f"{device}__params"])
        shell = np.asarray(bundle[f"{device}__shell"])
        key = bundle[f"{device}__key"].item()

    if (sid.shape != expected_shell.shape or params.shape != (*sid.shape, 9)
            or sid.dtype.kind not in "iu" or params.dtype.kind != "f" or shell.dtype != bool
            or not np.array_equal(shell, expected_shell)):
        raise ValueError(f"robust CAD shell or array dtype invalid for {device}")
    if (key != entry["key"] or geometry_id(sid, params) != key
            or not np.isin(sid, np.arange(6)).all() or not np.isfinite(params).all()
            or np.any(params[..., :2] <= 0)):
        raise ValueError(f"invalid locked robust CAD geometry for {device}")
    bg = ~shell
    if not (np.all(sid[bg] == 0) and np.allclose(params[bg, 0], bg_w, atol=1e-12)
            and np.allclose(params[bg, 1], bg_w, atol=1e-12)
            and np.allclose(params[bg, 2:], 0.0, atol=1e-12)):
        raise ValueError(f"robust CAD modified non-shell background pillars for {device}")

    metrics = entry["metrics_2d"]
    fh = entry["finite_height_1p6mm"]
    meta = dict(
        source="robust_40mm",
        device=device,
        V6=REV,
        key=key,
        archive_branch=archive["archive_branch"],
        archive_commit=archive["archive_commit"],
        source_study=archive["source_study"],
        target_scale_mm=archive["target_scale_mm"],
        high_grid=audit["devices"][device],
        source_variant=entry["source_variant"],
        target_height_mm=float(archive["target_height_mm"]),
        tolerance_um=float(archive["tolerance_um"]),
        metrics=metrics,
        finite_height_1p6mm=fh,
        archive_sha256=ROBUST_DIGESTS.copy(),
    )
    validate_robust_metrics(device, key, meta)
    des = dict(device_key=device, unit_shape_id=sid, unit_params=params,
               shell_mask=shell, unit_bbox4=_boxes(sid, params), key=key)
    m20 = next(r for r in metrics if r["mesh"] == 20)
    ref = dict(
        provenance=meta,
        reference_side_mm=meta["target_scale_mm"],
        shape_counts={micro.SHAPE_NAMES[k]: int(np.sum(sid[shell] == k)) for k in range(6)},
        h_eff_min_um=float(fh["nominal_h_min_um"]),
        min_clearance_um=float(fh["nominal_g_min_um"]),
        E_worst=float(m20["E"]),
        J_core_spectral=float(m20["J"]),
        polar_iso_gain=float(m20["polar_iso_gain"]),
        polar_rot_deg=float(m20["polar_rot_deg"]),
    )
    return des, ref
