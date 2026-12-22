"""Read a locked paper design for CAD without re-matching or re-solving it."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from reproduction.geometry import device_region_masks, unit_centroids_mm
from .limit_work import DATA
from .neighbor_fields import geometry_id
from .paper_design import inspect_arm
from .port_search import label
from .study_lattice_mfdco import REV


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
            "limit_results.json": hashlib.sha256(raw).hexdigest(),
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
