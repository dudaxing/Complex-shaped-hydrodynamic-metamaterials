"""Frozen 40 mm layouts for tolerance studies. No CAD or V6 checkout is needed.

Rebuild only the V6 archive from the two recorded production deliveries with
python -m verification.tol_layouts output/P0_Prism4 output/P0_Prism5
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from reproduction.geometry import device_region_masks, unit_centroids_mm
from .limit_work import DATA
from .neighbor_fields import DEVICES, geometry_id
from .paper_design import inspect_arm


ARCHIVE = DATA / "tol_v6_layouts.npz"
VARIANTS = ("free", "matched", "v6")
V6_FIELDS = tuple(f"{device}_{field}" for device in DEVICES for field in ("sid", "params"))


def _validate(device, sid, params, shell, key):
    # geometry_id casts to int32 and float64, so reject lossy conversions first.
    if (sid.shape != (50, 50) or sid.dtype != np.int32 or params.shape != (50, 50, 9)
            or params.dtype != np.float64 or not np.isin(sid, np.arange(6)).all()
            or not np.isfinite(params).all() or np.any(params[..., :2] <= 0)):
        raise ValueError(f"Invalid shape IDs or parameters for {device}")
    expected = device_region_masks(*unit_centroids_mm(), device)[1]
    if shell.dtype != bool or not np.array_equal(shell, expected):
        raise ValueError(f"Invalid shell mask for {device}")
    if np.any(sid[~shell] != 0) or np.any(params[~shell] != [.56, .56, 0., 0., 0., 0., 0., 0., 0.]):
        raise ValueError(f"Unexpected background outside the shell for {device}")
    if geometry_id(sid, params) != key:
        raise ValueError(f"Geometry digest mismatch for {device}")


def load_layouts(archive=ARCHIVE):
    """Return (device, variant) -> (shape IDs, pitch-based parameters) in study order."""
    controls = json.loads((DATA / "cad_controls.json").read_bytes())["v6"]
    layouts, keys = {}, set()
    with np.load(archive, allow_pickle=False) as data:
        if sorted(data.files) != sorted(V6_FIELDS):
            raise ValueError("Expected exactly six V6 geometry pairs")
        for device in DEVICES:
            for variant in VARIANTS:
                if variant == "v6":
                    sid, params = data[f"{device}_sid"], data[f"{device}_params"]
                    key = controls[device]["key"]
                    shell = device_region_masks(*unit_centroids_mm(), device)[1]
                else:
                    arrays, _, meta = inspect_arm(f"{device}_{variant}", policy="common")
                    sid, params = arrays["unit_shape_id"], arrays["unit_params"]
                    key, shell = meta["key"], arrays["shell"]
                _validate(device, sid, params, shell, key)
                if key in keys:
                    raise ValueError(f"Repeated geometry for {device}/{variant}")
                keys.add(key)
                layouts[device, variant] = sid, params
    return layouts


def _delivery(folder, version, reference):
    """Read only the archived manifest, report and layout members, never CAD geometry."""
    def checked(name, digest):
        raw = (Path(folder) / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {version} {name}")
        return raw

    manifest = json.loads(checked("delivery_manifest.json", reference["manifest_sha256"]))
    hashes = manifest["sha256"]
    name = "QA_Verification_Report.json"
    report = json.loads(checked(name, hashes[name]))
    if (report["gmsh_version"] != version or report["run_provenance"]["run_sha256"] != reference["run_sha256"]
            or not report["complete"] or not report["all_devices_pass"]):
        raise ValueError(f"Expected a verified Gmsh {version} delivery")
    records = {}
    for row in report["devices"]:
        device = row["device_key"]
        if row["mode"] == "paper_baseline_rect":
            continue
        if row["mode"] == "paper_locked" and row["provenance"]["policy"] == "common":
            variant = "matched" if row["provenance"]["matched"] else "free"
        elif row["mode"] == "ours_codesign":
            variant = "v6"
        else:
            raise ValueError("Unexpected CAD layout source")
        case = device, variant
        name = f"layouts/{row['stem']}.npz"
        if case in records or row["sha256"][name] != hashes[name]:
            raise ValueError(f"Duplicate or inconsistent CAD record for {case}")
        with np.load(io.BytesIO(checked(name, hashes[name])), allow_pickle=False) as a:
            sid, params, shell = a["unit_shape_id"], a["unit_params"], a["shell"]
            if a["key"].item() != row["layout_sha256"]:
                raise ValueError(f"Wrong CAD layout key for {case}")
            _validate(device, sid, params, shell, row["layout_sha256"])
            records[case] = hashes[name], sid, params
    if set(records) != {(d, v) for d in DEVICES for v in VARIANTS}:
        raise ValueError("Incomplete CAD layout set")
    return records


def rebuild_archive(gmsh4, gmsh5, output=ARCHIVE):
    """Check the two published manifests, both NPZ sets and the independent design locks."""
    versions = json.loads((DATA / "cad_delivery_regression.json").read_bytes())["versions"]
    first = _delivery(gmsh4, "4.15.2", versions["4.15.2"])
    second = _delivery(gmsh5, "5.0.0", versions["5.0.0"])
    arrays = {}
    for d in DEVICES:
        _, arrays[f"{d}_sid"], arrays[f"{d}_params"] = first[d, "v6"]
    raw = io.BytesIO()
    np.savez_compressed(raw, **arrays)
    raw.seek(0)
    for case, (sid, params) in load_layouts(raw).items():
        a, b = first[case], second[case]
        if a[0] != b[0] or any(not np.array_equal(sid, s) or not np.array_equal(params, p)
                               for _, s, p in (a, b)):
            raise ValueError(f"Different CAD or locked layouts for {case}")
    Path(output).write_bytes(raw.getvalue())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gmsh4", type=Path)
    parser.add_argument("gmsh5", type=Path)
    parser.add_argument("--output", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    rebuild_archive(args.gmsh4, args.gmsh5, args.output)
    print(f"Verified 18 common/free, common/matched and V6 pairs. Archived six V6 layouts in {args.output}")
