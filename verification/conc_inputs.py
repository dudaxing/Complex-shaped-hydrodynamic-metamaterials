"""Frozen 40 mm CAD, historical fab and common blank for whole-concentrator runs.

The solver-side entry point, case(), needs only this file, inputs.npz and NumPy.
Run python -B -m verification.conc_inputs to verify the full chain of custody.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
ROOT = DATA.parents[1]
STORE = DATA / "conc3d" / "inputs.npz"
ARCHIVE = "01f3a33964ae525ebc73c81ea287bb025a0222b6"
PRODUCTION = "ef9750fc19e83c0acb20dad20bfea4097cd6a3c6"
DEVICES = ("circ_conc", "comp_conc")
KEYS = {
    ("circ_conc", "cad"): "cbb8ede963d519aaeb5e85b33918e91cbe8c89107affeb4d9e448e5445c0d0c8",
    ("comp_conc", "cad"): "a225dff0d822a6b44f759db5e3fa790121331e9cf26a6b005fa6deea57149b1e",
    ("circ_conc", "fab"): "0239703db45ec92f66f8e4758834d47bb3b89e0824fc3ebbec3108e870f6ed94",
    ("comp_conc", "fab"): "52d9114978f691f6d0ab9ccb8ba96739e47a6b80590fd706938565d7450842d7",
    ("uniform", "bg"): "1a352f928eb941a25f1f250bb16a0d7dd7e6bf647686e2c7213b9de0f926333d",
}


def require(valid, description):
    if not valid:
        raise ValueError(f"Concentrator input mismatch: {description}")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _pair(arrays, d, v):
    require((d, v) in KEYS, (d, v))
    sid, params = (arrays[f"{d}__{v}__{name}"] for name in ("sid", "params"))
    require(sid.dtype == "<i4" and sid.shape == (50, 50), "shape identifiers")
    require(params.dtype == "<f8" and params.shape == (50, 50, 9), "parameter tensor")
    require(digest(sid.tobytes() + params.tobytes()) == KEYS[d, v], (d, v))
    return sid, params


def case(d, v, live=None):
    """Drop-in for lid_full.case with no optimizer or external cache dependency."""
    require(live is None, "live selections are not locked specimens")
    if v == "bg" and d in DEVICES:
        d = "uniform"
    with np.load(STORE, allow_pickle=False) as arrays:
        return _pair(arrays, d, v)


# The helpers below only run for the independent audit. In particular, a solver
# run does not need the large local ZIPs, a Git checkout, or a particular Gmsh.
VERSIONS = ("4.15.2", "5.0.0")
RECEIPT = "66931d1263ca97534edb46b8086290a4d0e0df9319f380992851fb0112ca4907"
WALL = "ef7bc24072c4d465e72a4cc6684fa5b804531f0b11833ad708c15b969233025f"
DIMS = dict(scale_mm=40., pitch_mm=.8, pillar_height_mm=1.6,
            base_thickness_mm=2., base_margin_mm=2., chamfer_mm=2.)


def receipt():
    raw = (DATA / "cad_p0/cad_delivery_regression.json").read_bytes().replace(b"\r\n", b"\n")
    require(digest(raw) == RECEIPT, "CAD delivery regression")
    proof = json.loads(raw)
    require(proof["parameters"] == DIMS and set(proof["versions"]) == set(VERSIONS),
            "delivery dimensions or writers")
    return proof


def _same(a, b, description):
    require(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), description)


def _stream_digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def _zip_case(z, prefix, row, device, layout, record, version):
    des, ref = layout
    key = KEYS[device, "cad"]
    require(row["mode"] == "robust_locked" and row["provenance"] == ref["provenance"]
            and row["layout_sha256"] == key and row["core_array_domain_mm"] == [-20, 20, -20, 20]
            and row["z_range_insert_mm"] == [-2, 1.6] and row["n_pillars_total"] == 2500
            and all(row[k] is True for k in ("complete", "overall_qa_pass", "chirality_ok",
                                             "layout_match", "files_match")), device)
    path = f"layouts/{row['stem']}.npz"
    raw = z.read(prefix + path)
    require(digest(raw) == row["sha256"][path], path)
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        for a, b in (("unit_shape_id", "unit_shape_id"), ("unit_params", "unit_params"),
                     ("shell", "shell_mask")):
            _same(data[a], des[b], path + " " + a)
        meta = ref["provenance"]
        for k in ("source", "archive_commit", "source_variant", "target_scale_mm",
                  "target_height_mm", "key", "tolerance_um"):
            require(data[k].item() == meta[k], k)
        for k, item in (("metrics_sha256", "robust_40mm_metrics.json"),
                        ("reconfirm_sha256", "cad_reconfirm.json")):
            require(data[k].item() == meta["archive_sha256"][item], k)
        pair = data["unit_shape_id"], data["unit_params"]
    steps = {}
    for role, suffix, lo in (("pillars", "pillars_only_compound", 0), ("insert", "plugin_insert_with_base", -2)):
        step = f"STEP/{row['stem']}_{suffix}.step"
        with z.open(prefix + step) as src:
            sha = _stream_digest(src)
        qa = row[f"step_{role}_qa"]
        require(sha == row["sha256"][step] == record["step_sha256"][f"{device}/robust/{role}"]
                and qa["ok"] and qa["unit_mm_ok"] and qa["prism_ok"] and qa["cap_extrusion_ok"]
                and qa["checked_cells"] == 2500 and qa["gmsh_version"] == version
                and qa["z_range_mm"] == [lo, 1.6] and 0 <= qa["max_profile_error_um"] <= .5, step)
        steps[role] = dict(sha256=sha, max_profile_error_um=qa["max_profile_error_um"])
    return pair, dict(key=key, member=path, sha256=digest(raw), step=steps)


def _deliveries(folder, layouts):
    out, pairs = {}, {}
    for version, item in receipt()["versions"].items():
        record = item["robust_delivery"]
        base = "rob" + version[0]
        path = folder / (base + "_CAD.zip")
        with path.open("rb") as stream:
            require(path.stat().st_size == record["full"]["bytes"]
                    and _stream_digest(stream) == record["full"]["sha256"], path)
        cases = {}
        with zipfile.ZipFile(path) as z:
            report = json.loads(z.read(base + "/QA_Verification_Report.json"))
            provenance = report["run_provenance"]
            require(report["complete"] and report["all_devices_pass"] and report["source"] == "robust"
                    and report["gmsh_version"] == version and report["parameters"] == DIMS
                    and provenance["git"] == dict(head=PRODUCTION, dirty_paths=[])
                    and provenance["run_sha256"] == record["run_sha256"], path)
            for d in DEVICES:
                row, = [r for r in report["devices"] if r["device_key"] == d]
                pair, cases[d] = _zip_case(z, base + "/", row, d, layouts[d], record, version)
                if (d, "cad") in pairs:
                    for a, b in zip(pairs[d, "cad"], pair, strict=True):
                        _same(a, b, "cross-writer " + d)
                pairs[d, "cad"] = pair
        out[version] = dict(zip=path.name, sha256=record["full"]["sha256"], devices=cases)
    return pairs, out


def _source(relpath):
    return subprocess.check_output(["git", "show", ARCHIVE + ":verification/" + relpath], cwd=ROOT)


def _archive(pairs):
    from .limit_wall import uniform

    sources = {}
    for filename, tag, v in (("stop_verified.npz", "winner", "cad"), ("guard_shortlist.npz", "fab", "fab")):
        raw = _source("data/" + filename)
        sources[filename] = digest(raw)
        with np.load(io.BytesIO(raw), allow_pickle=False) as bundle:
            for d in DEVICES:
                pair = tuple(bundle[f"{d}__{tag}__{k}"] for k in ("sid", "params"))
                if v == "cad":
                    for a, b in zip(pairs[d, v], pair, strict=True):
                        _same(a, b, "STOP winner " + d)
                else:
                    pairs[d, v] = pair
    sid, params = uniform()
    pairs["uniform", "bg"] = sid.astype("<i4"), params

    def rows(name):
        raw = _source("data/" + name)
        sources[name] = digest(raw)
        return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))

    controls, ledger = rows("restore_controls.csv"), rows("lid_full_costs.csv")
    for d, v in KEYS:
        if v == "fab":
            nominal = [q for q in controls if q["device"] == d and q["variant"] == v
                       and q["scenario"] == "nominal" and q["mesh"] in ("50", "60")]
            require(sorted(q["mesh"] for q in nominal) == ["50", "60"]
                    and all(q["key"] == KEYS[d, v] for q in nominal), "fine-grid fab " + d)
        if v in ("fab", "bg"):
            matching = [q for q in ledger if q["device"] == d and q["variant"] == v
                        and q["depth_um"] == "1600" and int(q["level"]) > 0]
            require(matching and {q["key"] for q in matching} == {KEYS[d, v]}, "3D control " + d)
    return sources


def _coordinates(micro, wall, sid, params):
    """Match physical CAD coordinates to the archived solver's signed-distance queries."""
    from reproduction.geometry import unit_centroids_mm

    cx, cy = unit_centroids_mm(50, 40.)
    require((wall.bias_um, wall.radius_um, wall.shrink, wall.pitch_um, wall.samples)
            == (0., 0., 0., 800., 2880), "unperturbed wall")
    count = probes = 0
    for i, j in np.ndindex((50, 50)):
        p, kind = params[i, j], int(sid[i, j])
        c, s = np.cos(p[2]), np.sin(p[2])
        rot = np.array([[c, -s], [s, c]])
        # The CAD exporter first scales local coordinates to mm, then rotates
        # counter-clockwise and adds each physical centre in the [-20,20]^2 frame.
        local = micro.shape_local_polygon(kind, p, n_pts=2880)
        cad = (.8 * local) @ rot.T + [cx[i, j], cy[i, j]]
        # Flow assembly works in pitch units measured from the lower left.
        actual = wall.shape_local_polygon(kind, p)
        require(actual.shape == local.shape, (i, j, "vertex count"))
        pitch = (cad + 20.) / .8
        expected = actual @ rot.T + [i + .5, j + .5]
        require(np.max(np.abs(expected - pitch)) * 800 < 1e-7, (i, j, "coordinate map"))
        count += len(actual)
        # Include a point inside and one outside, in addition to six positions
        # on the exported reference polygon. Probe the solver's inverse rotation.
        ring = pitch[np.arange(6) * len(pitch) // 6]
        check = np.vstack((ring, [i + .5, j + .5], [i, j]))
        dist = wall.eval_shape_sdf_world(*check.T, i + .5, j + .5, kind, p)
        require(np.max(np.abs(dist[:-2])) * 800 < 1e-7 and dist[-2] < 0 < dist[-1],
                (i, j, "wall position or sign"))
        probes += len(dist)
    return dict(pillars=sid.size, vertices=count, sdf_probes=probes, threshold_um=1e-7)


def build(folder, write=False):
    """Check the delivery ZIPs and Git blobs, and optionally reconstruct the compact input."""
    import runpy
    import tempfile

    from ._v6_fixture import micro_fixture
    from .cad_layout import load_robust_layout

    micro = micro_fixture()
    layouts = {d: load_robust_layout(d, micro) for d in DEVICES}
    pairs, evidence = _deliveries(folder, layouts)
    sources = _archive(pairs)
    for path in ("limit_wall.py", "_v6_frozen/study_v6_tomas_micro.py"):
        raw = _source(path)
        local = (DATA.parent/path).read_bytes()
        if path == "limit_wall.py":
            local = local.replace(b"\r\n", b"\n")
        require(raw == local, path)
        sources[path] = digest(raw)
    # Use the exact archived ProcessWall class, without changing the checkout.
    code = _source("tol_geometry.py")
    require(digest(code) == WALL, "archived ProcessWall")
    sources["tol_geometry.py"] = WALL
    with tempfile.TemporaryDirectory() as work:
        file = Path(work)/"tol_geometry.py"
        file.write_bytes(code)
        cls = runpy.run_path(str(file))["ProcessWall"]
    wall = cls(micro, samples=2880)
    arrays, checks = {}, {}
    for d, v in KEYS:
        stem = d + "__" + v
        arrays[stem + "__sid"], arrays[stem + "__params"] = pairs[d, v]
        sid, params = _pair(arrays, d, v)
        checks[stem] = dict(key=KEYS[d, v], **_coordinates(micro, wall, sid, params))
        if v == "cad":
            fs, fp = pairs[d, "fab"]
            checks[stem]["changed_from_fab"] = int(np.count_nonzero((sid != fs) | np.any(params != fp, axis=2)))
    if write:
        STORE.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(STORE, **arrays)
    with np.load(STORE, allow_pickle=False) as actual:
        require(sorted(actual.files) == sorted(arrays), "array inventory")
        for name in arrays:
            _same(actual[name], arrays[name], name)
    result = dict(schema="conc3d-inputs-v1", parameters=DIMS, archive=ARCHIVE, production=PRODUCTION,
                  receipt_sha256=RECEIPT, inputs_sha256=digest(STORE.read_bytes()),
                  archive_blobs=sources, deliveries=evidence, cases=checks)
    path = STORE.with_suffix(".json")
    if write:
        path.write_bytes((json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    else:
        require(json.loads(path.read_bytes()) == result, "input verification record")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deliveries", type=Path, default=ROOT / "output/p0_024bbdf")
    parser.add_argument("--write", action="store_true", help="Rebuild both the solver arrays and audit report")
    args = parser.parse_args()
    print(json.dumps(build(args.deliveries, args.write)["cases"], indent=2))
