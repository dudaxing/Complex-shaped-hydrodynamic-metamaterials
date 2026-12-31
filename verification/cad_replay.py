"""Portable CAD recipe. Only verified design identities may enter the export queue."""
import hashlib
from itertools import count
import json
import math
from pathlib import Path
import re
import sys

from .cad_layout import ROBUST_HEIGHT_MM, ROBUST_SIDE_MM
from .cad_provenance import _digest
from .paper_design import INSPECT_POLICIES
from .study_lattice_mfdco import DEVICES


SCHEMA = "cad-replay-v1"
SELECTORS = ("device", "all_devices", "source", "boundary", "policy", "layout_npz")
DIMENSIONS = ("scale_mm", "pillar_height_mm", "base_thickness_mm", "base_margin_mm", "chamfer_mm")
OPTIONS = DIMENSIONS + ("jobs", "skip_step", "skip_stl")
MODE_SOURCES = {"paper_locked": "paper_design", "robust_locked": "robust_40mm",
                "ours_codesign": "Current_Full_CoDesign", "paper_baseline_rect": "Paper_Original"}
ROBUST_FIELDS = ("archive_branch", "archive_commit", "source_study", "source_variant",
                 "target_scale_mm", "target_height_mm", "tolerance_um", "archive_sha256")


def _fresh_output(package: Path) -> Path:
    """Never reuse an existing directory or an orphaned distribution archive."""
    from .cad_delivery import zip_paths

    for n in count(1):
        out = package.parent / (package.name + "_replay" + (f"_{n}" if n > 1 else ""))
        if out.exists() or out.is_symlink():
            continue
        if not any(p.exists() or p.is_symlink() for p in zip_paths(out)):
            return out


def validate_recipe(recipe):
    if (not isinstance(recipe, dict) or recipe.keys() != {"schema", "settings", "designs"}
            or recipe["schema"] != SCHEMA):
        raise ValueError("unknown CAD replay schema")
    s, rows = recipe["settings"], recipe["designs"]
    if not isinstance(s, dict) or s.keys() != set(SELECTORS + OPTIONS):
        raise ValueError("missing or unexpected CAD replay settings")
    if (s["device"] not in (None, *DEVICES) or (s["device"] and s["all_devices"])
            or s["source"] not in ("paper", "robust", "v6", "both")
            or s["boundary"] not in ("free", "matched", "both")
            or s["policy"] not in INSPECT_POLICIES
            or any(type(s[k]) is not bool for k in ("all_devices", "layout_npz", "skip_step", "skip_stl"))
            or type(s["jobs"]) is not int or s["jobs"] < 1
            or any(type(s[k]) not in (float, int) or not math.isfinite(s[k]) or s[k] <= 0
                   for k in DIMENSIONS)):
        raise ValueError("invalid CAD replay settings")
    if (not isinstance(rows, list) or not rows or (s["layout_npz"] and len(rows) != 1)
            or any(not isinstance(row, dict) or not isinstance(row.get("stem"), str)
                   or not re.fullmatch(r"[0-9]{2}_[A-Za-z0-9_]+", row["stem"]) for row in rows)):
        raise ValueError("invalid CAD replay designs")
    if s["source"] == "robust":
        if (s["layout_npz"] or s["policy"] != "common" or s["boundary"] != "free"
                or (s["scale_mm"], s["pillar_height_mm"]) != (ROBUST_SIDE_MM, ROBUST_HEIGHT_MM)):
            raise ValueError("robust replay requires the locked 40 mm / 1.6 mm experiment")
        devices = DEVICES if s["all_devices"] else ("circ_rot", "comp_cloak", "comp_rot")
        expected = {("robust_locked", d) for d in ((s["device"],) if s["device"] else devices)}
        if not s["device"]:
            expected.add(("paper_baseline_rect", "circ_rot"))
        for row in rows:
            item = (row.get("mode"), row.get("device"))
            if (not all(isinstance(k, str) for k in item) or item not in expected
                    or row.get("source") != MODE_SOURCES[item[0]]
                    or row.get("boundary") != "" or not re.fullmatch("[0-9a-f]{64}", str(row.get("key")))):
                raise ValueError("invalid or repeated robust replay selection")
            expected.remove(item)
            if item[0] == "robust_locked" and (
                    not set(ROBUST_FIELDS) <= row.keys()
                    or (row["target_scale_mm"], row["target_height_mm"], row["tolerance_um"]) !=
                       (s["scale_mm"], s["pillar_height_mm"], 5.)
                    or not re.fullmatch("[0-9a-f]{64}", str(row.get("provenance_sha256")))):
                raise ValueError("missing or invalid robust replay identity")
        if expected:
            raise ValueError("incomplete robust replay selection")
    elif any(r.get("mode") == "robust_locked" or r.get("source") == "robust_40mm" for r in rows):
        raise ValueError("robust devices require a robust run")


def _manifest_hashes(package):
    """Partial exports have no manifest. Both complete ZIP types include one."""
    from .cad_delivery import MANIFEST

    path = package / MANIFEST
    if path.is_symlink():
        raise ValueError("expected a regular delivery manifest")
    if not path.exists():
        return None
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("sha256"), dict):
        raise ValueError("missing delivery manifest hashes")
    return manifest["sha256"], hashlib.sha256(raw).hexdigest()


def _check_digest(hashes, name, raw):
    if hashes.get(name) != hashlib.sha256(raw).hexdigest():
        raise ValueError(f"delivery manifest SHA-256 mismatch for {name}")


def _checked_layout(package, stem, hashes):
    name = f"layouts/{stem}.npz"
    layout = package / name
    if layout.resolve(strict=True) != layout or not layout.is_file():
        raise ValueError("expected a local, regular layout NPZ inside the package")
    if hashes is not None:
        _check_digest(hashes, name, layout.read_bytes())
    return layout


def apply_replay(parser, args, argv):
    """Restore selection and defaults before the ordinary exporter CLI checks."""
    if args.replay is None:
        return
    explicit = {t.split("=", 1)[0][2:].replace("-", "_")
                for t in (sys.argv[1:] if argv is None else argv) if t.startswith("--")}
    if explicit.intersection(SELECTORS):
        parser.error("--replay fixes the device, source, boundary, policy and layout selection")
    try:
        if args.replay.is_symlink():
            raise ValueError("expected a regular replay file")
        path = args.replay.resolve(strict=True)
        index = _manifest_hashes(path.parent)
        hashes, manifest_digest = index or (None, None)
        raw = path.read_bytes()
        if hashes is not None:
            _check_digest(hashes, "replay.json", raw)
        recipe = json.loads(raw)
        validate_recipe(recipe)
        if hashes is None and not (recipe["settings"]["skip_step"] or recipe["settings"]["skip_stl"]):
            raise ValueError("a complete replay requires delivery_manifest.json beside replay.json")
        args.replay_origin = dict(recipe_sha256=hashlib.sha256(raw).hexdigest(),
                                  manifest_sha256=manifest_digest,
                                  settings=recipe["settings"])
        for k, value in recipe["settings"].items():
            if k not in explicit:
                setattr(args, k, value)
        args._replay_designs = recipe["designs"]
        if args.source == "robust" and hashes is not None:
            for row in args._replay_designs:
                _checked_layout(path.parent, row["stem"], hashes)
        # A user-supplied NPZ may have lived outside the repository. Read only
        # its frozen package copy, then let load_paper_layout verify every array.
        args.layout_npz = None
        if recipe["settings"]["layout_npz"]:
            stem = args._replay_designs[0]["stem"]
            args.layout_npz = _checked_layout(path.parent, stem, hashes)
        if args.output_dir is None:
            args.output_dir = _fresh_output(path.parent)
        else:
            root = Path(__file__).resolve().parents[1]
            if (root / args.output_dir).resolve().is_relative_to(path.parent):
                raise ValueError("replay output must be outside the original package")
    except (OSError, ValueError, OverflowError, RuntimeError) as exc:
        parser.error(f"invalid --replay {args.replay}: {exc}")


def design_identity(stem, mode, boundary, prov):
    """Use the same binding before geometry generation and during offline ZIP checks."""
    if mode not in MODE_SOURCES or prov.get("source") != MODE_SOURCES[mode]:
        raise ValueError(f"CAD mode and provenance disagree: {stem}")
    keys = ("source", "device", "V6", "key")
    if mode == "paper_locked":
        keys += ("arm", "stage", "policy", "limit_method", "selected", "proposal")
    if mode == "robust_locked":
        keys += ROBUST_FIELDS
    if not set(keys) <= prov.keys():
        raise ValueError(f"Missing CAD provenance fields: {stem}")
    identity = dict(stem=stem, mode=mode, boundary=boundary, **{k: prov[k] for k in keys})
    if mode == "robust_locked":
        # Bind the actual per-device tables (including M40, W57 and fine-grid
        # disposition), even if the geometry and archive file names stay fixed.
        identity["provenance_sha256"] = _digest(prov)
    return identity


def _identity(spec, ref):
    return design_identity(spec.stem, spec.mode, spec.boundary, ref["provenance"])


def write_replay(out: Path, args, prepared):
    """Check all regenerated selections before writing a recipe or starting any CAD job.

    prepare_designs verifies each geometry SHA-256 against its authoritative
    archive. Also bind the ordered list, including controls and policy choices
    which can share that same geometry.
    """
    designs = [_identity(spec, ref) for spec, _, ref in prepared]
    # Python equality treats a Boolean as a valid selection index (False == 0).
    if (args.replay is not None and
            json.dumps(designs, sort_keys=True) != json.dumps(args._replay_designs, sort_keys=True)):
        raise ValueError("CAD replay design identity mismatch (selection, source, decision or layout SHA-256)")
    settings = {k: getattr(args, k) for k in SELECTORS + OPTIONS}
    settings["layout_npz"] = args.layout_npz is not None
    recipe = dict(schema=SCHEMA, settings=settings, designs=designs)
    validate_recipe(recipe)
    with (out / "replay.json").open("x", encoding="utf8") as stream:
        json.dump(recipe, stream, indent=2, allow_nan=False)
        stream.write("\n")
