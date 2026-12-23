"""Build and independently audit the CAD and size-limited Review deliveries."""
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple
from zipfile import ZipFile, ZIP_DEFLATED

from .cad_replay import DIMENSIONS, SELECTORS, validate_recipe
from .study_lattice_coupling import REV


REVIEW_LIMIT_BYTES = 20_000_000
MANIFEST = "delivery_manifest.json"
REPORT = "QA_Verification_Report.json"
DOCUMENTS = (REPORT, "QA_Verification_Report.md", "replay.json")


def zip_paths(out):
    """Return both standard archive paths and any stale Review parts."""
    usual = tuple(out.parent / f"{out.name}_{label}.zip" for label in ("Review", "CAD"))
    if not out.parent.exists():
        return usual
    prefix = (out.name + "_Review_part").casefold()
    return (*usual, *sorted(p for p in out.parent.iterdir()
                            if p.name.casefold().startswith(prefix) and p.suffix.lower() == ".zip"))


def _review_paths(out, count):
    return [out.parent / (f"{out.name}_Review.zip" if count == 1 else
                          f"{out.name}_Review_part{i:02d}_of_{count:02d}.zip")
            for i in range(1, count + 1)]


def _readme(scale):
    return f"README_{scale:g}mm实验样件CAD与水力参数说明.md"


class _Assets(NamedTuple):
    layout: str
    dxf: str
    stl: str
    png: str
    pdf: str
    insert: str
    pillars: str

    @property
    def optional(self):
        return self.png, self.pdf, self.insert, self.pillars


def _assets(stem, scale):
    return _Assets(f"layouts/{stem}.npz", f"DXF/{stem}.dxf", f"STL/{stem}_plugin_insert_with_base.stl",
                   f"previews/{stem}_{scale:g}mm_blueprint.png", f"previews/{stem}_{scale:g}mm_blueprint.pdf",
                   f"STEP/{stem}_plugin_insert_with_base.step", f"STEP/{stem}_pillars_only_compound.step")


def _digest(stream):
    h = hashlib.sha256()
    for data in iter(lambda: stream.read(1 << 20), b""):
        h.update(data)
    return h.hexdigest()


def _inventory(out):
    report = json.loads((out / REPORT).read_bytes())
    if not (report["complete"] and report["all_devices_pass"] and report["devices"]
            and report["pinned_v6_commit"] == REV):
        raise ValueError("A complete, successful export is required")
    replay = json.loads((out / "replay.json").read_bytes())
    validate_recipe(replay)
    settings = replay["settings"]
    if (settings["source"] != report["source"] or settings["skip_step"] or settings["skip_stl"]
            or any(settings[k] != report["parameters"][k] for k in DIMENSIONS)
            or [(d["stem"], d["key"]) for d in replay["designs"]] !=
               [(r["stem"], r["layout_sha256"]) for r in report["devices"]]):
        raise ValueError("Replay and QA dimensions, formats or designs disagree")
    hashes = {}
    scale = report["parameters"]["scale_mm"]
    for row, design in zip(report["devices"], replay["designs"]):
        stem = row["stem"]
        if not stem or "/" in stem or "\\" in stem or not (row["complete"] and row["overall_qa_pass"]):
            raise ValueError(f"Invalid device: {stem}")
        p = row["provenance"]
        paper = row["mode"] == "paper_locked"
        boundary = ("matched" if p["matched"] else "free") if paper else ""
        fields = ("source", "device", "V6", "key")
        if paper:
            fields += ("arm", "stage", "policy", "limit_method", "selected", "proposal")
        identity = dict(stem=stem, mode=row["mode"], boundary=boundary, **{k: p[k] for k in fields})
        if (json.dumps(design, sort_keys=True) != json.dumps(identity, sort_keys=True)
                or p["V6"] != REV or p["device"] != row["device_key"]
                or settings["device"] not in (None, p["device"])
                or (paper and (p["policy"] != settings["policy"]
                               or settings["boundary"] not in (boundary, "both")))):
            raise ValueError(f"Replay and QA identity disagree: {stem}")
        expected = set(_assets(stem, scale))
        if row["sha256"].keys() != expected or expected.intersection(hashes):
            raise ValueError(f"Missing or repeated files for {stem}")
        hashes.update(row["sha256"])
    deliverables = {*hashes, *DOCUMENTS, _readme(scale)}
    # Per-worker diagnostics are local copies of rows in the delivered report.
    checks = {}
    if (out / "checks").exists():
        checks = {f"checks/{r['stem']}.json": r for r in report["devices"]}
    actual = set()
    for path in out.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Unexpected link: {path}")
        if path.is_file():
            actual.add(path.relative_to(out).as_posix())
    diff = (actual - {MANIFEST}) ^ (deliverables | checks.keys())
    if diff:
        raise ValueError(f"Missing or unexpected assets: {diff}")
    for name, row in checks.items():
        if json.loads((out / name).read_bytes()) != row:
            raise ValueError(f"Inconsistent worker QA: {name}")
    for name in (*hashes, *DOCUMENTS, _readme(scale)):
        p = out / name
        if not p.stat().st_size:
            raise ValueError(f"Missing or invalid file: {name}")
        with p.open("rb") as stream:
            digest = _digest(stream)
        if name in hashes and hashes[name] != digest:
            raise ValueError(f"File changed since QA: {name}")
        hashes[name] = digest
    return report, hashes


def _writer(dest):
    return ZipFile(dest, "w", compression=ZIP_DEFLATED, compresslevel=6)


def _plan(out, specs, params, hashes, costs, write_readme):
    """Measure metadata anew for each trial. Archive members compress independently."""
    scale = params["scale_mm"]
    readme = _readme(scale)
    common = [*DOCUMENTS, readme, *sorted(n for n in hashes if n.startswith("layouts/"))]
    ordered = sorted(specs, key=lambda s: (s.stem[:2] not in ("01", "03"), s.mode != "paper_locked"))
    devices = [_assets(s.stem, scale) for s in ordered]
    last_steps = []

    def measure():
        nonlocal last_steps
        steps = [Path(name).name for part in parts for name in part if name.startswith("STEP/")]
        if steps != last_steps:
            write_readme(steps)
            last_steps = steps
        doc = (out / readme).read_bytes()
        hashes[readme] = hashlib.sha256(doc).hexdigest()
        manifest = json.dumps(dict(parameters=params, sha256=hashes, review_parts=parts),
                              sort_keys=True, ensure_ascii=False, indent=2).encode("utf8")
        # The two metadata members and end record, including their actual UTF-8 headers.
        buf = io.BytesIO()
        with _writer(buf) as z:
            z.writestr(f"{out.name}/{readme}", doc)
            z.writestr(f"{out.name}/{MANIFEST}", manifest)
        biggest = max(sum(costs[name] for name in part if name != readme) for part in parts)
        return biggest + buf.tell(), manifest, steps

    # Repeat all layouts and documentation in each independently extractable part.
    for n in range(1, len(devices) + 1):
        parts = [common.copy() for _ in range(n)]
        loads = [0] * n
        owners = {}
        for assets in sorted(devices, key=lambda a: -costs[a.dxf]):
            i = loads.index(min(loads))
            parts[i].append(assets.dxf)
            owners[assets] = parts[i]
            loads[i] += costs[assets.dxf]
        if measure()[0] < REVIEW_LIMIT_BYTES:
            break
    else:
        raise ValueError("A DXF with mandatory metadata and layouts exceeds the Review limit")

    # PNGs, then PDFs, then insert and pillar STEP files. Never drop the required DXFs.
    for names in zip(*(a.optional for a in devices)):
        for assets, name in zip(devices, names):
            part = owners[assets]
            if costs[name] >= REVIEW_LIMIT_BYTES:
                continue
            part.append(name)
            if measure()[0] >= REVIEW_LIMIT_BYTES:
                part.pop()
    size, manifest, steps = measure()
    if size >= REVIEW_LIMIT_BYTES:
        raise ValueError("Final Review metadata exceeds the limit")
    return parts, manifest, steps


def _check_zip(path, prefix, expected, review=False):
    if review and path.stat().st_size >= REVIEW_LIMIT_BYTES:
        raise ValueError(f"Review ZIP too large: {path.name}")
    with ZipFile(path) as z:
        members = z.namelist()
        if len(members) != len(expected) or set(members) != {f"{prefix}/{k}" for k in expected}:
            raise ValueError(f"Unexpected, repeated or missing ZIP members: {path.name}")
        for name, h in expected.items():
            with z.open(f"{prefix}/{name}") as stream:
                if _digest(stream) != h:
                    raise ValueError(f"Archive mismatch: {name}")


def package_delivery(out, specs, args, write_readme):
    """Publish only after verifying the complete staged archives."""
    paths = zip_paths(out)
    full = paths[1]
    if any(p.exists() or p.is_symlink() for p in (*paths, out / MANIFEST)):
        raise FileExistsError(f"Existing delivery for {out}")
    write_readme([])
    report, hashes = _inventory(out)
    params = report["parameters"]
    settings = json.loads((out / "replay.json").read_bytes())["settings"]
    if (any(params[k] != getattr(args, k) for k in DIMENSIONS) or
            any(settings[k] != getattr(args, k) for k in SELECTORS if k != "layout_npz") or
            settings["layout_npz"] != (args.layout_npz is not None) or
            sorted(s.stem for s in specs) != sorted(r["stem"] for r in report["devices"])):
        raise ValueError("Export request and QA report disagree")
    readme = _readme(args.scale_mm)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        costs = {}
        with _writer(stage / full.name) as z:
            for name in hashes:
                if name == readme:
                    continue
                arc = f"{out.name}/{name}"
                z.write(out / name, arc)
                # ZIP32 local header (30), central directory entry (46), two filenames.
                costs[name] = z.getinfo(arc).compress_size + 76 + 2 * len(arc.encode("utf8"))
            parts, manifest, steps = _plan(out, specs, params, hashes, costs, write_readme)
            z.write(out / readme, f"{out.name}/{readme}")
            z.writestr(f"{out.name}/{MANIFEST}", manifest)
        hashes[MANIFEST] = hashlib.sha256(manifest).hexdigest()
        _check_zip(stage / full.name, out.name, hashes)
        reviews = _review_paths(out, len(parts))
        for target, part in zip(reviews, parts):
            with _writer(stage / target.name) as z:
                for name in part:
                    z.write(out / name, f"{out.name}/{name}")
                z.writestr(f"{out.name}/{MANIFEST}", manifest)
            _check_zip(stage / target.name, out.name, {k: hashes[k] for k in [*part, MANIFEST]}, True)
        (out / MANIFEST).write_bytes(manifest)
        for target in [full, *reviews]:
            (stage / target.name).rename(target)
    return dict(review_zip_paths=[str(p) for p in reviews], review_bytes=[p.stat().st_size for p in reviews],
                print_zip_path=str(full), print_bytes=full.stat().st_size, email_included_steps=steps)


def verify_delivery(folder):
    """Recheck every raw and archived asset, manifest, and final Review size."""
    out = Path(folder)
    report, hashes = _inventory(out)
    raw = (out / MANIFEST).read_bytes()
    manifest = json.loads(raw)
    if hashes != manifest["sha256"] or report["parameters"] != manifest["parameters"]:
        raise ValueError("Manifest differs from the exported files or dimensions")
    parts = manifest["review_parts"]
    paths = zip_paths(out)
    full = paths[1]
    reviews = _review_paths(out, len(parts))
    if not parts or {p for p in paths if p.exists()} != {full, *reviews}:
        raise ValueError("Missing or stale delivery ZIPs")
    common = {k for k in hashes if "/" not in k or k.startswith("layouts/")}
    scale = report["parameters"]["scale_mm"]
    devices = [_assets(row["stem"], scale) for row in report["devices"]]
    pending = {a.dxf for a in devices}
    hashes[MANIFEST] = hashlib.sha256(raw).hexdigest()
    for path, part in zip(reviews, parts):
        files = set(part)
        dxf = files & pending
        optional = {k for a in devices if a.dxf in dxf for k in a.optional}
        if not dxf or len(files) != len(part) or not common <= files <= common | dxf | optional:
            raise ValueError(f"Invalid Review file list: {path}")
        pending -= dxf
        _check_zip(path, out.name, {k: hashes[k] for k in [*part, MANIFEST]}, True)
    if pending:
        raise ValueError(f"Missing Review DXF files: {pending}")
    _check_zip(full, out.name, hashes)
    return report
