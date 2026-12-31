"""Source, inputs and runtime identity for a CAD run, independent of the CAD stack.

The producer checks the working files at phase boundaries. The reader checks
the self-contained record without comparing it to a possibly newer checkout.
The record detects drift and accidental mismatches, it is not a signature.
"""
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from types import CodeType, FunctionType


ROOT = Path(__file__).resolve().parents[1]
EXPORTER = "scripts/export_partner_cad_package.py"
SCHEMA = "cad-run-v1"
INPUTS = ("verification/data/cad_controls.json", "verification/data/limit_results.json",
          "verification/data/limit_layouts.npz", "reproduction/data/stokes_database_50x50.npz")
ROBUST_INPUTS = ("verification/data/robust_40mm_layouts.npz", "verification/data/robust_40mm_metrics.json",
                 "verification/data/cad_reconfirm.json")
DEPENDENCIES = ("numpy", "scipy", "shapely", "gmsh", "ezdxf", "mapbox-earcut",
                "trimesh", "matplotlib", "Pillow")

# git show 38a13bf:verification/data/<name>, SHA-256 after LF normalization for JSON.
V6_DATA = {
    "capstone_paper_vs_current_results.json": "21559c69e6ce577b6306cfbae5bdf354f11235da585c50307a11b89c7f0273a4",
    "reviewer_defense_results.json": "36e2498d0bf51c37f89c157a5f912c97c23f1f4c51a8c46ed528baefb6fa67bb",
    "track_a_brinkman_reynolds_results.json": "038d6cd30065e0acc59fb5e4649f45e59d019485d7bd680ff6b2751828b7da75",
    "stokes_full_tensor_v6_tomas_enriched_N40.npz": "35115206c0fdca442cab5e92120ef1fe9585e0be4637e268a6b2d9aba7f0e1af",
    "stokes_full_tensor_ellipse_dense_N40.npz": "ef38f44e694aee1e98095701ee3f6dfeb88df995b12c111f1d8ebef5741b11dd",
    "stokes_full_tensor_s4_fish_dense_N40.npz": "a5a01dc63573eac3eb818b665a3a3b2bf6dc75937fd14e516ecc57f5c855fb12",
    "stokes_full_tensor_gielis_active9d_N40.npz": "c70a505d521fcbc5f2fa22f4017f9489b04834b7d408b241e7ef725f080a5c40",
}


def _file(path):
    """Git-compatible content digest. JSON/Python use LF, binary assets use raw bytes."""
    raw = path.read_bytes()
    if path.suffix in (".py", ".json"):
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")
    return hashlib.sha256(raw).hexdigest()


def verify_v6_data(folder):
    """Check the actual materialized catalog, including a local V6 checkout."""
    for name, expected in V6_DATA.items():
        if _file(Path(folder) / name) != expected:
            raise ValueError(f"V6 catalog digest mismatch: {name}")


def source_snapshot():
    """Call before importing the exporter dependencies in every process."""
    return {p.relative_to(ROOT).as_posix(): _file(p)
            for group in ("scripts", "verification", "reproduction")
            for p in sorted((ROOT / group).rglob("*.py"))
            if not p.name.startswith("test_") and p.name not in ("cad_matrix.py", "cad_regression.py")}


def _check_loaded(sources):
    """Catch a shadow checkout, altered temporary V6 copies or stale function bodies.

    The CLI generally imports into a fresh process. Embedded callers may
    already hold functions from an older revision in sys.modules.
    """
    for name, mod in tuple(sys.modules.items()):
        if name in ("__main__", "__mp_main__"):
            if Path(getattr(mod, "__file__", "") or "").name != Path(EXPORTER).name:
                continue
            key = EXPORTER
        elif name.startswith(("verification.", "reproduction.", "scripts.")):
            key = name.replace(".", "/") + ".py"
        else:
            continue
        if key not in sources:
            # archived_workflow copies the four pinned modules to a private
            # directory, which is removed before final package publication.
            frozen = "verification/_v6_frozen/" + Path(key).name
            if frozen in sources:
                path = Path(getattr(mod, "__file__", "") or "")
                if path.is_file() and _file(path) != sources[frozen]:
                    raise ValueError(f"Unexpected archived module: {name}")
            continue
        path = ROOT / key
        if Path(getattr(mod, "__file__", "") or "").resolve() != path.resolve():
            raise ValueError(f"Loaded CAD module outside source tree: {name}")
        code = compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
        definitions = {c.co_name: c for c in code.co_consts if isinstance(c, CodeType)}
        for k, obj in tuple(vars(mod).items()):
            if (isinstance(obj, FunctionType) and obj.__module__ == name and k in definitions
                    and obj.__code__.co_name == k and obj.__code__ != definitions[k]):
                raise ValueError(f"Stale loaded CAD function: {name}.{k}")


def _git(paths):
    # On Windows, Gmsh 4 can change the native executable search path during
    # initialization. Resolve against Python's environment and pass an
    # absolute path to CreateProcess, including in long-lived CAD workers.
    executable = shutil.which("git")
    if executable is None or not (ROOT / ".git").exists():
        return {"head": None, "dirty_paths": None}
    executable = str(Path(executable).absolute())

    def git(*args):
        return subprocess.check_output([executable, "--no-optional-locks", *args], cwd=ROOT,
                                       stderr=subprocess.DEVNULL)

    head = git("rev-parse", "--verify", "HEAD").decode().strip()
    status = git("status", "--porcelain=v1", "--no-renames", "-z", "-uall",
                 "--", "scripts", "verification", "reproduction").split(b"\0")
    # Restrict the status to recorded sources/inputs. Plotting or editing a
    # report alongside a CAD job does not change its scientific identity.
    changed = [s[3:].decode("utf8", errors="replace") for s in status if s]
    return {"head": head, "dirty_paths": sorted(k for k in changed if k in paths)}


def _runtime():
    versions = {}
    for dist in DEPENDENCIES:
        version = metadata.version(dist)
        name = {"Pillow": "PIL", "mapbox-earcut": "mapbox_earcut"}.get(dist, dist)
        loaded = sys.modules.get(name)
        if loaded is not None and getattr(loaded, "__version__", version) != version:
            raise ValueError(f"Loaded {name} version disagrees with installed distribution")
        versions[dist] = version
    return dict(python=platform.python_version(), implementation=platform.python_implementation(),
                platform=sys.platform, architecture=platform.machine(), dependencies=versions)


def _state(layout_path, include_v6, import_sources, include_robust=False):
    sources = source_snapshot()
    if import_sources is not None and import_sources != sources:
        raise ValueError("CAD source differs from pre-import snapshot")
    _check_loaded(sources)
    inputs = {name: _file(ROOT / name) for name in INPUTS}
    if include_robust:
        inputs.update({name: _file(ROOT / name) for name in ROBUST_INPUTS})
    if layout_path is not None:
        inputs["external/layout.npz"] = _file(Path(layout_path))
    if include_v6:
        inputs.update({"v6/" + name: h for name, h in V6_DATA.items()})
        data = ROOT / "verification/data"
        if all((data / name).is_file() for name in V6_DATA):
            verify_v6_data(data)
    return dict(sources=sources, source_sha256=_digest(sources),
                inputs=inputs, inputs_sha256=_digest(inputs),
                git=_git(sources.keys() | inputs.keys()), runtime=_runtime())


def capture_provenance(v6, *, layout_path=None, import_sources=None, include_v6=False, include_robust=False):
    started = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    state = _state(layout_path, include_v6, import_sources, include_robust=include_robust)
    record = dict(schema=SCHEMA, started_utc=started, pinned_v6_commit=v6,
                  include_v6=include_v6, **state)
    if include_robust:
        record["include_robust"] = True
    return dict(**record, run_sha256=_digest(record))


def validate_provenance(snapshot, *, expected_v6, expected_gmsh):
    """Validate the JSON structure and all bindings without reading local files."""
    def digest_map(d):
        return isinstance(d, dict) and all(
            isinstance(k, str) and isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)
            for k, v in d.items())

    if not isinstance(snapshot, dict):
        raise ValueError("Missing CAD provenance")
    record = snapshot.copy()
    claimed = record.pop("run_sha256", None)
    if claimed != _digest(record) or record.get("schema") != SCHEMA:
        raise ValueError("Invalid CAD provenance digest or schema")
    try:
        inputs, sources = record["inputs"], record["sources"]
        expected = set(INPUTS)
        include_robust = record.get("include_robust", False)
        if type(include_robust) is not bool:
            raise ValueError("Invalid include_robust flag")
        if include_robust:
            if record["include_v6"] or "external/layout.npz" in inputs:
                raise ValueError("A robust run cannot use V6 control data or an external layout")
            expected.update(ROBUST_INPUTS)
        if record["include_v6"]:
            expected.update("v6/" + n for n in V6_DATA)
            if any(inputs["v6/" + n] != h for n, h in V6_DATA.items()):
                raise ValueError("Invalid V6 input digests")
        deps = record["runtime"]["dependencies"]
        g = record["git"]
        if not (record["pinned_v6_commit"] == expected_v6 and type(record["include_v6"]) is bool
                and datetime.fromisoformat(record["started_utc"]).tzinfo == timezone.utc
                and digest_map(sources) and EXPORTER in sources and "verification/cad_provenance.py" in sources
                and digest_map(inputs) and expected <= inputs.keys() <= expected | {"external/layout.npz"}
                and record["source_sha256"] == _digest(sources) and record["inputs_sha256"] == _digest(inputs)
                and deps.keys() == set(DEPENDENCIES) and deps["gmsh"] == expected_gmsh
                and all(isinstance(v, str) and v for v in deps.values())
                and all(record["runtime"][k] for k in ("python", "implementation", "platform", "architecture"))
                and ((g["head"] is None and g["dirty_paths"] is None) or
                     (re.fullmatch("[a-f0-9]{40}", g["head"]) and isinstance(g["dirty_paths"], list)))):
            raise ValueError("Inconsistent CAD provenance")
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("Malformed CAD provenance") from exc


def check_provenance(snapshot, *, layout_path=None, import_sources=None):
    """Compare this process and checkout with the parent's original record."""
    state = _state(layout_path, snapshot["include_v6"], import_sources,
                   include_robust=bool(snapshot.get("include_robust", False)))
    validate_provenance(snapshot, expected_v6=snapshot["pinned_v6_commit"],
                        expected_gmsh=state["runtime"]["dependencies"]["gmsh"])
    for name, value in state.items():
        if value != snapshot[name]:
            raise ValueError(f"CAD run identity changed: {name}")
