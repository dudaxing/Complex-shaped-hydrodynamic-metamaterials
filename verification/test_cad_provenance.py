"""Isolated run snapshots and the Git lookup round trip with optional Gmsh."""
from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

from . import cad_provenance as cp


class TestGitAfterCad(unittest.TestCase):
    @unittest.skipUnless(find_spec("gmsh") and (cp.ROOT / ".git").exists() and shutil.which("git"),
                         "requires a Git checkout and Gmsh")
    def test_git_stays_visible_after_initialization(self):
        import gmsh
        before = cp._git(set(cp.source_snapshot()) | set(cp.INPUTS))
        self.assertIsNotNone(before["head"])
        gmsh.initialize(readConfigFiles=False)
        try:
            self.assertEqual(before, cp._git(set(cp.source_snapshot()) | set(cp.INPUTS)))
        finally:
            gmsh.finalize()
        self.assertEqual(before, cp._git(set(cp.source_snapshot()) | set(cp.INPUTS)))


class TestProvenance(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rev = "a"*40
        self.version = "4.15.2"
        entries = {cp.EXPORTER: b"print('run')\r\n",
                   "verification/cad_provenance.py": b"# test record\n",
                   "verification/test_edit.py": b"# excluded\n",
                   "verification/cad_matrix.py": b"# post-processing\n",
                   "reproduction/geometry.py": b"n = 50\n",
                   **{p: b"test" for p in cp.INPUTS}}
        for name, value in entries.items():
            file = self.root / name
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_bytes(value)
        self.runtime = dict(python="3.11", implementation="CPython", platform="win32",
                            architecture="AMD64", dependencies={n: "1.0" for n in cp.DEPENDENCIES})
        self.runtime["dependencies"]["gmsh"] = self.version
        # Use an isolated source tree for mutation tests. A separate test
        # below exercises the real module loader check on an in-memory import.
        self.loader = cp._check_loaded
        for name, value in (("ROOT", self.root), ("_runtime", lambda: deepcopy(self.runtime)),
                            ("_check_loaded", lambda _: None)):
            replacement = patch.object(cp, name, value)
            replacement.start()
            self.addCleanup(replacement.stop)

    def validate(self, record):
        cp.validate_provenance(record, expected_v6=self.rev, expected_gmsh=self.version)

    def test_offline_record_and_line_endings(self):
        initial = cp.source_snapshot()
        snapshot = cp.capture_provenance(self.rev, import_sources=initial)
        self.assertEqual(snapshot["git"], {"head": None, "dirty_paths": None})
        self.assertNotIn(str(self.root), json.dumps(snapshot))
        self.validate(json.loads(json.dumps(snapshot)))
        (self.root / cp.EXPORTER).write_bytes(b"print('run')\n")
        (self.root / "verification/test_edit.py").write_bytes(b"# edited")
        (self.root / "verification/cad_matrix.py").write_bytes(b"# edited")
        cp.check_provenance(snapshot, import_sources=initial)
        (self.root / "reproduction/geometry.py").write_bytes(b"n = 25\n")
        # A different checkout must be able to read an earlier record.
        self.validate(snapshot)
        with self.assertRaisesRegex(ValueError, "pre-import"):
            cp.capture_provenance(self.rev, import_sources=initial)
        with self.assertRaisesRegex(ValueError, "sources"):
            cp.check_provenance(snapshot)

    def test_runtime_and_input_drift(self):
        layout = self.root / "working.npz"
        layout.write_bytes(b"frozen")
        original = cp.capture_provenance(self.rev, layout_path=layout)
        cp.check_provenance(original, layout_path=layout)
        for path in [layout, *(self.root / name for name in cp.INPUTS)]:
            old = path.read_bytes()
            path.write_bytes(old + b"changed")
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "inputs"):
                cp.check_provenance(original, layout_path=layout)
            path.write_bytes(old)
        self.runtime["dependencies"]["gmsh"] = "5.0.0"
        second = cp.capture_provenance(self.rev, layout_path=layout)
        self.assertEqual(original["source_sha256"], second["source_sha256"])
        self.assertEqual(original["inputs_sha256"], second["inputs_sha256"])
        self.assertNotEqual(original["run_sha256"], second["run_sha256"])
        with self.assertRaises(ValueError):
            cp.check_provenance(original, layout_path=layout)
        with self.assertRaises(ValueError):
            self.validate(second)

    def test_robust_reconfirmation_is_bound_and_line_endings_are_portable(self):
        for name in cp.ROBUST_INPUTS:
            (self.root / name).write_bytes(b"{}\r\n")
        snap = cp.capture_provenance(self.rev, include_robust=True)
        self.validate(snap)
        reference = self.root / "verification/data/cad_reconfirm.json"
        reference.write_bytes(b"{}\n")
        cp.check_provenance(snap)
        reference.write_bytes(b'{"changed":true}\n')
        with self.assertRaisesRegex(ValueError, "inputs"):
            cp.check_provenance(snap)
        for name in cp.ROBUST_INPUTS:
            with self.subTest(name=name), self.assertRaises(ValueError):
                payload = deepcopy(snap)
                del payload["inputs"][name], payload["run_sha256"]
                payload["inputs_sha256"] = cp._digest(payload["inputs"])
                self.validate(dict(payload, run_sha256=cp._digest(payload)))
        with self.assertRaises(ValueError):
            self.validate(cp.capture_provenance(self.rev, include_robust=True, include_v6=True))

    def test_manifest_binds_fields_and_nested_digests(self):
        run = cp.capture_provenance(self.rev, include_v6=True)
        self.validate(run)
        changed = deepcopy(run)
        changed["runtime"]["dependencies"]["numpy"] = "2.0"
        with self.assertRaisesRegex(ValueError, "digest"):
            self.validate(changed)
        with self.assertRaises(ValueError):
            cp.validate_provenance(run, expected_v6="0"*40, expected_gmsh=self.version)
        for field in ("source_sha256", "inputs_sha256"):
            payload = run.copy()
            del payload["run_sha256"]
            payload[field] = "0"*64
            with self.assertRaises(ValueError):
                self.validate(dict(**payload, run_sha256=cp._digest(payload)))

    def test_changed_materialized_catalog_rejected(self):
        path = self.root / "verification/data"
        (path / next(iter(cp.V6_DATA))).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "V6 catalog"):
            cp.verify_v6_data(path)

    def test_loaded_code_from_an_earlier_import(self):
        key = "verification/local_fixture.py"
        name = "verification.local_fixture"
        module = ModuleType(name)
        path = self.root / key
        module.__file__ = str(path)
        path.write_bytes(b"def value(): return 1\n")
        exec(compile(path.read_bytes(), str(path), "exec", dont_inherit=True), vars(module))
        with patch.dict(sys.modules, {name: module}):
            self.loader({key: cp._file(path)})
            path.write_bytes(b"def value(): return 2\n")
            with self.assertRaisesRegex(ValueError, "Stale loaded"):
                self.loader({key: cp._file(path)})

    def test_dirty_paths_and_head_are_part_of_run(self):
        (self.root / ".git").mkdir()
        status = b" M reproduction/geometry.py\0?? verification/test_edit.py\0"
        with patch.object(cp.subprocess, "check_output", side_effect=[b"2"*40, status]):
            snapshot = cp.capture_provenance(self.rev)
        self.assertEqual(snapshot["git"], dict(head="2"*40, dirty_paths=["reproduction/geometry.py"]))
        self.validate(snapshot)
        with patch.object(cp.subprocess, "check_output", side_effect=[b"3"*40, status]):
            with self.assertRaisesRegex(ValueError, "git"):
                cp.check_provenance(snapshot)
