"""Small synthetic deliveries exercise the actual ZIP planner and independent audit."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from . import cad_delivery as cad
from .cad_layout import load_robust_layout, reference_dimensions
from .cad_replay import SCHEMA


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.out = Path(td.name) / "样件"
        self.out.mkdir()
        self.dims = dict(scale_mm=42.5, pillar_height_mm=1.7, base_thickness_mm=2.,
                         base_margin_mm=2., chamfer_mm=2.)
        self.args = SimpleNamespace(**self.dims, all_devices=False, device="circ_rot", policy="common",
                                    layout_npz=None, source="paper", boundary="both", jobs=1,
                                    skip_step=False, skip_stl=False)
        self.specs = [SimpleNamespace(stem=k, mode="paper_locked") for k in ("01_A", "02_B")]
        self.doc = self.out / cad._readme(self.args.scale_mm)
        self.rng = random.Random(500)
        # Keep the ZIP-size boundary tests independent of the installed CAD stack.
        # Source drift and internal provenance validation have their own suite.
        for name in ("validate_provenance", "check_provenance"):
            hook = patch.object(cad, name)
            hook.start()
            self.addCleanup(hook.stop)

    def fixture(self, dxf=100, png=100, pdf=100, step=100):
        rows, designs = [], []
        run = dict(source_sha256="a"*64, run_sha256="b"*64,
                   sources={"scripts/export_partner_cad_package.py": "e"*64})
        for sp, boundary in zip(self.specs, ("free", "matched")):
            hashes = {}
            sizes = (80, dxf, 100, png, pdf, step, step)
            for name, n in zip(cad._assets(sp.stem, self.args.scale_mm), sizes):
                path = self.out / name
                path.parent.mkdir(exist_ok=True)
                data = self.rng.randbytes(n)
                path.write_bytes(data)
                hashes[name] = hashlib.sha256(data).hexdigest()
            p = dict(source="paper_design", device="circ_rot", V6=cad.REV,
                     key=hashes[f"layouts/{sp.stem}.npz"], arm="circ_rot_" + boundary,
                     stage="plain", policy="common", limit_method="shared", selected=1, proposal=1)
            designs.append(dict(stem=sp.stem, mode=sp.mode, boundary=boundary, **p))
            rows.append(dict(complete=True, overall_qa_pass=True, stem=sp.stem, sha256=hashes,
                             run_sha256=run["run_sha256"], worker_source_sha256=run["source_sha256"],
                             step_insert_qa=dict(prism_ok=True), step_pillars_qa=dict(prism_ok=True),
                             manufacturing=dict(checked_cells=2500),
                             mode=sp.mode, device_key=p["device"], layout_sha256=p["key"],
                             provenance=dict(p, matched=boundary == "matched")))
        report = dict(complete=True, all_devices_pass=True, devices=rows, pinned_v6_commit=cad.REV,
                      run_provenance=run, exporter_sha256="e"*64, gmsh_version="mock",
                      source="paper", parameters=dict(self.dims, pitch_mm=self.args.scale_mm / 50))
        (self.out / cad.REPORT).write_text(json.dumps(report), encoding="utf8")
        (self.out / "QA_Verification_Report.md").write_bytes(b"QA")
        recipe = dict(schema=SCHEMA, settings=dict(vars(self.args), layout_npz=False), designs=designs)
        (self.out / "replay.json").write_text(json.dumps(recipe), encoding="utf8")
        self.args.run_provenance = run
        self.args._import_sources = run["sources"]

    def package(self, callback=None):
        def write(steps):
            self.doc.write_text("README " + ", ".join(steps), encoding="utf8")
        return cad.package_delivery(self.out, self.specs, self.args, callback or write)

    def test_full_contents_and_integrity(self):
        self.fixture()
        info = self.package()
        self.assertEqual(len(info["email_included_steps"]), 4)
        self.assertEqual(len(info["review_zip_paths"]), 1)
        self.assertIn(info["email_included_steps"][0], self.doc.read_text(encoding="utf8"))
        cad.verify_delivery(self.out)
        for path, kind in [(info["review_zip_paths"][0], "Review"), (info["print_zip_path"], "CAD")]:
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            self.assertEqual(cad.verify_archive(path, digest)["kind"], kind)
            with self.assertRaisesRegex(ValueError, "independent reference"):
                cad.verify_archive(path, "0"*64)
        with self.assertRaises(FileExistsError):
            self.package()
        for name in ("previews/01_A_42.5mm_blueprint.png", "previews/02_B_42.5mm_blueprint.pdf",
                     "layouts/01_A.npz", self.doc.name, "QA_Verification_Report.md", "replay.json"):
            path = self.out / name
            original = path.read_bytes()
            with self.subTest(name=name), self.assertRaises(ValueError):
                path.write_bytes(original + b" ")
                cad.verify_delivery(self.out)
            path.write_bytes(original)
        with ZipFile(info["print_zip_path"], "a") as z:
            z.writestr("unexpected", b"stale")
        with self.assertRaisesRegex(ValueError, "ZIP members"):
            cad.verify_delivery(self.out)

    @patch.object(cad, "REVIEW_LIMIT_BYTES", 12000)
    def test_split_review_but_one_full_archive(self):
        self.fixture(dxf=6500, png=500, pdf=4000, step=7000)
        info = self.package()
        self.assertEqual(len(info["review_zip_paths"]), 2)
        self.assertEqual(info["email_included_steps"], [])
        self.assertTrue(all(n < cad.REVIEW_LIMIT_BYTES for n in info["review_bytes"]))
        for path in info["review_zip_paths"]:
            self.assertEqual(cad.verify_archive(path)["review_parts"], 2)
            with ZipFile(path) as z:
                names = z.namelist()
                self.assertEqual(sum(n.endswith(".npz") for n in names), 2)
                self.assertEqual(sum(n.endswith(".dxf") for n in names), 1)
                self.assertEqual(sum(n.endswith(".png") for n in names), 1)
                self.assertFalse(any(n.endswith(".pdf") for n in names))
                self.assertIn(self.out.name + "/replay.json", names)
        cad.verify_delivery(self.out)
        cad.zip_paths(self.out)[0].touch()
        with self.assertRaisesRegex(ValueError, "stale"):
            cad.verify_delivery(self.out)

    @patch.object(cad, "REVIEW_LIMIT_BYTES", 12000)
    def test_metadata_budgeted_after_final_step_selection(self):
        self.fixture()
        padding = self.rng.randbytes(15000)

        def write(steps):
            self.doc.write_bytes(padding if steps else b"no step")
        info = self.package(write)
        self.assertEqual(info["email_included_steps"], [])
        self.assertEqual(self.doc.read_bytes(), b"no step")
        cad.verify_delivery(self.out)

    @patch.object(cad, "REVIEW_LIMIT_BYTES", 12000)
    def test_oversized_single_dxf_fails_closed(self):
        self.fixture(dxf=12000)
        with self.assertRaisesRegex(ValueError, "DXF"):
            self.package()
        self.assertFalse(any(p.exists() for p in cad.zip_paths(self.out)))
        self.assertFalse((self.out / cad.MANIFEST).exists())

    def test_strict_decimal_limit(self):
        self.assertEqual(cad.REVIEW_LIMIT_BYTES, 20_000_000)
        self.fixture()
        info = self.package()
        final_size = info["review_bytes"][0]
        with patch.object(cad, "REVIEW_LIMIT_BYTES", final_size + 1):
            cad.verify_delivery(self.out)
        with patch.object(cad, "REVIEW_LIMIT_BYTES", final_size):
            with self.assertRaisesRegex(ValueError, "too large"):
                cad.verify_delivery(self.out)

    def test_robust_archives_bind_runs_measurements_and_frozen_geometry(self):
        self.dims.update(scale_mm=40., pillar_height_mm=1.6)
        self.args.__dict__.update(self.dims, source="robust", boundary="free")
        self.doc = self.out / cad._readme(40)
        self.specs = [SimpleNamespace(stem="01_Circular_Rotator60_Robust_2p5D", mode="robust_locked")]
        self.fixture()
        report = json.loads((self.out / cad.REPORT).read_bytes())
        recipe = json.loads((self.out / "replay.json").read_bytes())
        report["source"] = "robust"
        row, = report["devices"]
        des, ref = load_robust_layout("circ_rot", SimpleNamespace(SHAPE_NAMES=range(6)))
        p = ref["provenance"]
        run = report["run_provenance"]
        run.update(include_robust=True, inputs={"verification/data/" + k: h for k, h in p["archive_sha256"].items()})
        self.args.run_provenance = run
        row.update(layout_sha256=p["key"], provenance=p, **reference_dimensions(ref, 40))
        recipe["designs"] = [cad.design_identity(row["stem"], row["mode"], "", p)]
        name = f"layouts/{row['stem']}.npz"
        arrays = {k: p[k] for k in ("source", "key", "archive_commit", "source_variant",
                                     "target_scale_mm", "target_height_mm", "tolerance_um")}
        arrays.update(unit_shape_id=des["unit_shape_id"], unit_params=des["unit_params"], shell=des["shell_mask"],
                      metrics_sha256=p["archive_sha256"]["robust_40mm_metrics.json"],
                      reconfirm_sha256=p["archive_sha256"]["cad_reconfirm.json"])
        np.savez_compressed(self.out / name, **arrays)
        row["sha256"][name] = hashlib.sha256((self.out / name).read_bytes()).hexdigest()
        (self.out / cad.REPORT).write_text(json.dumps(report), encoding="utf8")
        (self.out / "replay.json").write_text(json.dumps(recipe), encoding="utf8")
        info = self.package()
        for path in [info["print_zip_path"], *info["review_zip_paths"]]:
            cad.verify_archive(path)
        for key in ["flag", "run_input", "M40", "disposition", "source", "width", "gap"]:
            bad = deepcopy(report)
            q = bad["devices"][0]
            if key == "flag":
                del bad["run_provenance"]["include_robust"]
            elif key == "run_input":
                bad["run_provenance"]["inputs"][cad.ROBUST_INPUTS[-1]] = "f"*64
            elif key == "M40":
                q["provenance"]["finite_height_1p6mm"]["M40_nominal"]["gain"] += .1
            elif key == "disposition":
                q["provenance"]["high_grid"]["status"] = "changed"
            elif key == "source":
                q["provenance"]["source"] = "paper_design"
            elif key == "width":
                q["h_eff_ref_scaled_um"] *= 10
            else:
                q["g_min_ref_scaled_um"] *= 10
            with self.subTest(key=key), self.assertRaises(ValueError):
                cad._asset_index(bad, recipe)
        for field, alt in [("archive_commit", "a"*40), ("unit_params", arrays["unit_params"] + .01)]:
            np.savez_compressed(self.out / name, **(arrays | {field: alt}))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "robust layout"):
                cad._robust_layouts(report, lambda path: (self.out / path).read_bytes())

    def test_stale_preview_and_missing_layout(self):
        self.fixture()
        stale = self.out / "previews/stale.pdf"
        stale.write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "unexpected assets"):
            self.package()
        stale.unlink()
        (self.out / "layouts/02_B.npz").unlink()
        with self.assertRaisesRegex(ValueError, "unexpected assets"):
            self.package()

    def test_replay_dimension_mismatch(self):
        self.fixture()
        path = self.out / "replay.json"
        recipe = json.loads(path.read_bytes())
        recipe["settings"]["scale_mm"] = 40.
        path.write_text(json.dumps(recipe), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Replay and QA"):
            self.package()

    def test_worker_checks_and_extra_readme(self):
        self.fixture()
        checks = self.out / "checks"
        checks.mkdir()
        for row in json.loads((self.out / cad.REPORT).read_bytes())["devices"]:
            (checks / (row["stem"] + ".json")).write_text(json.dumps(row), encoding="utf8")
        self.package()
        cad.verify_delivery(self.out)
        stale = self.out / cad._readme(40.)
        stale.touch()
        with self.assertRaisesRegex(ValueError, "unexpected assets"):
            cad.verify_delivery(self.out)
        stale.unlink()
        (checks / "01_A.json").write_text("{}", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Inconsistent worker QA"):
            cad.verify_delivery(self.out)

    def test_same_hash_different_decision_does_not_ship(self):
        self.fixture()
        path = self.out / "replay.json"
        recipe = json.loads(path.read_bytes())
        recipe["designs"][1]["selected"] = 0
        path.write_text(json.dumps(recipe), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "identity"):
            self.package()
        self.assertFalse(any(p.exists() for p in cad.zip_paths(self.out)))

    def test_refuse_worker_drift_or_skipped_prism(self):
        self.fixture()
        path = self.out / cad.REPORT
        original = path.read_bytes()
        for key, value in (("run_sha256", "1"*64), ("worker_source_sha256", "2"*64),
                           ("step_insert_qa", dict(prism_ok=False))):
            report = json.loads(original)
            report["devices"][0][key] = value
            path.write_text(json.dumps(report), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Unverified worker"):
                self.package()
        self.assertFalse(any(p.exists() for p in cad.zip_paths(self.out)))

    def test_changed_preview_in_review_archive(self):
        self.fixture()
        path = Path(self.package()["review_zip_paths"][0])
        with ZipFile(path) as z:
            contents = {k: z.read(k) for k in z.namelist()}
        with ZipFile(path, "w") as z:
            for name, data in contents.items():
                z.writestr(name, b"stale" if name.endswith(".png") else data)
        with self.assertRaisesRegex(ValueError, "Archive mismatch"):
            cad.verify_delivery(self.out)


if __name__ == "__main__":
    unittest.main()
