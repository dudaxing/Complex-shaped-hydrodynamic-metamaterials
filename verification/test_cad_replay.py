"""Exercise the export CLI and locked selections without meshing or V6 reconstruction."""
import argparse
from contextlib import redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .cad_layout import load_paper_layout, load_robust_layout
from .cad_delivery import MANIFEST
from .cad_replay import SCHEMA, apply_replay, validate_recipe, write_replay
from .limit_work import DATA
from .paper_design import inspect_arm, save_npz_exclusive
from .test_export_partner_cad import HAS_CAD_DEPS


class TestManifestReplay(unittest.TestCase):
    """Verify inputs before any CAD imports or user overrides."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.recipe = root / "replay.json"
        self.manifest = root / MANIFEST
        stem = "03_Complex_3Lobe_Cloak_MF_DCO_common_matched"
        self.layout = root / "layouts" / f"{stem}.npz"
        self.layout.parent.mkdir()
        arrays, _, data = inspect_arm("comp_cloak_matched", "common")
        save_npz_exclusive(self.layout, arrays)
        settings = dict(device="comp_cloak", all_devices=False, source="paper", boundary="matched",
                        policy="common", layout_npz=True, scale_mm=20.5, pillar_height_mm=.82,
                        base_thickness_mm=2., base_margin_mm=1.5, chamfer_mm=1., jobs=1,
                        skip_stl=False, skip_step=False)
        recipe = dict(schema=SCHEMA, settings=settings, designs=[dict(stem=stem, key=data["key"])])
        self.recipe.write_text(json.dumps(recipe), encoding="utf8")
        self.hashes = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (self.recipe, self.layout)}
        self.manifest.write_text(json.dumps(dict(sha256=self.hashes)), encoding="utf8")

    def parse(self, *argv):
        parser = argparse.ArgumentParser()
        parser.add_argument("--scale-mm", type=float)
        args = parser.parse_args(argv)
        args.replay = self.recipe
        args.output_dir = None
        apply_replay(parser, args, argv)
        return args

    def rejected(self, message):
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit):
            self.parse("--scale-mm=40")
        self.assertIn(message, err.getvalue())

    def test_original_dimensions_checked_before_override(self):
        self.assertEqual(self.parse().scale_mm, 20.5)
        self.assertEqual(self.parse("--scale-mm=40").scale_mm, 40.)
        recipe = json.loads(self.recipe.read_bytes())
        recipe["settings"]["scale_mm"] = 40.
        self.recipe.write_text(json.dumps(recipe), encoding="utf8")
        self.rejected("SHA-256 mismatch for replay.json")

    def test_complete_requires_manifest(self):
        self.manifest.unlink()
        self.rejected("requires delivery_manifest")

    def test_reject_missing_or_changed_layout_digest(self):
        self.assertEqual(self.parse().layout_npz, self.layout)
        self.layout.write_bytes(self.layout.read_bytes() + b" ")
        self.rejected("SHA-256 mismatch for layouts/")
        self.manifest.write_text(json.dumps(dict(sha256={"replay.json": self.hashes["replay.json"]})),
                                 encoding="utf8")
        self.rejected("SHA-256 mismatch for layouts/")
        self.manifest.write_text("{}", encoding="utf8")
        self.rejected("missing delivery manifest hashes")


@unittest.skipUnless(HAS_CAD_DEPS, "Optional [cad] dependencies not installed")
class TestCadReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts import export_partner_cad_package
        cls.cad = export_partner_cad_package
        cls.controls = json.loads((DATA / "cad_controls.json").read_bytes())

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.package = self.root / "exported package"
        self.package.mkdir()
        self.recipe = self.package / "replay.json"
        self.replay = ["--replay", str(self.recipe)]

    def prepared(self, args):
        jobs = []
        for sp in self.cad.selected_specs(args):
            if sp.mode == "paper_locked":
                des, ref = load_paper_layout(
                    sp.device_key, SimpleNamespace(SHAPE_NAMES=range(6)), matched=sp.boundary == "matched",
                    policy=args.policy, layout_path=args.layout_npz)
            elif sp.mode == "robust_locked":
                des, ref = load_robust_layout(sp.device_key, SimpleNamespace(SHAPE_NAMES=range(6)))
            else:
                baseline = sp.mode == "paper_baseline_rect"
                pin = self.controls["baseline"] if baseline else self.controls["v6"][sp.device_key]
                des = None
                ref = dict(provenance=dict(source="Paper_Original" if baseline else "Current_Full_CoDesign",
                                           device=sp.device_key, V6=self.controls["pinned_v6_commit"],
                                           key=pin["key"]))
            jobs.append((sp, des, ref))
        return jobs

    def record(self, argv):
        args = self.cad.parse_args(argv)
        write_replay(self.package, args, self.prepared(args))
        if not (args.skip_stl or args.skip_step):
            self.index()
        return json.loads(self.recipe.read_bytes())

    def index(self):
        files = [self.recipe, *self.package.glob("layouts/*.npz")]
        sums = {p.relative_to(self.package).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files}
        (self.package / MANIFEST).write_text(json.dumps(dict(sha256=sums)), encoding="utf8")

    def test_replay_inside_parent_would_spoil_original(self):
        self.record(["--device", "circ_rot"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.cad.parse_args(self.replay + ["--output-dir", str(self.package / "new")])

    def test_full_matrix_order_dimensions_and_repeated_runs(self):
        recipe = self.record(["--all-devices", "--source", "both", "--boundary", "both",
                              "--scale-mm", "45", "--pillar-height-mm", "1.8", "--jobs", "3",
                              "--base-thickness-mm", "4", "--base-margin-mm", "3", "--chamfer-mm", "1"])
        self.assertEqual(len(recipe["designs"]), 19)
        self.assertEqual(sum(r["source"] == "Paper_Original" for r in recipe["designs"]), 1)
        self.assertEqual(sum(r["source"] == "Current_Full_CoDesign" for r in recipe["designs"]), 6)
        (self.root / "exported package_replay").mkdir()
        (self.root / "exported package_replay_2_Review.zip").touch()
        (self.root / "exported package_replay_3_Review_part01_of_02.zip").touch()
        args = self.cad.parse_args(self.replay)
        self.assertEqual(args.output_dir, self.root / "exported package_replay_4")
        self.assertEqual((args.scale_mm, args.pillar_height_mm, args.base_thickness_mm,
                          args.base_margin_mm, args.chamfer_mm, args.jobs), (45, 1.8, 4, 3, 1, 3))
        args.output_dir.mkdir()
        write_replay(args.output_dir, args, self.prepared(args))
        self.assertEqual(recipe, json.loads((args.output_dir / "replay.json").read_bytes()))
        override = self.cad.parse_args(self.replay + ["--output-dir", "another", "--jobs=1",
                                                      "--scale-mm=40", "--pillar-height-mm", "1.6"])
        self.assertEqual((override.output_dir, override.jobs, override.scale_mm, override.pillar_height_mm),
                         (Path("another"), 1, 40., 1.6))
        self.assertEqual(override.base_thickness_mm, 4)

    def test_portable_explicit_npz(self):
        original = self.root / "external.npz"
        arrays, _, _ = inspect_arm("comp_rot_matched", "legacy")
        save_npz_exclusive(original, arrays)
        recipe = self.record(["--device", "comp_rot", "--boundary", "matched", "--policy", "legacy",
                              "--layout-npz", str(original)])
        self.assertNotIn(original.name, self.recipe.read_text(encoding="utf8"))
        frozen = self.package / "layouts" / (recipe["designs"][0]["stem"] + ".npz")
        frozen.parent.mkdir()
        original.rename(frozen)
        self.index()
        args = self.cad.parse_args(self.replay)
        self.assertEqual(args.layout_npz, frozen)
        self.assertEqual(self.prepared(args)[0][2]["provenance"]["arm"], "comp_rot_matched")
        frozen.unlink()
        save_npz_exclusive(frozen, inspect_arm("comp_rot_free", "legacy")[0])
        with self.assertRaises(ValueError):
            self.prepared(args)
        recipe["designs"][0]["stem"] = "../../external"
        self.recipe.write_text(json.dumps(recipe), encoding="utf8")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.cad.parse_args(self.replay)

    def test_robust_matrix_exact_selection_and_dimensions(self):
        recipe = self.record(["--all-devices", "--source", "robust", "--skip-step"])
        self.assertEqual(len(recipe["designs"]), 7)
        self.assertEqual(sum(d["mode"] == "robust_locked" for d in recipe["designs"]), 6)
        for rows in [recipe["designs"][:-1], recipe["designs"] + recipe["designs"][:1],
                     [dict(recipe["designs"][0], mode="ours_codesign"), *recipe["designs"][1:]]]:
            with self.assertRaises(ValueError):
                validate_recipe(dict(recipe, designs=rows))
        for k, value in [("scale_mm", 36.), ("pillar_height_mm", 1.2), ("policy", "legacy"),
                         ("source", "both"), ("boundary", "matched")]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                validate_recipe(dict(recipe, settings=recipe["settings"] | {k: value}))
        for option in ("--scale-mm=36", "--pillar-height-mm=1.2"):
            with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.cad.parse_args(self.replay + [option])
        args = self.cad.parse_args(self.replay)
        write_replay(self.root, args, self.prepared(args))
        self.assertEqual(recipe, json.loads((self.root / "replay.json").read_bytes()))

    def test_robust_replay_binds_payload_even_if_geometry_matches(self):
        recipe = self.record(["--device", "circ_cloak", "--source", "robust"])
        layout = self.package / "layouts" / (recipe["designs"][0]["stem"] + ".npz")
        layout.parent.mkdir()
        layout.write_bytes(b"frozen")
        self.index()
        args = self.cad.parse_args(self.replay)
        for field in ("archive_commit", "source_variant", "archive_sha256", "metrics", "high_grid", "M40"):
            jobs = self.prepared(args)
            p = jobs[0][2]["provenance"]
            if field == "M40":
                p["finite_height_1p6mm"]["M40_nominal"]["L"] += 0.01
            elif field == "archive_sha256":
                p[field]["cad_reconfirm.json"] = "0"*64
            elif field == "metrics":
                p[field][0]["E"] = 999.
            else:
                p[field] = "changed"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "identity mismatch"):
                write_replay(self.root, args, jobs)
        layout.write_bytes(b"changed")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.cad.parse_args(self.replay)

    def test_single_v6_partial_and_selector_conflicts(self):
        self.record(["--device", "circ_conc", "--source", "v6", "--skip-stl", "--skip-step"])
        args = self.cad.parse_args(self.replay)
        self.assertTrue(args.skip_stl and args.skip_step)
        self.assertEqual([(s.device_key, s.mode) for s in self.cad.selected_specs(args)],
                         [("circ_conc", "ours_codesign")])
        for flag in ("--source=paper", "--device=circ_rot", "--all-devices", "--boundary=free",
                     "--policy=common", "--layout-npz=outside.npz"):
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.cad.parse_args(self.replay + [flag])

    def test_identity_mismatch_fails_before_output(self):
        recipe = self.record([])
        self.assertEqual(len(recipe["designs"]), 4)
        prepared = self.prepared(self.cad.parse_args([]))
        for field, changed in (("source", "Current_Full_CoDesign"), ("key", "0"*64),
                               ("arm", "circ_rot_matched"), ("policy", "legacy")):
            with self.subTest(field=field):
                bad = json.loads(json.dumps(recipe))
                bad["designs"][0][field] = changed
                self.recipe.write_text(json.dumps(bad), encoding="utf8")
                self.index()
                args = self.cad.parse_args(self.replay)
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    write_replay(self.root, args, prepared)
                self.assertFalse((self.root / "replay.json").exists())

    def test_reject_untrusted_settings(self):
        recipe = self.record(["--device", "circ_rot"])
        for field, value in (("device", "../evil"), ("policy", "unknown"), ("jobs", True),
                             ("skip_stl", "false"), ("output_dir", "outside"), ("scale_mm", float("nan"))):
            with self.subTest(field=field), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bad = dict(recipe, settings=recipe["settings"] | {field: value})
                self.recipe.write_text(json.dumps(bad), encoding="utf8")
                self.cad.parse_args(self.replay)

    def test_exporter_rejects_last_mismatch_before_first_cad_job(self):
        recipe = self.record(["--device", "comp_cloak", "--boundary", "both"])
        recipe["designs"][-1]["key"] = "f" * 64
        self.recipe.write_text(json.dumps(recipe), encoding="utf8")
        self.index()
        micro = SimpleNamespace(SHAPE_NAMES=range(6))
        with (patch.object(self.cad, "archived_workflow", return_value=(micro, None, None)),
              patch.object(self.cad, "export_one") as export,
              self.assertRaisesRegex(ValueError, "identity mismatch")):
            self.cad.main(self.replay)
        export.assert_not_called()
