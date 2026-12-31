"""Check the committed probe study even in the core-only CI environment."""
import csv
import math
import unittest

from .cad_regression import CASES, DATA, LEVELS
from .paper_design import inspect_arm


class PairedOccRegression(unittest.TestCase):
    def test_inventory_includes_zero_outlier_files_and_both_controls(self):
        from collections import Counter
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from .cad_matrix import _occ_files, _save_csv, expected_cases
        from .cad_regression import _occ_inventory

        version = "4.15.2"
        cohorts = {}
        tasks = []
        for source in ("both", "robust"):
            hashes = {}
            for device, variant in sorted(expected_cases(source)):
                for role in ("pillars", "insert"):
                    sha = f"{len(tasks):064x}"
                    hashes[f"{device}/{variant}/{role}"] = sha
                    info = dict(gmsh_version=version, prism_qa=dict(solids_checked=2500 + (role == "insert")))
                    tasks.append((None, sha, device, variant, role, info))
            cohorts[source] = hashes
        proof = dict(versions={version: dict(step_sha256=cohorts["both"],
                                           robust_delivery=dict(step_sha256=cohorts["robust"]))},
                     csv_sha256={})
        rows = _occ_inventory(tasks, [[] for _ in tasks], 38)
        self.assertEqual(len(rows), 52)
        with TemporaryDirectory() as td:
            root = Path(td)
            path = root / "writer.files.csv"
            inputs = [root / "writer.csv"]
            _save_csv(path, rows)
            _occ_files(proof, inputs, Counter(), root)
            self.assertIn("cad_occ_files.csv", proof["csv_sha256"])
            for bad in (rows[:-1], rows + [rows[0]], [*rows[:-1], dict(rows[-1], outliers=1)],
                        [*rows[:-1], dict(rows[-1], step_sha256=rows[0]["step_sha256"])]):
                _save_csv(path, bad)
                with self.assertRaisesRegex(ValueError, "OCC"):
                    _occ_files(proof, inputs, Counter(), root)

    def test_robust_task_selection_rejects_incomplete_or_mixed_runs(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from .cad_delivery import REPORT
        from .cad_matrix import expected_cases
        from .cad_regression import _occ_tasks

        def identify(root, q, controls):
            return (q["device_key"], q["variant"]), None

        with TemporaryDirectory() as td, patch("verification.cad_matrix.verified_layout", identify):
            root = Path(td)
            (root / "checks").mkdir()
            rows = []
            for device, variant in sorted(expected_cases("robust")):
                stem = device + "_" + variant
                hashes = {f"STEP/{stem}_{s}.step": "a"*64
                          for s in ("pillars_only_compound", "plugin_insert_with_base")}
                rows.append(dict(stem=stem, device_key=device, variant=variant, n_pillars_total=2500,
                                 core_array_domain_mm=[-20, 20, -20, 20], overall_qa_pass=True, complete=True,
                                 step_pillars_qa={}, step_insert_qa={}, run_sha256="b"*64, sha256=hashes))
                path = root / "checks" / (stem+".json")
                path.write_text(json.dumps(rows[-1]), encoding="utf8")
            report = dict(source="robust", complete=True, all_devices_pass=True, devices=rows,
                          run_provenance=dict(run_sha256="b"*64))
            (root / REPORT).write_text(json.dumps(report), encoding="utf8")
            self.assertEqual(len(_occ_tasks(root)), 14)
            with self.assertRaisesRegex(ValueError, "source"):
                _occ_tasks(root, "both")
            path.write_text(json.dumps(dict(rows[-1], run_sha256="0"*64)), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "40 mm"):
                _occ_tasks(root)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                _occ_tasks(root)


class ProbeRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (DATA / "cad_probe_convergence.csv").open(encoding="utf8") as f:
            cls.rows = list(csv.DictReader(f))

    def test_archived_shapes_and_resolution(self):
        self.assertEqual(len(self.rows), 18)
        for arm, i, j in CASES:
            key = inspect_arm(arm, policy="common")[2]["key"]
            rows = [r for r in self.rows if (r["case"], r["i"], r["j"]) == (arm, str(i), str(j))]
            self.assertEqual([(int(r["n_pts"]), int(r["quad_segs"])) for r in rows], list(LEVELS))
            for r in rows:
                self.assertEqual(r["layout_sha256"], key)
                self.assertEqual((r["shape_id"], r["components"], r["cavities"], r["degenerate"]),
                                 ("5", "1", "0", "0"))
                self.assertLessEqual(float(r["chord_257_129_um"]), float(r["chord_65_33_um"]) + 1e-8)
            for field, threshold in (("opening_loss_pct", .002), ("opening_deviation_um", .003)):
                self.assertAlmostEqual(float(rows[1][field]), float(rows[-1][field]), delta=threshold)
            if arm == "comp_rot_free":
                for field, expected in (("prescribed_um", 120.024935),
                                        ("chord_65_33_um", 66.892278), ("chord_257_129_um", 36.568374)):
                    self.assertAlmostEqual(float(rows[1][field]), expected, delta=1e-5)

    def test_analytic_probes(self):
        disks = [r for r in self.rows if r["case"] == "disk"]
        self.assertEqual(len(disks), len(LEVELS))
        for r in disks:
            self.assertLess(float(r["opening_loss_pct"]), .001)
            self.assertLess(float(r["opening_deviation_um"]), .01)
        for name, factor in (("rectangle_limit", 1.), ("capsule_limit", 0.)):
            row, = [r for r in self.rows if r["case"] == name]
            self.assertEqual((row["components"], row["degenerate"]), ("1", "1"))
            self.assertAlmostEqual(float(row["opening_loss_pct"]), factor*100*(4-math.pi)/16)
            self.assertAlmostEqual(float(row["opening_deviation_um"]), factor*40*(math.sqrt(2)-1))
