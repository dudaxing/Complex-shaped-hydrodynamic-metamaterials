"""Check committed geometry evidence without CAD libraries or a sibling branch."""
import csv
import json
import unittest
from collections import defaultdict
from .limit_work import DATA
from .neighbor_fields import DEVICES


class CadMatrixTests(unittest.TestCase):
    def test_evidence_requires_distinct_writers(self):
        from .cad_matrix import dual_evidence
        run = {("circ_rot", "free"): {"gmsh": "4.15.2"}}
        for runs in ([run], [run, run]):
            with self.assertRaisesRegex(ValueError, "4.15.2"):
                dual_evidence([], runs)

    def test_paired_layouts_share_exactly_one_control(self):
        import numpy as np
        from unittest.mock import patch
        from .cad_matrix import expected_cases, summarize, RECT

        def cohort(source, control="same"):
            keys = expected_cases(source)
            rows = {k: dict(key=control if k == RECT else k) for k in keys}
            layouts = {k: (np.zeros((1, 1)), np.zeros((1, 1, 9)), np.ones((1, 1), bool)) for k in keys}
            return rows, layouts

        with patch("verification.cad_matrix._delivery_rows", side_effect=[cohort("both"), cohort("robust")]):
            merged = summarize("primary", "other")
        self.assertEqual(set(merged), {(d, v) for d in DEVICES for v in ("free", "matched", "v6", "robust")}
                         | {("circ_rot", "rect")})
        for wrong in (True, False):
            extra = cohort("robust", "wrong" if wrong else "same")
            if not wrong:
                extra[1][RECT][2][0, 0] = False
            with patch("verification.cad_matrix._delivery_rows", side_effect=[cohort("both"), extra]):
                with self.assertRaisesRegex(ValueError, "shared rectangle"):
                    summarize("primary", "other")

    def test_robust_archive_is_authoritative_for_regression(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import numpy as np
        from types import SimpleNamespace
        from .cad_layout import load_robust_layout, reference_dimensions
        from .cad_matrix import verified_layout

        dev = "comp_rot"
        des, ref = load_robust_layout(dev, SimpleNamespace(SHAPE_NAMES=range(6)))
        p = ref["provenance"]
        item = dict(stem=dev, mode="robust_locked", device_key=dev, provenance=p,
                    layout_sha256=p["key"], **reference_dimensions(ref, 40.))
        arrays = {k: p[k] for k in ("source", "key", "archive_commit", "source_variant",
                                     "target_scale_mm", "target_height_mm", "tolerance_um")}
        arrays.update(unit_shape_id=des["unit_shape_id"], unit_params=des["unit_params"],
                      shell=des["shell_mask"], metrics_sha256=p["archive_sha256"]["robust_40mm_metrics.json"],
                      reconfirm_sha256=p["archive_sha256"]["cad_reconfirm.json"])
        with TemporaryDirectory() as td:
            root = Path(td)
            (root / "layouts").mkdir()
            path = root / "layouts" / (dev+".npz")
            np.savez(path, **arrays)
            self.assertEqual(verified_layout(root, item, {})[0], (dev, "robust"))
            with self.assertRaisesRegex(ValueError, "reference dimensions"):
                verified_layout(root, dict(item, h_eff_ref_scaled_um=item["h_eff_ref_scaled_um"]*10), {})
            with self.assertRaisesRegex(ValueError, "decision"):
                verified_layout(root, dict(item, provenance=dict(p, high_grid={})), {})
            for change in (dict(shell=~arrays["shell"]), dict(reconfirm_sha256="0"*64)):
                np.savez(path, **dict(arrays, **change))
                with self.assertRaisesRegex(ValueError, "frozen layout"):
                    verified_layout(root, item, {})

    def test_delivery_measurements(self):
        from .cad_delivery import REVIEW_LIMIT_BYTES
        evidence = json.loads((DATA / "cad_delivery_regression.json").read_bytes())
        self.assertEqual(set(evidence["versions"]), {"4.15.2", "5.0.0"})
        for version, run in evidence["versions"].items():
            self.assertEqual(run["cases"], dict(free=6, matched=6, v6=6, rect=1))
            self.assertEqual(run["serialized_profiles"], 190000)
            self.assertEqual(run["step_files"], 38)
            self.assertEqual(run["full"]["members_by_extension"],
                             {".dxf": 19, ".step": 38, ".stl": 19, ".npz": 19,
                              ".pdf": 19, ".png": 19, ".md": 2, ".json": 3})
            self.assertEqual(sum(r["members_by_extension"][".dxf"] for r in run["review"]), 19)
            for archive in run["review"]:
                self.assertLess(archive["bytes"], REVIEW_LIMIT_BYTES)
                self.assertEqual(archive["members_by_extension"][".npz"], 19)
            for archive in [*run["review"], run["full"]]:
                self.assertRegex(archive["sha256"], "^[0-9a-f]{64}$")
        self.assertLessEqual(max(evidence["max_abs_writer_difference"].values()), .01)
        h = evidence["hydraulics_reference"]
        from .cad_matrix import _check_operating_conditions
        controls = json.loads((DATA / "cad_controls.json").read_bytes())
        _check_operating_conditions(h, controls)
        with self.assertRaisesRegex(ValueError, "Hydraulic table"):
            _check_operating_conditions(dict(h, glycerol_window=h["rows"][-2:]), controls)
        self.assertEqual(h["H_over_a"], 2.)
        self.assertAlmostEqual(h["k0_norm_eff"], .008379239799298372, delta=1e-12)
        for row, q, dp in zip(h["glycerol_window"], (1.624, 4.873), (11.74, 35.21)):
            self.assertAlmostEqual(row["Q_mL_min"], q, places=3)
            self.assertAlmostEqual(row["dP_eff_Pa"], dp, places=2)

    def test_two_writer_results_against_independent_decisions(self):
        controls = json.loads((DATA / "cad_controls.json").read_bytes())
        with (DATA / "limit_decisions.csv").open(encoding="utf8") as stream:
            keys = {x["arm"]: x["key"] for x in csv.DictReader(stream)
                    if (x["stage"], x["method"], x["mesh"]) == ("plain", "shared", "20")}
        self.assertEqual(len(keys), 12)
        with (DATA / "cad_matrix.csv").open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 38)
        index = defaultdict(dict)
        for r in rows:
            dev, v = r["device"], r["variant"]
            self.assertNotIn(r["gmsh"], index[dev, v])
            index[dev, v][r["gmsh"]] = r
            if v in ("free", "matched"):
                self.assertEqual(r["key"], keys[f"{dev}_{v}"])
                self.assertGreater(int(r["changed_cells_vs_v6"]), 0)
            else:
                ref = controls["baseline"] if v == "rect" else controls["v6"][dev]
                self.assertEqual(r["key"], ref["key"])
            for fmt in ("dxf", "pillars", "insert", "stl"):
                self.assertLessEqual(float(r[fmt + "_max_profile_error_um"]), 1 if fmt == "stl" else .5)
                self.assertGreaterEqual(float(r[fmt + "_h_eff_min_um"]), 79.95)
                self.assertGreaterEqual(float(r[fmt + "_g_min_um"]), 79.95)
            self.assertLess(float(r["stl_volume_error_pct"]), .05)
        self.assertEqual(set(index), {(d, v) for d in DEVICES for v in ("free", "matched", "v6")}
                         | {("circ_rot", "rect")})
        for by_version in index.values():
            a, b = by_version["4.15.2"], by_version["5.0.0"]
            self.assertEqual(a["key"], b["key"])
            for kind in ("insert", "pillars"):
                self.assertEqual(a[kind + "_schema"], "native-ap214")
                self.assertEqual(b[kind + "_schema"], "recovered-occt8-ap214")
                for field in ("_max_profile_error_um", "_h_eff_min_um", "_g_min_um"):
                    self.assertAlmostEqual(float(a[kind+field]), float(b[kind+field]), delta=.01)


class TestPrismEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proof = json.loads((DATA / "cad_delivery_regression.json").read_bytes())

        def load(name):
            with (DATA / name).open(encoding="utf8") as stream:
                return list(csv.DictReader(stream))

        cls.table = load("cad_prism_matrix.csv")
        cls.flags = load("cad_manufacturing_cells.csv")
        cls.mass = load("cad_occ_quadrature.csv")
        cls.keys = {(q["gmsh"], q["device"], q["variant"]): q["key"] for q in load("cad_matrix.csv")}

    def test_run_and_evidence_bindings(self):
        from hashlib import sha256
        p = self.proof
        for name in ("source_sha256", "inputs_sha256"):
            self.assertRegex(p["snapshot"][name], "^[0-9a-f]{64}$")
        self.assertRegex(p["snapshot"]["git"]["head"], "^[0-9a-f]{40}$")
        self.assertEqual(p["snapshot"]["git"]["dirty_paths"], [])
        self.assertEqual(set(p["csv_sha256"]), {f"cad_{name}.csv" for name in (
            "matrix", "prism_matrix", "manufacturing_cells", "occ_quadrature",
            "probe_convergence", "chord_refinement")})
        for name, digest in p["csv_sha256"].items():
            self.assertEqual(sha256((DATA / name).read_bytes()).hexdigest(), digest, name)
        self.assertEqual(len({v["run_sha256"] for v in p["versions"].values()}), 2)
        for gmsh, v in p["versions"].items():
            self.assertEqual(v["runtime"]["dependencies"]["gmsh"], gmsh)
            self.assertEqual(len(v["step_sha256"]), 38)
            self.assertRegex(v["manifest_sha256"], "^[0-9a-f]{64}$")
        self.assertLessEqual(max(p["max_relative_step_writer_difference"].values()), 1e-8)
        self.assertLessEqual(max(p["max_flagged_chord_writer_difference_um"].values()), .01)

    def test_prism_and_probe_counts(self):
        from .cad_matrix import STEP_LIMITS
        self.assertEqual(len(self.table), 38)
        self.assertEqual({(r["gmsh"], r["device"], r["variant"]): r["key"] for r in self.table}, self.keys)
        for row in self.table:
            pair = (row["device"], row["variant"])
            cells = [c for c in self.flags if (c["device"], c["variant"]) == pair]
            self.assertEqual(sum(c["r40_degenerate"] == "True" for c in cells), int(row["r40_degenerate"]))
            self.assertEqual(sum(c["short"] == "True" for c in cells), int(row["short_union"]))
            self.assertEqual(row["requires_geometry_review"], str(bool(cells)))
            self.assertEqual(row["process_qualification"], "unverified")
            self.assertAlmostEqual(float(row["r40_pair_gap_remaining_um"]),
                                   2*float(row["bilateral_gap_margin_um"]), places=9)
            for prefix in ("r20_", "r40_"):
                self.assertEqual(row[prefix+"fluid_connected"], "True")
                self.assertEqual(int(row[prefix+"empty"]) + int(row[prefix+"split"]), 0)
                self.assertGreater(float(row[prefix+"wall_gap_remaining_um"]), 0)
            self.assertEqual(int(row["r20_degenerate"]), 0)
            for fmt, count in (("pillars", 2500), ("insert", 2501)):
                self.assertEqual(int(row[fmt+"_solids_checked"]), count)
                for name, tol in STEP_LIMITS.items():
                    self.assertTrue(0 <= float(row[fmt+"_"+name]) <= tol)
            self.assertEqual(int(row["insert_side_faces"]) - int(row["pillars_side_faces"]), 5)
            for field, model in (("volume_mm3", 3868.), ("side_area_mm2", 344+4*2**.5)):
                delta = float(row["insert_"+field])-float(row["pillars_"+field])
                self.assertAlmostEqual(delta/model, 1., delta=1e-8)
        for version, evidence in self.proof["versions"].items():
            items = [r for r in self.table if r["gmsh"] == version]
            for name, expected in (("solids_checked", 95019), ("side_faces", 375729), ("occ_raw_over_1pct", 218)):
                total = sum(int(q[f+"_"+name]) for q in items for f in ("insert", "pillars"))
                self.assertEqual(total, expected)
                self.assertEqual(total, evidence["step"][name])
            for col, expected in (("r40_degenerate", 1055), ("source_short", 9), ("short_union", 24)):
                self.assertEqual(sum(int(q[col]) for q in items), expected)
                self.assertEqual(expected, evidence["manufacturing"][col])
            self.assertEqual(sum(q["requires_geometry_review"] == "True" for q in items), 17)

    def test_warning_locations_and_profiles(self):
        from collections import Counter
        self.assertEqual(len(self.flags), 1079)
        self.assertEqual(len({(q["device"], q["variant"], q["i"], q["j"]) for q in self.flags}), 1079)
        self.assertEqual(Counter(q["shape"] for q in self.flags), {"0": 576, "2": 479, "5": 24})
        by_profile = Counter()
        for cell in self.flags:
            self.assertTrue(all(0 <= int(cell[k]) < 50 for k in ("i", "j")))
            p = json.loads(cell["local_parameters"])
            self.assertEqual(len(p), 8)
            if cell["short"] == "True":
                self.assertEqual(cell["shape"], "5")
                by_profile[cell["local_parameters"]] += 1
                self.assertAlmostEqual(float(cell["pillars_chord_um"]), float(cell["insert_chord_um"]), delta=.01)
                if cell["source_chord_um"]:
                    self.assertAlmostEqual(float(cell["source_chord_um"]), 66.892278, delta=.001)
                else:
                    self.assertAlmostEqual(float(cell["insert_chord_um"]), 3.070002, delta=.001)
            else:
                self.assertEqual(cell["r40_degenerate"], "True")
                self.assertAlmostEqual(800*min(p[:2]), 80., delta=1e-10)
        self.assertEqual(sorted(by_profile.values()), [9, 15])

    def test_quadrature_replay_and_corruption(self):
        from copy import deepcopy
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from .cad_matrix import _occ_recheck, _save_csv
        self.assertEqual(len(self.mass), 436)
        self.assertEqual(len({(r["device"], r["variant"], r["i"], r["j"]) for r in self.mass}), 109)
        with TemporaryDirectory() as td:
            folder = Path(td)
            inputs = [DATA / "cad_occ_quadrature.csv"]
            _save_csv(folder / "cad_prism_matrix.csv", self.table)
            proof = deepcopy(self.proof)
            _occ_recheck(proof, inputs, folder)
            self.assertEqual(proof, self.proof)
            bad = folder / "bad.csv"
            for name, value, error in (("step_sha256", "0"*64, "another STEP"),
                                       ("gauss1024_volume_mm3", "12.34", "comparison|integration")):
                _save_csv(bad, [dict(self.mass[0], **{name: value}), *self.mass[1:]])
                with self.assertRaisesRegex(ValueError, error):
                    _occ_recheck(proof, [bad], folder)
            _save_csv(bad, self.mass[:-1])
            with self.assertRaisesRegex(ValueError, "Missing or extra"):
                _occ_recheck(proof, [bad], folder)


class TestPairedDeliveryEvidence(unittest.TestCase):
    @unittest.skipUnless((DATA / "cad_p0/cad_delivery_regression.json").exists(), "Paired run not published yet")
    def test_complete_paired_matrix_and_raw_occ_files(self):
        """Validate the compact 25-case release without requiring the multi-GB ZIPs."""
        from collections import Counter
        from copy import deepcopy
        from hashlib import sha256
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from .cad_matrix import _occ_recheck, expected_cases

        folder = DATA / "cad_p0"
        proof = json.loads((folder / "cad_delivery_regression.json").read_bytes())
        self.assertEqual(proof["cohorts_per_writer"], dict(both=19, robust=7, shared_rect=1, unique=25))
        for key in ("git", "source_sha256", "pinned_v6_commit"):
            self.assertEqual(proof["snapshot"][key], proof["robust_snapshot"][key])
        self.assertNotEqual(proof["snapshot"]["inputs_sha256"], proof["robust_snapshot"]["inputs_sha256"])
        for name, digest in proof["csv_sha256"].items():
            base = DATA if name in ("cad_probe_convergence.csv", "cad_chord_refinement.csv") else folder
            self.assertEqual(sha256((base / name).read_bytes()).hexdigest(), digest, name)

        def load(name):
            with (folder / name).open(encoding="utf8") as stream:
                return list(csv.DictReader(stream))

        rows = load("cad_matrix.csv")
        flags = load("cad_prism_matrix.csv")
        self.assertEqual(len(rows), 50)
        self.assertEqual(len(flags), 50)
        self.assertEqual(len(load("cad_occ_files.csv")), 104)
        self.assertEqual({(q["gmsh"], q["device"], q["variant"], q["key"]) for q in flags},
                         {(q["gmsh"], q["device"], q["variant"], q["key"]) for q in rows})
        robust = json.loads((DATA / "robust_40mm_metrics.json").read_bytes())["devices"]
        reconfirm = json.loads((DATA / "cad_reconfirm.json").read_bytes())["devices"]
        self.assertEqual(set(proof["versions"]), {"4.15.2", "5.0.0"})
        keys = {}
        for version, record in proof["versions"].items():
            cases = [q for q in rows if q["gmsh"] == version]
            self.assertEqual({(q["device"], q["variant"]) for q in cases},
                             expected_cases("both") | expected_cases("robust"))
            self.assertEqual(record["cases"], Counter(q["variant"] for q in cases))
            self.assertEqual(record["step"]["solids_checked"], 25*5001)
            self.assertEqual(len(record["step_sha256"]), 50)
            self.assertEqual(record["serialized_profiles"], 250000)
            for delivery, n in ((record, 19), (record["robust_delivery"], 7)):
                self.assertEqual(delivery["runtime"]["dependencies"]["gmsh"], version)
                self.assertEqual(delivery["full"]["members_by_extension"][".step"], 2*n)
                self.assertEqual(sum(r["members_by_extension"][".dxf"] for r in delivery["review"]), n)
            for q in cases:
                dev, variant = q["device"], q["variant"]
                self.assertEqual(keys.setdefault((dev, variant), q["key"]), q["key"])
                if variant != "robust":
                    continue
                h = robust[dev]["finite_height_1p6mm"]
                self.assertEqual(q["key"], robust[dev]["key"])
                self.assertEqual(q["high_grid_status"], reconfirm[dev]["status"])
                self.assertEqual(float(q["reference_side_mm"]), 40.)
                self.assertEqual(float(q["h_eff_ref_scaled_um"]), round(h["nominal_h_min_um"], 4))
                self.assertEqual(float(q["g_min_ref_scaled_um"]), round(h["nominal_g_min_um"], 4))
        with TemporaryDirectory() as td:
            stage = Path(td)
            for dest, source in (("cad_prism_matrix.csv", "cad_prism_matrix.csv"),
                                 ("all.files.csv", "cad_occ_files.csv"), ("all.csv", "cad_occ_quadrature.csv")):
                (stage / dest).write_bytes((folder / source).read_bytes())
            repeat = deepcopy(proof)
            _occ_recheck(repeat, [stage / "all.csv"], stage)
            self.assertEqual(repeat, proof)
