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
