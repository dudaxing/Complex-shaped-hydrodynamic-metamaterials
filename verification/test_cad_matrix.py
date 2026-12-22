"""Check committed geometry evidence without CAD libraries or a sibling branch."""
import csv
import json
import unittest
from collections import defaultdict
from .limit_work import DATA
from .neighbor_fields import DEVICES


class CadMatrixTests(unittest.TestCase):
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
