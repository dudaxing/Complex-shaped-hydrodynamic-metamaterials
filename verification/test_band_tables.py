"""Cross-check the multi-grid summary and independent diagnostics from archived fields."""
import csv
import unittest

import numpy as np

from .band_statistics import DATA, DEVICES, GRIDS, RULES, STEMS, budget, prediction, read, selections


class PublishedResults(unittest.TestCase):
    def test_normal_moment(self):
        from .band_thickness import study
        archived = read("band_thickness")
        check = study(order=12)
        np.testing.assert_allclose(check["rms"], archived["rms"], atol=2.e-11)
        np.testing.assert_allclose(check["rates"][-1], (1., 2.), atol=.003)
        for values in check["cases"].values():
            orders = np.log2(np.array(values[-2])/values[-1])
            np.testing.assert_allclose(orders, (1., 2.), atol=.02)

    def test_comparisons(self):
        doc = read("band_all_stats")
        with (DATA/"band_all_grids.csv").open(encoding="utf8") as f:
            table = list(csv.DictReader(f))
        self.assertEqual(len(table), 108)
        clearance = read("band_clearance")
        keys = set()
        for rule, stem in STEMS.items():
            cases = read(stem+"_results")["cases"]
            stats = doc["results"][rule]
            self.assertEqual(stats["budget"], budget(cases, rule == "center"))
            self.assertEqual(stats["budget"]["attempts"], 3456)
            recomputed = prediction(stem, cases)
            for subset, rows in recomputed.items():
                for method, row in rows.items():
                    for k, value in row.items():
                        self.assertAlmostEqual(stats["prediction"][subset][method][k], value, places=11)
            for row in selections(rule, cases):
                dev, b, m = row["device"], row["matched"], row["mesh"]
                key = dev, b, rule, m
                self.assertNotIn(key, keys)
                keys.add(key)
                found, = (r for r in table if r["device"] == dev and int(r["matched"]) == b
                          and r["rule"] == rule and int(r["mesh"]) == m)
                self.assertEqual(found, {k: str(v) for k, v in row.items()})
                name = dev+("_matched" if b else "_free")
                gaps = clearance[rule][name]
                self.assertEqual(gaps["key"], row["key"])
                self.assertEqual(gaps["320"]["min_gap_um"], row["min_gap_um"])
                for n in (320, 640, 1280):
                    g = gaps[str(n)]
                    self.assertEqual(g["n_pts"], n)
                    self.assertEqual(g["pass_8um"], g["min_gap_um"] >= 8.)
        self.assertEqual(len(keys), len(table))
        for dev in DEVICES:
            for m in GRIDS:
                diff = doc["differences"][dev][str(m)]
                for rule in RULES:
                    pairs = {int(r["matched"]): r for r in table if r["device"] == dev
                             and int(r["mesh"]) == m and r["rule"] == rule}
                    for k, v in diff[rule]["boundary"].items():
                        self.assertAlmostEqual(v, float(pairs[1][k])-float(pairs[0][k]))

    def test_fixed_geometry_controls(self):
        fixed = read("band_fixed_results")["cases"]
        original = read("band_control")["cases"]
        with np.load(DATA/"band_fixed_fields.npz") as archive, np.load(DATA/"port_mfdco_fields.npz") as a:
            for name, case in fixed.items():
                self.assertEqual(case["x"], original[name]["x"])
                goal = a[name+"_goal"]
                for rule in ("average", "band", "conserve"):
                    if rule != "conserve":
                        self.assertEqual(case[rule]["key"], original[name][rule]["key"])
                    idx = case["index"]
                    z = archive[f"{name}_{rule}_Z6"]
                    y = a[name+"_H"][idx]+(z-a[name+"_Z6"][idx])
                    observations = {"port6": y}
                    observations.update({f"M{m}": archive[f"{name}_{rule}_M{m}"] for m in GRIDS})
                    for k, f in observations.items():
                        e = np.linalg.norm(f[:-2], 2)
                        j = np.linalg.norm(f[-2:]-goal, 2)
                        a0 = case[rule][k]
                        np.testing.assert_allclose([e, j, np.hypot(e, j)],
                                                   [a0["E"], a0["J"], a0["L"]], atol=1.e-12)


if __name__ == "__main__":
    unittest.main()
