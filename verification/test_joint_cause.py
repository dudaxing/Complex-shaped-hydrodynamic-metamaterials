"""Offline checks for polar recovery, factor masks and the direct nominal path."""
import itertools
import unittest

import numpy as np

from . import joint_cause as c


class RotatorCause(unittest.TestCase):
    def test_complex_polar_and_inverse(self):
        rng = np.random.default_rng(1723)
        for _ in range(100):
            C = rng.normal(size=(2, 2))
            if np.linalg.det(C) < 0:
                C[:, 0] *= -1
            y = c.polar(C)
            s = np.linalg.svd(C, compute_uv=False)
            J = np.linalg.norm(C-c.TARGET, 2)
            self.assertAlmostEqual(y["amplitude"], .5*(s[0]+s[1]))
            self.assertAlmostEqual(y["anisotropy"], .5*(s[0]-s[1]))
            self.assertAlmostEqual(sum(y[k] for k in y if k.endswith("_part")), J**2)
            z = c.recover(y["angle_deg"], y["gain"], J)
            for k in z:
                self.assertAlmostEqual(z[k], y[k], delta=1.e-10)
        with self.assertRaises(ValueError):
            c.recover(25., 1., .001)
        with self.assertRaises(ValueError):
            c.polar(np.diag([-1., 1.]))

    def test_nominal_path_and_radial_partition(self):
        stages = c.designs()
        keys = list(map(lambda x: c.geometry_id(*x), stages))
        core, shell, outer, _ = c.masks_and_radius()
        self.assertEqual((core.sum(), shell.sum(), outer.sum()), (248, 868, 1000))
        zones = c.bands()
        np.testing.assert_array_equal(sum(zones[k].astype(int) for k in c.FACTORS["radial"]), shell)
        geometry = c.read_csv("joint_cause_geometry")
        self.assertEqual(len(geometry), 30)
        for row in geometry:
            i = c.STAGES.index(row["stage"])
            curr, past = stages[i], stages[max(0, i-1)]
            name = row["region"]
            region = shell & (past[0] == int(name[4:])) if name.startswith("type") else zones[name]
            self.assertEqual(int(row["changes"]), int(c.changed(curr, past)[region].sum()))
            self.assertEqual(int(row["total"]), int(region.sum()))
            self.assertAlmostEqual(float(row["thickness_um"]), curr[1][region, 1].mean()*800)
        radial = c.read_csv("joint_cause_radial")
        self.assertEqual(len(radial), 36)
        rank = {(r["mesh"], r["variant"]): r for r in c.read_csv("fab_rank")
                if r["device"] == c.DEVICE and r["scenario"] == "nominal"}
        metrics = c.read_csv("joint_cause_metrics")
        for m in ("30", "40"):
            path = [r for r in metrics if r["mesh"] == m and r["method"] == "MAC"]
            self.assertEqual([r["key"] for r in path], keys)
            self.assertAlmostEqual(float(path[1]["L"]), float(rank[m, "free"]["project"]))
            self.assertAlmostEqual(float(path[2]["L"]), float(rank[m, "free"]["refreshed"]))
            for row in path:
                local = {r["region"]: r for r in radial if r["mesh"] == m and r["stage"] == row["stage"]}
                for k in ("rr", "rt", "tr", "tt"):
                    value = sum(float(local[s][k])*int(local[s]["cells"]) for s in c.FACTORS["radial"])
                    # Each ring uses its own background normalization.
                    self.assertLess(abs(value/868-float(local["shell"][k])), 2.e-3)

    def test_control_path_and_independent_permutation_effects(self):
        layouts, lookup = c.experiments()
        self.assertEqual(len(layouts), 14)
        records = c.read_csv("joint_cause_metrics")
        factors = c.read_csv("joint_cause_effects")
        self.assertEqual((len(records), len(factors)), (34, 12))
        for row in records:
            self.assertLess(float(row["residual"]), 1e-7)
            self.assertEqual(int(row["sealed"]), 0)
            matrix = np.array([float(row[k]) for k in ("Cxx", "Cxy", "Cyx", "Cyy")]).reshape(2, 2)
            for k, value in c.polar(matrix).items():
                self.assertAlmostEqual(value, float(row[k]))
            self.assertAlmostEqual(float(row["J"]), np.linalg.norm(matrix-c.TARGET, 2))
            self.assertAlmostEqual(float(row["L"])**2, float(row["E2"])+float(row["J2"]))
        for mesh in ("30", "40"):
            for group, labels in c.FACTORS.items():
                table = {int(r[group]): r for r in records if r["mesh"] == mesh and r[group]}
                self.assertEqual(set(table), set(range(8)))
                self.assertTrue(all(table[j]["key"] == lookup[group, j] for j in table))
                saved = {r["factor"]: r for r in factors if r["experiment"] == group and r["mesh"] == mesh}
                for k in c.EFFECTS:
                    counts = np.zeros(3)
                    for order in itertools.permutations(range(3)):
                        state = 0
                        for j in order:
                            dest = state | (1 << j)
                            counts[j] += (float(table[dest][k])-float(table[state][k]))/6
                            state = dest
                    np.testing.assert_allclose(counts, [float(saved[s][k]) for s in labels], atol=1.e-12)
                    self.assertAlmostEqual(counts.sum(), float(table[7][k])-float(table[0][k]))

    def test_paired_stress_decomposition(self):
        actual = c.stress_comparison()
        self.assertEqual(len(actual), 106)
        self.assertTrue(all(r["delta_angle_deg"] < 0 for r in actual))
        self.assertEqual(sum(r["delta_anisotropy"] > 0 for r in actual), 104)
        expected = c.read_csv("joint_cause_stress")
        nominal = {(r["mesh"], r["stage"]): r for r in c.read_csv("joint_cause_metrics")
                   if r["method"] == "MAC"}
        for a, b in zip(actual, expected, strict=True):
            for k, v in a.items():
                if isinstance(v, str):
                    self.assertEqual(v, b[k])
                else:
                    self.assertAlmostEqual(v, float(b[k]), delta=1.e-11)
            if a["scenario"] == "nominal":
                for stage in ("original", "winner"):
                    for k in ("L", "E", "J", "angle_deg", "gain", "anisotropy"):
                        self.assertAlmostEqual(a[stage+"_"+k], float(nominal[a["mesh"], stage][k]))
