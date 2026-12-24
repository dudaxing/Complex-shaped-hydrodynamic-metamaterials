"""Offline verification of the two regional intervention cubes."""
from itertools import product
import unittest
import numpy as np
from .balance_nom import (DEVICES, DATA, MESHES, SCENARIOS, SOURCES, HISTORY, COLS, NAMES,
                          layouts, geometry_id, read, tiers, shapley)
from .fab_qa import STATES


def table(name):
    return read(DATA/f"balance_nom_{name}.csv")


class RegionalInterventions(unittest.TestCase):
    def test_geometry_and_cost(self):
        changes, keys = [], {}
        for d in DEVICES:
            cases = layouts(d)
            keys.update({(d, i): geometry_id(*p) for i, p in cases.items()})
            a, b = cases[0], cases[7]
            for j, t in enumerate(tiers(d)):
                changes.append(int(np.sum(t & ((a[0] != b[0]) | (a[1] != b[1]).any(axis=-1)))))
                for m, q in cases.items():
                    for x, y in zip(q, b if m & 1 << j else a, strict=True):
                        np.testing.assert_array_equal(x[t], y[t])
        self.assertEqual(changes, [5, 8, 10, 4, 9, 25])
        self.assertEqual(changes, [int(q["changed"]) for q in table("changes")])
        checks = set(product(keys, STATES))
        for q in table("qa"):
            key = q["device"], int(q["variant"])
            checks.remove((key, q["geometry"]))
            self.assertEqual(q["layout_sha256"], keys[key])
            self.assertEqual((q["qa_ok"], q["strict_ok"]), ("1", "1"))
            self.assertGreaterEqual(min(float(q[k]) for k in ("g_min_um", "h_min_um")), 80.)
        self.assertFalse(checks)
        cost = set(product(keys, MESHES, SOURCES))
        for q in table("cost"):
            key = q["device"], int(q["mask"])
            cost.remove((key, int(q["mesh"]), q["source"]))
            self.assertEqual(keys[key], q["key"])
            self.assertGreater(float(q["seconds"]), 0.)
            for name in ("residual", "flux", "reciprocity"):
                self.assertTrue(0. <= float(q[name]) < 1.e-7)
        self.assertFalse(cost)

    def test_endpoints_and_spectra(self):
        ref = {(r["device"], r["mesh"], r["scenario"], r["tag"]): r
               for r in read(DATA/"balance_history.csv")
               if r["device"] in DEVICES and r["scenario"] in SCENARIOS and r["tag"] in HISTORY}
        mac = ref.copy()
        cases = {d: {i: geometry_id(*p) for i, p in layouts(d).items()} for d in DEVICES}
        cube = set(product(DEVICES, MESHES, SCENARIOS, ("joint", "update"), range(8)))
        for r in table("metrics"):
            dev, m, s, t = (r[k] for k in ("device", "mesh", "scenario", "arm"))
            X = np.array([float(r["C"+k]) for k in ("xx", "xy", "yx", "yy")]).reshape(2, 2)
            G = np.array([float(r["G"+k]) for k in ("xx", "xy", "xy", "yy")]).reshape(2, 2)
            c, v = np.cos(np.pi/8), np.sin(np.pi/8)
            goal = np.exp(-1.)*np.eye(2) if dev == "circ_cloak" else np.array([[c, -v], [v, c]])
            a, b = np.linalg.svd(X, compute_uv=False)
            self.assertGreater(np.linalg.det(X), 0.)
            self.assertGreaterEqual(np.linalg.eigvalsh(G)[0], -1.e-15)
            self.assertAlmostEqual(float(r["b"]), .5*(a-b), places=13)
            self.assertAlmostEqual(float(r["gain"]), np.sqrt(a*b), places=13)
            self.assertAlmostEqual(float(r["J"]), np.linalg.norm(X-goal, 2), places=13)
            self.assertAlmostEqual(float(r["E2"]), np.linalg.eigvalsh(G)[1], places=13)
            self.assertAlmostEqual(float(r["L"])**2, float(r["L2"]), places=13)
            self.assertAlmostEqual(float(r["L2"]), float(r["E2"])+float(r["J2"]), places=13)
            for k, group in (("J2", ("scale", "phase", "skew")), ("E2", ("mean", "split"))):
                self.assertAlmostEqual(float(r[k]), sum(float(r[j]) for j in group), places=13)
            if r["model"] == "MAC":
                mac.pop((dev, m, s, t))
            else:
                self.assertEqual(r["model"], "R6")
                mask = int(r["mask"])
                cube.remove((dev, int(m), s, t, mask))
                self.assertEqual(cases[dev][mask], r["key"])
                if mask != (0 if t == "joint" else 7):
                    continue
            q = ref[dev, m, s, t]
            self.assertEqual(q["key"], r["key"])
            for k in ("E", "J", "L", "angle_deg", "gain", "b"):
                self.assertAlmostEqual(float(q[k]), float(r[k]), places=10)
        self.assertFalse(cube or mac)

    def test_all_permutation_means(self):
        cubes = {(r["device"], r["mesh"], r["scenario"], r["arm"], int(r["mask"])): r
                 for r in table("metrics") if r["model"] == "R6"}
        expected = set(product(DEVICES, map(str, MESHES), SCENARIOS, ("joint", "update"), COLS, NAMES))
        for q in table("effects"):
            key = tuple(q[k] for k in ("device", "mesh", "scenario", "anchor"))
            k, j = q["metric"], NAMES.index(q["region"])
            expected.remove((*key, k, q["region"]))
            a = [float(cubes[*key, i][k]) for i in range(8)]
            # Finite inclusion-exclusion gives the average marginal independently.
            div = a.copy()
            for bit in (1, 2, 4):
                for i in range(8):
                    if i & bit:
                        div[i] -= div[i-bit]
            avg = sum(div[i]/i.bit_count() for i in range(1, 8) if i & 1 << j)
            self.assertAlmostEqual(avg, float(q["mean"]), places=12)
            self.assertAlmostEqual(a[7]-a[0], float(q["total"]), places=12)
            np.testing.assert_allclose(shapley(np.array(a), j), [float(q[x]) for x in ("mean", "lo", "hi")],
                                       rtol=0., atol=1.e-13)
        self.assertFalse(expected)


if __name__ == "__main__":
    unittest.main()
