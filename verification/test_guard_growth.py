"""Offline checks for the concentric edit and regional process experiments."""
import unittest

import numpy as np

from .guard_growth import (ARMS, DATA, DEV, DIRECT, EFFECTS, FACTOR_NAMES, GOAL, MESHES, PROFILES,
                           admissible, baseline, geometry_id, partitions, plan, read, split)


def data(name):
    return read(DATA/("guard_growth_"+name+".csv"))


def transfer(gain, b, angle, skew_phase):
    a = np.hypot(gain, b)
    u = a*np.exp(1j*np.radians(angle))
    v = b*np.exp(1j*skew_phase)
    return np.array([[(u+v).real, -(u-v).imag], [(u+v).imag, (u-v).real]])


def verify_decomposition(test, r):
    C = np.asarray([float(r[k]) for k in ("Cxx", "Cxy", "Cyx", "Cyy")]).reshape(2, 2)
    a, b = np.linalg.svd(C, compute_uv=False)
    def check(k, x):
        test.assertAlmostEqual(float(r[k]), x, places=11)
    check("a", (a+b)/2)
    check("b", (a-b)/2)
    check("gain", np.sqrt(np.linalg.det(C)))
    check("log_gain", np.log(float(r["gain"])))
    check("log_gain", float(r["log_device"])-float(r["log_control"]))
    check("angle_deg", np.degrees(np.arctan2(C[1, 0]-C[0, 1], np.trace(C))))
    check("J", np.linalg.norm(C-GOAL*np.eye(2), 2))
    check("J2", sum(float(r[k]) for k in ("scale", "angle", "skew")))
    check("L2", float(r["E2"])+float(r["J2"]))
    for k in ("E", "J", "L"):
        check(k+"2", float(r[k])**2)


class Growth(unittest.TestCase):
    def test_conditional_gain_interval(self):
        self.assertIsNone(admissible(.2, .3, 0., 0.))
        self.assertIsNone(admissible(.2, .1, .3, 0.))
        self.assertIsNone(admissible(.2, 0., 0., 180.))
        self.assertEqual(admissible(0., 0., 0., 0.), (GOAL, GOAL))
        self.assertEqual(admissible(2., 0., 0., 0.)[0], 0.)
        with self.assertRaises(ValueError):
            admissible(.03, .01, -.002, 0.)
        with self.assertRaises(ValueError):
            split(np.diag([1., -1.]))
        rng = np.random.default_rng(86141)
        for _ in range(160):
            angle, phi = rng.uniform(-30, 30), rng.uniform(0., 2*np.pi)
            b, e, tau = rng.uniform([0., 0., 0.], [.25, .1, 1.8])
            interval = admissible(tau, e, b, angle)
            for g in rng.uniform(.1, 3., 16):
                C = transfer(g, b, angle, phi)
                L = np.hypot(e, np.linalg.norm(C-GOAL*np.eye(2), 2))
                inside = interval is not None and interval[0] <= g <= interval[1]
                self.assertEqual(inside, L <= tau)
            if interval is not None:
                for g in interval:
                    if g > 0:
                        J = np.linalg.norm(transfer(g, b, angle, phi)-GOAL*np.eye(2), 2)
                        self.assertAlmostEqual(np.hypot(J, e), tau, places=11)

    def test_cases_and_diagnostics(self):
        pairs, keys, cases = plan()
        self.assertEqual(len(keys), 689)
        self.assertEqual(len(cases), 56)
        self.assertEqual(len({x.tobytes() for x in cases.values()}), 56)
        zones, tiers = partitions()
        self.assertEqual([p.sum() for p in (*zones, *tiers)], [91, 686, 1723, 156, 225, 305])
        ids = {t: cases["wall", t, 0] for t in pairs}
        for (kind, arm, mask), code in cases.items():
            s = zones if kind == "wall" else tiers
            support = sum(v.ravel().astype(int)*((mask >> j) & 1) for j, v in enumerate(s))
            np.testing.assert_array_equal(code//len(keys), support if kind == "wall" else int(kind == "plus5"))
            expected = ids[arm] if kind == "wall" else np.where(support, ids[arm], ids["robust"])
            np.testing.assert_array_equal(code % len(keys), expected)
        costs = data("cost")
        expected = {(m, *case) for m in MESHES for case in cases}
        for q in costs:
            expected.remove((int(q["mesh"]), q["experiment"], q["arm"], int(q["mask"])))
            self.assertTrue(0 <= int(q["sealed"]) <= 4)
            for k in ("flux", "reciprocity", "residual"):
                self.assertTrue(0 <= float(q[k]) < 1.e-7)
            self.assertGreater(float(q["seconds"]), 0.)
            self.assertRegex(q["field_sha"], r"^[0-9a-f]{64}$")
        self.assertFalse(expected)
        ledger = {(int(q["mesh"]), q["key"], q["state"]): q for f in ("fab", "joint")
                  for q in read(DATA/f"{f}_mac.csv") if q["device"] == DEV}
        for q in costs:
            if q["experiment"] == "wall" and q["mask"] in ("0", "7") and q["arm"] in ARMS:
                tab = ledger[int(q["mesh"]), geometry_id(*pairs[q["arm"]]), PROFILES[q["mask"] == "7"]]
                self.assertEqual(q["sealed"], tab["sealed"])

    def test_existing_controls_and_interaction(self):
        rows, ref = data("mac"), baseline()
        keys = {(m, a, s) for m in MESHES for a in ARMS for s in DIRECT}
        table = {}
        for r in rows:
            verify_decomposition(self, r)
            idx = int(r["mesh"]), r["arm"], r["scenario"]
            keys.remove(idx)
            self.assertEqual(ref[idx]["key"], r["key"])
            for k in ("L", "E", "J", "gain", "angle_deg", "dP_Pa"):
                self.assertAlmostEqual(float(r[k]), float(ref[idx][k]), places=11)
            table[idx] = {k: float(v) for k, v in r.items() if k not in ("scenario", "arm", "key")}
        self.assertFalse(keys)
        rows = data("contrast")
        self.assertEqual(len(rows), 6)
        for q in rows:
            m, a = int(q["mesh"]), q["arm"]
            p, n = table[m, a, "plus5"], table[m, a, "nominal"]
            o, b = table[m, "robust", "plus5"], table[m, "robust", "nominal"]
            delta = p["gain"]-n["gain"]
            self.assertAlmostEqual(float(q["interaction"]), p["gain"]-o["gain"]-(n["gain"]-b["gain"]))
            self.assertAlmostEqual(float(q["increment"]), delta)
            for k in ("gain", "E2", "J2", "L2", "scale", "angle", "skew"):
                self.assertAlmostEqual(float(q["change_"+k]), p[k]-o[k], places=12)
            for side in ("min", "max"):
                g = float(q["allowed_"+side])
                C = transfer(g, p["b"], p["angle_deg"], 0.)
                loss = np.hypot(np.linalg.norm(C-GOAL*np.eye(2), 2), p["E"])
                self.assertAlmostEqual(loss, o["L"], places=11)
            self.assertAlmostEqual(float(q["conditional_max"]), float(q["allowed_max"])-delta, places=11)

    def test_cube_attribution_via_inclusion_exclusion(self):
        """Check the permutation computation using dividends of all nonempty subsets."""
        rows, effects, ref = data("cube"), data("effects"), baseline()
        self.assertEqual((len(rows), len(effects)), (224, 84))
        table = {}
        for r in rows:
            verify_decomposition(self, r)
            key = int(r["mesh"]), r["experiment"], r["arm"], r["method"]
            table.setdefault(key, {})[int(r["mask"])] = r
        expected = {(m, kind, arm, method) for m in MESHES for kind in FACTOR_NAMES
                    for method in ("R6", "anchored") for arm in (ARMS if kind == "wall" else ARMS[1:])}
        self.assertEqual(set(table), expected)
        pending = {(*k, name) for k in table for name in FACTOR_NAMES[k[1]]}
        for key, cube in table.items():
            self.assertEqual(set(cube), set(range(8)))
            m, kind, a, method = key
            if kind == "wall" and method == "anchored":
                for i, state in zip((0, 7), PROFILES, strict=True):
                    for k in ("gain", "L", "E", "J"):
                        self.assertAlmostEqual(float(cube[i][k]), float(ref[m, a, state]["estimate_"+k]),
                                               places=10)
            elif kind in PROFILES and method == "anchored":
                for k in ("gain", "L", "E", "J"):
                    self.assertAlmostEqual(float(cube[0][k]), float(ref[m, "robust", kind][k]), places=10)
        for r in effects:
            key = int(r["mesh"]), r["experiment"], r["arm"], r["method"]
            pending.remove((*key, r["factor"]))
            bit = 1 << FACTOR_NAMES[key[1]].index(r["factor"])
            cube = table[key]
            for column in EFFECTS:
                def dividend(s):
                    return sum((-1)**((s ^ t).bit_count())*float(cube[t][column])
                               for t in range(8) if (t & s) == t)
                effect = sum(dividend(s)/s.bit_count() for s in range(1, 8) if s & bit)
                self.assertAlmostEqual(float(r[column]), effect, places=11)
        self.assertFalse(pending)


if __name__ == "__main__":
    unittest.main()
