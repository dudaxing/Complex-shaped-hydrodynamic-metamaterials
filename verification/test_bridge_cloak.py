"""Offline checks from the published hashes, matched direct values, and cross Grams."""
import unittest

import numpy as np

from . import bridge_cloak as bc
from . import bridge_cloak_segment as seg
from .fab_qa import STATES as GEOMETRIES


def read(name):
    return bc.read(bc.DATA/f"bridge_cloak_{name}.csv")


def state(r):
    return int(r["mesh"]), r["scenario"]


def largest(g):
    return np.trace(g)/2+np.hypot((g[0, 0]-g[1, 1])/2, g[0, 1])


def part(index):
    return slice(2*index, 2*index+2)


class TestBridgeCloak(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read("metrics")
        cls.table = {(*state(r), r["method"]): r for r in cls.rows}
        with np.load(bc.DATA/"bridge_cloak_gram.npz") as data:
            cls.gram = {q: data[f"M{q[0]}_{q[1]}"] for q in seg.CASES}

    def test_cube_geometry_and_budget(self):
        cube = bc.layouts()
        a, b = cube[0]
        keys = {k: bc.geometry_id(*p) for k, p in cube.items()}
        for k, (f, p) in cube.items():
            changed = set(np.flatnonzero((a != f) | np.any(b != p, axis=2)))
            self.assertEqual(changed, {i for bit, v in bc.BITS.items() if k & bit for i in v})
        self.assertEqual(sum(bc.BITS[1]+bc.BITS[2]), 2499)
        for i in (563, 1936):
            x, y = divmod(i, 50)
            self.assertAlmostEqual(np.rad2deg(cube[3][1][x, y, 2]-b[x, y, 2]), 2.5)
        work = read("cost")
        self.assertEqual(len(work), 224)
        self.assertEqual(len({(r["source"], r["mesh"], r["mask"]) for r in work}), len(work))
        for r in work:
            self.assertEqual(keys[int(r["mask"])], r["key"])
            self.assertLess(max(float(r[k]) for k in ("residual", "flux", "reciprocity")), 1.e-7)
            self.assertEqual(int(r["sealed"]), 0)
        checks = read("qa")
        self.assertEqual(len(checks), 480)
        self.assertEqual({(int(r["variant"]), r["geometry"]) for r in checks},
                         {(i, s) for s in GEOMETRIES for i in cube})
        for r in checks:
            self.assertEqual(keys[int(r["variant"])], r["layout_sha256"])
            self.assertGreater(min(float(r[k]) for k in ("h_min_um", "g_min_um")), 80.)

    def test_direct(self):
        anchors = {v: (f"M{k}" if k else "R0") for k, v in bc.ANCHORS.items()}
        coverage = set()
        for r in bc.read(bc.DATA/"coop_matched.csv"):
            if r["device"] == bc.DEVICE and r["variant"] in anchors and state(r) in seg.CASES:
                tag = anchors[r["variant"]]
                z = self.table[(*state(r), tag)]
                coverage.add((*state(r), tag))
                self.assertNotEqual(r["method"], "prediction")
                self.assertEqual(r["key"], z["key"])
                for k in ("L", "E", "J"):
                    self.assertAlmostEqual(float(r[k]), float(z[k]), places=11)
        self.assertEqual(len(coverage), 136)
        solo = [r for r in bc.read(bc.DATA/"coop_interaction.csv")
                if r["device"] == bc.DEVICE and r["arm"] == "coop"]
        self.assertEqual(len(solo), 8)
        for r in solo:
            z = self.table[(*state(r), "M8")]
            self.assertEqual(r["key"], z["key"])
            for k in ("L", "E", "J"):
                self.assertAlmostEqual(float(r[k+"_B"]), float(z[k]), places=11)

    def test_spectral_and_parity_energies(self):
        self.assertEqual(len(self.rows), len(self.table))
        self.assertEqual(len(self.table), 950)
        for q, g in self.gram.items():
            names = bc.COMMON+(bc.EXTRA if (*q, "M8") in self.table else ())
            self.assertEqual(g.shape, (3, 2*len(names), 2*len(names)))
            self.assertGreater(np.min(np.linalg.eigvalsh(g)), -1.e-14)
            for i, name in enumerate(names):
                r = self.table[(*q, name)]
                a, b, c = g[:, part(i), part(i)]
                e, j = largest(a+b), largest(c)
                for k, x in (("E2", e), ("J2", j), ("L2", e+j), ("L", np.sqrt(e+j)),
                             ("even2", a.trace()), ("odd2", b.trace())):
                    self.assertAlmostEqual(float(r[k]), x, places=12)

    def test_interactions(self):
        rows = read("interaction")
        self.assertEqual(len(rows), 244)
        for r in rows:
            g = self.gram[state(r)]
            ids = [0]+[(bc.COMMON+bc.EXTRA).index(r[k]) for k in ("a", "b", "pair")]
            slices = [part(i) for i in ids]
            a, b, c = [np.array([np.trace(p[i, i]) for i in slices]) for p in g]
            mixed = np.array([1., -1., -1., 1.])
            parts = 0.
            for tag, trace, p in zip(bc.PARTS, (a, b, c), g, strict=True):
                h, x, y, _ = slices
                dot = np.trace(p[x, y]-p[x, h]-p[h, y]+p[h, h])
                self.assertAlmostEqual(dot, float(r[tag+"_dot"]), places=14)
                self.assertAlmostEqual(.5*(mixed@trace)-dot, float(r[tag+"_field"]), places=14)
                parts += .5*(mixed@trace)
            total = parts
            for tag, p in (("outer", g[0]+g[1]), ("inside", g[2])):
                split = [np.hypot((p[i, i][0, 0]-p[i, i][1, 1])/2, p[i, i][0, 1]) for i in slices]
                self.assertAlmostEqual(mixed@split, float(r["split_"+tag]), places=14)
                total += mixed@split
            self.assertAlmostEqual(total, float(r["L2"]), places=14)
            if r["group"] == "remote":
                self.assertGreater(total, 0.)
                self.assertLess(float(r["odd_amplitude"]), .023)
                self.assertGreater(float(r["even_cos"]), .999)

    def test_transport(self):
        rng = np.random.default_rng(276)
        raw = rng.normal(size=(16, 7))
        # An additive model defect cancels exactly in both orientations of the stencil.
        effect = rng.normal(size=(5, 7))
        exact = {k: x+effect[0]+sum((effect[b+1] for b in range(4) if k & (1 << b)), 0)
                 for k, x in enumerate(raw)}
        obs = bc.experiments(raw, {k: exact[k] for k in (0, 3, 4, 8, 12)})
        for name in ("fix7", "fix11", "fix12", "fix15", "lift8", "lift11"):
            i, u = obs[name]
            np.testing.assert_allclose(u, exact[i], rtol=0., atol=3.e-15)
        for method, direct in (("lift8", "M8"), ("fix12", "M12")):
            hold = [r for r in read("transfer") if r["method"] == method]
            self.assertEqual(len(hold), 20)
            for r in hold:
                for k in ("L", "E", "J"):
                    a = self.table[(*state(r), method)]
                    b = self.table[(*state(r), direct)]
                    v = abs(float(a[k])-float(b[k]))
                    self.assertLess(v, 1.e-8)
                    self.assertAlmostEqual(v, float(r[k+"_error"]), places=14)

    def test_support(self):
        with np.load(bc.DATA/"bridge_cloak_gram.npz") as data:
            rows = {r["method"]: r for r in seg.diagnose(data)}
            for r in read("support"):
                row = rows[r["method"]]
                for k, v in row.items():
                    if isinstance(v, str):
                        self.assertEqual(v, r[k])
                    else:
                        self.assertAlmostEqual(float(r[k]), v, places=9)
                coef = seg.pencil(data, r["method"])
                h = 1.e-6
                a, b = (seg.values(coef, t) for t in (h, -h))
                n, w, k = seg.active(seg.values(coef, 0.))
                grad = (a-b)/(2*h)
                np.testing.assert_allclose([grad[n, 0], grad[w, 0], grad[k, 1]],
                                           [row[s+"_slope"] for s in "NWK"], rtol=0., atol=2.e-11)
            for k in ("R0", "M4", "M12", "fix7", "fix15"):
                self.assertGreater(rows[k]["N_slope"], 4.e-6)
                self.assertEqual(rows[k]["t_100_hi"], 0.)
            r = rows["lift11"]
            self.assertLess(max(r[k+"_delta"] for k in "NWK"), 0.)
            self.assertEqual(r["t_000_hi"], 0.)
            self.assertAlmostEqual(r["t_010_lo"], .43964523)
            self.assertEqual(r["t_025_lo"], 1.)


if __name__ == "__main__":
    unittest.main()
