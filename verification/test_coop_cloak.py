"""Offline validation using archived grids, the factorial table and response cross-products."""
from itertools import combinations, product
import unittest

import numpy as np

from .coop_cloak import (DATA, DEVICE, STATES, MESHES, SOURCES, METRICS, layouts, read,
                         geometry_id, response, region, certificates)
from .coop_cloak_fields import different, frozen
from .fab_qa import STATES as GEOMETRIES


def table(key):
    return read(DATA/f"coop_cloak_{key}.csv")


class CloakInterventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cube = layouts(DEVICE)
        cls.keys = [geometry_id(*pair) for pair in cls.cube.values()]
        cls.record = {(int(r["mesh"]), r["scenario"], int(r["mask"])): r for r in table("metrics")}
        with np.load(DATA/"coop_cloak_hull.npz", allow_pickle=False) as f:
            cls.H = f["grams"]
            np.testing.assert_array_equal(f["states"], np.array(STATES))
            np.testing.assert_array_equal(f["keys"], cls.keys)

    def test_region(self):
        groups = {1: (682, 863, 1636, 1817), 2: (716, 835, 1664, 1783),
                  4: (783,), 8: (666, 836, 1663, 1833)}
        g, b, h, f = frozen()
        rows = region()
        self.assertEqual(np.count_nonzero(different(b,f)), 10)
        self.assertEqual([sum(r["distance"] == v for r in rows) for v in (0,1,2)], [9,68,112])
        for r, s in zip(rows, table("region"), strict=True):
            self.assertFalse(r["free_diff"] or r["five_diff"])
            for k in r:
                self.assertEqual(float(r[k]), float(s[k]))
        for bit, cells in groups.items():
            self.assertEqual(tuple(r["cell"] for r in rows if r["bit"] == bit), cells)
            donor = g if bit < 8 else h
            for cell in cells:
                i, j = divmod(cell, 50)
                for mask, pair in self.cube.items():
                    for a, z in zip(pair, donor if bit & mask else f, strict=True):
                        np.testing.assert_array_equal(a[i,j], z[i,j])
        for mask, pair in self.cube.items():
            changed = np.flatnonzero(different(pair,f))
            self.assertEqual(sorted(c for k,v in groups.items() if mask & k for c in v), changed.tolist())

    def test_sampling_and_qa(self):
        cells = [r for r in region() if r["bit"]]
        proc = set(product(MESHES, SOURCES, [r["cell"] for r in cells]))
        pressure = {(30, "nominal"): (8, 0, 2, 8), (40, "nominal"): (2, 10, 6, 2),
                    (30, "plus5"): (6, 8, 0, 6), (40, "plus5"): (8, 12, 0, 8)}
        for r in table("sampling"):
            m, s, bit = int(r["mesh"]), r["source"], int(r["bit"])
            proc.remove((m, s, int(r["cell"])))
            area = float(r["after_area"])-float(r["before_area"])
            self.assertTrue(area == 0. if bit == 4 else area > 0.)
            self.assertEqual(int(r["p_after"])-int(r["p_before"]), pressure[m,s][bit.bit_length()-1])
            for k in "puv":
                delta = int(r[k+"_after"])-int(r[k+"_before"])
                xor = int(r[k+"_changed"])
                self.assertTrue(xor >= abs(delta) and (xor-delta)%2 == 0)
        qa = set(product(self.keys, GEOMETRIES))
        for r in table("qa"):
            qa.remove((r["layout_sha256"], r["geometry"]))
            self.assertEqual(self.keys[int(r["variant"])], r["layout_sha256"])
            self.assertEqual((r["strict_ok"], r["qa_ok"]), ("1","1"))
            self.assertGreaterEqual(min(float(r[k]) for k in ("h_min_um", "g_min_um")), 80.)
        solves = set(product(self.keys, MESHES, SOURCES))
        for r in table("cost"):
            self.assertEqual(r["key"], self.keys[int(r["mask"])])
            solves.remove((r["key"], int(r["mesh"]), r["source"]))
            self.assertEqual(int(r["sealed"]), 0)
            self.assertTrue(all(0. <= float(r[k]) < 1.e-7 for k in ("residual", "flux", "reciprocity")))
        self.assertFalse(proc or qa or solves)

    def test_anchors_and_eigenvalues(self):
        old = {(int(q["mesh"]), q["scenario"]): q for q in read(DATA/"floor_direct.csv")
               if q["arm"] == "full" and q["device"] == DEVICE and q["tag"] == "refine"}
        self.assertEqual(len(table("metrics")), 128)
        self.assertEqual(self.H.shape, (8,2,32,32))
        np.testing.assert_allclose(self.H, self.H.swapaxes(-1, -2), atol=1.e-15)
        self.assertGreaterEqual(np.linalg.eigvalsh(self.H).min(), -1.e-13)
        for mask in self.cube:
            ext, core, loss, _ = response(self.H, np.eye(16)[mask])
            if mask:
                self.assertGreater(max(x/float(old[s]["L"]) for s,x in zip(STATES,loss,strict=True)), 1.00173)
            for i, (m,s) in enumerate(STATES):
                r = self.record[m,s,mask]
                self.assertEqual(r["key"], self.keys[mask])
                for k,x in zip(("E","J","L"), (ext[i],core[i],loss[i]), strict=True):
                    self.assertAlmostEqual(float(r[k]), x, places=12)
                    if not mask:
                        self.assertAlmostEqual(float(old[m,s][k]), x, places=12)
                self.assertAlmostEqual(float(r["E2"]), float(r["mean"])+float(r["split"]), places=13)
                self.assertAlmostEqual(float(r["J2"]), sum(float(r[k]) for k in
                                      ("phase", "scale", "skew")), places=13)

    def test_cross_terms_from_gram(self):
        expected = set((s,a,b,p,k) for s in STATES for a,b in combinations((1,2,4,8),2)
                       for p in range(16) if not p & (a+b) for k in ("E2","J2","L2"))
        for r in table("cross"):
            state, col = (int(r["mesh"]),r["scenario"]), r["metric"]
            p, a, b = [int(r[k]) for k in ("context","bit1","bit2")]
            expected.remove((state,a,b,p,col))
            vals = [float(self.record[(*state,i)][col]) for i in (p,p+a,p+b,p+a+b)]
            mixed = vals[3]-vals[1]-vals[2]+vals[0]
            self.assertAlmostEqual(float(r["mixed"]), mixed, places=13)
            self.assertAlmostEqual(sum(float(r[k]) for k in ("score","gap","field")), mixed, places=13)
            w = np.zeros(16)
            w[[p,p+a,p+b]] = (-1.,1.,1.)
            W = np.kron(w[:,None], np.eye(2))
            e,j = np.linalg.eigvalsh(W.T@self.H[STATES.index(state)]@W)[:,1]
            self.assertAlmostEqual(float(r["additive_depth"]), dict(E2=e,J2=j,L2=e+j)[col], places=13)
            self.assertAlmostEqual(float(r["field"])+float(r["additive_plane"]), vals[3], places=13)
            self.assertLess(abs(float(r["gap"])), 2.e-12)
            if "short" not in state[1]:
                self.assertAlmostEqual(float(r["gap"]), 0., places=15)
        self.assertFalse(expected)

    def test_effects_by_inclusion_exclusion(self):
        expected = set(product(STATES, (1,2,4,8), METRICS))
        for r in table("effects"):
            state, k, bit = (int(r["mesh"]),r["scenario"]), r["metric"], int(r["bit"])
            expected.remove((state,bit,k))
            arr = [float(self.record[(*state,i)][k]) for i in range(16)]
            marg = [arr[i+bit]-arr[i] for i in range(16) if not i & bit]
            self.assertAlmostEqual(float(r["lo"]), min(marg), places=13)
            self.assertAlmostEqual(float(r["hi"]), max(marg), places=13)
            self.assertAlmostEqual(float(r["total"]), arr[-1]-arr[0], places=13)
            for b in (1,2,4,8):
                for i in range(16):
                    if i & b:
                        arr[i] -= arr[i-b]
            mean = sum(arr[i]/i.bit_count() for i in range(16) if i & bit)
            self.assertAlmostEqual(float(r["mean"]), mean, places=13)
        self.assertFalse(expected)

    def test_hull_certificates(self):
        for key, data in certificates(self.H).items():
            for row, check in zip(table(key), data, strict=True):
                for k,x in check.items():
                    if isinstance(x, str):
                        self.assertEqual(row[k], x)
                    else:
                        self.assertAlmostEqual(float(row[k]), x, places=10)
        rng = np.random.default_rng(358)
        for cert in table("cert"):
            lower, upper = (float(cert[k]) for k in ("lower", "upper"))
            self.assertTrue(lower <= upper+1.e-13 and upper-lower < 1.e-10)
            self.assertAlmostEqual(lower, .999999594147 if cert["name"] == "full" else 1.007046506378,
                                   places=10)
            data = [q for q in table("dual") if q["name"] == cert["name"]]
            caps = np.array([float(q["cap"]) for q in table("mixture") if q["name"] == cert["name"]])
            support = np.array([float(q["support"]) for q in data])
            self.assertAlmostEqual(support.min(), lower, places=13)
            w = np.array([float(q["weight"]) for q in data])
            for v in np.vstack((w, np.eye(16), rng.dirichlet(np.ones(16),size=24))):
                u = max(response(self.H,v)[2]/caps)
                self.assertGreaterEqual(u+1.e-13, support@v)
            self.assertAlmostEqual(max(response(self.H,w)[2]/caps), upper, places=12)
        with self.assertRaises(ValueError):
            response(self.H, np.r_[-.1,1.1,np.zeros(14)])


if __name__ == "__main__":
    unittest.main()
