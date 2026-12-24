"""Offline checks of the two endpoint contrasts, regional cube and response relaxation."""
import unittest
from itertools import product
import numpy as np
from .floor_cloak import (DEVICE, ARMS, NAMES, SOURCES, MESHES, SCENARIOS, PROBES, DATA, read,
                          COLS, tiers, layouts, geometry_id, value, certificate, relaxation)
from .balance_model import CASES
from .fab_qa import STATES


def rows(name):
    return read(DATA/f"floor_cloak_{name}.csv")


def pencils():
    data = {}
    for q in rows("pencils"):
        k = int(q["mesh"]), q["scenario"]
        a = data.setdefault(k, np.full((3, 2, 2, 2), np.nan))
        x, y, z = [float(q[t]) for t in ("xx", "xy", "yy")]
        a[int(q["degree"]), int(q["region"] == "core")] = [[x, y], [y, z]]
    return [data[k] for k in PROBES]


class CircularCloak(unittest.TestCase):
    def test_cube_geometry_and_solves(self):
        cases = layouts(DEVICE)
        tags = {k: geometry_id(*p) for k, p in cases.items()}
        for j, t in enumerate(tiers(DEVICE)):
            for i, pair in cases.items():
                ref = cases[15 if i & 1 << j else 0]
                for x, y in zip(pair, ref, strict=True):
                    np.testing.assert_array_equal(x[t], y[t])
        self.assertEqual([int(q["changed"]) for q in rows("changes")], [4, 9, 17, 25])
        qa = set(product(tags, STATES))
        for q in rows("qa"):
            m = int(q["variant"])
            qa.remove((m, q["geometry"]))
            self.assertEqual(q["layout_sha256"], tags[m])
            self.assertEqual((q["strict_ok"], q["qa_ok"]), ("1", "1"))
            self.assertGreaterEqual(min(float(q[k]) for k in ("h_min_um", "g_min_um")), 80.)
        cost = set(product(tags, MESHES, SOURCES))
        for q in rows("cost"):
            m = int(q["mask"])
            cost.remove((m, int(q["mesh"]), q["source"]))
            self.assertEqual(q["key"], tags[m])
            self.assertTrue(all(0. <= float(q[k]) < 1.e-7 for k in ("residual", "flux", "reciprocity")))
        self.assertFalse(qa or cost)

    def test_tables(self):
        old = {(q["tag"], q["mesh"], q["scenario"]): q for q in read(DATA/"balance_direct.csv")
               if q["device"] == DEVICE and q["scenario"] in SCENARIOS}
        cube = {}
        for q in rows("metrics"):
            m, s, model, i = q["mesh"], q["scenario"], q["model"], q["arm"]
            cube[m,s,model,i] = q
            self.assertAlmostEqual(float(q["L2"]), sum(float(q[k]) for k in
                                   ("mean", "split", "phase", "scale", "skew")), places=13)
            if model == "MAC":
                ref = old.pop((i,m,s))
                self.assertEqual(ref["key"], q["key"])
                for k in ("L", "E", "J", "gain", "b"):
                    self.assertAlmostEqual(float(q[k]), float(ref[k]), places=12)
        self.assertFalse(old)
        self.assertEqual(len(cube), 344)
        expected = set(product(map(str,MESHES), SCENARIOS, ARMS, COLS, NAMES))
        for r in rows("effects"):
            m, s, a, k, z = [r[x] for x in ("mesh", "scenario", "anchor", "metric", "region")]
            expected.remove((m,s,a,k,z))
            vals = np.array([float(cube[m,s,a,str(i)][k]) for i in range(16)])
            for bit in (1,2,4,8):
                for i in range(16):
                    if bit & i:
                        vals[i] -= vals[i-bit]
            avg = sum(vals[i]/i.bit_count() for i in range(1,16) if i & (1 << NAMES.index(z)))
            self.assertAlmostEqual(avg, float(r["mean"]), places=12)
        self.assertFalse(expected)
        self.assertEqual(len(rows("contrasts")), 66)
        for q in rows("contrasts"):
            m, a, k = (q[n] for n in ("mesh", "model", "metric"))
            i, j = ARMS if a == "MAC" else ("0","15")
            v = [float(cube[m,s,a,j][k])-float(cube[m,s,a,i][k]) for s in SCENARIOS]
            self.assertAlmostEqual(v[-1], float(q["total"]), places=13)
            self.assertAlmostEqual(v[3]-v[2]-v[1]+v[0], float(q["interaction"]), places=13)
            self.assertAlmostEqual(v[3], sum(float(q[k]) for k in
                                   ("nominal", "growth", "short", "interaction")), places=13)

    def test_segment_and_hull(self):
        data = dict(np.load(DATA/"floor_cloak_hull.npz", allow_pickle=False))
        tags = data["tags"].tolist()
        old = {(q["tag"], int(q["mesh"]), q["scenario"]): q for q in read(DATA/"balance_direct.csv")
               if q["device"] == DEVICE}
        self.assertEqual(len(set(tags)), 11)
        for m, s in CASES:
            g = data[f"M{m}_{s}"]
            self.assertGreaterEqual(np.linalg.eigvalsh(g).min(), -1.e-13)
            for i, t in enumerate(tags):
                e = np.linalg.eigvalsh(g[:, 2*i:2*i+2, 2*i:2*i+2])[:,1]
                self.assertAlmostEqual(sum(e), float(old[t,m,s]["L"])**2, places=13)
        coeff = pencils()
        for (m,s), c in zip(PROBES, coeff, strict=True):
            g = data[f"M{m}_{s}"]
            for t in np.linspace(0, 1, 21):
                weights = np.zeros(len(tags))
                weights[tags.index("local")] = t
                weights[tags.index("update")] = 1-t
                w = np.kron(weights[:,None], np.eye(2))
                np.testing.assert_allclose(c[0]+t*(c[1]+t*c[2]), w.T@g@w, atol=1.e-13, rtol=0.)
        cert, = rows("certificate")
        caps = np.array([float(cert[k]) for k in ("nominal_cap", "joint_cap")])
        est = certificate(coeff, caps)
        for k in est:
            self.assertAlmostEqual(est[k], float(cert[k]), places=12)
        self.assertGreater(value(coeff[1], 0.)[1], 0.)
        self.assertTrue(.00379 < est["lower"] <= est["upper"]+1.e-12 < .00380)
        for q in rows("relax"):
            d = [r for r in rows("dual") if r["name"] == q["name"]]
            self.assertAlmostEqual(sum(float(r["weight"]) for r in d), 1.)
            self.assertAlmostEqual(min(float(r["dual"]) for r in d), float(q["lower"]))
            self.assertTrue(0 < float(q["lower"]) <= float(q["upper"])+1.e-12 < 1.)
            self.assertLess(max(float(q[k]) for k in ("max_functional", "short_ratio")), 1.)
        for name, results in relaxation(data).items():
            for a, b in zip(rows(name), results, strict=True):
                for k, x in b.items():
                    if isinstance(x, str):
                        self.assertEqual(x, a[k])
                    else:
                        self.assertAlmostEqual(float(a[k]), x, places=10)


if __name__ == "__main__":
    unittest.main()
