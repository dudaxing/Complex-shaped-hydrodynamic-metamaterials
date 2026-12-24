"""Cross-check a first-pair audit using the frozen menu, compact observations and Grams."""
import unittest
import json
from pathlib import Path
import numpy as np
from . import bridge_local as bl
from .bridge_cloak import read, layouts, geometry_id
from .bridge_model import origin


def rows(name):
    return read(bl.DATA/f"bridge_local_{name}.csv")


def largest(A):
    return max(0., .5*np.trace(A)+np.hypot(.5*(A[0, 0]-A[1, 1]), A[0, 1]))


class TestFirstPairAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(bl.DATA/"bridge_local_gram.npz") as data:
            cls.data = dict(data)
        cls.summary = {(r["arm"], r["start"]): r for r in rows("summary")}
        cls.observations = {(r["arm"], r["start"], int(r["mesh"]), r["scenario"]): r
                            for r in rows("metrics")}
        cls.grades = {(r["arm"], r["start"], r["kind"]): r for r in rows("grades")}

    def test_accounting(self):
        self.assertEqual(set(self.summary), set(bl.EXPECTED))
        self.assertEqual(len(self.observations), 162)
        self.assertEqual(len(self.grades), 45)
        self.assertEqual(len(self.data), 171)
        done = set()
        for r in rows("cost"):
            a, v, k = r["arm"], r["start"], r["kind"]
            self.assertEqual(r["key"], self.grades[a, v, k]["key"])
            self.assertTrue(0. <= float(r["residual"]) < 1.e-7)
            self.assertGreater(float(r["seconds"]), 0.)
            self.assertEqual(len(r["raw_sha256"]), 64)
            done.add((a, v, k, int(r["mesh"]), r["source"]))
        self.assertEqual(done, {(a, v, k, m, s) for a, v in bl.EXPECTED for k in bl.NAMES[1:]
                                for m, s in bl.SYSTEMS})

    def test_actions(self):
        with np.load(bl.DATA/"guard_domain.npz") as archive:
            sid, params, menu = (archive[bl.D+"__"+k] for k in ("sid", "params", "menu"))
        old = layouts()
        for (arm, start), row in self.summary.items():
            edits = [(int(row["cell_"+k]), int(row["dest_"+k])) for k in ("a", "b")]
            p, q = (divmod(i, 50) for i, _ in edits)
            length = np.linalg.norm(np.subtract(p, q))
            self.assertAlmostEqual(.8*length, float(row["distance_mm"]))
            self.assertEqual(int(row["distant"]), int(length >= 10.))
            self.assertEqual(int(row["inverse"]), int(sum(i for i, _ in edits) == 2499))
            self.assertNotEqual(p, q)
            for k, name in enumerate(bl.NAMES):
                a, b = (x.copy() for x in old[bl.MASK[start]])
                for bit, (pos, dest) in enumerate(edits):
                    self.assertIn(dest, menu[:, pos])
                    if k & (1 << bit):
                        xy = divmod(pos, 50)
                        a[xy], b[xy] = sid[dest], params[dest]
                self.assertEqual(geometry_id(a, b), self.grades[arm, start, name]["key"])
            self.assertEqual(row["key"], self.grades[arm, start, "pair"]["key"])

    def test_anchors_observations_and_grades(self):
        prior = {(r["variant"], int(r["mesh"]), r["scenario"]): r
                 for r in read(bl.DATA/"coop_matched.csv") if r["device"] == bl.D}
        for (a, v), row in self.summary.items():
            points = self.data[a+"_"+v]
            self.assertEqual(points.shape, (5, 18, 7))
            for name, z in zip((*bl.NAMES, "tangent"), points, strict=True):
                actual = bl.grade(bl.D, "bridge", z, bl.GOAL)
                for k, val in actual.items():
                    self.assertAlmostEqual(float(self.grades[a, v, name][k]), val, places=10)
            for i, (m, s) in enumerate(bl.TRAIN):
                r = self.observations[a, v, m, s]
                anchor = prior[origin(bl.D, v), m, s]
                g = self.data[f"{a}_{v}_M{m}_{s}"]
                self.assertEqual(g.shape, (3, 8, 8))
                self.assertGreater(np.min(np.linalg.eigvalsh(g)), -1.e-14)
                for k, tag in enumerate(bl.NAMES):
                    coef = np.array([1, k & 1, k >> 1, int(k == 3)])[:, None]
                    x = np.kron(coef, np.eye(2))
                    u, b, c = x.T@g@x
                    zz = points[k, i]
                    np.testing.assert_allclose((u+b)[np.triu_indices(2)], zz[:3], rtol=0., atol=1.e-14)
                    z = zz[3:].reshape(2, 2)
                    np.testing.assert_allclose(z.T@z, c, rtol=0., atol=1.e-14)
                    e, j = largest(u+b), largest(c)
                    for metric, y in zip("EJL", (e, j, e+j), strict=True):
                        baseline = float(r[metric+"_start"])
                        self.assertAlmostEqual(baseline, float(anchor[metric]), places=11)
                        estimate = baseline if k == 0 else baseline+float(r[metric+"_"+tag])
                        self.assertAlmostEqual(estimate, np.sqrt(y), places=12)

    def test_interactions(self):
        for (a, v), row in self.summary.items():
            panel = [self.observations[a, v, m, s] for m, s in bl.TRAIN]
            for metric in "LE":
                gap, cross = [], []
                for r in panel:
                    h, x, y, b, t = (float(r[metric+"_"+tag]) for tag in (*bl.NAMES, "tangent"))
                    self.assertAlmostEqual(b-x-y, float(r[metric+"_interaction"]), places=13)
                    self.assertAlmostEqual((h+b)**2-(h+x)**2-(h+y)**2+h*h, float(r[metric+"2"]), places=13)
                    self.assertEqual(int(r[metric+"_rescue"]), int(b < 0. <= max(x, y)))
                    self.assertEqual(int(r[metric+"_better_both"]), int(b < min(0., x, y)))
                    gap.append(h+b-t)
                    cross.append(b-x-y)
                for title, values in (("tangent", gap), ("additive", cross), ("rest", np.subtract(gap, cross))):
                    self.assertAlmostEqual(float(row[metric+"_"+title+"_mae"]), np.mean(np.abs(values)), places=13)
            for m, s in bl.TRAIN:
                r = self.observations[a, v, m, s]
                g = self.data[f"{a}_{v}_M{m}_{s}"]
                for key, mat in (("outer", g[0]+g[1]), ("inner", g[2])):
                    def norm(w):
                        op = np.kron(np.array(w)[:, None], np.eye(2))
                        return np.sqrt(max(0., np.trace(op.T@mat@op)))
                    den = norm((0, 1, 0, 0))+norm((0, 0, 1, 0))
                    self.assertAlmostEqual(1.-norm((0, 1, 1, 0))/den,
                                           float(r[key+"_cancel"]), places=12)
                    self.assertAlmostEqual(norm((0, 0, 0, 1))/den,
                                           float(r[key+"_relative_cross"]), places=12)

    def test_search(self):
        # May be run before the aggregate search archive is published.
        path = bl.DATA/"bridge_steps.csv"
        if not path.exists():
            for (a, v), r in self.summary.items():
                path = Path("output")/("Bridge1_"+a)/f"run_{bl.D}_{v}.json"
                if not path.exists():
                    self.skipTest("Neither the aggregate nor the local trace was published")
                rec = json.loads(path.read_text(encoding="utf8"))["rows"][4]
                expected = [[int(r["cell_"+k]), int(r["dest_"+k])] for k in ("a", "b")]
                self.assertEqual([step for g in rec["history"] for step in g], expected)
                for name, i in (("z", 3), ("tangent", 4)):
                    np.testing.assert_allclose(rec[name], self.data[a+"_"+v][i], rtol=0., atol=2.e-11)
            return
        steps = read(path)
        with np.load(bl.DATA/"bridge_observations.npz") as f:
            for (a, v), r in self.summary.items():
                label = v+"_04"
                actual = [(int(t["cell"]), int(t["dest"])) for t in steps
                          if t["arm"] == a and t["device"] == bl.D and t["label"] == label]
                expected = [(int(r["cell_"+k]), int(r["dest_"+k])) for k in ("a", "b")]
                self.assertEqual(actual, expected)
                for name, i in (("z", 3), ("tangent", 4)):
                    np.testing.assert_allclose(f[f"{bl.D}__{a}_{label}__{name}"],
                                               self.data[a+"_"+v][i], rtol=0., atol=2.e-11)

    def test_tangent_error_partition(self):
        table = rows("split")
        self.assertEqual(len(table), len(self.observations))
        for r in table:
            a, v, m, s = r["arm"], r["start"], int(r["mesh"]), r["scenario"]
            i = bl.TRAIN.index((m, s))
            f = self.observations[a, v, m, s]
            g = self.data[f"{a}_{v}_M{m}_{s}"]
            self.assertGreater(float(r["min_eig"]), 0.)
            x = np.kron(np.array([[1], [1], [1], [0]]), np.eye(2))
            u, b, c = x.T@g@x
            e, j = largest(u+b), largest(c)
            z = self.data[a+"_"+v][:, i]
            single = z[1]+z[2]-z[0]
            G = single[[0, 1, 1, 2]].reshape(2, 2)
            for k, nominal, mixed in (("L", largest(G)+j, e+j), ("E", largest(G), e)):
                t = float(f[k+"_tangent"])
                total = float(f[k+"_start"])+float(f[k+"_pair"])
                seq = [t, np.sqrt(nominal), np.sqrt(mixed), total]
                for q, w in zip(("single", "outer", "field"), np.diff(seq), strict=True):
                    self.assertAlmostEqual(w, float(r[k+"_"+q]), places=12)
                self.assertAlmostEqual(total-t, float(r[k+"_gap"]), places=12)


if __name__ == "__main__":
    unittest.main()
