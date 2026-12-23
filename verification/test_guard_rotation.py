"""Independent offline checks on circular-rotator controls and interaction allocations."""
import unittest

import numpy as np

from . import guard_rotation as g
from .joint_cause import TARGET, recover


def table(name):
    return g.read_csv("guard_rotation_"+name)


def value(r, col):
    return np.array([float(r[k]) for k in col])


def successive(array, bits):
    """Reduce a factorial grid in binary counting order by differences and means."""
    y = np.asarray(array)
    n = len(y).bit_length()-1
    for k in range(n):
        pairs = y.reshape(-1, 2, y.shape[-1])
        if bits & (1 << k):
            y = pairs[:, 1]-pairs[:, 0]
        else:
            y = np.mean(pairs, axis=1)
    return y[0]


class GuardRotator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = table("metrics")
        cls.effects = table("effects")
        cls.layouts, cls.idx = g.experiments()

    def test_intervention_masks_and_orbits(self):
        a, p, f, h, j = g.sources()
        self.assertEqual(len(self.layouts), 27)
        self.assertEqual(len(self.idx), 30)
        inner = g.bands()["inner"]
        self.assertEqual(inner.sum(), 212)
        restored = inner & (p[1][..., 0] < a[1][..., 0])
        for i, stage in enumerate((p, f, h)):
            self.assertEqual(self.idx["restore", 2*i], g.geometry_id(*stage))
            control = self.layouts[self.idx["restore", 2*i+1]]
            np.testing.assert_array_equal(g.changed(stage, control), restored)
            np.testing.assert_array_equal(control[1][restored, 0], a[1][restored, 0])
            np.testing.assert_array_equal(control[1][..., 1:], stage[1][..., 1:])
        self.assertEqual(restored.sum(), 64)
        self.assertEqual((g.changed(f, h) & inner).sum(), 14)
        self.assertEqual((g.changed(f, h) & ~inner).sum(), 30)
        self.assertEqual((f[1][inner, 2] != h[1][inner, 2]).sum(), 0)
        moves = g.changed(h, j)
        sub = inner & moves
        self.assertEqual(sub.sum(), 24)
        moved = {int(r["cell"]): int(r["atom"]) for r in g.read_csv("joint_steps")
                 if r["device"] == g.DEVICE and r["label"] == "free_12" and int(r["atom"]) >= 3}
        self.assertEqual(set(moved), set(np.flatnonzero(moves)))
        for cell, group in moved.items():
            i, k = divmod(cell, 50)
            self.assertEqual(group, moved[50*(49-k)+i])
        for r in range(16):
            sid, p0 = self.layouts[self.idx["bridge", r]]
            family, angle, remote = j if r & 4 else h, j if r & 2 else h, j if r & 8 else h
            np.testing.assert_array_equal(sid[inner], family[0][inner])
            np.testing.assert_array_equal(p0[inner, 2], angle[1][inner, 2])
            np.testing.assert_array_equal(p0[inner, 1], family[1][inner, 1])
            np.testing.assert_array_equal(p0[inner, 3:], family[1][inner, 3:])
            np.testing.assert_array_equal(p0[~inner], remote[1][~inner])
            np.testing.assert_array_equal(sid[~inner], remote[0][~inner])
            low = np.minimum(h[1][sub, 0], j[1][sub, 0])
            np.testing.assert_array_equal(p0[sub, 0], (1 if r & 1 else .98)*low)

    def test_geometry_scope(self):
        geom = {r["key"]: r for r in table("geometry")}
        self.assertEqual(len(geom), len(self.layouts)+2)
        inner = g.bands()["inner"]
        sub = g.changed(*g.sources()[-2:]) & inner
        for key, (_, p) in self.layouts.items():
            q = geom[key]
            self.assertEqual(q["role"], "solved")
            self.assertEqual(q["states"], "30")
            for k, mask in (("inner", inner), ("moved", sub)):
                self.assertAlmostEqual(float(q[k+"_mean_um"]), 800*p[mask, 0].mean())
            passed = key not in {self.idx["restore", i] for i in (1, 3, 5)}
            self.assertEqual(q["passed"] == "30", passed)
            self.assertEqual(min(float(q[k]) for k in ("min_width_um", "min_gap_um")) >= 80, passed)
            self.assertEqual(float(q["extent_um"]) <= 380.5, passed and key != self.idx["first", 1])
        for key in geom.keys()-self.layouts.keys():
            self.assertGreater(float(geom[key]["extent_um"]), 380.5)
            self.assertEqual(geom[key]["states"], "0")

    def test_response_and_group_projection(self):
        self.assertEqual(len(self.metrics), 224)
        R = np.array([[0., -1.], [1., 0.]])
        for r in self.metrics:
            self.assertLess(float(r["residual"]), 1.e-7)
            self.assertEqual(int(r["sealed"]), 0)
            C = value(r, ("Cxx", "Cxy", "Cyx", "Cyy")).reshape(2, 2)
            x, sv, y = np.linalg.svd(C)
            O = x @ y
            self.assertGreater(np.linalg.det(O), 0.)
            self.assertAlmostEqual(float(r["angle_deg"]), np.degrees(np.arctan2(O[1, 0], O[0, 0])))
            self.assertAlmostEqual(float(r["gain"]), np.sqrt(np.linalg.det(C)))
            b = float(r["anisotropy"])
            self.assertAlmostEqual(b, .5*(sv[0]-sv[1]))
            self.assertAlmostEqual(b*b, float(r["b2"]))
            self.assertAlmostEqual(b, np.linalg.norm(C-R.T@C@R)/np.sqrt(8))
            self.assertAlmostEqual(float(r["J"]), np.linalg.norm(C-TARGET, 2))
            self.assertAlmostEqual(float(r["L2"]), float(r["L"])**2)
            self.assertAlmostEqual(float(r["L2"]), sum(value(r, ("E2", "scale_part", "angle_part",
                                                                 "anisotropy_part"))))
            u, v = value(r, ("u1", "u2")), value(r, ("v1", "v2"))
            np.testing.assert_allclose(C, [[u[0]+v[0], -u[1]+v[1]], [u[1]+v[1], u[0]-v[0]]], atol=1.e-13)

    def test_cross_endpoint_validation(self):
        matched = g.read_csv("joint_cause_metrics")
        frozen = g.read_csv("joint_rotation")
        predictions = g.read_csv("joint_search")
        compare = ("L", "J", "E", "dP_Pa", "angle_deg", "gain", "anisotropy")
        for m in ("30", "40"):
            rows = [r for r in self.metrics if r["mesh"] == m]
            indexing = {(r["key"], r["method"]): r for r in rows}
            self.assertEqual(len(indexing), len(rows))
            for method in g.METHODS:
                self.assertEqual({k for k, name in indexing if name == method}, set(self.layouts))
            for i, (stage, tag) in enumerate(zip(g.STAGES, ("", "prior", "risk", "cap"), strict=True)):
                q, = [r for r in rows if r["stage"] == stage and r["method"] == "MAC"]
                if i:
                    other, = [r for r in frozen if r["tag"] == tag and r["scenario"] == "nominal"
                              and r["mesh"] == m]
                    self.assertEqual(other["key"], q["key"])
                    np.testing.assert_allclose(value(q, compare), value(other, compare), atol=1.e-11, rtol=0.)
                    cal = indexing[q["key"], g.METHODS[i]]
                    np.testing.assert_allclose(value(q, compare), value(cal, compare), atol=1.e-11, rtol=0.)
                if i < 2:
                    for method in ("R6", "MAC"):
                        old, = [r for r in matched if r["mesh"] == m and r["key"] == q["key"]
                                and r["method"] == method]
                        np.testing.assert_allclose(value(indexing[q["key"], method], compare),
                                                   value(old, compare), atol=1.e-11, rtol=0.)
                if i >= 2:
                    old, = [r for r in predictions if r["key"] == q["key"]]
                    self.assertAlmostEqual(float(indexing[q["key"], "R6_F"]["L"]),
                                           float(old["L_"+m+"_nominal"]), places=11)

    def test_matrix_interactions(self):
        records = table("interactions")
        self.assertEqual(len(records), 48)

        def indicators(c):
            x, s, y = np.linalg.svd(c)
            q = x @ y
            return np.array([np.degrees(np.arctan2(q[1, 0], q[0, 0])), .25*(s[0]-s[1])**2])

        for t in records:
            family = t["experiment"]
            group = {int(r[family]): r for r in self.metrics if r[family] and
                     r["mesh"] == t["mesh"] and r["method"] == t["method"]}
            cube = [value(group[int(t["base"])+i], ("Cxx", "Cxy", "Cyx", "Cyy")).reshape(2, 2)
                    for i in range(4)]
            readout = indicators(cube[1]+cube[2]-cube[0])
            raw = list(map(indicators, cube))
            d = raw[0]-raw[1]-raw[2]
            for label, expected in (("readout", readout+d), ("response", raw[3]-readout),
                                    ("total", d+raw[3])):
                np.testing.assert_allclose(value(t, ("angle_"+label+"_deg", "b2_"+label)),
                                           expected, atol=1.e-12, rtol=0.)

    def test_historical_scenario_endpoints(self):
        def panel(name, variant):
            values = {}
            for r in g.read_csv(name):
                if r["device"] != g.DEVICE or r["variant"] != variant:
                    continue
                theta, gain, J, E, L = value(r, ("angle_deg", "gain", "J", "E", "L"))
                b = recover(theta, gain, J)["anisotropy"]
                self.assertTrue(0 < theta < 60)
                values[r["mesh"], r["scenario"], r["method"]] = np.array([theta, b, E, gain, J, L])
            self.assertEqual(len(values), 106)
            return values

        f = panel("fab_panel", "robust")
        h = panel("joint_secondary_panel", "secondary")
        j = panel("joint_panel", "joint")
        self.assertEqual(f.keys(), h.keys())
        self.assertEqual(h.keys(), j.keys())
        for a, b, higher in ((f, h, [106, 1, 0, 98, 1, 0]), (h, j, [0, 101, 0, 106, 105, 0])):
            d = np.array([b[k]-a[k] for k in f])
            self.assertFalse((d == 0.).any())
            np.testing.assert_array_equal((d > 0).sum(0), higher)
        supported = np.array([j[k]-h[k] for k in f if k[2] in ("MAC", "gap_from_MAC")])
        self.assertEqual(len(supported), 18)
        np.testing.assert_array_equal((supported > 0).sum(0), [0, 18, 0, 18, 18, 0])

    def test_orthogonal_contrasts_and_two_paths(self):
        for n, k in ((1, 1), (3, 2), (4, 0), (4, 4)):
            with self.assertRaises(ValueError):
                g.interaction(np.arange(n), k)
        for m in ("30", "40"):
            for method in g.METHODS:
                rows = [r for r in self.metrics if r["mesh"] == m and r["method"] == method]
                effects = {(r["section"], r["factor"]): value(r, g.OBS)
                           for r in self.effects if r["mesh"] == m and r["method"] == method}
                self.assertEqual(len(effects), 43)

                def states(name):
                    return np.array([value(r, g.OBS) for r in sorted(
                        (q for q in rows if q[name]), key=lambda r: int(r[name]))])

                def compare(x, y):
                    np.testing.assert_allclose(x, y, atol=1.e-12, rtol=0.)

                full = states("bridge")
                for mask in range(1, 16):
                    label = "+".join(k for j, k in enumerate(g.BRIDGE) if mask & (1 << j))
                    compare(effects["bridge", label], successive(full, mask))
                for section, labels in (("first", ("support", "others")), ("groups", ("inner", "remote"))):
                    cube = states(section)
                    cross = successive(cube, 3)
                    compare(effects[section, "cross"], cross)
                    for bit, name in enumerate(labels):
                        alone = cube[1 << bit]-cube[0]
                        compare(effects[section, name+"_alone"], alone)
                        compare(effects[section, name+"_shapley"], alone+.5*cross)
                for mode in (0, 1):
                    steps = [effects["path"+str(mode), name] for name in
                             ("retract", "angle", "profile", "extend", "remote")]
                    compare(sum(steps[:4]), effects["groups", "inner_shapley"])
                    compare(steps[-1], effects["groups", "remote_shapley"])
                    compare(steps[1], successive(full[mode::2], 1))
                    compare(steps[2], successive(full[mode::2], 2))
                    part = np.take(full, np.flatnonzero((np.arange(16) & 4) == 4*mode), axis=0)
                    compare(effects["conditional", "support+angle_"+str(mode)], successive(part, 3))
                restored = states("restore")
                for k, name in enumerate(g.STAGES[:3]):
                    compare(effects["restore", name], restored[2*k+1]-restored[2*k])
