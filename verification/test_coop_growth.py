"""Independent real-matrix check of the joint-growth diagnostic."""
import math
import unittest
import numpy as np
from .coop_analysis import DATA, records


def unpack(r):
    C = np.array([float(r["C"+k]) for k in ("xx", "xy", "yx", "yy")]).reshape(2, 2)
    s = np.linalg.svd(C, compute_uv=False)
    return np.array([float(r["E"]), np.sqrt(s.prod()), .5*(s[0]-s[1]), math.radians(float(r["angle_deg"]))])


def squared(x, goal):
    e, k, b, t = x
    c, s = math.cos(t), math.sin(t)
    u = np.array([[c, -s], [s, c]])
    a = math.hypot(k, b)
    J = np.linalg.norm(u@np.diag([a+b, a-b])-goal, ord=2)
    return e*e+J*J


class GrowthAttribution(unittest.TestCase):
    def test_allocations(self):
        log = records("growth")
        self.assertEqual(len(log), 72)
        raw = {(r["device"], r["variant"], r["mesh"], r["scenario"]): r for r in records("plus")}
        for r in records("direct"):
            if r["scenario"] == "plus5":
                name = r["tag"] if r["tag"] == "full" else r["arm"]+"_"+r["tag"]
                raw[r["device"], name, r["mesh"], r["scenario"]] = r
        with np.load(DATA/"floor_observations.npz") as obs:
            for r in log:
                d, v, m, s = (r[k] for k in ("device", "variant", "mesh", "scenario"))
                x, y = [unpack(raw[d, tag, m, s]) for tag in ("full", v)]
                goal = obs[d+"__goal"]
                value = [squared([y[j] if i & (1<<j) else x[j] for j in range(4)], goal)
                         for i in range(16)]
                self.assertAlmostEqual(value[-1]-value[0], float(r["dL2"]), delta=1.e-13)
                for j, k in enumerate(("by_E", "by_gain", "by_b", "by_angle")):
                    w = 1 << j
                    phi = sum((value[i+w]-value[i])/(4*math.comb(3, i.bit_count())) for i in range(16) if not i & w)
                    self.assertAlmostEqual(phi, float(r[k]), delta=1.e-13)
                alt = y.copy()
                alt[2] = x[2]
                self.assertAlmostEqual(math.sqrt(squared(alt, goal)/value[0]), float(r["reset_b_ratio"]), delta=1.e-11)
                if r["status"] == "conditional":
                    y[2] -= float(r["reduction"])
                    self.assertGreaterEqual(y[2], 0.)
                    self.assertAlmostEqual(squared(y, goal), value[0], delta=1.e-13)
                elif r["status"] == "insufficient":
                    y[2] = 0.
                    self.assertGreater(squared(y, goal), value[0])
                else:
                    self.assertEqual(r["status"], "pass")
                    self.assertLessEqual(value[-1], value[0]+1.e-13)
