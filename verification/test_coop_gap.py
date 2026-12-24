"""Offline checks for the fixed-lid pointwise comparison."""
import unittest
import numpy as np
from .balance_continuous import Branch
from .coop_gap import DATA, run, STARTS, records, SAFETY, bounds


class GapComparison(unittest.TestCase):
    def test_pair(self):
        published = records("gap_pair")
        self.assertEqual(len(published), 384)
        controls = {(r["device"], r["variant"]): r["key"] for r in records("matched")}
        with (np.load(DATA/"floor_continuous.npz") as old, np.load(DATA/"coop_continuous.npz") as new,
              np.load(DATA/"coop_observations.npz") as obs):
            for row, calc in zip(published, run(), strict=True):
                d, v, m, w = (row[k] for k in ("device", "variant", "mesh", "wall"))
                self.assertEqual(row["key"], controls[d, v])
                self.assertEqual(row["ref"], controls[d, "full"])
                j = ("L", "F").index(row["metric"])
                for key in ("device", "mesh", "wall", "variant", "metric", "key", "ref", "passed"):
                    self.assertEqual(row[key], str(calc[key]))
                goal = obs[d+"__goal"]
                x = Branch((old if v in STARTS else new)[f"{d}_{v}_{m}_{w}"], d, goal)
                b = Branch(old[f"{d}_full_{m}_{w}"], d, goal)
                t = min(1., (float(row["gap_um"])/160.)**3)
                diff = x.point(t)[j]-b.point(t)[j]
                self.assertAlmostEqual(diff, float(row["sample_max"]), delta=1.e-11)
                if int(row["passed"]):
                    self.assertLess(float(row["cover_upper"]), -SAFETY)
                    self.assertLessEqual(diff, float(row["cover_upper"])+SAFETY)
                else:
                    self.assertGreater(diff, SAFETY)
                    self.assertFalse(row["cover_upper"])
                if j == 0:
                    c, radius = np.array([.125, .375, .625, .875]), .125
                    z, e = bounds(x, d, goal, c, radius)
                    for k, center in enumerate(c):
                        for step in (0., -radius, radius):
                            value = np.array(x.point(center+step)[:2])
                            np.testing.assert_array_less(abs(value-z[k]), (e[k] if step else 0.)+1.e-11)
