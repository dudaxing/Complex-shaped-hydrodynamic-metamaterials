"""Fast checks of the frozen A/B geometry, observation and controls."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from . import grid_geometry as gg


class GridGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = json.loads(gg.OUTPUT.read_text(encoding="utf-8"))
        with np.load(gg.SNAPSHOT, allow_pickle=False) as data:
            cls.data = dict(data)

    def test_snapshot(self):
        gg.verify(self.data)
        self.assertEqual(self.result["revision"], gg.REV)
        for key, row in self.result["shell"].items():
            self.assertEqual(row["key"], gg.geometry_id(self.data[key+"_sid"], self.data[key+"_p"]))
            for m in gg.MESHES:
                self.assertEqual(row[f"M{m}"]["ndof"], self.data[f"{key}{m}_ndof"])

    def test_strict_square_sampling(self):
        for m in gg.MESHES:
            bg = self.result["background"][f"M{m}"]
            _, _, d, signs = gg.square_grid(m)
            counts = (d <= 0).reshape(50, m).sum(axis=1)
            assert_array_equal(counts, bg["widths"])
            self.assertEqual(int((abs(d) < 1.e-14).sum()), 100 if m == 25 else 0)
            maps, size = gg.census(signs, m, self.data[f"bg{m}_ndof"], connected=False)
            assert_allclose(maps["solid_p"], np.outer(counts, counts)/m**2)
            self.assertEqual(size["ndof"], bg["ndof"])
            for key in maps:
                assert_allclose(maps[key].mean(), bg[key])
            p = bg["periodic"]
            self.assertEqual(p["narrow"]["ndof"] == p["wide"]["ndof"], m != 25)
            assert_allclose(p["narrow"]["speed"]/p["wide"]["speed"]-1., bg["sensitivity"])

    def test_pressure_and_open_connectivity(self):
        p = np.ones((7, 7), bool)
        p[2:5, 2:5] = False
        p[3, 3] = True
        face = np.ones((8, 7), bool)
        connected, a, b = gg.active(p, face, face.T)
        self.assertTrue(p[3, 3])
        self.assertFalse(connected[3, 3])
        self.assertEqual(int(connected.sum()), 40)
        self.assertFalse(a[2, 2])
        assert_array_equal(a, b.T)

    def test_controlled_reference(self):
        c = gg.masks()[0]
        for tag in gg.CASES:
            for m in gg.MESHES:
                a, b = (self.data[f"{tag}{letter}{m}"] for letter in "AB")
                z = self.data[f"bg{m}"]
                row = self.result["cases"][tag][f"M{m}"]
                for ref in gg.MESHES:
                    alt = self.data[f"bg{ref}"]
                    swaps = row["swap"][f"M{ref}"]
                    for key in ("core_target", "trace_only"):
                        assert_allclose(swaps[key]["E"], row["delta"]["E"], atol=1.e-14)
                    assert_allclose(swaps["exterior_offset"]["J"], row["delta"]["J"], atol=1.e-14)
                    full = gg.paired(gg.metrics(a, alt), gg.metrics(b, alt))
                    assert_allclose(list(swaps["full"].values()), list(full.values()), atol=1.e-13)
                t = row["target_root"]
                if t is not None:
                    target = (1.-t)*self.data["bg20"][c].mean(0)+t*self.data["bg30"][c].mean(0)
                    assert_allclose(gg.metrics(a, z, target=target)["L"],
                                    gg.metrics(b, z, target=target)["L"], atol=1.e-12)
                assert_allclose(row["perimeter"]["2"]["L"], row["delta"]["L"], atol=1.e-13)

    def test_common_scaling(self):
        u, z = self.data["FA20"], self.data["bg20"]
        x = gg.metrics(u, z)
        y = gg.metrics(u, z, scale=1.1*z)
        for k in "EJL":
            assert_allclose(y[k], x[k]/1.1, atol=1.e-14)


if __name__ == "__main__":
    unittest.main()
