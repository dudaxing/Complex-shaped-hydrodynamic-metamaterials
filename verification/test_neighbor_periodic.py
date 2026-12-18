"""Cross-check the vectorized periodic solver against the frozen V6 assembly."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from .neighbor_periodic import periodic_grid
from .study_lattice_mfdco import archived_workflow


def _layout():
    sid = np.zeros((50, 50), dtype=int)
    p = np.zeros((50, 50, 9))
    p[..., :2] = .56
    return sid, p


class PeriodicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as folder:
            cls.micro, _, _ = archived_workflow(Path(folder))

    def test_all_shapes_against_reference(self):
        sid, p = _layout()
        sid[0, :6] = np.arange(6)
        p[0, :6, :3] = [.69, .32, .41]
        p[0, 3, 3] = 3.5
        p[0, 4, 3] = .34
        p[0, 5, 3:] = [1., .92, 6., 2., 3., 2.]
        cache = {}
        grid = periodic_grid(self.micro, sid, p, 14, cache)
        self.assertEqual(grid.shape, (50, 50, 2, 2))
        self.assertEqual(len(cache), 7)
        assert_allclose(grid[1, 0], np.eye(2), atol=1e-13)
        # The original periodic code requested 96 vertices. Force the 80
        # vertices used by the assembled device, leaving the solver intact.
        polygon = self.micro.shape_local_polygon
        with patch.object(self.micro, "shape_local_polygon",
                          lambda kind, params, n_pts: polygon(kind, params, n_pts=80)):
            for (m, kind, buf), k in cache.items():
                ref = self.micro.solve_periodic_tomas_stokes(
                    kind, np.frombuffer(buf), N=m, use_pardiso=False, k0_ref=1.)
                target = [[ref["Kxx_raw"], ref["Kxy_raw"]], [ref["Kxy_raw"], ref["Kyy_raw"]]]
                assert_allclose(k, target, rtol=1e-11, atol=1e-14, err_msg=f"S{kind}")
        with patch.object(self.micro, "eval_shape_sdf_world", side_effect=AssertionError):
            np.testing.assert_array_equal(grid, periodic_grid(self.micro, sid, p, 14, cache))
        periodic_grid(self.micro, sid, p, 12, cache)
        self.assertEqual(len(cache), 14)

    def test_blocked_direction_is_reported(self):
        sid, p = _layout()
        p[1, 3, :2] = [1., .5]
        with self.assertRaisesRegex(ArithmeticError, r"M=14 cell=\(1, 3\) S0 .*non-percolating"):
            periodic_grid(self.micro, sid, p, 14, {})


if __name__ == "__main__":
    unittest.main()
