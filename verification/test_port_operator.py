"""Checks for the pressure-constrained Stokes port operator."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from ._v6_fixture import micro_fixture
from .port_operator import _basis, _indices, solve
from .port_patch_study import _embed, controls, direct, OUTPUT


class PortOperatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.micro = micro_fixture()

    def test_nested_face_spaces(self):
        m = 10
        normal, tangential, _ = _basis(m, m)
        assert_allclose(normal[:, :4*m].T@normal[:, :4*m], np.eye(4*m), atol=1.e-14)
        traces = np.vstack((normal, tangential))[:, :-1]
        self.assertEqual(np.linalg.matrix_rank(traces), 8*m+4)
        for r in (1, 4, m):
            A, B, _ = _basis(m, r)
            assert_allclose(np.vstack((A, B)), np.vstack((normal, tangential))[:, _embed(m, r)])
            ix, _, _, total = _indices(3, r)
            self.assertEqual(total, 2*3*4*(2*r-1)+2*4**2+3**2)
            ids = ix.reshape(3, 3, -1)
            assert_allclose(ids[:-1, :, r:2*r], ids[1:, :, :r])
            assert_allclose(ids[:, :-1, 3*r:4*r], ids[:, 1:, 2*r:3*r])
            self.assertEqual(len(np.unique(ix)), total)

    def test_all_families_and_cache(self):
        sid, p, _ = controls()["six"]
        m = 12
        ref, _ = direct(self.micro, sid, p, m)
        cache = {}
        v, stats = solve(self.micro, sid, p, m, m, cache)
        assert_allclose(v, ref, atol=1.e-12)
        self.assertLess(stats["flux_res"], 1.e-10)
        self.assertEqual(stats["cache_misses"], 9)
        with patch.object(self.micro, "eval_shape_sdf_world", side_effect=AssertionError):
            again, fresh = solve(self.micro, sid, p, m, m, cache)
        self.assertEqual(fresh["cache_hits"], 9)
        assert_allclose(again, v, atol=1.e-14)
        smaller, _ = solve(self.micro, sid, p, m, 4, cache)
        self.assertEqual(len(cache), 18)
        self.assertGreater(np.linalg.eigvalsh((v-smaller).mean(axis=(0, 1)))[0], -1.e-13)

    def test_quarter_turn(self):
        sid, p, _ = controls()["six"]
        q, _ = solve(self.micro, sid, p, 16, 4, {})
        turned = np.rot90(p, axes=(0, 1)).copy()
        turned[..., 2] += np.pi/2
        y, _ = solve(self.micro, np.rot90(sid), turned, 16, 4, {})
        R = np.array([[0., -1.], [1., 0.]])
        assert_allclose(y, R@np.rot90(q, axes=(0, 1))@R.T, atol=1.e-12)

    def test_invalid_cases(self):
        sid, p, _ = controls()["uniform"]
        for r in (0, 21, 1.5):
            with self.assertRaises(ValueError):
                solve(self.micro, sid, p, 20, r, {})
        p[0, 0, :3] = (1.1, .5, 0.)
        with self.assertRaisesRegex(ArithmeticError, "intersects tile edge"):
            solve(self.micro, sid, p, 20, 4, {})

    def test_patch_archive(self):
        data = json.loads(OUTPUT.read_text(encoding="utf-8"))
        survey = data["survey"]
        self.assertEqual(len(survey["layouts"]), 42)
        self.assertEqual(survey["clipped_rows"], 4)
        self.assertEqual(sum(case["altered_cells"] for case in survey["layouts"]), 36)
        self.assertEqual(np.sum([s["changed_points"] for s in survey["layouts"]], axis=0).tolist(),
                         [72, 0, 108])
        for sample in data["patches"]:
            self.assertEqual([r["r"] for r in sample["rows"]], data["orders"])
            self.assertLess(sample["rows"][-1]["field_rel"], 1.e-9)
            self.assertLess(sample["sampling_rel"], .008 if sample["name"] == "clipped" else 1.e-10)
            for r in sample["rows"]:
                for key in ("projection_rel", "moment_rel", "energy_identity_rel"):
                    self.assertLess(r[key], 1.e-9)
                self.assertGreater(r["min_increment"], -1.e-10)
                self.assertGreater(r["min_direction_loss"], -1.e-10)
        modes = json.loads(OUTPUT.with_name("port_patch_modes.json").read_text(encoding="utf-8"))
        for sample in modes["patches"]:
            rows = sample["rows"]
            for key in ("shift_one", "shift_two"):
                self.assertEqual(rows[key]["ndof"], rows["r4"]["ndof"])
            for key in ("normal", "tangent", "outer_tangent", "outer_all", "r5", "r6"):
                self.assertLessEqual(rows[key]["trace_loss"], rows["r4"]["trace_loss"]+1.e-10)
            self.assertLess(rows["full"]["field_rel"], 1.e-9)


if __name__ == "__main__":
    unittest.main()
