"""Geometry-only checks, a small reduced solve and stored background diagnostics."""
import json
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from reproduction.em_solver import rect_sdf
from . import port_operator as op
from .grid_alignment import (DATA, MESHES, _World, _background_error, _fill,
                             background_counts, solve_aligned)


class _Square:
    BG_PILLAR_W = .56

    @staticmethod
    def eval_shape_sdf_world(x, y, cx, cy, kind, params, poly=None):
        if kind != 0:
            raise ValueError("the test geometry contains only rectangles")
        return rect_sdf(x, y, cx, cy, *params[:3])


def _masks(grids):
    p, u, v = (phi > 0. for phi in grids)
    u[0] &= p[0]
    u[-1] &= p[-1]
    u[1:-1] &= p[:-1] & p[1:]
    v[:, 0] &= p[:, 0]
    v[:, -1] &= p[:, -1]
    v[:, 1:-1] &= p[:, :-1] & p[:, 1:]
    return p, u, v


def _cut_change(a, b, active):
    """Compare 1/alpha before edge/control-volume weights for unchanged masks."""
    from reproduction.em_solver import _cutcell_alpha
    worst = 0.
    for k in (1, 2):
        for axis in (0, 1):
            for step in (-1, 1):
                src = np.moveaxis(active[k], axis, 0)[::step]
                links = src[:-1] & ~src[1:]
                if links.any():
                    def coefficients(phi):
                        f = np.moveaxis(phi, axis, 0)[::step]
                        return 1./_cutcell_alpha(f[:-1][links], f[1:][links], .05)
                    change = np.max(abs(coefficients(a[k])-coefficients(b[k])))
                    worst = max(worst, float(change))
    return worst


def rectangle_activity():
    """Replay affected S0 rows only, independently of the V6 code or work folders."""
    data = json.loads((DATA/"grid_alignment_results.json").read_text(encoding="utf8"))
    result = {}
    for m in MESHES:
        result[str(m)] = {}
        for name, entry in data["meshes"][str(m)]["shell_S0"].items():
            with np.load(DATA/f"{name}_layouts.npz", allow_pickle=False) as f:
                ar = dict(f)
            subset = entry["affected_rows"]
            changed_signs, changed_dofs = np.zeros(3, int), np.zeros(3, int)
            changed_cells = changed_active = from_velocity = 0
            penalty = 0.
            cases = set()
            for key in [k[:-6] for k in ar if k.endswith("_shell")]:
                xy = np.argwhere(ar[key+"_shell"])
                for i, j in np.argwhere(np.isin(ar[key], subset)):
                    loc = np.searchsorted(ar["ids"], ar[key][i, j])
                    if ar["shape_id"][loc] != 0:
                        raise ValueError("expected rectangle")
                    p = ar["params"][loc]
                    world = _World(_Square, 50, m, 4., *xy[j])
                    old, old_flags = op.distances(_Square, 0, p, m)
                    new, new_flags = op.distances(world, 0, p, m)
                    if any(old_flags) or any(new_flags):
                        raise ValueError("clipped or sealed cell in this special audit")
                    sign = [(x > 0.) != (y > 0.) for x, y in zip(old, new)]
                    if not any(s.any() for s in sign):
                        continue
                    changed_cells += 1
                    changed_signs += [s.sum() for s in sign]
                    u, v = _masks(old), _masks(new)
                    delta = [x != y for x, y in zip(u, v)]
                    from_velocity += sum(int((s & d).sum()) for s, d in zip(sign[1:], delta[1:]))
                    changed_dofs += [d.sum() for d in delta]
                    if any(d.any() for d in delta):
                        changed_active += 1
                        cases.add((key, int(i)))
                    else:
                        penalty = max(penalty, _cut_change(old, new, u))
            assert_array_equal(entry["changed_signs"], changed_signs)
            assert_array_equal(entry["changed_cells"], changed_cells)
            result[str(m)][name] = dict(changed_cells=changed_active, changed_layouts=len(cases),
                                          changed_dofs=changed_dofs.tolist(),
                                          sign_and_activity_velocity=from_velocity,
                                          max_inverse_alpha_delta_same_dofs=penalty)
    return result


class GridAlignment(unittest.TestCase):
    def test_rectangle_activity(self):
        replay = rectangle_activity()
        expected = json.loads((DATA/"grid_alignment_activity.json").read_text(encoding="utf8"))
        for m in MESHES:
            for key, vals in replay[str(m)].items():
                reference = expected[str(m)][key]
                for name, value in vals.items():
                    assert_allclose(value, reference[name], rtol=0., atol=1.e-11)
                if m == 20:
                    self.assertEqual(vals["changed_dofs"], [0, 0, 0])
                    self.assertLess(vals["max_inverse_alpha_delta_same_dofs"], 1.e-10)
                else:
                    self.assertGreater(vals["changed_dofs"][0], 0)

    def test_actual_world_samples(self):
        """Independent global coordinate construction, including ties on both axes."""
        p = np.zeros(9)
        p[:2] = .56
        for m in MESHES:
            c = (np.arange(50*m)+.5)*(4./(50*m))
            f = np.arange(50*m+1)*(4./(50*m))
            for i, j in ((0, 0), (6, 7), (27, 19), (49, 38)):
                expected = []
                for x, y, nx, ny in ((c, c, m, m), (f, c, m+1, m), (c, f, m, m+1)):
                    u, v = np.meshgrid(x[i*m:i*m+nx], y[j*m:j*m+ny], indexing="ij")
                    expected.append(rect_sdf(u, v, (i+.5)*.08, (j+.5)*.08,
                                             .56*.08, .56*.08, 0.).ravel()/.08)
                sample = _World(_Square, 50, m, 4., i, j).sample(0, p)
                assert_array_equal(sample, np.concatenate(expected))

    def test_background_counts(self):
        for m, ndof in ((20, 1862000), (25, 3093593), (30, 4753000)):
            stats = background_counts(m)
            self.assertEqual(stats["world"]["ndof"], ndof)
            if m == 25:
                assert_array_equal(np.bincount(stats["counts"])[13:], [3, 31, 16])
                self.assertEqual(stats["local"]["solid_p"]-stats["world"]["solid_p"], 54131)
            else:
                self.assertEqual(stats["local"], stats["world"])

    def test_sign_pattern_cache(self):
        p = np.zeros(9)
        p[:2] = .56
        bucket = {}
        indices = list(range(2500))
        blocks, misses = _fill(_Square, 50, 25, 6, 4., 0, p, indices, bucket)
        self.assertEqual(misses, 16)
        again, misses = _fill(_Square, 50, 25, 6, 4., 0, p, indices[::-1], bucket)
        self.assertEqual(misses, 0)
        self.assertTrue(all(a is b for a, b in zip(blocks, reversed(again))))

    def test_reduced_cache_namespaces(self):
        sid = np.zeros((2, 2), int)
        params = np.zeros((2, 2, 9))
        params[..., :2] = .56
        cap = SimpleNamespace(DOMAIN_SIZE_MM=4.)
        cache = {}
        original, _ = op.solve(_Square, sid, params, 8, 3, cache)
        for m, r in ((8, 3), (8, 4), (10, 3)):
            first, info = solve_aligned(_Square, cap, sid, params, m, r, cache)
            self.assertEqual(info["cache_misses"], 1)
            again, info = solve_aligned(_Square, cap, sid, params, m, r, cache)
            self.assertEqual(info["cache_misses"], 0)
            assert_allclose(first, again, rtol=1.e-11, atol=1.e-13)
            if (m, r) == (8, 3):
                assert_allclose(first, original, rtol=1.e-11, atol=1.e-13)

    def test_background_and_six_shape_patch(self):
        result = json.loads((DATA/"grid_alignment_results.json").read_text(encoding="utf8"))
        with np.load(DATA/"grid_alignment_background.npz", allow_pickle=False) as ar:
            for m in MESHES:
                row = result["meshes"][str(m)]
                bg = row["background"]
                mac = ar[f"mac{m}"]
                self.assertEqual(int(ar[f"ndof{m}"]), background_counts(m)["world"]["ndof"])
                self.assertLess(float(ar[f"res{m}"]), 1.e-8)
                for method in ("local", "world", "mac"):
                    actual = _background_error(ar[method+str(m)], mac)
                    for key, value in actual.items():
                        self.assertAlmostEqual(value, bg[method][key], places=12)
                self.assertLess(bg["world"]["relative"], 5.e-4)
                if m == 25:
                    self.assertGreater(bg["local"]["relative"], .02)
                    self.assertEqual(bg["world"]["solver"]["unique_blocks"], 16)
                else:
                    assert_allclose(ar[f"world{m}"], ar[f"local{m}"], rtol=1.e-9, atol=1.e-11)
                self.assertEqual(row["patch"]["sign_mismatch"], [0, 0, 0])
                self.assertLess(row["patch"][str(m)]["relative"], 1.e-8)


if __name__ == "__main__":
    unittest.main()
