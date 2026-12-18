"""Checks of open MAC wall links and the independent port tile masks."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from reproduction.em_solver import rect_sdf
from . import limit_stencil as st


class Rectangles:
    """Analytic SDF evaluated in the same local frame as the production tiles."""
    shape_local_polygon = None

    @staticmethod
    def eval_shape_sdf_world(x, y, cx, cy, kind, p, poly):
        if kind != 0:
            raise ValueError("expected rectangle")
        return rect_sdf(x, y, cx, cy, *p[:3])


class StencilTests(unittest.TestCase):
    def setUp(self):
        self.wall = st.lw.Wall(Rectangles())

    def test_shared_edges_and_ties(self):
        sid, p = st.lw.uniform(n=3)
        z = st.lw.assemble(self.wall, sid, p, 25)
        assert_array_equal((z[0] <= 0).reshape(3, 25, 3, 25).sum(axis=(1, 3)), 225)
        a = st.active(*(v > 0 for v in z))
        b, y, edits = st.stitch(self.wall, sid, p, 25)
        self.assertFalse(edits)
        delta = st.compare(a, st.cut_links(z, a), b, y)
        self.assertTrue(delta["fixed_space"])
        self.assertLess(delta["inverse_max"], 1.e-12)

    def test_tile_weights_match_actual_matrix(self):
        _, q = st.lw.uniform(n=1)
        d, _ = st.op.distances(self.wall, 0, q[0, 0], 20)
        sys = st.op.mac(d, .05, False)
        masks = (sys.pressure >= 0, *(v >= 0 for v in sys.faces))
        x = st.cut_links(d, masks, scale=1., local=True)
        nv = sum(int((f >= 0).sum()) for f in sys.faces)
        penalty = np.zeros(nv)
        for (comp, _, _, i, j), alpha in x.items():
            penalty[sys.faces[comp][i, j]] += 1./alpha
        # A constant velocity annuls every fluid-fluid spring. Only the
        # wall contributions remain in the velocity block.
        assert_allclose(sys.A[:nv, :nv]@np.ones(nv), penalty, atol=1.e-13)

    def test_unclipped_counterexample(self):
        _, sid, p = next(z for z in st.layouts() if z[0] == "narrow")
        d = st.lw.assemble(self.wall, sid, p, 20)
        a = st.active(*(v > 0 for v in d))
        x = st.cut_links(d, a)
        b, y, edits = st.stitch(self.wall, sid, p, 20)
        key = (0, 0, 1, 40, 30)
        self.assertFalse(edits)
        self.assertTrue(st.compare(a, x, b, y)["fixed_space"])
        assert_allclose(x[key], .026/(.026+.013), atol=1.e-14)
        assert_allclose(y[key], .037/.05, atol=1.e-14)

    def test_frozen_cases(self):
        r = json.loads(st.OUTPUT.read_text(encoding="utf-8"))
        self.assertEqual(r["revision"], st.REV)
        self.assertEqual(r["tol"], st.lw.TOL)
        for tag, sid, _ in st.layouts():
            if tag == "mixed":
                assert_array_equal(np.unique(sid), np.arange(6))
            rows = r["cases"][tag]
            self.assertEqual([z["m"] for z in rows], list(st.MESHES))
            for z in rows:
                check = z["full_vs_extension"]
                self.assertTrue(check["fixed_space"])
                self.assertEqual(z["raw_sign_diff"], [0, 0, 0])
                self.assertEqual(check["common"], z["cuts"])
                self.assertLess(check["alpha_max"], st.CHECK)
        cloak = r["cases"]["cloak"][0]
        self.assertFalse(cloak["extension_vs_port"]["fixed_space"])
        self.assertTrue(any(row["pressure"] > 0 for row in cloak["port_edits"]))


if __name__ == "__main__":
    unittest.main()
