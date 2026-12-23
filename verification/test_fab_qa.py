"""Manufacturing QA replay on small synthetic catalogues and analytic profiles."""
from importlib.util import find_spec
import io
import unittest

import numpy as np
from reproduction.geometry import device_region_masks, unit_centroids_mm
from . import fab_qa as qa
from .limit_wall import uniform


def archive(**arrays):
    data = io.BytesIO()
    np.savez(data, **arrays)
    data.seek(0)
    return data


class IndependentGeometry(unittest.TestCase):
    def test_checks_archive_and_selected_tags(self):
        sid, p = uniform()
        other = p.copy()
        k = tuple(np.argwhere(device_region_masks(*unit_centroids_mm(), "circ_rot")[1])[0])
        other[k][0] = .11
        arrays = dict(circ_rot__old__sid=sid, circ_rot__old__params=p,
                      circ_rot__new__sid=sid, circ_rot__new__params=other)
        loaded = qa.load_layouts(archive(**arrays, metadata=1), ["new"])
        self.assertEqual(list(loaded), [("circ_rot", "new")])
        self.assertEqual(qa.geometry_id(*loaded["circ_rot", "new"]), qa.geometry_id(sid, other))
        self.assertNotEqual(qa.geometry_id(sid, other), qa.geometry_id(sid, p))
        with self.assertRaises(ValueError):
            qa.load_layouts(archive(**arrays), ["absent"])
        for field, value in (("sid", sid.astype(float)), ("sid", sid+6),
                             ("params", p.astype(np.float32)), ("params", p[:49]),
                             ("params", p*np.nan), ("params", p*1.01)):
            with self.assertRaises(ValueError):
                qa.load_layouts(archive(**{**arrays, "circ_rot__new__"+field: value}))
        with self.assertRaises(ValueError):
            qa.load_layouts(archive(circ_rot__new__sid=sid))

    def test_strict_and_operational_thresholds(self):
        for h, g, result in ((80., 80., 1), (80.-1.e-9, 120., 1),
                             (120., 80.-1.e-7, 0), (79.96, 90., 0)):
            q = qa._row("nominal", ("circ_rot", "trial"), "demo",
                        dict(h_min_um=h, g_min_um=g, wall_min_um=176., qa_ok=1))
            self.assertEqual((q["qa_ok"], q["strict_ok"]), (1, result))

    @unittest.skipUnless(find_spec("shapely"), "install CAD geometry dependencies")
    def test_flat_and_mixed_full_panel_on_two_rectangles(self):
        class Rectangles:
            @staticmethod
            def shape_local_polygon(kind, p, n_pts):
                return np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])*p[:2]/2

        sid, p = uniform()
        k = tuple(np.argwhere(device_region_masks(*unit_centroids_mm(), "circ_rot")[1])[0])
        p[k][0] = .11
        rows = qa._scan(Rectangles(), {("circ_rot", "trial"): (sid, p)}, qa.GEOMETRY, True)
        self.assertEqual(len(rows), 30)
        self.assertEqual([r["geometry"] for r in rows], list(qa.STATES))
        for r in rows:
            s = r["geometry"]
            self.assertEqual(r["layout_sha256"], qa.geometry_id(sid, p))
            self.assertEqual((r["h_i"], r["h_j"]), k)
            if s in qa.GEOMETRY:
                b, _, shrink = qa.GEOMETRY[s]
                width = 88*(1-shrink)+2*b
                gap = 800-448*(1-shrink)-2*b
                self.assertAlmostEqual(r["h_min_um"], width)
                self.assertAlmostEqual(r["g_min_um"], gap)
                self.assertAlmostEqual(r["wall_min_um"], gap/2)
                self.assertEqual(r["h_fail"], int(width < 79.95))
            else:
                self.assertEqual(r["bias_um"], "")
                self.assertEqual(r["strict_ok"], 1)
            self.assertEqual(r["g_fail"], 0)
        panel = {r["geometry"]: r for r in rows}
        for geom, h, gap in (("plus2_checker", None, 352.), ("minus2_checker", None, 352.),
                             ("minus2_shell", 84., 352.), ("plus2_background", 88., 348.)):
            self.assertAlmostEqual(panel[geom]["g_min_um"], gap)
            if h is not None:
                self.assertAlmostEqual(panel[geom]["h_min_um"], h)
