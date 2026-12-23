"""Small independent readers' tests, without a V6 database or Gmsh runtime."""

import importlib.util
import io
import unittest

import numpy as np


class _Rectangle:
    @staticmethod
    def shape_local_polygon(sid, p, n_pts):
        assert sid == 0
        return np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]]) * p[:2] / 2


@unittest.skipUnless(all(importlib.util.find_spec(module) for module in ("ezdxf", "shapely", "trimesh")),
                     "Optional CAD readers unavailable")
class TestCadReadback(unittest.TestCase):
    def setUp(self):
        from . import cad_readback
        self.reader = cad_readback
        self.des = dict(
            unit_shape_id=np.zeros((2, 2), int),
            unit_params=np.tile([.4, .2, 0.], (2, 2, 1)),
            shell_mask=np.array([[1, 0], [0, 1]], bool),
        )
        self.base = np.array([[-2, -2], [2, -2], [2, 2], [-2, 2]])

    def _dxf(self):
        import ezdxf
        doc = ezdxf.new("R2010", units=4)
        msp = doc.modelspace()
        for box in (self.base, self.base / 2):
            msp.add_lwpolyline(box, close=True, dxfattribs={"layer": "00_ACTIVE_ARRAY_BOX"})
        for i, j in reversed(list(np.ndindex(2, 2))):
            xy = _Rectangle.shape_local_polygon(0, self.des["unit_params"][i, j], 4)
            layer = "02_PILLARS_SHELL" if i == j else "03_PILLARS_BG_AND_CORE"
            msp.add_lwpolyline(xy + [i - .5, j - .5], close=True, dxfattribs={"layer": layer})
        raw = io.StringIO()
        doc.write(raw)
        raw.seek(0)
        return ezdxf.read(raw)

    def test_dxf_reject_legacy_scale_on_custom_array(self):
        doc = self._dxf()
        self.assertEqual(self.reader.array_layer(40.), "00_ACTIVE_ARRAY_40MM_BOX")
        for e in doc.modelspace():
            if e.dxf.layer == "00_ACTIVE_ARRAY_BOX":
                e.dxf.layer = self.reader.array_layer(40.)
        self.assertFalse(self.reader.audit_dxf(doc, self.des, _Rectangle, 2., self.base)["ok"])

    def test_dxf_order_gap_and_shift(self):
        doc = self._dxf()
        check = lambda: self.reader.audit_dxf(doc, self.des, _Rectangle, 2., self.base)
        result = check()
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["checked_cells"], 4)
        self.assertAlmostEqual(result["h_eff_min_um"], 200.)
        self.assertAlmostEqual(result["g_min_um"], 600.)
        doc.modelspace()[-1].translate(.001, 0., 0.)
        result = check()
        self.assertFalse(result["ok"])
        self.assertEqual(result["max_profile_error_cell"], [0, 0])
        self.assertAlmostEqual(result["max_profile_error_um"], 1.)
        self.assertAlmostEqual(result["g_min_um"], 599.)

    def test_dxf_wrong_layer_or_duplicate_fails_with_same_entity_count(self):
        doc = self._dxf()
        doc.modelspace()[-1].dxf.layer = "03_PILLARS_BG_AND_CORE"
        result = self.reader.audit_dxf(doc, self.des, _Rectangle, 2., self.base)
        self.assertFalse(result["ok"])
        doc.modelspace()[-1].translate(1., 0., 0.)
        result = self.reader.audit_dxf(doc, self.des, _Rectangle, 2., self.base)
        self.assertFalse(result["ok"])
        self.assertIn("Duplicate", result["error"])

    def test_dxf_capsule_bulges(self):
        import ezdxf
        capsule = ezdxf.new().modelspace().add_lwpolyline(
            [(-.2, -.1, 0), (.2, -.1, 1), (.2, .1, 0), (-.2, .1, 1)], format="xyb", close=True
        )
        pts = self.reader._dxf_xy(capsule)
        np.testing.assert_allclose(np.ptp(pts, axis=0), [.6, .2], atol=2e-5)

    def test_stl_extrusions_reload_and_wrong_z(self):
        import trimesh
        # The exporter separately checks the manifold condition. This fixture
        # isolates the wall reader with disjoint, independently built boxes.
        parts = [trimesh.creation.box([4., 4., .5]).apply_translation([0., 0., -.25])]
        for i, j in np.ndindex(2, 2):
            parts.append(trimesh.creation.box([.4, .2, .6]).apply_translation([i - .5, j - .5, .3]))
        data = trimesh.util.concatenate(parts).export(file_type="stl")
        mesh = trimesh.load(io.BytesIO(data), file_type="stl", force="mesh")
        result = self.reader.audit_stl(mesh, self.des, _Rectangle, 2., self.base, .6, .5)
        self.assertTrue(result["ok"], result)
        self.assertLess(result["max_profile_error_um"], .001)
        self.assertFalse(self.reader.audit_stl(mesh, self.des, _Rectangle, 2., self.base, .5, .5)["ok"])
        mesh.vertices[mesh.vertices[:, 2] > 0, 0] += .001
        self.assertFalse(self.reader.audit_stl(mesh, self.des, _Rectangle, 2., self.base, .6, .5)["ok"])

    def test_gielis_counts_disjoint_solid_intervals(self):
        u = np.array([[0., 0.], [1., 0.], [1., 1.], [.9, 1.], [.9, .2],
                      [.1, .2], [.1, 1.], [0., 1.]])
        self.assertAlmostEqual(self.reader.profile_thickness_um(5, u), 100.)

    def test_dense_wire_distance_includes_closing_edge(self):
        import shapely as shp
        def oval(n):
            t = np.arange(n) * (2 * np.pi / n)
            return np.column_stack((.3 * np.cos(t), .2 * np.sin(t)))

        a, b = oval(1101), oval(1500) + [.0002, 0.]
        ref = shp.hausdorff_distance(shp.LinearRing(a), shp.LinearRing(b))
        self.assertAlmostEqual(self.reader._profile_error_um(a, b), 1000 * ref, places=9)
