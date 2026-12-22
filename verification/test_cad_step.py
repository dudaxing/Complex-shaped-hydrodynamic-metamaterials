"""STEP writer-compatibility fixtures and an optional real B-rep round trip."""

from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .cad_step import audit_step, normalize_step_schema


_EMPTY_HEADER = b"""ISO-10303-21;
HEADER;
FILE_NAME('','',(''),(''),'Open CASCADE STEP processor 8.0','','');
FILE_SCHEMA((''));
ENDSEC;
DATA;
#1 = APPLICATION_PROTOCOL_DEFINITION('international standard',
  'automotive_design',2000,#2);
#2 = APPLICATION_CONTEXT('core data for automotive mechanical design processes');
#3 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
#4 = MANIFOLD_SOLID_BREP('',#5);
#5 = CLOSED_SHELL('',());
ENDSEC;
END-ISO-10303-21;
"""


class TestStepHeaders(unittest.TestCase):
    def test_restore_identified_ap214_and_preserve_data(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.step"
            path.write_bytes(_EMPTY_HEADER)
            self.assertEqual(normalize_step_schema(path), "recovered-occt8-ap214")
            restored = path.read_bytes()
            self.assertIn(b"FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));", restored)
            self.assertEqual(restored.partition(b"DATA;")[2], _EMPTY_HEADER.partition(b"DATA;")[2])
            self.assertEqual(normalize_step_schema(path), "native-ap214")
            self.assertEqual(path.read_bytes(), restored)

    def test_refuse_relabelling(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.step"
            for original, replacement in [
                (b"processor 8.", b"processor 7."), (b"automotive_design", b"other_protocol"),
                (b"FILE_SCHEMA((''))", b"FILE_SCHEMA(('CONFIG_CONTROL_DESIGN'))"),
                (b".MILLI.", b"$"), (b"END-ISO-10303-21;", b""),
                (b"MANIFOLD_SOLID_BREP", b"UNKNOWN_ENTITY"),
            ]:
                with self.subTest(replacement=replacement):
                    raw = _EMPTY_HEADER.replace(original, replacement)
                    path.write_bytes(raw)
                    with self.assertRaises(ValueError):
                        normalize_step_schema(path)
                    self.assertEqual(path.read_bytes(), raw)


@unittest.skipUnless(find_spec("gmsh") and find_spec("shapely"), "install optional CAD dependencies")
class TestStepReadback(unittest.TestCase):
    def test_roundtrip_and_wrong_geometry(self):
        import gmsh
        from shapely.geometry import Polygon

        class Rectangles:
            @staticmethod
            def shape_local_polygon(sid, p, n_pts):
                return np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]]) * p[:2] / 2

        des = dict(unit_shape_id=np.zeros((2, 2), int), shell_mask=np.ones((2, 2), bool),
                   unit_params=np.tile([.5, .25, 0.], (2, 2, 1)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "small.step"
            gmsh.initialize()
            try:
                gmsh.option.setNumber("General.Terminal", 0)
                gmsh.model.add("fixture")
                occ = gmsh.model.occ
                occ.addBox(-1.5, -1.5, -2., 3., 3., 2.)
                for i, j in np.ndindex((2, 2)):
                    occ.addBox(i - .75, j - .625, 0., .5, .25, 1.6)
                occ.synchronize()
                gmsh.write(str(path))
            finally:
                gmsh.finalize()
            normalize_step_schema(path)
            base = Polygon([(-1.5, -1.5), (1.5, -1.5), (1.5, 1.5), (-1.5, 1.5)])
            kwargs = dict(des=des, micro=Rectangles(), scale_mm=2.)
            qa = audit_step(path, 1.6, base, 2., **kwargs)
            self.assertTrue(qa["ok"], qa)
            self.assertEqual(qa["checked_cells"], 4)
            self.assertAlmostEqual(qa["g_min_um"], 500.)
            self.assertAlmostEqual(qa["h_eff_min_um"], 250.)
            self.assertFalse(audit_step(path, 1.61, base, 2., **kwargs)["ok"])
            self.assertFalse(audit_step(path, 1.6, **kwargs)["ok"])
            des["unit_params"][0, 0, 2] = np.pi / 2
            self.assertFalse(audit_step(path, 1.6, base, 2., **kwargs)["ok"])
            self.assertFalse(audit_step(path.with_suffix(".missing"), 1.6, **kwargs)["ok"])
            self.assertTrue(audit_step(None, 1.6, **kwargs)["skipped"])
