"""Analytic and locked-layout checks for the process-perturbed CAD wall."""
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from .limit_wall import tile
from .paper_design import inspect_arm
from .port_operator import distances
from .study_lattice_mfdco import archived_workflow, V6FILES, REV


@unittest.skipUnless(find_spec("shapely"), "install the CAD geometry dependencies")
class ProcessGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import verification
        from .tol_geometry import ProcessWall
        cls.wall = ProcessWall
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        # A previous CAD test can have populated these four module names
        # from its own temporary extraction. Isolate this extraction and
        # restore both the import cache and package attributes afterwards.
        original = list(verification.__path__)
        modules = {n: sys.modules.pop("verification."+n, None) for n in V6FILES}
        attrs = {n: vars(verification).pop(n, None) for n in V6FILES}

        def restore():
            archived_workflow.cache_clear()
            verification.__path__[:] = original
            for name in V6FILES:
                sys.modules.pop("verification."+name, None)
                vars(verification).pop(name, None)
                if modules[name] is not None:
                    sys.modules["verification."+name] = modules[name]
                if attrs[name] is not None:
                    setattr(verification, name, attrs[name])

        cls.addClassCleanup(restore)
        verification.__path__.insert(0, str(Path(tmp.name)/REV))
        cls.micro = archived_workflow(Path(tmp.name))[0]

    def test_exact_rectangle_rotation_translation_and_ties(self):
        wall = self.wall(self.micro)
        p = [.56, .20, .59]
        c, s = np.cos(p[2]), np.sin(p[2])
        u = np.array([[0., .28, .28+5e-13], [.31, -.28-2e-12, -.32]])
        v = np.array([[0., .05, .01], [.14, .02, -.07]])
        d = wall.eval_shape_sdf_world(4+c*u-s*v, -1+s*u+c*v, 4, -1, 0, p)
        np.testing.assert_allclose(d, [[-.1, 0., 0.], [.05, 2e-12, .04]], atol=2e-15, rtol=0.)
        self.assertEqual(d[0, 1], 0.)
        self.assertEqual(d[0, 2], 0.)
        self.assertGreater(d[1, 1], 0.)

    def test_offset_scale_then_open(self):
        p = [.5, .3, 0.]
        for b in (-5., -2., 0., 2., 5.):
            for r in (10., 20.):
                for shrink in (-.005, .005):
                    wall = self.wall(self.micro, b, r, shrink)
                    g = wall.polygon(0, p)
                    w, h = (1-shrink)*np.array(p[:2])+2*b/800
                    np.testing.assert_allclose(np.ptp(wall.shape_local_polygon(0, p), axis=0),
                                               [w, h], atol=1e-12, rtol=0)
                    # r is larger than any positive bias. The result is a
                    # rounded rectangle with the new spans and radius r.
                    area = w*h-(4-np.pi)*(r/800)**2
                    self.assertAlmostEqual(g.area, area, delta=4e-7)
                    d = wall.eval_shape_sdf_world(w/2, h/2, 0., 0., 0, p)
                    self.assertAlmostEqual(float(d), (np.sqrt(2)-1)*r/800, delta=1e-12)
                    same = self.wall(self.micro, 2*b, 2*r, shrink, pitch_um=1600.)
                    self.assertTrue(g.equals_exact(same.polygon(0, p), 1e-14))

    def test_circle_chord_error_and_nonpositive_core(self):
        wall = self.wall(self.micro, samples=720)
        t = np.linspace(0., 2*np.pi, 900)
        radius = np.linspace(0., .7, len(t))
        d = wall.eval_shape_sdf_world(radius*np.cos(t), radius*np.sin(t), 0., 0., 1, [.5, .5, .1])
        # Distance difference cannot exceed the inscribed polygon sagitta.
        np.testing.assert_allclose(d, radius-.25, atol=.25*(1-np.cos(np.pi/720))+1e-14, rtol=0)
        for kwargs in (dict(radius_um=-1), dict(shrink=1.), dict(pitch_um=0.), dict(bias_um=np.nan)):
            with self.assertRaises(ValueError):
                self.wall(self.micro, **kwargs)
        for kwargs in (dict(radius_um=40.), dict(bias_um=-41.)):
            with self.assertRaises(ValueError):
                self.wall(self.micro, **kwargs).polygon(0, [.4, .1, 0.])

    def test_six_source_families_and_exact_segments(self):
        import shapely as shp
        src = self.wall(self.micro, samples=2880)
        process = self.wall(self.micro, -5, 20, .005)
        params = [[.5, .2, .21], [.5, .3, .35], [.55, .2, .17], [.5, .3, .61, 4.],
                  [.55, .28, .56, .4], [.69, .59, .27, 1., .89, 6., 3.1, 8.5, 4.8]]
        x, y = np.random.default_rng(87).uniform(-.45, .45, size=(2, 120))
        for kind, p in enumerate(params):
            with self.subTest(kind=kind):
                xy = src.shape_local_polygon(kind, p, n_pts=80)
                np.testing.assert_array_equal(xy, self.micro.shape_local_polygon(kind, p, n_pts=2880))
                for wall in (src, process):
                    g = wall.polygon(kind, p)
                    c, s = np.cos(p[2]), np.sin(p[2])
                    pts = shp.points(c*x+s*y, -s*x+c*y)
                    ref = shp.distance(pts, g.boundary)*np.where(shp.contains(g, pts), -1, 1)
                    np.testing.assert_allclose(wall.eval_shape_sdf_world(x, y, 0., 0., kind, p),
                                               ref, atol=2e-14, rtol=0)

    def test_actual_gielis_cells_use_the_same_mac_and_port_wall(self):
        layout = inspect_arm("comp_rot_free", policy="common")[0]
        for cell in ((19, 31), (12, 37)):
            kind, p = layout["unit_shape_id"][cell], layout["unit_params"][cell]
            self.assertEqual(kind, 5)
            for b, r, s in ((0., 0., 0.), (5., 20., -.005), (-5., 10., .005)):
                wall = self.wall(self.micro, b, r, s)
                for m in (20, 30):
                    port, edits = distances(wall, kind, p, m)
                    self.assertEqual(edits, (0, 0, 0))
                    for full, compact in zip(tile(wall, m, kind, p), port):
                        np.testing.assert_allclose(full[1:-1, 1:-1], compact, rtol=0, atol=1e-14)
                        self.assertTrue(np.min(compact) < 0 < np.max(compact))
