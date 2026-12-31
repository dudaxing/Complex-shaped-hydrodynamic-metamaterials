"""Minimal independent checks for the additional through mode and div moment."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.sparse.linalg import splu

from . import gap_rich as rich
from .test_gap_fitted import _has_archive
from .test_gap_mode import _forms
from .test_gap_tipfit import _moments


class TestInterfaceMode(unittest.TestCase):
    def test_vertical_shapes_and_constraints(self):
        r = rich.modes(2., .2, rich.LEVEL)
        self.assertEqual(r["beta"].shape, (4, 3))
        f, _, j = rich._vertical([0., 1.8, 2.])
        np.testing.assert_allclose(f[:, [0, 2]], 0., atol=2.e-14)
        np.testing.assert_allclose(f[2:, 1], [1., 0.], atol=2.e-14)
        Q = r["rotation"]@r["beta"]
        np.testing.assert_allclose(Q.T@j[:, [0, 2]], 0., atol=2.e-13)
        np.testing.assert_allclose(Q.T@j[:, 1], r["tip"])
        self.assertGreater(np.linalg.norm(r["tip"]), .01)
        self.assertEqual(np.linalg.matrix_rank(Q), 3)
        # Independent quadrature and differentiation, outside the construction.
        x, w = np.polynomial.legendre.leggauss(56)
        z = np.r_[.9*(1+x), 1.8+.1*(1+x)]
        weights = np.r_[.9*w, .1*w]
        f, df, j = rich._vertical(z)
        V = r["rotation"]
        def gram(a):
            return (a*weights)@a.T
        np.testing.assert_allclose(gram(V.T@f), r["H"], atol=1.e-13)
        np.testing.assert_allclose(gram(V.T@df), r["K"], atol=2.e-12)
        np.testing.assert_allclose(gram(Q.T@j), np.eye(3), atol=1.e-12)
        np.testing.assert_allclose(gram(Q.T@f), np.diag(r["lam"]), atol=5.e-12)
        self.assertNotEqual(rich.LEVEL, 1)
        for a in ((2., .2, 1), (2., 0., rich.LEVEL), (2.2, .2, rich.LEVEL)):
            with self.assertRaises(ValueError):
                rich.modes(*a)

    def test_exact_mac_parent_basis(self):
        c, layers = _forms()["profile"]()
        x, _ = np.polynomial.legendre.leggauss(48)
        for (a, b), (_, u, dz, j, _) in zip(((0., 1.8), (1.8, 2.)), layers, strict=True):
            z = a+(x+1)*(b-a)/2
            np.testing.assert_allclose((u, dz, j), rich._vertical(z), atol=2.e-14)
        np.testing.assert_allclose(c, rich._vertical([2.])[2][:, 0], atol=5.e-15)


@unittest.skipUnless(_has_archive() and importlib.util.find_spec("shapely"), "Requires FEM and Shapely")
class TestEnrichedSystem(unittest.TestCase):
    def test_four_independent_moments_and_trace(self):
        gt = rich.gt
        q = 3
        th = gt.gf._backend()[0]
        param = np.array([.56, .35, .38, 0., 0., 0., 0., 0., 0.])
        c, s = np.cos(param[2]), np.sin(param[2])
        xy = gt.gf._geometry().shape_local_polygon(0, param)@np.array([[c,s], [-s,c]])
        wall, _, _ = th.profile(xy, q, .012)
        x, v, p, stats = th.triangulate(wall, q)
        low = x, v, p
        sheet, inject, _ = gt._sheet(x, v, p, stats["wall_nodes"], q)
        basis = rich.modes(2., .2, rich.LEVEL)
        A, f, perm, sizes = gt._mixed(low, sheet, inject, q, basis)
        self.assertEqual(sizes[-4:], [p.max()+1]*3+[sheet[2].max()+1])
        self.assertEqual(len(sizes), 15)
        self.assertEqual(rich._trace(1, q), 104*q)
        sol = splu(A).solve(f)
        u = np.split(sol[np.argsort(perm)], np.cumsum(sizes)[:-1])
        w = np.stack(u[8:11])
        for j in range(4):
            h = np.stack(u[2*j:2*j+2])
            dz = np.einsum("k,kib->ib", basis["beta"][j], w)
            if j == 3:
                ext = np.zeros_like(h[0])
                ext[inject] = dz
                dz = ext
            np.testing.assert_allclose(_moments(low if j < 3 else sheet, h, dz), 0., atol=2.e-11)
        tip = np.einsum("k,kib->ib", basis["tip"], w)
        pred, log = rich.solve("test", np.zeros((1, 1), int), param[None, None], q)
        np.testing.assert_allclose(pred[0,0], f.T@sol, atol=1.e-11)
        np.testing.assert_allclose(log["tip_trace_max"], abs(tip[:8*q]).max(axis=0), atol=1.e-11)
        self.assertGreater(min(log["tip_trace_rms"]), 0.)
        self.assertEqual(log["dof"], len(sol))

    def test_same_mesh_cache_and_mobility(self):
        sid = np.zeros((2, 2), int)
        p = np.zeros((2, 2, 9))
        p[..., :2] = .56
        p[0, 1, :3] = [.57, .31, .21]
        cache = {}
        original = rich.gt.modes
        high, log = rich.solve("probe", sid, p, 3, cache=cache, budget=0.)
        self.assertIs(rich.gt.modes, original)
        low, base = rich.gt.solve("probe", sid, p, 3, cache=cache, budget=0.)
        self.assertEqual(log["mesh_sha256"], base["mesh_sha256"])
        self.assertEqual(log["fresh"], 2)
        self.assertEqual(base["fresh"], 2)
        self.assertGreater(np.linalg.eigvalsh((high-low).mean((0, 1)))[0], 1.e-6)
        again, meta = rich.solve("probe", sid, p, 3, cache=cache)
        np.testing.assert_allclose(again, high, atol=1.e-13)
        self.assertEqual(meta["fresh"], 0)
        self.assertEqual(log["trace_dof"], 891)
        self.assertEqual(log["pressure_fields"], 4)
        self.assertLess(max(log["residuals"]), 1.e-10)
        json.dumps(log, allow_nan=False)


def _pair_files(root, d, v, a, b, *, modified_mesh=False):
    from .gap_results import fit_name
    from .gap_mode import KEYS

    folder = root/"rich"
    label = rich._name(d, v, 3)
    key = KEYS[d, v]
    info = dict(**rich._fingerprint(), device=d, variant=v, key=key, label=label,
                mesh=3, level=rich.LEVEL, method=rich.METHOD, velocity_fields=11, pressure_fields=4,
                trace_dof=rich._trace(50, 3), depth_um=1600, gap_um=160, dof=900000, phase=0,
                chord=.012, triangles=100, sheet_triangles=140, seconds=.1, min_quality=.3,
                sheet_min_quality=.3, tip_trace_rms=[.002,.002], mesh_sha256="x" if modified_mesh else "y",
                residuals=[0.,0.], local_res=0., asym=0., reciprocity=0.,
                field_sha256=rich.gt.gf._sha(a.tobytes()))
    np.savez_compressed(folder/(label+".npz"), fields=a, meta=json.dumps(info))
    info.update(level=1, mesh_sha256="y", trace_dof=263211, dof=600000,
                field_sha256=rich.gt.gf._sha(b.tobytes()))
    name = fit_name((d, v, 3, "S", 1))
    np.savez_compressed(root/(name+".npz"), fields=b, meta=json.dumps(info))


class TestRichReplay(unittest.TestCase):
    def test_same_and_changed_mesh(self):
        from .test_gap_mode import _row
        from .gap_mode import _effect
        n, a, b = (_row(s, bg, g, method="fit", m=3) for s, bg, g in (
            ("N", .02, 1.5), ("S", .022, 1.46), ("S", .021, 1.47)))
        nom, full, reduced = _row("N", .02, 1.5), _row("S", .022, 1.458), _row("S", .021, 1.471)
        control = _effect(nom, full, reduced["u"], reduced["blank"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"rich").mkdir()
            _pair_files(root, "uniform", "bg", a["blank"], b["blank"])
            for diff in (False, True):
                _pair_files(root, "circ_conc", "cad", a["u"], b["u"], modified_mesh=diff)
                t = rich.tables(root, [n, b, nom, full], {}, partial=True, mode_effects=[control])
                e, = t["rich_effect"]
                c, = t["rich_cross"]
                self.assertEqual(e["paired_mesh"], int(not diff))
                self.assertEqual(e["paired_blank"], 1)
                self.assertEqual(c["paired_mesh"], int(not diff))
                self.assertAlmostEqual(c["D_mac"], .042)
                self.assertAlmostEqual(c["D_fit"], .03)
                self.assertAlmostEqual(c["D_rich"], .04)
                self.assertAlmostEqual(c["D_fit_shift"], .01)
                self.assertAlmostEqual(c["D_mac_shift"], .013)
                self.assertAlmostEqual(c["D_interaction"], .003)
                self.assertAlmostEqual(c["D_abs_improvement"], .01)
                self.assertAlmostEqual(c["D_mac_rel_rich"], .05)
                c = rich._cross(e, nom, full, None)
                self.assertEqual(c["D_interaction"], "")
                self.assertEqual(c["mac_reduced_available"], 0)
            with self.assertRaises(ValueError):
                rich.tables(root, [n, dict(b, u=full["u"])], {}, partial=True)
