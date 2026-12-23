"""Check the independent channel replay without launching production systems."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from . import fab_replay as fr
from .limit_wall import uniform


class WinnerReplay(unittest.TestCase):
    def test_sources_and_physical_depth(self):
        self.assertEqual(len(fr.STRESS), 53)
        self.assertEqual((len(fr.UNIFORM), len(fr.SPATIAL)), (28, 16))
        sources = set(fr.UNIFORM).union(fr.SPATIAL)
        self.assertEqual(sources, {fr.SCENARIOS[s][1] for s in fr.STRESS})
        layouts = {("circ_rot", "robust"): uniform()}
        for label in fr.STRESS:
            _, state, h, g, _ = fr.SCENARIOS[label]
            meta = fr.metadata(40, state, layouts, 1, "fixture")
            self.assertEqual(meta["depth_um"], h+g)
            self.assertAlmostEqual(meta["drag"], 12/(.00125*(h+g))**2)
            self.assertEqual(meta["unique"], int(state in fr.UNIFORM))
            self.assertEqual(meta["ndof"], 63802)
        with self.assertRaises(ValueError):
            fr.metadata(40, "stokes", layouts, 1, "fixture")

    def test_selection_and_pair_identity(self):
        with TemporaryDirectory() as td:
            file = Path(td)/"layouts.npz"
            sid, p = uniform()
            np.savez(file, circ_rot__robust__sid=sid, circ_rot__robust__params=p,
                     comp_cloak__robust__sid=sid, comp_cloak__robust__params=p,
                     circ_rot__free__sid=sid, circ_rot__free__params=p)
            layouts = fr.winners(file, ["comp_cloak", "circ_rot"])
            self.assertEqual(list(layouts), [("comp_cloak", "robust"), ("circ_rot", "robust")])
            for names in (["circ_conc"], ["circ_rot", "circ_rot"], []):
                with self.assertRaises(ValueError):
                    fr.winners(file, names)

    def test_spatial_indices_respect_pillar_identity(self):
        k = "comp_cloak", "robust"
        ids = {k: np.arange(2500) % 3}
        total = 3
        for state in fr.SPATIAL:
            sign, mode = state.split("_")
            idx = fr.indices(ids, total, k, state)
            signed = fr.pattern(mode, k[0]).ravel()*(1 if sign == "plus2" else -1)
            np.testing.assert_array_equal(idx % total, ids[k])
            np.testing.assert_array_equal(idx // total-1, signed)

    def test_restart_integrity_and_library_reuse(self):
        layouts = {("circ_rot", "robust"): uniform()}
        digest = fr.fingerprint()

        def local(micro, keys, meta):
            self.assertEqual(len(keys), 1)
            marker = fr.KEEP.index(meta["state"])+1
            return [(np.eye(53), np.ones((53, 2)), marker*np.eye(2))], np.zeros((1, 3), int)

        def small(blocks, n, r):
            field = np.stack([b[2] for b in blocks]).reshape(n, n, 2, 2)
            return field, dict(rel_res=1.e-12, flux_res=0., reciprocity=0.)

        with TemporaryDirectory() as td, patch.object(fr, "archived_workflow", return_value=(None,)), \
                patch.object(fr, "uniform_blocks", side_effect=local) as tiles, \
                patch.object(fr.op, "_global", side_effect=small) as solver:
            root = Path(td)
            for state in (*fr.KEEP, "minus2_checker"):
                job = root, 30, state, layouts, digest
                fr.run(job)
                fr.run(job)
            self.assertEqual((tiles.call_count, solver.call_count), (3, 4))
            with np.load(fr.path_for(root, 30, state), allow_pickle=False) as f:
                data = dict(f)
            self.assertFalse(set(fr.LIBRARY).intersection(data))
            np.testing.assert_array_equal(data["fields"][0, ..., 0, 0], 2-fr.pattern("checker", "circ_rot"))
            meta = fr.metadata(30, state, layouts, 1, digest)
            for field, invalid in (("keys", ["changed"]), ("mesh", 40), ("fields", data["fields"]+.1),
                                   ("edits", np.ones((1, 3))), ("residuals", np.array([np.nan]))):
                with self.assertRaises(ValueError):
                    fr.validate({**data, field: invalid}, meta)

    @unittest.skipUnless(find_spec("shapely"), "install CAD geometry dependencies")
    def test_small_live_channel_and_clipping(self):
        class Rectangle:
            @staticmethod
            def shape_local_polygon(kind, p, n_pts):
                return np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])*p[:2]/2

        layouts = {("circ_rot", "robust"): uniform()}
        keys, _ = fr.layout_ids(layouts)
        mobility = []
        for state in fr.KEEP:
            meta = fr.metadata(30, state, layouts, len(keys), "fixture")
            blocks, edits = fr.uniform_blocks(Rectangle(), keys, meta)
            self.assertFalse(edits.any())
            fields, stats = fr.op._global(blocks*4, 2, fr.ORDER)
            self.assertLess(stats["rel_res"], 1.e-7)
            mobility.append(fields[..., 0, 0].mean())
        self.assertTrue(np.all(np.diff(mobility) < 0.))
        with self.assertRaisesRegex(ValueError, "Trace clipping"):
            fr.uniform_blocks(Rectangle(), [(0, np.array([.97, .4, 0.]).tobytes())], meta)
