"""Exact key reuse, shared geometry and source integrity for joint R6 replay."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import joint_replay as jr
from . import fab_replay as fr
from .limit_wall import uniform


class JointReplay(unittest.TestCase):
    def test_published_identity_and_panel(self):
        winners, rows = jr.previous()
        self.assertEqual(len(rows), len(winners)*len(fr.MESHES)*(len(fr.UNIFORM)+len(fr.SPATIAL)))
        for (d, tag), pair in winners.items():
            key = fr.geometry_id(*pair)
            self.assertEqual(tag, "robust")
            for m in fr.MESHES:
                for s in (*fr.UNIFORM, *fr.SPATIAL):
                    self.assertEqual(rows[d, m, s]["key"], key)
                    self.assertEqual(len(rows[d, m, s]["checksum"]), 64)

    def test_full_key_exactness_and_order(self):
        a = np.array([.56, .56, 0., 0., 0., 0., 0., 0., 0.])
        b = a.copy()
        b[2] = np.nextafter(0., 1.)
        first, second, third = (0, a.tobytes()), (0, b.tobytes()), (1, a.tobytes())
        self.assertNotEqual(first, second)
        wanted = [third, second, first]
        source = dict(blocks=np.ones((2, 53, 53)), rhs=np.ones((2, 53, 2)),
                      base=np.array([np.eye(2), 2*np.eye(2)]), flags=np.zeros((2, 3), int))
        slots = [None]*3
        self.assertEqual(jr.take(wanted, slots, [first, third], source), 2)
        self.assertIsNone(slots[1])
        np.testing.assert_array_equal(slots[0][2], source["base"][1])
        np.testing.assert_array_equal(slots[2][2], source["base"][0])
        self.assertEqual(jr.take(wanted, slots, [first, third], source), 0)
        with self.assertRaises(ValueError):
            jr.take(wanted, slots, [second, second], source)
        source["flags"][0, 0] = 1
        with self.assertRaises(ValueError):
            jr.take(wanted, slots, [second, first], source)

    def test_changed_layout_cannot_use_old_field(self):
        case = "circ_rot", "robust"
        with TemporaryDirectory() as td:
            root = Path(td)
            job = jr.Job(root, root/"fab", root/"tol", {case: uniform()}, 30, "plus5", fr.fingerprint())
            with patch.object(jr, "original", side_effect=AssertionError("stale field used")), \
                    patch.object(jr, "assemble", side_effect=RuntimeError("must assemble")):
                jr.old_path(job).parent.mkdir(parents=True)
                jr.old_path(job).touch()
                with self.assertRaisesRegex(RuntimeError, "must assemble"):
                    jr.run(job)

    @unittest.skipUnless(find_spec("shapely"), "install CAD geometry dependencies")
    def test_shared_samples_and_independent_depth_condensation(self):
        class Square:
            @staticmethod
            def shape_local_polygon(kind, p, n_pts):
                return np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])*p[:2]/2

        real_global = fr.op._global

        def small(blocks, n, order):
            u, diag = real_global(blocks[:4], 2, order)
            return np.tile(u, (n//2, n//2, 1, 1)), diag

        with TemporaryDirectory() as td, patch.object(fr, "archived_workflow", return_value=(Square(),)), \
                patch.object(fr.op, "_global", side_effect=small):
            root = Path(td)
            case = "comp_cloak", "robust"
            layouts = {case: uniform()}
            keys = fr.layout_ids(layouts)[0]
            job = jr.Job(root, root/"fab", root/"tol", layouts, 30, "d1520", fr.fingerprint())
            deeper = job._replace(state="d1640")
            self.assertEqual(jr.wall_file(job), jr.wall_file(deeper))
            for other in (job._replace(mesh=40), job._replace(state="mix_minus_1560")):
                self.assertNotEqual(jr.wall_file(job), jr.wall_file(other))
            jr.prepare_wall(job)
            response = []
            for current in (job, deeper):
                meta = fr.metadata(current.mesh, current.state, layouts, len(keys), current.digest)
                ref, _ = fr.uniform_blocks(Square(), keys, meta)
                direct, _ = real_global(ref*4, 2, fr.ORDER)
                jr.run(current, shared=True)
                jr.run(current, shared=True)
                with np.load(current.file, allow_pickle=False) as f:
                    data = dict(f)
                jr.validate(data, meta)
                np.testing.assert_allclose(data["fields"][0, :2, :2], direct, atol=1.e-14)
                response.append(float(data["fields"][..., 0, 0].mean()))
                with self.assertRaises(ValueError):
                    jr.validate({**data, "new_blocks": 0}, meta)
            self.assertGreater(response[1], response[0])
            other = uniform()
            other[1][2, 2, 0] = .5
            with self.assertRaises(ValueError):
                jr.read_wall(job._replace(layouts={case: other}))
            cache = jr.read_wall(job)
            cache["u"][0, 0, 0] += .1
            fr.persist(jr.wall_file(job), **cache)
            with self.assertRaises(ValueError):
                jr.prepare_wall(job)
