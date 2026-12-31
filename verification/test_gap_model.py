"""Cheap offline tests of the transfer and promotion logic."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import gap_model as model
from . import gap_pick as pick
from . import gap_assess as assess
from .gap_results import OLD
from .gap_publish import pack, unpack


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(OLD/'fields.npz', allow_pickle=False) as f:
            cls.data = {d: model.train(f, d) for d in model.DEVICES}

    def test_minimum_norm(self):
        rng = np.random.default_rng(50)
        for n in (3, 4):
            x, y = rng.normal(size=(2, n))
            a = model.secant(x, y, .91)
            delta = rng.normal(size=(n, n))@(np.eye(n)-np.outer(x, x)/(x@x))
            np.testing.assert_allclose(a@x, y)
            gap = a-.91*np.eye(n)
            np.testing.assert_allclose(np.linalg.norm(gap+delta)**2,
                                       np.linalg.norm(gap)**2+np.linalg.norm(delta)**2)
        with self.assertRaises(ArithmeticError):
            model.secant(x*0, y, 1.)

    def test_training_reproduction_is_algebraic(self):
        for d, a in self.data.items():
            tr = model.Transfer(d, a)
            np.testing.assert_allclose(tr.predict(a[0]).swapaxes(0, 1), a[1:], atol=1e-14)
            for k in ('G', 'b', 'E', 'F', 'L'):
                out = model.metrics(tr.predict(a[0]), d)[k]
                np.testing.assert_allclose(out, model.metrics(a[1:], d)[k].T, atol=1e-14)
            for arm in range(1, 4):
                self.assertAlmostEqual(tr.objective(d, tr.base, tr.base[None], arm)[0], 0.)
            with self.assertRaises(ValueError):
                tr.predict(tr.base, [(36, 'N')])

    def test_core_direction_comparison(self):
        rng = np.random.default_rng(88)
        for d, a in self.data.items():
            for z in a[:, 0]:
                q = model.metrics(z, d)
                c = z[3:].reshape(2, 2)
                self.assertAlmostEqual(q['J'], np.linalg.norm(c-model.GOALS[d]*np.eye(2), 2))
                self.assertAlmostEqual(q['G'], np.sqrt(np.linalg.det(c)))
                h = rng.normal(size=(2, 2))
                dif = np.trace(np.linalg.solve(c, h))*q['G']/2
                def f(t):
                    return model.metrics(z+t*np.r_[np.zeros(3), h.ravel()], d)['G']
                self.assertAlmostEqual((f(1e-5)-f(-1e-5))/2e-5, dif, places=8)
        with self.assertRaises(ValueError):
            model.metrics(np.zeros(7), model.DEVICES[0])

    def test_componentwise_max_and_eligibility(self):
        d = model.DEVICES[0]
        a = self.data[d]
        tr = model.Transfer(d, a)
        base = tr.predict(tr.base, pick.SCREEN+pick.TEST)
        q = base.copy()
        q[[1, 4], 3:] *= .9998
        delta = pick.deltas(q, base, d)
        self.assertGreater(delta['D'], pick.CAP['D'])
        self.assertGreater(pick.rank(delta)[0], 0.)
        delta = pick.deltas(base, base, d)
        self.assertEqual(pick.rank(delta), (0., 0.))
        self.assertEqual(assess.direction(-1.e-14), 0)

    def test_full_screen_only(self):
        d = model.DEVICES[0]
        rows = {f'v{v}': ({'arm': v, 'key': str(v), 'reassembled_score': v}, None, None)
                for v in range(4)}
        reference = self.data[d][0, 0]
        seen = []
        with np.load(OLD/'fields.npz') as bank:
            def only_selected(path, j, key):
                seen.append(j)
                self.assertEqual(j[2], 10)
                self.assertEqual(j[3], 1600)
                self.assertIn(j[4], (0, 160))
                return None, bank[pick.label(d, 'cad', *j[2:])]
            with (patch.object(pick, 'read_mac', only_selected),
                  patch.object(pick, 'beam', return_value=rows),
                  patch.object(pick, 'corrected', return_value=reference)):
                v, result = pick.pick(Path('.'), d, bank)
        self.assertEqual(v, 'v0')
        self.assertTrue(all(r['pareto'] and r['screen_ok'] for r in result))
        self.assertEqual(len(set(seen)), 8)

    def test_roundtrip_and_corrupt_hash(self):
        with TemporaryDirectory() as d:
            base = Path(d)
            p = base/'source'
            p.mkdir()
            (p/'reduced').mkdir()
            np.savez(p/'a.npz', point=3)
            np.savez(p/'reduced'/'b.npz', point=4)
            digests = pack(base, p)
            unpack(base, base/'checked', digests)
            digests['a.npz'] = '0'*64
            with self.assertRaises(ValueError):
                unpack(base, base/'other', digests)
