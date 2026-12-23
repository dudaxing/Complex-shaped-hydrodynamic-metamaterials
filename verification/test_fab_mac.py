"""Direct manufacturing controls, artifact integrity and resolvent checks."""
import csv
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy import sparse

from . import fab_mac as fm
from .limit_wall import uniform
from .neighbor_schur import mac
from .tol_response import DATA, couple


def bounds(Ka, Kb, a, b, q):
    """Enclose K(q) between the chord and its resolvent correction, a < b."""
    slope = (Ka-Kb)/(b-a)
    chord = Ka-(q-a)*slope
    remainder = (q-a)*(b-q)/q
    return chord-max(0., remainder)*slope, chord-min(0., remainder)*slope


def inverse_mobility(row):
    """Recover the planar mobility from a depth-integrated T in tol_panel."""
    T = np.array([float(row["T"+ij]) for ij in ("xx", "xy", "yx", "yy")]).reshape(2, 2)
    spec = fm.specification(row["scenario"])
    gap = spec["gap_um"]/800
    depth = gap+spec["height_um"]/800
    alpha = (gap/depth)**3
    q = spec["drag"]
    Y = q*(T+T.T)/(2*depth)-alpha*np.eye(2)
    return q, np.linalg.solve((1-alpha)**2*np.eye(2)+alpha*Y, Y)/q


class Circle:
    @staticmethod
    def eval_shape_sdf_world(x, y, cx, cy, kind, p, poly):
        return np.hypot(x-cx, y-cy)-p[0]/2


class FabricationMAC(unittest.TestCase):
    def test_depth_and_gap(self):
        self.assertEqual(fm.STATES, ("nominal", "minus5", "plus5",
                                     "mix_minus_1560_80", "mix_minus_1560_0"))
        for state, bias in (("nominal", 0), ("minus5", -5), ("plus5", 5)):
            spec = fm.specification(state)
            self.assertEqual(spec["drag"], 3.)
            self.assertEqual(spec["geometry"], (bias, 0, 0))
        for gap in (80, 0):
            spec = fm.specification(f"mix_minus_1560_{gap}")
            self.assertEqual(spec["geometry"], (-5, 20, .005))
            self.assertEqual(spec["gap_um"], gap)
            self.assertAlmostEqual(spec["drag"], 12*(800/(1560+gap))**2)
        for state in ("stokes", "plus2_shell", "similarity995"):
            with self.assertRaises(ValueError):
                fm.specification(state)

    def test_pairs_and_schedule(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            f = root/"input.npz"
            sid, params = uniform()
            arrays = {f"{d}__{v}__{field}": array
                      for d in ("circ_rot", "comp_cloak") for v in ("p0", "p1")
                      for field, array in (("sid", sid), ("params", params))}
            np.savez(f, **arrays)
            self.assertEqual(len(fm.pending(root, fm.load_layouts(f))), 40)
            subset = fm.load_layouts(f, ["circ_rot"], ["p0"])
            jobs = fm.pending(root, subset, [40], ["nominal"])
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0][0].name, "M40_nominal_circ_rot_p0.npz")
            with self.assertRaises(ValueError):
                fm.load_layouts(f, tags=["p0", "p9"])
            with self.assertRaises(ValueError):
                fm.pending(root, subset, [30, 30])
            arrays["circ_rot__p0__sid"] = sid+.5
            np.savez(f, **arrays)
            with self.assertRaises(ValueError):
                fm.load_layouts(f)
            del arrays["circ_rot__p0__sid"]
            np.savez(f, **arrays)
            with self.assertRaises(ValueError):
                fm.load_layouts(f)

    def test_refuse_changed_layout_wrong_depth_or_corrupt_field(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            layouts = {("circ_rot", "seed_a"): uniform()}
            path, pair, meta = fm.pending(root, layouts)[0]
            u = np.broadcast_to(.02*np.eye(2), (50, 50, 2, 2)).copy()
            record = dict(**meta, fields=u, field_sha256=fm._hash(u), seconds=1.,
                          residuals=np.zeros(2), ndof=123, nnz=345, peak_mib=1., sealed=0)
            fm.persist(path, **record)
            self.assertEqual(len(fm.pending(root, layouts)), 9)
            pair[1][0, 0, 0] += .001
            with self.assertRaises(ValueError):
                fm.pending(root, layouts)
            for kw in (dict(drag=3.25), dict(state="minus5"), dict(identity="stale"),
                       dict(fields=u*1.00001), dict(residuals=np.array([0., np.nan]))):
                with self.assertRaises(ValueError):
                    fm.validate({**record, **kw}, meta)
            with self.assertRaises(ArithmeticError):
                fm.validate({**record, "fields": -u, "field_sha256": fm._hash(-u)}, meta)

    def test_depth_interpolation_and_extrapolation(self):
        """Verify Loewner bounds at two additional depths of the same footprint."""
        with (DATA/"tol_panel.csv").open(encoding="utf8") as f:
            lookup = {(row["mesh"], row["layout_sha256"], row["scenario"]): row
                      for row in csv.DictReader(f) if row["geometry"] == "mix_minus"}
        keys = {(m, k) for m, k, s in lookup}
        self.assertEqual(len(keys), 36)
        for mesh, key in keys:
            a, Ka = inverse_mobility(lookup[mesh, key, "mix_minus_1560_80"])
            b, Kb = inverse_mobility(lookup[mesh, key, "mix_minus_1560_0"])
            self.assertGreater(np.linalg.eigvalsh(Ka-Kb).min(), 0.)
            for state in ("mix_minus", "mix_minus_1640_80"):
                q, K = inverse_mobility(lookup[mesh, key, state])
                lo, hi = bounds(Ka, Kb, a, b, q)
                self.assertGreaterEqual(np.linalg.eigvalsh(K-lo).min(), -1.e-11)
                self.assertGreaterEqual(np.linalg.eigvalsh(hi-K).min(), -1.e-11)
                self.assertLess(np.linalg.norm(hi-lo, 2)/np.linalg.eigvalsh(K).min(), .003)

    @unittest.skipUnless(find_spec("pypardiso"), "requires the optional MKL sparse solver")
    def test_monolithic_depth_resolvent(self):
        """Check finite depth increments independently of R6 and field averaging."""
        mesh = 10
        pair = uniform(2)
        pair[1][..., 0] = [[.41, .54], [.58, .47]]
        wall = Circle()
        grids = fm.assemble(wall, *pair, mesh)
        system = mac(grids, 1./mesh, False)
        weights = system.F.sum(axis=1)
        M = sparse.diags(weights, format="csc")
        lambdas, K, X, T = [], [], [], []
        for gap in (80, 0):
            depth = (1560+gap)/800.
            lam = 12/depth**2
            response = fm.direct(wall, pair, mesh, lam)
            self.assertEqual(response["sealed"], 0)
            x = sparse.linalg.splu((system.A+lam*M).tocsc()).solve(system.F)
            k = response["fields"].mean(axis=(0, 1))
            np.testing.assert_allclose(k, system.F.T@x/4, atol=2.e-13, rtol=0.)
            lambdas.append(lam)
            K.append(k)
            X.append(x)
            T.append(couple(response["fields"], depth, gap/800.).mean(axis=(0, 1)))
        expected = (lambdas[1]-lambdas[0])*X[0].T@(M@X[1])/4
        np.testing.assert_allclose(K[0]-K[1], expected, atol=2.e-13, rtol=0.)
        self.assertGreater(np.linalg.eigvalsh(K[0]-K[1]).min(), 0.)
        self.assertGreater(np.linalg.eigvalsh(T[0]-T[1]).min(), 0.)
        for depth in (2., 2.15):
            q = 12/depth**2
            low, high = bounds(K[0], K[1], lambdas[0], lambdas[1], q)
            k = system.F.T@sparse.linalg.splu((system.A+q*M).tocsc()).solve(system.F)/4.
            self.assertGreater(np.linalg.eigvalsh(k-low).min(), 0.)
            self.assertGreater(np.linalg.eigvalsh(high-k).min(), 0.)
