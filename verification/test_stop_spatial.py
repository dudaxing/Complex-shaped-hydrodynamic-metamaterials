"""Offline independent checks of historical leakage, kernels and spatial response."""
from collections import Counter
import unittest

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized
from reproduction import geometry
from . import stop_spatial as model
from . import stop_spatial_fields as fields
from . import stop_spatial_report as report
from .active_model import DATA, ALL, ORDER, MESHES, EPS, rows, read, scale


class Spatial(unittest.TestCase):
    def test_geometry_and_sparse_graph(self):
        # Independent Neumann filter using a sparse solve in physical coordinates.
        D = sparse.diags([-np.ones(49), np.ones(49)], [0, 1], shape=(49, 50))
        L = sparse.kronsum(D.T@D, D.T@D)
        solve = factorized((sparse.eye(2500)+model.LENGTH**2*L).tocsc())
        for d in ORDER:
            for name in ("constant", "white", "spatial"):
                K = model.map_kernel(d, name)
                np.testing.assert_allclose(K, K.T, rtol=0., atol=1.e-12)
                self.assertGreaterEqual(np.linalg.eigvalsh(K)[0], -1.e-11)
            v = np.stack([model.offsets(d, s).ravel() for s in model.SPATIAL]) / 2
            g = np.zeros_like(K)
            energy = np.zeros(len(v))
            for mask in geometry.device_region_masks(*geometry.unit_centroids_mm(), d):
                x = v*mask.ravel()/np.sqrt(mask.sum()*3.)
                u = solve(x.T)
                energy += np.diag(x@x.T)
                g += (x@x.T + u.T@u)/2
            np.testing.assert_allclose(K, .5*g+.375*g**2+.125*np.outer(energy, energy), atol=2.e-12)

    def test_frozen_examples_and_holds(self):
        self.assertEqual(model.HISTORICAL, ("bridge_outside_errors", "reserve_validation",
                                            "reserve_stress_pairs", "active_errors_transfer"))
        control = {}
        for name in ("bridge_outside", "reserve_checked", "active_panel"):
            for q in read(DATA / (name+".csv")):
                if q["variant"] == "inc":
                    self.assertEqual(control.setdefault(q["device"], q["key"]), q["key"])
        self.assertEqual(len(control), 6)
        pool, base = model.history()
        self.assertEqual(len(pool), 24)
        self.assertEqual(sum(map(len, pool.values())), 840)
        for (d, m, j), records in pool.items():
            self.assertEqual(len({(q.source, q.key) for q in records}), len(records))
            self.assertTrue(all(q.key != control[d] for q in records))
            self.assertTrue(np.all(base[d, m, j] > 0))
            for split in report.SPLITS:
                seen = []
                for s in ([None] if split == "geometry" else {r.mode for r in records}):
                    test, train = report.partition(records, split, s)
                    if split != "map":
                        self.assertTrue(all(q.key not in report.fresh() for q in train))
                    if split != "geometry":
                        self.assertFalse(any(q.source.endswith("_"+s) for q in train))
                    self.assertFalse(set(test).intersection(train))
                    seen.extend(test)
                self.assertEqual(Counter(seen), Counter(q for q in records
                                                        if split == "map" or q.key in report.fresh()))

    def test_adjustment_and_power(self):
        for (d, m, j), records in model.history()[0].items():
            K = model.map_kernel(d)
            ids = [model.INDEX[q.source] for q in records]
            p = np.array([q.predicted for q in records])
            e = np.array([q.error for q in records])
            A = K[np.ix_(ids, ids)]/(1+(np.subtract.outer(p, p)/EPS)**2)
            counts = np.array([ids.count(i) for i in ids])
            reg, radii = model.production(d, m, j)
            for s in model.SPATIAL:
                delta = .031
                i = model.INDEX[s]
                r = K[i, ids]/(1+((p-delta)/EPS)**2)
                w = np.linalg.solve(A+np.diag(counts*model.RIDGE), r)
                norm = K[i, i]-2*(r@w)+w@A@w+model.RIDGE*np.sum(counts*w*w)
                actual = model.adjust(d, m, s, j, delta)
                np.testing.assert_allclose(actual, [delta+w@e, *(np.sqrt(1+norm)*radii)], atol=1.e-11)
                self.assertTrue(actual[1] > 0. and actual[2] > 0.)
            # Both signed directions are removed before width calibration.
            for q in records:
                pairs = [r for r in records if r.mode != q.mode]
                independent = model.Regression(K, pairs)
                bias, scale_factor = independent.predict(q.source, q.predicted)
                z = q.error-bias
                self.assertLessEqual(z, radii[1]*scale_factor+1.e-12)
                self.assertGreaterEqual(z, -radii[0]*scale_factor-1.e-12)
        with self.assertRaises(ValueError):
            model.adjust("circ_cloak", 30, "minus2", "F", 0.)
        with self.assertRaises(ValueError):
            model.adjust("circ_cloak", 30, "minus2_gradient", "F", np.nan)

    def test_mechanism_independent_svd(self):
        with np.load(fields.ARCHIVE, allow_pickle=False) as bank:
            summary = list(fields.mechanism(bank))
            self.assertEqual(len(summary), 42)
            hits = Counter()
            for q in summary:
                s, m = q["source"], q["mesh"]
                if s in fields.AUDIT and not q["covered"]:
                    hits[m, s, q["upper_ok"]] += 1
                qr = bank[fields.code(m, s, q["variant"])]
                # Cholesky whitening, unshared with the symmetric eigensolver.
                def check(b, h, x):
                    B, H, R = [qr[:, :, 2*i:2*i+2].reshape(-1, 2) for i in (b, 2+h, 4+x)]
                    W = np.linalg.inv(np.linalg.cholesky(B.T@B)).T
                    return scale(s)*(np.linalg.norm((H+R)@W, 2)-np.linalg.norm(H@W, 2))
                self.assertAlmostEqual(check(0, 0, 0), q["predicted"], 10)
                self.assertAlmostEqual(check(1, 1, 1), q["direct"], 10)
                self.assertAlmostEqual(check(1, 1, 0), q["corrected"], 10)
                ref = sum((2 if b == x else 1)*(check(b, 1, x)-check(b, 0, x))
                          for b in range(2) for x in range(2)) / 6
                self.assertAlmostEqual(ref, q["reference"], 10)
                self.assertAlmostEqual(ref, sum(q[k] for k in ("near", "middle", "far", "switch")), 10)
            self.assertEqual(hits, {(30, "minus2_random2", 1): 5, (30, "minus2", 1): 2, (40, "minus2", 0): 3})

    def test_mode_weights_and_covariance(self):
        for d in ORDER:
            U, v = report.modes_for(d)
            self.assertEqual(U.shape, (2500, 6))
            for lam in report.LAMBDAS:
                p = report.probabilities(v, lam)
                shifts = np.concatenate((U, -U), axis=1)
                w = np.tile(p, 2)/2
                np.testing.assert_allclose(shifts@w, 0., atol=1.e-12)
                np.testing.assert_allclose((shifts*shifts)@w, 4., atol=1.e-12)
                z = shifts.reshape(50, 50, -1)
                x = np.vstack([(z[1:]*z[:-1]).reshape(-1, 12), (z[:, 1:]*z[:, :-1]).reshape(-1, 12)])
                self.assertAlmostEqual(np.mean(x@w)/4, 1-2*p@v, 11)
                data = np.random.default_rng(123).normal(size=(2, 6, 2))
                result = report.law_statistics(d, data, lam)
                self.assertLess(result["identity_err"], 1.e-12)
                self.assertLess(result["derivative_err"], 1.e-8)
                self.assertAlmostEqual(result["exceedance"], np.repeat(p/2, 2) @
                                       (data.reshape(2, 12).max(axis=0) > EPS), 12)

    def test_report(self):
        for label, records in report.generate().items():
            ref = read(DATA / f"stop_spatial_{label}.csv")
            self.assertEqual(len(records), len(ref))
            for k, v in records[0].items():
                if isinstance(v, str):
                    self.assertEqual([q[k] for q in records], [q[k] for q in ref])
                else:
                    np.testing.assert_allclose([q[k] for q in records], [float(q[k]) for q in ref],
                                               atol=2.e-8, rtol=1.e-8)
