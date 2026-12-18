"""Synthetic tests of layout secants, R6 acquisition and the two-MAC workflow.

All fields are small, deterministic arrays. No solver, archive or workspace is
needed. The independent references use explicit one-hot features, singular
values and log sums over all grid/competitor pairs.
"""
from contextlib import ExitStack
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from . import limit_ports as ports
from . import tangent_design as design
from . import tangent_model as model
from . import tangent_policy as policy
from . import tangent_search as search


MESH = (20, 25, 30)
W = np.array([.2615574879823335, .19296027680103767, .5454822352166295])
GOAL = np.array([[.8, -.6], [.6, .8]])


def sample(n=8):
    rng = np.random.default_rng(904+n)
    idx = rng.integers(0, 5, size=(n, 10))
    idx[:, 0] = np.arange(n)
    z = .08*rng.normal(size=(3, n, 8, 2))
    z[..., -2:, :] += GOAL
    h0 = z[0, 0]+.02*rng.normal(size=(8, 2))
    return idx, z, h0, [2, 0, n-1]


def features(index, fields, var):
    n, width = index.shape
    one_hot = np.eye(index.max()+1)[index].reshape(n, -1)
    return np.column_stack((one_hot/np.sqrt(width), fields.reshape(n, -1)/np.sqrt(var)))


def scenarios(y):
    return np.concatenate((y, (W[0]*y[0]+W[1]*y[1]+W[2]*y[2])[None]))


def costs(y):
    def singular(x):
        return np.linalg.svd(x, compute_uv=False)[..., 0]
    return np.hypot(singular(y[..., :-2, :]), singular(y[..., -2:, :]-GOAL))


def smooth_reference(table, tau):
    gaps = table[:, :, None]-table[:, None, :]
    return tau*np.logaddexp.reduce(gaps/tau, axis=(0, 2))


class LayoutSecants(unittest.TestCase):
    def test_explicit_feature_projection_and_pilot_interpolation(self):
        ids, z, _, _ = sample()
        d = z[0]-.1*z[2]
        # Put the anchor in the middle of an unsorted pilot list.
        rows = [3, 5, 0]
        var = sum(np.linalg.norm(d[j]-d[5])**2 for j in (3, 0))/2
        self.assertAlmostEqual(model.scale(d[rows], 1), var)
        self.assertEqual(model.scale(np.zeros_like(d[rows]), 0), 1.e-16)
        x = features(ids, d, var)
        basis = (x[[3, 0]]-x[5]).T
        frame, residual = model.fit(ids[rows], d[rows], z[:, rows], 1, var)
        assert_allclose(frame.gram, basis.T@basis, atol=1.e-13)
        for i in range(len(ids)):
            a = np.linalg.lstsq(basis, x[i]-x[5], rcond=None)[0]
            expected = d[i]-d[5]+sum(c*(z[:, j]-z[:, 5]-d[j]+d[5])
                                      for j, c in zip((3, 0), a))
            predicted, radius = model.predict(frame, residual, ids[i], d[i])
            assert_allclose(predicted, expected, atol=2.e-14)
            self.assertAlmostEqual(radius**2, np.sum((basis@a-x[i]+x[5])**2), places=12)
            if i in rows:
                assert_allclose(predicted, z[:, i]-z[:, 5], atol=2.e-14)
        # A dependent pilot must not double the secant.
        rows = [5, 3, 3]
        frame, residual = model.fit(ids[rows], d[rows], z[:, rows], 0, var)
        a, r = frame.weights(ids[3], d[3])
        assert_allclose(a, [.5, .5])
        self.assertLess(r, 1.e-6)
        assert_allclose(model.predict(frame, residual, ids[3], d[3])[0],
                        z[:, 3]-z[:, 5], atol=1.e-13)

    def test_mixed_difference_and_unobserved_direction(self):
        # The fourth layout combines two disjoint swaps. The fifth introduces
        # a third independent ID. The final layout is an anchor duplicate.
        idx = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                        [1, 1, 0], [0, 0, 1], [0, 0, 0]])
        u = np.arange(12.).reshape(3, 4)
        base = np.arange(8.).reshape(4, 2)
        first = base+np.einsum("il,lr,c->irc", idx, u, [1., -.2])
        second = first+2.*base+np.einsum("il,lr,c->irc", idx, u**2, [.1, .3])
        pilots = [1, 0, 2]
        known = np.array([True, True, True, False, False, False])
        z = np.stack((first, second))
        z[1, ~known] = np.nan
        k = policy.gram(idx, first, pilots)
        var = np.square(first[1:3]-first[0]).sum()/2
        x = features(idx, first, var)
        x -= x[0].copy()
        assert_allclose(k, x@x.T, atol=2.e-14)
        pred, c = policy.transfer(k, z, known)
        assert_array_equal(pred[known], second[known])
        assert_allclose(pred[[3, 5]], second[[3, 5]], atol=1.e-12)
        projection = np.linalg.lstsq(x[1:3].T, x.T, rcond=None)[0]
        delta = x-projection.T@x[1:3]
        assert_allclose(c, delta@delta.T, atol=3.e-14)
        self.assertGreater(c[4, 4], .6)
        assert_array_equal(c[known], 0.)
        assert_array_equal(c[:, known], 0.)
        flat, _ = policy.transfer(k, z, known, flat=True)
        assert_array_equal(flat[known], second[known])
        assert_allclose(flat[~known], first[~known]+2.*base)
        # Exact common drift, independent of kernel rank.
        z[1, known] = first[known]+3.*base
        assert_allclose(policy.transfer(k, z, known)[0], first+3.*base, atol=1.e-12)


class DifferentialChecks(unittest.TestCase):
    def test_smooth_and_pullback_fixed_temperature(self):
        _, raw, _, _ = sample()
        y = scenarios(raw)
        tau = .024
        t = costs(y)
        risk, outer, inner = policy.smooth(t, tau)
        assert_allclose(risk, smooth_reference(t, tau), atol=2.e-14)
        hard = (t-t.min(axis=1)[:, None]).max(axis=0)
        self.assertTrue(np.all((risk >= hard-1.e-14) & (risk <= hard+tau*np.log(t.size))))
        assert_allclose(policy.smooth(t+np.arange(4)[:, None], tau)[0], risk, atol=1.e-13)
        assert_allclose(outer.sum(axis=0), 1.)
        assert_allclose(inner.sum(axis=1), 1.)
        grad = policy.gradients(y, GOAL)
        rng = np.random.default_rng(21)
        eps = 2.e-7
        direction = rng.normal(size=y.shape)
        finite = (costs(y+eps*direction)-costs(y-eps*direction))/(2*eps)
        assert_allclose(np.sum(grad*direction, axis=(-2, -1)), finite, rtol=2.e-7, atol=2.e-9)
        for g in (1, 2):
            col = rng.normal(size=raw.shape[1])
            vector = rng.normal(size=raw.shape[-2:])
            delta = np.zeros_like(raw)
            delta[g] = col[:, None, None]*vector
            expected = policy.pullback(grad, outer, inner, g, col)
            def score(h):
                return smooth_reference(costs(scenarios(raw+h*delta)), tau)
            assert_allclose(np.sum(expected*vector, axis=(1, 2)), (score(eps)-score(-eps))/(2*eps),
                            atol=3.e-9, rtol=1.e-6)

    def test_tied_singular_values_are_supporting_subgradients(self):
        y = np.zeros((4, 3, 6, 2))
        y[..., -2:, :] = GOAL
        y[:, 0, :2] = 3.*np.eye(2)
        y[:, 0, -2:] += 4.*np.eye(2)
        y[:, 1, -2:] += 2.*np.eye(2)
        grad = policy.gradients(y, GOAL)
        assert_array_equal(grad[:, 2], 0.)
        assert_allclose(np.linalg.norm(grad[:, :2], axis=(-2, -1)), 1.)
        rng = np.random.default_rng(37)
        for _ in range(12):
            d = rng.normal(size=y.shape)
            p = (d*grad).sum(axis=(-2, -1))
            # At a tie use the two one-sided supporting inequalities.
            for h in (1.e-6, .1):
                self.assertTrue(np.all(costs(y+h*d) >= costs(y)+h*p-2.e-13))
                self.assertTrue(np.all(costs(y-h*d) >= costs(y)-h*p-2.e-13))

    def test_active_scores_via_all_basis_directions(self):
        idx, z, _, pilots = sample(7)
        k = policy.gram(idx, z[0], pilots)
        known = np.zeros(z.shape[:2], bool)
        known[0] = True
        known[:, pilots] = True
        known[1, 1] = True
        c = {}
        for g in (1, 2):
            use = np.flatnonzero(known[g])[1:]
            c[g] = k-k[:, use]@np.linalg.solve(k[np.ix_(use, use)], k[use])
        # Include a zero-variance unobserved candidate.
        c[2][1] = c[2][:, 1] = 0.
        y = scenarios(z)
        t = costs(y)
        tau = .05*np.median(t)
        a = -smooth_reference(t, tau)[1:]/tau
        p = .9*np.exp(a-np.logaddexp.reduce(a))+.1/len(a)
        actual = policy.priorities(y, GOAL, t, known, k, c, pilots)
        self.assertTrue(np.isneginf(actual[known]).all())
        self.assertEqual(actual[2, 1], 0.)
        for g, i in zip(*np.where(~known)):
            if c[g][i, i] < 1.e-12:
                continue
            mixed = (z[g]-z[g, 0])-(z[0]-z[0, 0])
            scale2 = np.sum(mixed[pilots]**2)/sum(k[j, j] for j in pilots)
            score = 0.
            for u, v in np.ndindex(z.shape[-2:]):
                delta = np.zeros_like(z)
                delta[g, :, u, v] = c[g][:, i]/np.sqrt(c[g][i, i])
                def evaluate(h):
                    return smooth_reference(costs(scenarios(z+h*delta)), tau)[1:]
                h = 5.e-7
                q = (evaluate(h)-evaluate(-h))/(2*h)
                score += .5*p@np.square(q[:, None]-q[None, :])@p
            self.assertAlmostEqual(actual[g, i], scale2*score, delta=1.e-8*scale2+1.e-12)


class Acquisition(unittest.TestCase):
    def test_exact_budget_and_invisibility_of_unqueried_data(self):
        for n in (7, 8, 9):
            ids, z, h0, pilots = sample(n)
            for method in ("flat", "secant", "active"):
                with self.subTest(n=n, method=method):
                    queried = []

                    def fetch(g, i):
                        self.assertNotIn((g, i), queried)
                        queried.append((g, i))
                        return z[g, i].copy()

                    j, hat, trace = policy.choose(h0, GOAL, ids, pilots, method, fetch)
                    self.assertEqual(len(queried), 19)
                    self.assertEqual(queried[:n], [(0, i) for i in range(n)])
                    self.assertEqual(set(queried[n:n+6]), {(g, i) for g in (1, 2) for i in pilots})
                    self.assertEqual(queried[n+6:], [tuple(r["query"]) for r in trace[:-1]])
                    self.assertEqual([r["count"] for r in trace], list(range(n+9, 23)))
                    seen = {}
                    for g, i in queried:
                        assert_array_equal(hat[g, i], z[g, i])
                        seen[g, i] = z[g, i]
                    self.assertTrue(np.isfinite(hat).all())
                    # Re-run with no access to any value outside the original trace.
                    again = policy.choose(h0, GOAL, ids, pilots, method, lambda g, i: seen[g, i])
                    self.assertEqual((j, trace), (again[0], again[2]))
                    assert_array_equal(hat, again[1])
                    sc = costs(scenarios(h0+(hat-z[0, 0])))
                    score = (sc-sc.min(axis=1)[:, None]).max(axis=0)
                    self.assertEqual(j, 1+int(score[1:].argmin()))
                    assert_allclose(sc, trace[-1]["losses"], atol=1.e-13)

    def test_budget_endpoints_and_ties(self):
        ids, z, h0, pilots = sample()
        n = len(ids)
        for budget in (n+8, 3*n+4):
            with self.assertRaises(ValueError):
                policy.choose(h0, GOAL, ids, pilots, "active", lambda *_: self.fail(), budget)
        for method in ("flat", "secant", "active"):
            _, _, history = policy.choose(h0, GOAL, ids, pilots, method, lambda g, i: z[g, i], n+9)
            self.assertEqual(len(history), 1)
            _, complete, _ = policy.choose(h0, GOAL, ids, pilots, method, lambda g, i: z[g, i], 3*n+3)
            assert_array_equal(complete, z)
            j, hat, history = policy.choose(h0, GOAL, ids, pilots, method, lambda *_: h0)
            self.assertEqual(j, 1)
            self.assertEqual(history[-1]["count"], 22)
            assert_array_equal(hat, np.broadcast_to(h0, hat.shape))


class Protocol(unittest.TestCase):
    """Exercise real R6 de-duplication and normalization with an in-memory backend."""

    def setUp(self):
        self.idx, self.z, self.h0, self.pilots = sample()
        self.keys = [f"layout_{i}" for i in range(len(self.idx))]
        self.layouts = [(i, None) for i in range(len(self.idx))]
        self.calls = []
        self.w = Path("synthetic")
        self.dev = "circ_rot"
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)

        def replace(obj, attr, new):
            self.stack.enter_context(patch.object(obj, attr, new))

        def layout_key(i, _):
            return "background" if i is None else self.keys[i]

        def response(_work, layout, m, order, _cache):
            self.assertEqual(order, 6)
            key = layout_key(*layout)
            self.calls.append((m, key))
            # The background's outer Gram and mean core response are both I.
            raw = np.zeros((4, 2, 2))
            raw[0] = raw[1] = np.eye(2)
            if layout[0] is not None:
                field = self.z[MESH.index(m), layout[0]]
                raw[0] = field[-2:]
                raw[1:] += field[:-2].reshape(3, 2, 2)
            return raw.reshape(2, 2, 2, 2), dict(mesh=m, key=key, order=order)

        core = np.array([[True, False], [False, False]])
        for module in (search, ports, design):
            replace(module, "archived_workflow", lambda *_: (None, None, None))
            replace(module, "geometry_id", layout_key)
        for module in (search, ports):
            replace(module, "masks", lambda *_: (core, None, ~core))
        replace(ports, "fetch", response)
        replace(ports, "uniform", lambda: (None, None))
        replace(search, "catalog", lambda *_: (None, None))
        replace(search, "rebuild", lambda db, shell, idx: self.layouts[idx[0]])
        replace(design, "target", lambda *_: GOAL)

    def test_generation_mixes_and_anchor_query(self):
        var = self.z[0]+.23*self.z[1]
        pilots = self.pilots
        records = [dict(idx=self.idx[i], D=var[i]) for i in pilots]
        observed = []

        def measure(work, dev, layout, m):
            observed.append((layout[0], m))
            return self.h0, dict(key=self.keys[0])

        # The seed with the lowest first-stage loss need not be seed zero.
        win = pilots.index(0)
        anchor_drift = self.z[:, 0]-self.z[0, 0]
        original = self.h0+anchor_drift[:, None]+(var[pilots]-var[0])
        integral = self.h0+(self.z[:, pilots]-self.z[0, 0])
        old = costs(scenarios(original))
        new = costs(scenarios(integral))
        self.assertGreater(abs(new-old).max(), .01)
        with patch.object(search, "measure", measure), patch.object(Path, "is_file", return_value=False):
            for mode in ("plain", "early", "split", "integral", "mixed"):
                self.calls.clear()
                obj = search.Strategy(self.w, self.dev, mode)
                with self.assertRaises(RuntimeError):
                    obj.observe(self.w, self.dev, 0, None, 25)
                h0, _, _ = obj.observe(self.w, self.dev, 0, None, 20)
                with self.assertRaises(RuntimeError):
                    obj.observe(self.w, self.dev, 0, None, 20)
                obj.initialize(h0, GOAL, win, records)
                self.assertEqual(len(self.calls), 12)
                self.assertEqual(len(set(self.calls)), 12)
                for seed in range(3):
                    for pos, i in enumerate(pilots):
                        corrected = var[i]+(h0-var[0])
                        got = obj.evaluate(seed, corrected, self.idx[i])
                        if mode == "plain" or (mode in ("mixed", "split") and seed == win):
                            expected = costs(corrected)
                        else:
                            table = old if mode in ("early", "split") else new
                            expected = np.max(table[:, pos]-table.min(axis=1))
                        self.assertAlmostEqual(got, expected, places=12)
                self.assertEqual(len(self.calls), 12)
        self.assertEqual(observed, [(0, 20)]*5)

    def run_decision(self, method, lift, trial_shift, focus, cache):
        self.calls.clear()
        order, frozen = [], []
        pilot_log = [dict(mesh=m, key=k) for m in MESH
                     for k in (["background"]+[self.keys[i] for i in self.pilots])]
        bundle = (dict(generation=dict(r6=pilot_log)), dict(idx=self.idx, H0=self.h0),
                  self.pilots, self.keys, self.layouts)

        def lock(path, record):
            self.assertEqual(order, [])
            self.assertEqual(len(self.calls), 22)
            self.assertEqual(len(set(self.calls)), 22)
            self.assertEqual(set(m for m, k in self.calls if k == "background"), set(MESH))
            self.assertTrue(all((p["mesh"], p["key"]) in self.calls for p in pilot_log))
            order.append("lock")
            frozen.append(record.copy())

        def measure(w, dev, layout, m):
            self.assertEqual(order, ["lock"])
            self.assertEqual(m, 20)
            self.assertEqual(layout[0], frozen[0]["proposal"])
            self.assertNotEqual(layout[0], 0)
            order.append("trial")
            return self.z[0, layout[0]]+trial_shift, dict(key=self.keys[layout[0]])

        def bound(w, dev, layout, m):
            self.assertTrue(lift)
            self.assertEqual(order[:2], ["lock", "trial"])
            i = layout[0]
            self.assertIn(i, (0, frozen[0]["proposal"]))
            self.assertIn(m, (25, 30))
            order.append((m, i))
            field = np.zeros_like(self.h0)
            field[-2:] = GOAL
            field[0, 0] = .01 if (i == 0) == focus else 10.
            return field, np.array([3.e-5, 4.e-5]), [dict(key=self.keys[i]), dict(key="background")]

        with (patch.object(design, "locked", lock), patch.object(design, "measure", measure),
              patch.object(design, "bound", bound)):
            out = design.decision(self.w, self.dev, False, "mixed", method, bundle, cache, lift=lift)
        self.assertEqual(out["pre"], frozen[0])
        self.assertEqual(out["queries"], [self.keys[0], self.keys[out["proposal"]]])
        self.assertEqual(order[:2], ["lock", "trial"])
        return out, order[2:]

    def test_lock_precedes_trial_and_corrections(self):
        for method in ("flat", "secant", "active"):
            with self.subTest(method=method):
                before, updates = self.run_decision(method, False, .04, True, {})
                self.assertEqual(updates, [])
                self.assertNotIn("selected", before)
                first, updates = self.run_decision(method, True, .04, True, {})
                j = first["proposal"]
                self.assertEqual(updates, [(25, 0), (25, j), (30, 0), (30, j)])
                self.assertEqual(first["pre"], before["pre"])
                self.assertEqual(first["post"], before["post"])
                self.assertEqual(first["selected"], 0)
                cache = {}
                other, _ = self.run_decision(method, True, -.08, False, cache)
                self.assertEqual(other["pre"], first["pre"])
                self.assertNotEqual(other["trial"], first["trial"])
                self.assertEqual(other["selected"], j)
                self.assertEqual(other["key"], self.keys[j])
                replay, updates = self.run_decision(method, True, -.08, False, cache)
                self.assertEqual(updates, [])
                self.assertEqual(replay, other)
                assert_allclose(other["state"]["widths"], scenarios(np.array([[0., 0.],
                    [5.e-5, 5.e-5], [5.e-5, 5.e-5]])), atol=1.e-14)


class TimerReplay(unittest.TestCase):
    def test_only_wall_time_is_ignored(self):
        import json
        from tempfile import TemporaryDirectory
        from .tangent_design import lock_results

        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"record.json"
            record = {"active": {"selected": 1, "calls": [{"key": "a", "sec": 3.1, "mesh": 20}]}}
            lock_results(file, record)
            record["active"]["calls"][0]["sec"] = 5.2
            lock_results(file, record)
            self.assertEqual(json.loads(file.read_text())["active"]["calls"][0]["sec"], 3.1)
            record["active"]["calls"][0]["mesh"] = 30
            with self.assertRaises(ValueError):
                lock_results(file, record)
            record["active"]["calls"][0]["mesh"] = 20
            record["active"]["selected"] = 0
            with self.assertRaises(ValueError):
                lock_results(file, record)


if __name__ == "__main__":
    unittest.main()
