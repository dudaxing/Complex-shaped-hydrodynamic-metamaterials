"""Independent checks of global pressure connectivity, the solver and the tabulation."""
import csv
from importlib.util import find_spec
import unittest

import numpy as np
from scipy import sparse

from . import port_operator as op
from . import tol_direct as td
from .limit_work import DATA


class _RoundWall:
    @staticmethod
    def eval_shape_sdf_world(x, y, cx, cy, kind, p, poly):
        return np.hypot(x-cx, y-cy)-p[0]/2.


class TestDirect(unittest.TestCase):
    def test_directional_order_requires_more_than_a_trace(self):
        u = np.eye(2)[None, None]
        lo, hi = td._mobility_drop(u, .8*u)
        np.testing.assert_allclose([lo, hi], [.2, .2])
        v = np.array([[.8, .3], [.3, .8]])[None, None]
        with self.assertRaises(ArithmeticError):
            td._mobility_drop(u, v)

    def test_pressure_graph(self):
        p = np.ones((7, 7))
        u, v = np.ones((8, 7)), np.ones((7, 8))
        # Close off two points with a single active face between them.
        u[2, 4] = u[4, 4] = 0.
        v[2:4, 4:6] = 0.
        self.assertEqual(td._connected((p, u, v)), 2)
        np.testing.assert_array_equal(np.argwhere(p == 0), [[2, 4], [3, 4]])
        p[0, 0] = 0.
        with self.assertRaises(ValueError):
            td._connected((p, u, v))

    @unittest.skipUnless(find_spec("pypardiso"), "requires optional MKL solver")
    def test_monolith_against_affine_forcing_and_full_trace(self):
        mesh = 10
        sid, params = td.uniform(2)
        params[:, :, 0] = [[.43, .51], [.56, .60]]
        wall = _RoundWall()
        grids = td.assemble(wall, sid, params, mesh)
        self.assertEqual(td._connected(grids), 0)
        result = td.solve(grids, mesh)
        # An independent affine boundary-pressure RHS differs by a pressure gradient.
        system = td.mac(grids, 1./mesh, False)
        A = system.A+sparse.diags(td.DRAG*system.F.sum(axis=1))
        n = len(grids[0])
        rhs = np.zeros_like(system.F)
        for axis, idx in enumerate(system.faces):
            for edge, sign in ((0, 1), (n, -1)):
                face = np.take(idx, edge, axis=axis)
                rhs[face, axis] = -sign*(edge-n/2)/mesh**2
                rhs[face, 1-axis] = -sign*(np.arange(n)+.5-n/2)/mesh**2
        x = sparse.linalg.splu(A.tocsc()).solve(rhs)
        field = td._means(system.fields(x), mesh)
        np.testing.assert_allclose(result["fields"], field, atol=1e-11, rtol=0.)
        blocks = [op.condense_tile(*op.distances(wall, 0, p, mesh), mesh, mesh, td.DRAG)
                  for p in params.reshape(-1, 9)]
        trace, _ = op._global(blocks, 2, mesh)
        np.testing.assert_allclose(trace, field, atol=1e-11, rtol=0.)

    def test_ranks_are_within_one_state(self):
        rows = [dict(device="a", state=s, L=a, r6_L=b)
                for s in ("nominal", "other") for a, b in [(1., 2.), (2., 1.), (4., 4.)]]
        td._rank(rows)
        self.assertEqual([r["rank_L"] for r in rows], [1, 2, 3]*2)
        self.assertEqual([r["rank_r6_L"] for r in rows], [2, 1, 3]*2)
        with self.assertRaises(ValueError):
            td._rank(rows[:-1])

    def test_paired_archive(self):
        with (DATA/"tol_direct.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        names = {td.BG: td.uniform(), **td.load_layouts()}
        self.assertEqual(len(rows), 57)
        identity = {r["r6_identity"] for r in rows}
        self.assertEqual(len(identity), 1)
        states = ("nominal", "minus5", "plus5")
        table = {(r["state"], r["device"], r["variant"]): r for r in rows}
        self.assertEqual(set(table), {(s, *k) for s in states for k in names})
        self.assertEqual(sum(int(r["sealed"]) for r in rows), 14)
        for state, k in zip(states, (16, 16, 18), strict=True):
            expected = 2500*(3*30**2 - k*k - 2*k*(k+1)) + 3000
            self.assertEqual(int(table[state, *td.BG]["ndof"]), expected)
        for (state, device, variant), r in table.items():
            case = device, variant
            self.assertEqual(r["layout_sha256"], td.geometry_id(*names[case]))
            self.assertEqual(float(r["bias_um"]), td.BIASES[state])
            self.assertEqual(int(r["mesh"]), 30)
            self.assertGreater(int(r["ndof"]), int(r["r6_ndof"]))
            lo, hi = float(r["mobility_drop_min"]), float(r["mobility_drop_max"])
            self.assertTrue(0 <= lo <= hi)
            self.assertAlmostEqual(-2*float(r["diff_k_mean"]), lo+hi)
            points = set(r["sealed_ij"].split())
            self.assertEqual(len(points), int(r["sealed"]))
            if state != "nominal":
                self.assertFalse(points)
            for key in ("residual_x", "residual_y", "r6_residual", "reciprocity"):
                self.assertTrue(0 <= float(r[key]) < 1.e-7)
            for key in ("field_sha256", "r6_field_sha256", "r6_identity"):
                self.assertRegex(r[key], "^[0-9a-f]{64}$")
            for prefix in ("", "r6_"):
                val = lambda k: float(r[prefix+k])
                self.assertAlmostEqual(val("Q_mean"), val("k_mean")*2*(8e-4)**3*60e6/1.002e-3)
                self.assertAlmostEqual(val("Q_x"), val("k_xx")*2*(8e-4)**3*60e6/1.002e-3)
                if case == td.BG:
                    self.assertEqual(r[prefix+"L"], "")
                    continue
                self.assertAlmostEqual(val("L"), np.hypot(val("E"), val("J")))
                rank = 1+sum(float(q[prefix+"L"]) < val("L") for q in rows
                             if q["state"] == state and q["device"] == device)
                self.assertEqual(int(r["rank_"+prefix+"L"]), rank)
                if state != "nominal":
                    for key in ("L", "Q_mean"):
                        base = float(table["nominal", *case][prefix+key])
                        self.assertAlmostEqual(val("delta_"+key), val(key)-base)
            if case != td.BG:
                self.assertAlmostEqual(float(r["diff_L"]), float(r["r6_L"])-float(r["L"]))
        reversals = {(r["state"], r["device"]) for r in rows
                     if r["rank_L"] == "1" and r["rank_r6_L"] != "1"}
        self.assertEqual(reversals, {("nominal", "comp_cloak"), ("plus5", "comp_cloak"),
                                     ("plus5", "circ_rot")})
        for key, wrong in (("delta_L", 5), ("delta_Q_mean", 0)):
            changes = [r for r in rows if r[key] and r["device"] != "bg"]
            self.assertEqual(len(changes), 36)
            self.assertEqual(sum(float(r[key])*float(r["r6_"+key]) < 0 for r in changes), wrong)


if __name__ == "__main__":
    unittest.main()
