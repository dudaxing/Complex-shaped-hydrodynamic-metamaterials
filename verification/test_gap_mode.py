"""Vertical ablation checks on one tiny MAC grid and synthetic paired fields."""
import ast
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu

from reproduction.em_solver import _cutcell_alpha
from . import gap_mode as gm, gap_tipfit as fit
from .gap_mechanism import _regions
from .neighbor_schur import _springs, mac


def _forms():
    """Exercise just the pinned assembler without its batch dependencies or MKL."""
    here = Path(gm.__file__).resolve().parent
    path = here/"lid_full.py"
    if path.is_file():
        source = path.read_bytes().replace(b"\r\n", b"\n")
    else:
        try:
            source = subprocess.check_output(["git", "show", gm.ARCHIVE+":verification/lid_full.py"],
                                             cwd=here.parent, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.CalledProcessError):
            raise unittest.SkipTest("Requires pinned assembler source")
    if gm._digest(source) != gm.ledger.SIGNATURE:
        raise AssertionError("Changed assembler")
    names = {"profile", "gram", "horizontal", "scalar_laplace", "forms", "wblock", "assembly"}
    mod = ast.parse(source)
    mod.body = [node for node in mod.body if isinstance(node, ast.FunctionDef) and node.name in names]
    ns = dict(np=np, sp=sp, _cutcell_alpha=_cutcell_alpha, _springs=_springs, mac=mac)
    exec(compile(mod, str(path), "exec"), ns)
    return ns


class TestRestriction(unittest.TestCase):
    def test_profile_support(self):
        for kw in (dict(gap=0.), dict(gap=.1), dict(level=2), dict(depth=2.2), dict(n=12)):
            with self.assertRaises(ValueError):
                gm.reduced_profile(None, **kw)

    def test_same_depth_functions_as_fitted(self):
        f = _forms()["profile"]
        c, rows = gm.reduced_profile(f)
        x, _ = np.polynomial.legendre.leggauss(48)
        for (a, b), (w, u, dz, j, r) in zip(((0., 1.8), (1.8, 2.)), rows, strict=True):
            z = a+(x+1)*(b-a)/2
            np.testing.assert_allclose((u, dz, j), fit._vertical(z, 2., .2, 1), atol=2.e-14)
            np.testing.assert_allclose(c@r, 0., atol=2.e-15)
            self.assertEqual(np.linalg.matrix_rank(r), 2)
            self.assertAlmostEqual(sum(w), b-a)
        tip = fit._vertical(np.array([1.8]), 2., .2, 1)[2]
        self.assertGreater(np.linalg.norm(r.T@tip), 1.e-3)
        np.testing.assert_allclose(c, fit._vertical(np.array([2.]), 2., .2, 1)[2].ravel())

    def test_principal_submatrix_and_energy_difference(self):
        mod = _forms()
        p, u, v = np.ones((6, 6)), np.ones((7, 6)), np.ones((6, 7))
        p[2:4, 2:4] = u[2:5, 2:4] = v[2:4, 2:5] = -1.
        def matrix():
            tab = mod["forms"]((p, u, v), 6, .2, 1)
            upper = mod["assembly"](tab)
            t = upper+upper.T-sp.diags(upper.diagonal())
            rhs = tab["rhs"]
            return t.tocsc(), rhs, splu(t.tocsc()).solve(rhs), len(tab["f"])

        T, f, x, nf = matrix()
        orig = mod["profile"]
        mod["profile"] = lambda *a, **kw: gm.reduced_profile(orig, *a, **kw)
        t, g, y, nr = matrix()
        self.assertEqual(nf, nr)
        retained = np.r_[:2*nf, 3*nf:T.shape[0]]
        np.testing.assert_array_equal(g, f[retained])
        np.testing.assert_allclose(t.toarray(), T[retained][:, retained].toarray(),
                                   atol=3.e-14, rtol=1.e-14)
        error = x.copy()
        error[retained] -= y
        gain = f.T@x-g.T@y
        np.testing.assert_allclose(T@x, f, atol=2.e-12)
        np.testing.assert_allclose(t@y, g, atol=2.e-12)
        np.testing.assert_allclose(gain, error.T@(T@error), atol=1.e-13)
        self.assertGreater(np.linalg.eigvalsh(gain).min(), 1.e-8)


def _row(s, blank, scale, anti=0., method="mac", m=10):
    d = "circ_conc"
    core = _regions(d)[0]
    b = np.broadcast_to(blank*np.eye(2), (50, 50, 2, 2)).copy()
    a = b.copy()
    a[core] = np.diag((scale+anti, scale-anti))*blank
    return dict(device=d, tag="cad", variant="cad", key=gm.KEYS[d, "cad"], scenario=s,
                method=method, level=1, mesh=m, u=a, blank=b, A=a[core].mean(0), B=b[core].mean(0))


def _file(folder, d, v, a, **overrides):
    p = np.zeros((50, 50, 2))
    meta = dict(**gm._fingerprint(), archive=gm.ARCHIVE, method=gm.METHOD,
                label=gm._name(d, v, 10), level=gm.LEVEL, origin="fresh_reduced", keep=list(gm.KEEP),
                gap_um=160, depth_um=1600, mesh=10, device=d, variant=v, key=gm.KEYS[d, v],
                sha256=gm.ledger.digest(a), pressure_sha256=gm.ledger.digest(p),
                ndof=300, stored_nnz=520, ordering="native", seconds=.1, work_residual=0.)
    for axis in "xy":
        for name, value in (("flux", 0.), ("residual", 0.), ("vertical_energy", .001),
                            ("vertical_rms", .01), ("over_tip", .001), ("upper", .01)):
            meta[name+"_"+axis] = value
    meta.update(overrides)
    path = folder/(gm._name(d, v, 10)+".npz")
    np.savez_compressed(path, fields=a, pressure=p, meta=json.dumps(meta))
    return path


class TestReplay(unittest.TestCase):
    def test_result_identity(self):
        d, v = "uniform", "bg"
        a = _row("S", .022, 1.)["blank"]
        with TemporaryDirectory() as tmp:
            for wrong in (dict(signature=gm.ledger.SIGNATURE), dict(level=1), dict(keep=[0, 1, 2]),
                          dict(sha256=""), dict(pressure_sha256=""), dict(method="mac"),
                          dict(gap_um=80), dict(residual_x=.1), dict(key="other")):
                path = _file(Path(tmp), d, v, a, **wrong)
                with self.assertRaises(ValueError):
                    gm.read(path, d, v, 10, gm.KEYS[d, v])

    def test_symmetric_pair_and_signs(self):
        n = _row("N", .02, 1.5)
        red = _row("S", .021, 1.48, .004)
        f = _row("S", .022, 1.475, .01)
        fit_n = _row("N", .02, 1.499, method="fit", m=3)
        fit_s = _row("S", .021, 1.478, method="fit", m=3)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"reduced"
            folder.mkdir()
            _file(folder, "uniform", "bg", red["blank"])
            _file(folder, "circ_conc", "cad", red["u"])
            rows = [n, f, fit_n, fit_s]
            t = gm.tables(tmp, rows, {}, partial=True)
            self.assertEqual(len(t["mode_cost"]), 2)
            e, = t["mode_effect"]
            c, = t["mode_cross"]
            self.assertAlmostEqual(e["G_N"], 1.5)
            self.assertAlmostEqual(e["b_shift"], .006)
            self.assertAlmostEqual(e["F_shift"], e["D_shift"])
            self.assertAlmostEqual(e["D_full"]-e["D_reduced"], e["D_shift"])
            self.assertAlmostEqual(e["D_shift_core"]+e["D_shift_bg"], e["D_shift"])
            self.assertAlmostEqual(e["db_shift_rim"]+e["db_shift_bulk"], e["b_shift"])
            self.assertAlmostEqual(c["D_fit"], .021)
            for k in ("G", "D", "F", "b", "E", "L"):
                self.assertAlmostEqual(c[k+"_full_minus_fit"],
                                       c[k+"_mode_shift"]+c[k+"_reduced_minus_fit"])
            self.assertGreater(c["D_abs_improvement"], 0.)
            with self.assertRaises(ValueError):
                gm.tables(tmp, rows, {})
            with self.assertRaises(ValueError):
                gm.tables(tmp, rows+[n], {}, partial=True)
            with self.assertRaises(ValueError):
                gm.tables(tmp, [dict(n, key="fab"), f], {}, partial=True)
            with self.assertRaises(ValueError):
                gm._effect(n, red, f["u"], f["blank"])

    def test_rank_flip(self):
        n, s, a = _row("N", .02, 1.5), _row("S", .022, 1.46), _row("S", .021, 1.47)
        e = gm._effect(n, s, a["u"], a["blank"])
        ref = dict(e, variant="fab", D_full=.035, D_reduced=.035)
        _, rank = gm._contrasts([e, ref], {}, True)
        flip, = [r for r in rank if r["quantity"] == "D"]
        self.assertAlmostEqual(flip["shift"], .01)
        self.assertEqual(flip["sign_flip"], 1)
