"""Independent checks of heterogeneous MAC distances and the plus2_shell archive."""
import csv
import hashlib
from importlib.util import find_spec
from itertools import product
import unittest

import numpy as np

from reproduction import geometry
from . import coop_shell as shell, limit_wall
from .coop_analysis import DATA, MESHES, ORDER, SOURCES, STARTS


class Disk:
    """Small analytic wall. The first parameter denotes the diameter."""
    def __init__(self, shift):
        self.shift = shift

    def eval_shape_sdf_world(self, x, y, cx, cy, kind, p, poly):
        return np.hypot(x-cx, y-cy)-(p[0]/2+self.shift)


class ByCell:
    """Use a reserved mock parameter to route the original global assembler."""
    def __init__(self, walls):
        self.walls = walls

    def eval_shape_sdf_world(self, x, y, cx, cy, kind, p, poly):
        selected = self.walls[int(p[-1])]
        original = p.copy()
        original[-1] = 0.
        return selected.eval_shape_sdf_world(x, y, cx, cy, kind, original, poly)


class ShellAssembly(unittest.TestCase):
    def setUp(self):
        self.walls = {0: Disk(0.), 1: Disk(2./800)}
        # Asymmetry detects transposes. Repeated tiles need different offsets.
        self.shift = np.array([[0, 1, 0], [0, 1, 1], [1, 0, 1]], np.int8)
        self.pair = limit_wall.uniform(3)
        self.pair[1][2, 1, 0] = .41

    def check_arrays(self, actual, reference):
        for got, expected in zip(actual, reference, strict=True):
            self.assertTrue(np.isfinite(got).all())
            np.testing.assert_array_equal(got, expected)

    def test_uniform_offset(self):
        for mesh, z in product((7, 12), (0, 1)):
            actual = shell.assemble(self.walls, self.pair, mesh, np.full_like(self.shift, z))
            self.check_arrays(actual, limit_wall.assemble(self.walls[z], *self.pair, mesh))

    def compare_cells(self, walls):
        sid, params = self.pair
        coded = params.copy()
        coded[..., -1] = self.shift
        for m in (7, 12):
            actual = shell.assemble(walls, self.pair, m, self.shift)
            reference = limit_wall.assemble(ByCell(walls), sid, coded, m)
            self.check_arrays(actual, reference)
            # The positive wall of (0,1) must influence the shared y face
            # even as seen from the unmodified (0,0) side of the interface.
            flat = limit_wall.assemble(walls[0], *self.pair, m)[2]
            self.assertLess(actual[2][m//2, m], flat[m//2, m])
        np.testing.assert_array_equal(params[..., -1], 0.)

    def test_repeated_tile_and_halo(self):
        self.compare_cells(self.walls)

    @unittest.skipUnless(find_spec("shapely"), "requires the optional process geometry package")
    def test_process_wall(self):
        from .tol_geometry import ProcessWall

        class Box:
            @staticmethod
            def shape_local_polygon(kind, p, n_pts):
                return np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*p[:2]/2

        self.compare_cells({0: ProcessWall(Box()), 1: ProcessWall(Box(), bias_um=2.)})

    def test_invalid_inputs(self):
        sid, p = self.pair
        for shift in (self.shift.T[:2], -self.shift, 2*self.shift, self.shift*.5):
            with self.assertRaises(ValueError):
                shell.assemble(self.walls, self.pair, 7, shift)
        for pair in ((sid[:2], p), (sid, p[..., :8])):
            with self.assertRaises(ValueError):
                shell.assemble(self.walls, pair, 7, self.shift)


def rows(name):
    with (DATA/f"coop_{name}.csv").open(encoding="utf8") as source:
        return list(csv.DictReader(source))


def layout_key(sid, params):
    return hashlib.sha256(sid.astype("<i4").tobytes()+params.astype("<f8").tobytes()).hexdigest()


def index(row):
    return row["device"], row["variant"], int(row["mesh"])


class ShellEvidence(unittest.TestCase):
    def test_map_and_geometry(self):
        variants = (*STARTS, *SOURCES)
        records = rows("shell_mac")
        self.assertEqual(len(records), 120)
        self.assertEqual({index(q) for q in records}, set(product(ORDER, (*variants, "background"), MESHES)))
        bg = layout_key(*limit_wall.uniform())
        previous = {index(q): q["key"] for q in rows("plus") if q["scenario"] == "mix_plus_1640_0"}
        self.assertEqual(set(previous), set(product(ORDER, variants, MESHES)))
        x, y = geometry.unit_centroids_mm()
        masks = {}
        for d in ORDER:
            r1, r2, *_ = geometry.get_device_boundaries(d)
            r, theta = np.hypot(x, y), np.arctan2(y, x)
            active = (r > r1(theta)) & (r < r2(theta))
            masks[d] = hashlib.sha256(active.astype("i1").tobytes()).hexdigest()
            np.testing.assert_array_equal(shell.shift_for(d), active)
        self.assertEqual(len({q["identity"] for q in records}), 1)
        with (np.load(DATA/"floor_winners.npz") as old, np.load(DATA/"coop_shortlist.npz") as new):
            for q in records:
                d, v, m = index(q)
                self.assertEqual(q["map_sha256"], masks[d])
                self.assertEqual(q["state"], "plus2_shell")
                self.assertTrue(0 <= float(q["residual"]) < 1.e-7)
                self.assertTrue(0 < int(q["ndof"]) <= int(q["nnz"]))
                self.assertTrue(0 <= int(q["sealed"]) < (50*m)**2)
                for col in ("peak_mib", "seconds"):
                    self.assertTrue(0. < float(q[col]) < np.inf)
                for col in ("field_sha256", "identity"):
                    self.assertRegex(q[col], r"^[0-9a-f]{64}$")
                if v == "background":
                    self.assertEqual(q["key"], bg)
                    continue
                self.assertEqual(q["key"], previous[d, v, m])
                bank = old if v in STARTS else new
                self.assertEqual(q["key"], layout_key(*(bank[f"{d}__{v}__{k}"] for k in ("sid", "params"))))

    def test_observations(self):
        observations = rows("shell")
        ledger = {index(q): q["key"] for q in rows("shell_mac") if q["variant"] != "background"}
        self.assertEqual(len(observations), 108)
        self.assertEqual({index(q) for q in observations}, set(product(ORDER, (*STARTS, *SOURCES), MESHES)))
        with np.load(DATA/"floor_observations.npz") as goals:
            for q in observations:
                d = q["device"]
                self.assertEqual(q["scenario"], "plus2_shell")
                self.assertEqual(q["key"], ledger[index(q)])
                self.assertTrue(0. < float(q["dP_Pa"]) < np.inf)
                c = np.array([float(q["C"+k]) for k in ("xx", "xy", "yx", "yy")]).reshape(2, 2)
                goal = goals[d+"__goal"]
                self.assertGreater(np.linalg.det(c), 0.)
                k = np.sqrt(np.linalg.det(c))
                a = np.degrees(np.arctan2(c[1, 0]-c[0, 1], np.trace(c)))
                e = float(q["E"])
                self.assertTrue(0. <= e < np.inf)
                j = np.linalg.svd(c-goal, compute_uv=False)[0]
                if d.endswith("cloak"):
                    f = e
                elif d.endswith("conc"):
                    f = abs(k-goal[0, 0])
                else:
                    target = np.degrees(np.arctan2(goal[1, 0], goal[0, 0]))
                    f = abs((a-target+180.) % 360.-180.)
                for field, value in (("J", j), ("L", np.hypot(e, j)), ("F", f), ("gain", k), ("angle_deg", a)):
                    self.assertAlmostEqual(float(q[field]), value, delta=1.e-10)
