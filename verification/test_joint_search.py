"""Offline checks for grouped R6 moves and archived two-grid selection. No PDE solves."""
import csv
from collections import defaultdict
import hashlib
from itertools import groupby, product
import math
import unittest

import numpy as np

from . import joint_search as search
from .fab_qa import load_layouts
from .joint_select import short_ids
from .neighbor_fields import DATA
from .tol_response import couple


# Freeze the experimental design independently of the production loops.
DEVICES = ("circ_rot", "comp_cloak", "circ_cloak", "circ_conc", "comp_conc", "comp_rot")
STARTS = ("free", "matched", "v6")
MESHES = (30, 40)
SCENES = ("nominal", "short160", "mix_minus_1560_80", "mix_minus_1640_0", "plus5")
CASES = tuple(product(MESHES, SCENES))
TAGS = ("prior", "cap", "nom", "risk")
STAGES = (
    (("center", 0), ("size", 32), ("angle", 32), ("single", 32), ("balance", 8),
     ("balance", 32), ("balance", 96), ("balance", 224), ("nominal", 32), ("worst", 32)),
    (("center", 0), ("balance", 12), ("balance", 64), ("nominal", 24), ("worst", 24)),
)
SCHEDULE = [(i, rule, radius) for i, stage in enumerate(STAGES) for rule, radius in stage]


def efficient(point, points):
    n, w = point
    return not any(a <= n and b <= w and (a < n or b < w) for a, b in points)


def shortlist(rows, limit):
    excluded = {r["key"] for r in rows if int(r["record"]) == 0}
    distinct = {}
    for r in rows:
        if r["key"] not in excluded:
            distinct.setdefault(r["key"], r)
    pool = list(distinct.values())

    def score(row, tag):
        n, w = float(row["nominal"]), float(row["worst"])
        if tag == "cap":
            return max(n-limit, 0.), w, n
        return (n, w) if tag == "nom" else (w, n)

    result = {}
    for tag in TAGS[1:]:
        choice = min(pool, key=lambda r: score(r, tag))
        result[choice["label"]] = tag
        pool.remove(choice)
    return result


class TestGroups(unittest.TestCase):
    def test_objectives_and_protocol(self):
        self.assertEqual(tuple(search.CASES), CASES)
        self.assertEqual(tuple(search.VARIANTS), STARTS)
        self.assertEqual(set(search.ORDER), set(DEVICES))
        for stage, expected in zip(search.PATHS, STAGES, strict=True):
            actual = tuple((rule, r) for rule, radii in stage for r in radii)
            self.assertEqual((("center", 0),)+actual, expected)
        y = np.zeros((10, 2))
        y[0], y[5], y[3], y[9] = [1.8, .8], [1.6, 2.4], [4., 3.], [3., 5.]
        points = search.objectives(y)
        np.testing.assert_array_equal(points, [[1.8, 4.], [2.4, 5.]])
        for rule, expected in (("balance", [1.315, 2.07]), ("nominal", [.925, 1.23125]),
                               ("worst", [1.0225, 1.28])):
            np.testing.assert_allclose(search.merit(points, [2., 4.], rule), expected, rtol=1.e-14)

    def test_gap_spectrum(self):
        # A rotated reciprocal channel gives a strict Jensen inequality.
        d, gap = 2., .2
        alpha = (gap/d)**3
        v, z = np.array([[.6, -.8], [.8, .6]]), np.array([.05, .7])
        x = (v*z)@v.T
        u = np.broadcast_to(x*d*d/12, (2, 2, 2, 2))
        y = 12*couple(u, d, gap).mean(axis=(0, 1))/d**3

        def f(t):
            return alpha+(1-alpha)**2*t/(1-alpha*t)

        np.testing.assert_allclose(y, (v*f(z))@v.T, rtol=1.e-14)
        self.assertLess(f(x[0, 0]), y[0, 0])
        self.assertLess(y[0, 0], alpha+(1-alpha)*x[0, 0])

    def test_group_menu(self):
        cur, menu = np.zeros(2500, int), np.zeros((3, 2500), int)
        cells = [0, 1, 49, 50, 51, 2450, 2499]
        menu[:2, cells] = 1
        menu[2, :2] = 2
        moves = np.array([(c, 1) for c in cells]+[(0, 2), (1, 2)])
        par = np.zeros((3, 9))
        par[1, 0], par[2, 2] = 1., .1

        def atoms(rule):
            return search.groups(cur, menu, moves, rule, np.ones(3), par)

        self.assertEqual(atoms("size"), [(i,) for i in range(7)])
        self.assertEqual(atoms("angle"), [(7,), (8,)])
        self.assertEqual(atoms("single"), [(i,) for i in range(9)])
        for rule in ("balance", "nominal", "worst"):
            self.assertCountEqual(atoms(rule), atoms("single")+[(0, 2, 5, 6), (0, 1, 3, 4), (7, 8)])

    def test_simultaneous_and_rollback(self):
        # Only the final pair (1,2) is legal. A diagonal neighbour can veto member 2.
        class Gate:
            def safe(self, a, b, dx, dy):
                return not ((a == 1 and (dx, dy) == (0, 1) and b != 2) or (a == 2 and b == 3))

        safe = search.adjacency(Gate(), range(4), n=4)
        ids = np.zeros(16, int)
        moves = np.array([(5, 1), (6, 2)])
        self.assertFalse(search.apply_atom(ids, moves, (0,), safe))
        ids[11] = 3
        before = ids.copy()
        self.assertFalse(search.apply_atom(ids, moves, (0, 1), safe))
        np.testing.assert_array_equal(ids, before)
        ids[11] = 0
        self.assertTrue(search.apply_atom(ids, moves, (0, 1), safe))
        np.testing.assert_array_equal(ids[[5, 6]], [1, 2])

    def test_path_rejection_and_radius(self):
        # The best pair fails, so retry its cells with different destinations.
        moves = np.array([(0, 1), (1, 2), (0, 3), (1, 4), (2, 1), (3, 1)])
        atoms = [(0, 1), (2, 3), (4,), (5,)]
        values = np.tile([1., .1, .4, .3, .1, .1, .2], (10, 1))
        grad = np.zeros((10, 6, 7))
        grad[:, :, 0] = [-.18, -.12, -.08, -.06, -.03, -.02]
        grad[:, :, 3] = np.arange(10)[:, None]*1.e-4
        ids = np.zeros(4, int)

        def run(radii):
            return list(search.path(ids, moves, atoms, values, grad, "balance", radii,
                                    lambda now, c, d: d != 2, [1., 1.]))

        first, last = run([2, 3])
        for (state, predicted, log, rejected), keep in zip((first, last), ([2, 3], [2, 3, 4])):
            expected = ids.copy()
            expected[moves[keep, 0]] = moves[keep, 1]
            np.testing.assert_array_equal(state, expected)
            self.assertEqual(sum(log, []), moves[keep].tolist())
            self.assertEqual(rejected, 1)
            y = values+grad[:, keep].sum(axis=1)
            gram = y[:, [0, 1, 1, 2]].reshape(-1, 2, 2)
            a = np.linalg.eigvalsh(gram)[:, -1]
            b = np.linalg.svd(y[:, 3:].reshape(-1, 2, 2), compute_uv=False)[:, 0]
            np.testing.assert_allclose(predicted, np.sqrt(a+b*b), rtol=1.e-13)
        self.assertFalse(ids.any())
        with self.assertRaises(ArithmeticError):
            run([5])

    def test_screen_without_feasible_new_candidate(self):
        rows = [dict(key=k, record=i, nominal=n, worst=w) for i, (k, n, w) in enumerate(
            [("old", 1, 2), ("old", 1, 2), ("a", 2, 5), ("b", 2, 4),
             ("b", 2, 4), ("c", 3, 3), ("d", 3, 3)])]
        self.assertEqual(short_ids(rows, 1), [3, 2, 5])
        with self.assertRaises(ValueError):
            short_ids(rows[:5], 1)


def read(name, directory=DATA):
    with (directory/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(pair):
    sid, p = pair
    return hashlib.sha256(sid.astype("<i4").tobytes()+p.astype("<f8").tobytes()).hexdigest()


def completions(cells):
    """Possible unchanged members of a 2 x 2 patch or quarter-turn orbit."""
    x, y = divmod(cells[0], 50)
    origin = 100*(x//2)+2*(y//2)
    block = {origin+i for i in (0, 1, 50, 51)}
    orbit = {50*x+y, 50*(49-y)+x, 50*(49-x)+49-y, 50*y+49-x}
    selected = set(cells)
    for group in (block, orbit):
        if selected <= group:
            yield sorted(group-selected)


def action_rows(project, starts):
    """Possible pre-projection parameters in each of the nine old and twelve added menu rows."""
    k, p = [], []
    for layouts, actions in (
        (project, [(1., 1., 0.), (1.04, .925, 0.), (.958, 1.045, 0.)]),
        (starts, [(1., 1., -2.5), (1., 1., 2.5), (1.025, .98, -5.), (1.025, .98, 5.)]),
    ):
        for a, b, angle in actions:
            for sid, params in layouts:
                q = params.reshape(-1, 9).copy()
                bg = (sid.ravel() == 0) & (q[:, :3] == (.56, .56, 0.)).all(axis=1)
                if angle:
                    bg &= (q[:, 3:] == 0.).all(axis=1)
                q[~bg, :2] *= [a, b]
                q[~bg, 2] += np.deg2rad(angle)
                k.append(sid.ravel())
                p.append(q)
    return np.stack(k), np.stack(p)


def possible_rows(menu, pair, cells):
    """Necessary projection conditions for each menu row and cell in the proposed group."""
    k = pair[0].ravel()[cells]
    q = pair[1].reshape(-1, 9)[cells]
    raw = menu[1][:, cells]
    ok = (menu[0][:, cells] == k) & (raw[..., 2:] == q[:, 2:]).all(axis=2)
    ok &= (raw[..., 0] >= q[:, 0]) & (raw[..., 1] <= q[:, 1])
    ok[:3] &= (raw[:3] == q).all(axis=2)
    return ok


class TestJointArchive(unittest.TestCase):
    directory = DATA
    devices = DEVICES

    @classmethod
    def setUpClass(cls):
        cls.layouts = load_layouts(cls.directory/"joint_candidates.npz")
        cls.project = load_layouts(DATA/"fab_candidates.npz", [v+"_s0r0" for v in STARTS])
        cls.prior = load_layouts(DATA/"fab_winners.npz")
        cls.cost = {r["device"]: r for r in read("fab_cost")}
        cls.panel = {(r["device"], int(r["mesh"]), r["scenario"]): r for r in read("fab_panel")
                     if r["variant"] == "robust"}
        cls.rows = read("joint_search", cls.directory)

    def by_device(self, table):
        groups = defaultdict(list)
        for r in table:
            groups[r["device"]].append(r)
        self.assertEqual(set(groups), set(self.devices))
        return groups

    def cap(self, dev):
        return max(float(self.panel[dev, m, "nominal"]["L"]) for m in MESHES)

    def test_scores_and_budget(self):
        rows = self.by_device(self.rows)
        factors = self.by_device(read("joint_factors", self.directory))
        expected = [(v, -1, "offset", m, "nominal") for v, m in product(STARTS, MESHES)]
        expected.extend((v, i, rule, m, s) for v in STARTS for i, (_, rule, _) in enumerate(SCHEDULE)
                        for m, s in product(MESHES, ("nominal", "mix_minus_1640", "plus5")))
        prior = {(r["device"], r["variant"], int(r["mesh"]), r["scenario"]): r
                 for r in read("fab_rank")}
        for dev in self.devices:
            with self.subTest(device=dev):
                self.assertCountEqual([(f["variant"], int(f["record"]), f["rule"], int(f["mesh"]),
                                        f["source"]) for f in factors[dev]], expected)
                elapsed = defaultdict(float)
                for f in factors[dev]:
                    self.assertTrue(0 <= float(f["residual"]) < 1.e-7)
                    self.assertGreater(float(f["seconds"]), 0.)
                    elapsed[f["variant"]] += float(f["seconds"])
                cap = self.cap(dev)
                reference = float(self.cost[dev]["winning_score"])
                points, merit = [], {}
                self.assertEqual([(r["variant"], int(r["record"])) for r in rows[dev]],
                                 list(product(STARTS, range(15))))
                for r in rows[dev]:
                    v, i = r["variant"], int(r["record"])
                    self.assertEqual(r["label"], f"{v}_{i:02d}")
                    self.assertEqual((int(r["stage"]), r["rule"], int(r["radius"])), SCHEDULE[i])
                    self.assertEqual(digest(self.layouts[dev, r["label"]]), r["key"])
                    y = [float(r[f"L_{m}_{s}"]) for m, s in CASES]
                    pred = [float(r[f"linear_{m}_{s}"]) for m, s in CASES]
                    self.assertTrue(all(0. <= x < math.inf for x in y+pred))
                    n, w = max(y[0], y[5]), max(y)
                    self.assertEqual((float(r["nominal"]), float(r["worst"])), (n, w))
                    points.append((n, w))
                    merit[v, i] = w/reference+.35*(n/cap)+2*max(0., n/cap-1.)
                    self.assertAlmostEqual(float(r["merit"]), merit[v, i], delta=1.e-12)
                    if r["rule"] == "center":
                        self.assertEqual(pred, y)
                    if not i:
                        self.assertTrue(elapsed[v] <= float(r["task_s"]) < math.inf)
                        for (m, s), x in zip(CASES, y, strict=True):
                            anchor = prior[dev, v, m, s]
                            self.assertEqual(r["key"], anchor["key"])
                            self.assertEqual(digest(self.project[dev, v+"_s0r0"]), anchor["initial_key"])
                            self.assertAlmostEqual(x, float(anchor["refreshed"]), delta=1.e-10)
                    else:
                        self.assertEqual(float(r["task_s"]), 0.)
                for v in STARTS:
                    run = [r for r in rows[dev] if r["variant"] == v]
                    for stage in (range(10), range(10, 15)):
                        win = min(stage, key=lambda j: (merit[v, j], j))
                        for j in stage:
                            self.assertEqual(int(run[j]["chosen"]), int(j == win))
                        if stage.start == 0:
                            self.assertEqual(run[10]["key"], run[win]["key"])
                            for m, s in CASES:
                                field = f"L_{m}_{s}"
                                self.assertAlmostEqual(float(run[10][field]), float(run[win][field]),
                                                       delta=1.e-10)
                screen = shortlist(rows[dev], cap)
                for r, point in zip(rows[dev], points, strict=True):
                    self.assertEqual(r["screen"], screen.get(r["label"], ""))
                    self.assertEqual(int(r["efficient"]), int(efficient(point, points)))

    def test_paths(self):
        rows = self.by_device(self.rows)
        domains = self.by_device(read("joint_domains", self.directory))
        steps = defaultdict(list)
        for z in read("joint_steps", self.directory):
            steps[z["device"], z["label"]].append(tuple(int(z[k]) for k in ("atom", "cell", "dest")))
        self.assertEqual(set(self.layouts), {(r["device"], r["label"]) for r in self.rows})
        self.assertEqual(set(steps), {(r["device"], r["label"]) for r in self.rows if int(r["radius"])})
        for dev in self.devices:
            domain, = domains[dev]
            old, new = int(domain["prior"]), int(domain["new"])
            self.assertEqual(old, int(self.cost[dev]["catalogue_size"]))
            self.assertEqual(domain["prior_digest"], self.cost[dev]["library_key"])
            self.assertEqual(int(domain["blocks"]), 6*new)
            self.assertGreater(float(domain["kernel_um"]), 0.)
            self.assertGreaterEqual(float(domain["width_um"]), 80.2)
            self.assertLessEqual(float(domain["extent_um"]), 380.50000001)
            self.assertLessEqual(float(domain["radius_um"]), 1000.)
            menu = action_rows([self.project[dev, v+"_s0r0"] for v in STARTS],
                               [self.layouts[dev, v+"_00"] for v in STARTS])
            id_to_tile, tile_to_id, paths, unchanged_rows = {}, {}, {}, {}
            for r in rows[dev]:
                v, label = r["variant"], r["label"]
                with self.subTest(device=dev, label=label):
                    log = steps[dev, label]
                    start = self.layouts[dev, v+("_00" if r["stage"] == "0" else "_10")]
                    end = self.layouts[dev, label]
                    rule, rejected = r["rule"], int(r["rejected"])
                    key = (v, r["stage"], rule)
                    prev, conflicts = paths.get(key, ([], 0))
                    self.assertEqual(log[:len(prev)], prev)
                    self.assertGreaterEqual(rejected, conflicts)
                    paths[key] = log, rejected
                    self.assertEqual(len(log), int(r["radius"]))
                    diff = (start[0] != end[0]) | (start[1] != end[1]).any(axis=2)
                    cells = [c for _, c, _ in log]
                    self.assertEqual(sorted(cells), np.flatnonzero(diff).tolist())
                    atoms = [(t, list(g)) for t, g in groupby(log, key=lambda x: x[0])]
                    self.assertEqual([t for t, _ in atoms], list(range(int(r["atoms"]))))
                    grouped = sum(len(g) for _, g in atoms if len(g) > 1)
                    self.assertEqual(grouped, int(r["grouped"]))
                    if rule == "center":
                        self.assertEqual(rejected, 0)
                        unchanged_rows[v, r["stage"]] = possible_rows(menu, start, slice(None))
                        continue
                    if rule in ("size", "angle", "single"):
                        self.assertEqual(grouped, 0)
                    if rule in ("size", "angle"):
                        unchanged = slice(2, None) if rule == "size" else [0, 1, 3, 4, 5, 6, 7, 8]
                        np.testing.assert_array_equal(start[0], end[0])
                        np.testing.assert_array_equal(start[1][..., unchanged], end[1][..., unchanged])
                    k, q = end[0].ravel()[cells], end[1].reshape(-1, 9)[cells]
                    dest = np.array([d for _, _, d in log])
                    self.assertTrue(np.all((0 <= dest) & (dest < old+new)))
                    for d, sid, p in zip(dest, k, q, strict=True):
                        tile = (sid, p.tobytes())
                        self.assertEqual(id_to_tile.setdefault(d, tile), tile)
                        self.assertEqual(tile_to_id.setdefault(tile, d), d)
                    ok = possible_rows(menu, end, cells)
                    ok[:9, dest >= old] = False
                    preserve = unchanged_rows[v, r["stage"]]
                    cursor = 0
                    for _, atom in atoms:
                        size = len(atom)
                        possible = ok[:, cursor:cursor+size].all(axis=1)
                        self.assertTrue(possible.any(), atom)
                        if size > 1:
                            missing = completions([a[1] for a in atom])
                            self.assertTrue(any((possible & preserve[:, other].all(axis=1)).any()
                                                for other in missing), atom)
                        cursor += size

    def test_direct_front(self):
        direct = self.by_device(read("joint_direct", self.directory))
        front = self.by_device(read("joint_front", self.directory))
        winners = load_layouts(self.directory/"joint_winners.npz")
        self.assertEqual(set(winners), {(d, "robust") for d in self.devices})
        alias = {"short160": "nominal", "mix_minus_1640_0": "mix_minus_1560_80"}
        fields = ("L", "E", "J", "gain", "angle_deg", "dP_Pa")
        for dev in self.devices:
            with self.subTest(device=dev):
                pairs = {r["screen"]: self.layouts[dev, r["label"]] for r in self.rows
                         if r["device"] == dev and r["screen"]}
                pairs["prior"] = self.prior[dev, "robust"]
                self.assertEqual(set(pairs), set(TAGS))
                samples, points = {}, {}
                for r in direct[dev]:
                    t, m, s = r["tag"], int(r["mesh"]), r["scenario"]
                    self.assertNotIn((t, m, s), samples)
                    self.assertEqual(r["key"], digest(pairs[t]))
                    self.assertEqual(r["source"], alias.get(s, s))
                    loss, e, j, gain, angle, dp = [float(r[k]) for k in fields]
                    self.assertTrue(min(e, j, gain) >= 0 and dp > 0 and abs(angle) <= 180.)
                    self.assertTrue(all(math.isfinite(float(r[k])) for k in fields))
                    self.assertAlmostEqual(loss, math.hypot(e, j), delta=1.e-12)
                    if t == "prior":
                        old = self.panel[dev, m, s]
                        self.assertEqual(old["key"], r["key"])
                        # The old panel reported only a prediction for the zero-gap sibling.
                        if s != "mix_minus_1640_0":
                            self.assertIn(old["method"], ("MAC", "gap_from_MAC"))
                            for k in fields:
                                self.assertAlmostEqual(float(old[k]), float(r[k]), delta=1.e-10)
                    samples[t, m, s] = loss, dp
                self.assertEqual(set(samples), set(product(TAGS, MESHES, SCENES)))
                for t in TAGS:
                    n = max(samples[t, m, "nominal"][0] for m in MESHES)
                    w = max(samples[t, m, s][0] for m, s in CASES)
                    points[t] = n, w
                    for m in MESHES:
                        for closed, opened, depth, gap in (
                            ("nominal", "short160", 1600, 160),
                            ("mix_minus_1640_0", "mix_minus_1560_80", 1640, 80),
                        ):
                            # Convex spectral bounds on normalized Kxx. No isotropy assumption.
                            alpha = (gap/depth)**3
                            c = 12*.00372*(1.624e-6/60)/(depth*1.e-6)**3
                            x, y = [c/samples[t, m, s][1] for s in (closed, opened)]
                            lower = alpha+(1-alpha)**2*x/(1-alpha*x)
                            self.assertTrue(0 < x <= 1.)
                            self.assertTrue(lower-1.e-10 <= y <= alpha+(1-alpha)*x+1.e-10)
                cap = points["prior"][0]
                self.assertAlmostEqual(cap, self.cap(dev), delta=1.e-11)
                feasible = [t for t in TAGS if points[t][0] <= cap]
                best = min(feasible, key=lambda t: points[t][::-1])
                self.assertCountEqual([r["tag"] for r in front[dev]], TAGS)
                for r in front[dev]:
                    t = r["tag"]
                    self.assertEqual(r["key"], digest(pairs[t]))
                    self.assertEqual(float(r["cap"]), cap)
                    self.assertEqual((float(r["nominal"]), float(r["worst"])), points[t])
                    self.assertEqual(int(r["feasible"]), int(t in feasible))
                    self.assertEqual(int(r["efficient"]), int(efficient(points[t], points.values())))
                    self.assertEqual(int(r["chosen"]), int(t == best))
                self.assertEqual(digest(winners[dev, "robust"]), digest(pairs[best]))
                for a, b in zip(winners[dev, "robust"], pairs[best], strict=True):
                    np.testing.assert_array_equal(a, b)

    def test_mac_budget(self):
        mac = self.by_device(read("joint_mac", self.directory))
        winners = load_layouts(self.directory/"joint_winners.npz")
        identity, = {r["identity"] for r in read("fab_mac")}
        channels = {"nominal": (1600, 0), "mix_minus_1560_80": (1560, 80), "plus5": (1600, 0),
                    "minus5": (1600, 0), "mix_minus_1560_0": (1560, 0)}
        expected = [("trials", t, m, s) for t, m, s in product(TAGS[1:], MESHES, list(channels)[:3])]
        expected.extend(("checks", "robust", m, s) for m, s in product(MESHES, list(channels)[3:]))
        for dev in self.devices:
            with self.subTest(device=dev):
                keys = {r["screen"]: r["key"] for r in self.rows if r["device"] == dev and r["screen"]}
                keys["robust"] = digest(winners[dev, "robust"])
                self.assertCountEqual([(r["role"], r["tag"], int(r["mesh"]), r["state"])
                                       for r in mac[dev]], expected)
                for r in mac[dev]:
                    self.assertEqual(r["key"], keys[r["tag"]])
                    self.assertEqual(r["identity"], identity)
                    self.assertRegex(r["field_sha256"], "^[a-f0-9]{64}$")
                    h, gap = channels[r["state"]]
                    self.assertEqual((int(r["height_um"]), int(r["gap_um"])), (h, gap))
                    self.assertAlmostEqual(float(r["drag"]), 12/((h+gap)/800)**2, delta=1.e-12)
                    self.assertTrue(0 < int(r["ndof"]) <= int(r["nnz"]))
                    self.assertTrue(0 <= int(r["sealed"]) < (50*int(r["mesh"]))**2)
                    for k in ("residual_x", "residual_y"):
                        self.assertTrue(0 <= float(r[k]) < 1.e-7)
                    for k in ("seconds", "peak_mib"):
                        self.assertTrue(0. < float(r[k]) < math.inf)


if __name__ == "__main__":
    unittest.main()
